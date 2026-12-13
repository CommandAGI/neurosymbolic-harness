/*
 * Native Apple Silicon / POSIX C Int8 Inference Engine for DICK-NS-LM (25M-param Graph-Conditioned Transformer).
 *
 * Reads the exact binary exported by `training/train_dick_nslm_gb10.py` (`dick_nslm_v1.bin`):
 *   - Magic: "DICKNSLM" (8 bytes)
 *   - Header: 7 x int32 (vocab_size, dim, n_layers, n_heads, n_kv_heads, d_ff, max_seq)
 *   - Weights: tok_emb (qmat), per-layer [norm1, wq, wk, wv, wo, norm2, w1, w3, w2], norm_f
 *
 * Implements exact RMSNorm, RoPE, Grouped-Query Attention (GQA) with KV-cache, SwiGLU FFN,
 * and temperature/top-k sampling. Zero external dependencies beyond libc + libm.
 *
 * Usage:
 *   dick-lm-infer <weights.bin> <max_new> <temp> <top_k> <end_id> <id0> <id1> ...
 * Prints space-separated generated token IDs to stdout.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int rows;
    int cols;
    float *scales;
    int8_t *q;
} QMat;

typedef struct {
    float *norm1;
    QMat wq, wk, wv, wo;
    float *norm2;
    QMat w1, w3, w2;
} LayerWeights;

typedef struct {
    int vocab_size, dim, n_layers, n_heads, n_kv_heads, d_ff, max_seq;
    QMat tok_emb;
    LayerWeights *layers;
    float *norm_f;
} Model;

static void read_exact(FILE *f, void *dst, size_t n) {
    if (fread(dst, 1, n, f) != n) {
        fprintf(stderr, "Unexpected EOF reading weights\n");
        exit(2);
    }
}

static QMat read_qmat(FILE *f, int rows, int cols) {
    QMat m;
    m.rows = rows;
    m.cols = cols;
    m.scales = (float *)malloc((size_t)rows * sizeof(float));
    m.q = (int8_t *)malloc((size_t)rows * (size_t)cols);
    read_exact(f, m.scales, (size_t)rows * sizeof(float));
    read_exact(f, m.q, (size_t)rows * (size_t)cols);
    return m;
}

static float *read_fvec(FILE *f, int n) {
    float *v = (float *)malloc((size_t)n * sizeof(float));
    read_exact(f, v, (size_t)n * sizeof(float));
    return v;
}

static void load_model(const char *path, Model *m) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "Failed to open %s\n", path);
        exit(1);
    }
    char magic[8];
    read_exact(f, magic, 8);
    if (memcmp(magic, "DICKNSLM", 8) != 0 && memcmp(magic, "DKLM", 4) != 0) {
        fprintf(stderr, "Bad magic in %s\n", path);
        exit(1);
    }
    int32_t hdr[7];
    read_exact(f, hdr, sizeof(hdr));
    m->vocab_size = hdr[0];
    m->dim = hdr[1];
    m->n_layers = hdr[2];
    m->n_heads = hdr[3];
    m->n_kv_heads = hdr[4];
    m->d_ff = hdr[5];
    m->max_seq = hdr[6];

    int hd = m->dim / m->n_heads;
    int kv_dim = m->n_kv_heads * hd;

    m->tok_emb = read_qmat(f, m->vocab_size, m->dim);
    m->layers = (LayerWeights *)calloc((size_t)m->n_layers, sizeof(LayerWeights));
    for (int l = 0; l < m->n_layers; l++) {
        LayerWeights *lw = &m->layers[l];
        lw->norm1 = read_fvec(f, m->dim);
        lw->wq = read_qmat(f, m->dim, m->dim);
        lw->wk = read_qmat(f, kv_dim, m->dim);
        lw->wv = read_qmat(f, kv_dim, m->dim);
        lw->wo = read_qmat(f, m->dim, m->dim);
        lw->norm2 = read_fvec(f, m->dim);
        lw->w1 = read_qmat(f, m->d_ff, m->dim);
        lw->w3 = read_qmat(f, m->d_ff, m->dim);
        lw->w2 = read_qmat(f, m->dim, m->d_ff);
    }
    m->norm_f = read_fvec(f, m->dim);
    fclose(f);
}

static void rmsnorm(float *out, const float *x, const float *w, int n) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)n + 1e-5f);
    for (int i = 0; i < n; i++) out[i] = x[i] * inv * w[i];
}

static void qmatvec(float *out, const QMat *m, const float *x) {
    const int rows = m->rows;
    const int cols = m->cols;
    for (int r = 0; r < rows; r++) {
        const int8_t *row = m->q + (size_t)r * (size_t)cols;
        float acc = 0.0f;
        for (int c = 0; c < cols; c++) {
            acc += (float)row[c] * x[c];
        }
        out[r] = acc * (m->scales[r] / 127.0f);
    }
}

static void rope_inplace(float *v, int n_heads, int hd, int pos) {
    for (int h = 0; h < n_heads; h++) {
        float *hv = v + h * hd;
        for (int i = 0; i < hd; i += 2) {
            float freq = 1.0f / powf(10000.0f, (float)i / (float)hd);
            float ang = (float)pos * freq;
            float c = cosf(ang), s = sinf(ang);
            float v0 = hv[i], v1 = hv[i + 1];
            hv[i] = v0 * c - v1 * s;
            hv[i + 1] = v0 * s + v1 * c;
        }
    }
}

static uint64_t rng_state = 0x9e3779b97f4a7c15ULL;
static float rand_f32(void) {
    uint64_t x = rng_state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    rng_state = x;
    return (float)((x * 0x2545F4914F6CDD1DULL) >> 40) / 16777216.0f;
}

typedef struct { float val; int idx; } Pair;
static int cmp_pair_desc(const void *a, const void *b) {
    float va = ((const Pair *)a)->val;
    float vb = ((const Pair *)b)->val;
    return (vb > va) - (vb < va);
}

static int sample_topk(const float *logits, int vocab, float temp, int top_k) {
    if (temp <= 0.01f || top_k <= 1) {
        int best = 0;
        for (int i = 1; i < vocab; i++) if (logits[i] > logits[best]) best = i;
        return best;
    }
    Pair *pairs = (Pair *)malloc((size_t)vocab * sizeof(Pair));
    for (int i = 0; i < vocab; i++) { pairs[i].val = logits[i] / temp; pairs[i].idx = i; }
    qsort(pairs, (size_t)vocab, sizeof(Pair), cmp_pair_desc);
    int k = top_k < vocab ? top_k : vocab;
    float maxv = pairs[0].val;
    float sum = 0.0f;
    for (int i = 0; i < k; i++) { pairs[i].val = expf(pairs[i].val - maxv); sum += pairs[i].val; }
    float r = rand_f32() * sum;
    float acc = 0.0f;
    int chosen = pairs[0].idx;
    for (int i = 0; i < k; i++) {
        acc += pairs[i].val;
        if (acc >= r) { chosen = pairs[i].idx; break; }
    }
    free(pairs);
    return chosen;
}

int main(int argc, char **argv) {
    if (argc < 7) {
        fprintf(stderr, "Usage: %s <weights.bin> <max_new> <temp> <top_k> <end_id> <id0> ...\n", argv[0]);
        return 1;
    }
    Model m;
    load_model(argv[1], &m);
    const char *seed_env = getenv("DICK_LM_SEED");
    if (seed_env && seed_env[0]) {
        uint64_t s = (uint64_t)strtoull(seed_env, NULL, 10);
        if (s != 0) rng_state = s ^ 0x9e3779b97f4a7c15ULL;
    }
    int max_new = atoi(argv[2]);
    float temp = (float)atof(argv[3]);
    int top_k = atoi(argv[4]);
    int end_id = atoi(argv[5]);

    int n_prompt = argc - 6;
    if (n_prompt > m.max_seq - 1) n_prompt = m.max_seq - 1;
    int *prompt = (int *)malloc((size_t)n_prompt * sizeof(int));
    for (int i = 0; i < n_prompt; i++) prompt[i] = atoi(argv[6 + i]);

    int D = m.dim, L = m.n_layers, H = m.n_heads, KVH = m.n_kv_heads, HD = D / H, KVD = KVH * HD, FF = m.d_ff, S = m.max_seq;
    int kv_mul = H / KVH;

    float *x = (float *)calloc((size_t)D, sizeof(float));
    float *xb = (float *)calloc((size_t)D, sizeof(float));
    float *xb2 = (float *)calloc((size_t)D, sizeof(float));
    float *q = (float *)calloc((size_t)D, sizeof(float));
    float *k = (float *)calloc((size_t)KVD, sizeof(float));
    float *v = (float *)calloc((size_t)KVD, sizeof(float));
    float *att = (float *)calloc((size_t)S, sizeof(float));
    float *hb = (float *)calloc((size_t)FF, sizeof(float));
    float *hb2 = (float *)calloc((size_t)FF, sizeof(float));
    float *logits = (float *)calloc((size_t)m.vocab_size, sizeof(float));
    float *k_cache = (float *)calloc((size_t)L * (size_t)S * (size_t)KVD, sizeof(float));
    float *v_cache = (float *)calloc((size_t)L * (size_t)S * (size_t)KVD, sizeof(float));

    int total_steps = n_prompt + max_new;
    if (total_steps > S) total_steps = S;
    int token = prompt[0];
    int first_printed = 0;
    int recent_gen[64];
    int recent_n = 0;

    for (int pos = 0; pos < total_steps; pos++) {
        // Embedding lookup
        const int8_t *erow = m.tok_emb.q + (size_t)token * (size_t)D;
        float esc = m.tok_emb.scales[token] / 127.0f;
        for (int d = 0; d < D; d++) x[d] = (float)erow[d] * esc;

        for (int l = 0; l < L; l++) {
            LayerWeights *lw = &m.layers[l];
            rmsnorm(xb, x, lw->norm1, D);
            qmatvec(q, &lw->wq, xb);
            qmatvec(k, &lw->wk, xb);
            qmatvec(v, &lw->wv, xb);
            rope_inplace(q, H, HD, pos);
            rope_inplace(k, KVH, HD, pos);

            size_t loff = (size_t)l * (size_t)S * (size_t)KVD;
            memcpy(k_cache + loff + (size_t)pos * (size_t)KVD, k, (size_t)KVD * sizeof(float));
            memcpy(v_cache + loff + (size_t)pos * (size_t)KVD, v, (size_t)KVD * sizeof(float));

            float scale = 1.0f / sqrtf((float)HD);
            for (int h = 0; h < H; h++) {
                float *qh = q + h * HD;
                int kvh = h / kv_mul;
                float max_a = -1e30f;
                for (int t = 0; t <= pos; t++) {
                    const float *kt = k_cache + loff + (size_t)t * (size_t)KVD + kvh * HD;
                    float dot = 0.0f;
                    for (int i = 0; i < HD; i++) dot += qh[i] * kt[i];
                    att[t] = dot * scale;
                    if (att[t] > max_a) max_a = att[t];
                }
                float sum_a = 0.0f;
                for (int t = 0; t <= pos; t++) { att[t] = expf(att[t] - max_a); sum_a += att[t]; }
                float inv_sum = 1.0f / (sum_a > 1e-12f ? sum_a : 1.0f);
                float *oh = xb + h * HD;
                memset(oh, 0, (size_t)HD * sizeof(float));
                for (int t = 0; t <= pos; t++) {
                    float w = att[t] * inv_sum;
                    const float *vt = v_cache + loff + (size_t)t * (size_t)KVD + kvh * HD;
                    for (int i = 0; i < HD; i++) oh[i] += w * vt[i];
                }
            }
            qmatvec(xb2, &lw->wo, xb);
            for (int d = 0; d < D; d++) x[d] += xb2[d];

            rmsnorm(xb, x, lw->norm2, D);
            qmatvec(hb, &lw->w1, xb);
            qmatvec(hb2, &lw->w3, xb);
            for (int i = 0; i < FF; i++) {
                float v1 = hb[i];
                float silu = v1 / (1.0f + expf(-v1));
                hb[i] = silu * hb2[i];
            }
            qmatvec(xb2, &lw->w2, hb);
            for (int d = 0; d < D; d++) x[d] += xb2[d];
        }

        if (pos < n_prompt - 1) {
            token = prompt[pos + 1];
        } else {
            rmsnorm(xb, x, m.norm_f, D);
            qmatvec(logits, &m.tok_emb, xb);
            // Apply mild repetition penalty (1.18) over recent generated tokens to prevent loops
            int start_r = recent_n > 32 ? recent_n - 32 : 0;
            for (int r = start_r; r < recent_n; r++) {
                int tid = recent_gen[r & 63];
                if (tid >= 0 && tid < m.vocab_size) {
                    logits[tid] = logits[tid] > 0.0f ? logits[tid] / 1.18f : logits[tid] * 1.18f;
                }
            }
            int next_tok = sample_topk(logits, m.vocab_size, temp, top_k);
            if (next_tok == end_id) break;
            recent_gen[recent_n & 63] = next_tok;
            recent_n++;
            if (first_printed) putchar(' ');
            printf("%d", next_tok);
            first_printed = 1;
            token = next_tok;
        }
    }
    putchar('\n');
    return 0;
}
