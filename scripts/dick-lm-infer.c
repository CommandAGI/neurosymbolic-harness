/*
 * High-Performance Native Apple Silicon / POSIX C Int8 Inference Engine for DICK-NS-LM.
 *
 * Optimizations:
 *   - Zero-copy `mmap()` weight loading: N parallel Best-of-N worker processes share physical RAM pages
 *     and cold-start in < 1 ms even for 125M-parameter models!
 *   - ARM NEON SIMD vectorized Int8xFP32 inner dot products (`#ifdef __ARM_NEON`).
 *   - Apple Grand Central Dispatch (`dispatch_apply`) multi-core matvec for large projections (`#ifdef __APPLE__`),
 *     controllable via `DICK_LM_THREADS` (default: 4 when single-process, 2 when spawning parallel Best-of-N workers).
 *   - Supports both v1 ("DICKNSLM") and v2/v3 ("DKLM") headers, RMSNorm, RoPE, GQA + KV-cache, SwiGLU,
 *     repetition penalty, and per-worker `DICK_LM_SEED` RNG seeding.
 *
 * Usage:
 *   dick-lm-infer <weights.bin> <max_new> <temp> <top_k> <end_id> <id0> <id1> ...
 */
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif

typedef struct {
    int rows;
    int cols;
    const float *scales;
    const int8_t *q;
} QMat;

typedef struct {
    const float *norm1;
    QMat wq, wk, wv, wo;
    const float *norm2;
    QMat w1, w3, w2;
} LayerWeights;

typedef struct {
    int vocab_size, dim, n_layers, n_heads, n_kv_heads, d_ff, max_seq;
    QMat tok_emb;
    LayerWeights *layers;
    const float *norm_f;
    void *mmap_base;
    size_t mmap_size;
} Model;

static const uint8_t *advance_ptr(const uint8_t **p, const uint8_t *end, size_t n) {
    if ((size_t)(end - *p) < n) {
        fprintf(stderr, "Unexpected EOF mapping weights\n");
        exit(2);
    }
    const uint8_t *cur = *p;
    *p += n;
    return cur;
}

static QMat map_qmat(const uint8_t **p, const uint8_t *end, int rows, int cols) {
    QMat m;
    m.rows = rows;
    m.cols = cols;
    m.scales = (const float *)advance_ptr(p, end, (size_t)rows * sizeof(float));
    m.q = (const int8_t *)advance_ptr(p, end, (size_t)rows * (size_t)cols);
    return m;
}

static const float *map_fvec(const uint8_t **p, const uint8_t *end, int n) {
    return (const float *)advance_ptr(p, end, (size_t)n * sizeof(float));
}

static void load_model(const char *path, Model *m) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "Failed to open %s\n", path);
        exit(1);
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 36) {
        fprintf(stderr, "Invalid file %s\n", path);
        exit(1);
    }
    void *base = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (base == MAP_FAILED) {
        fprintf(stderr, "mmap failed on %s\n", path);
        exit(1);
    }
    m->mmap_base = base;
    m->mmap_size = (size_t)st.st_size;

    const uint8_t *p = (const uint8_t *)base;
    const uint8_t *end = p + m->mmap_size;

    const uint8_t *magic = advance_ptr(&p, end, 8);
    if (memcmp(magic, "DICKNSLM", 8) != 0 && memcmp(magic, "DKLM", 4) != 0) {
        fprintf(stderr, "Bad magic in %s\n", path);
        exit(1);
    }
    int32_t hdr[7];
    memcpy(hdr, advance_ptr(&p, end, sizeof(hdr)), sizeof(hdr));
    m->vocab_size = hdr[0];
    m->dim = hdr[1];
    m->n_layers = hdr[2];
    m->n_heads = hdr[3];
    m->n_kv_heads = hdr[4];
    m->d_ff = hdr[5];
    m->max_seq = hdr[6];

    int hd = m->dim / m->n_heads;
    int kv_dim = m->n_kv_heads * hd;

    m->tok_emb = map_qmat(&p, end, m->vocab_size, m->dim);
    m->layers = (LayerWeights *)calloc((size_t)m->n_layers, sizeof(LayerWeights));
    for (int l = 0; l < m->n_layers; l++) {
        LayerWeights *lw = &m->layers[l];
        lw->norm1 = map_fvec(&p, end, m->dim);
        lw->wq = map_qmat(&p, end, m->dim, m->dim);
        lw->wk = map_qmat(&p, end, kv_dim, m->dim);
        lw->wv = map_qmat(&p, end, kv_dim, m->dim);
        lw->wo = map_qmat(&p, end, m->dim, m->dim);
        lw->norm2 = map_fvec(&p, end, m->dim);
        lw->w1 = map_qmat(&p, end, m->d_ff, m->dim);
        lw->w3 = map_qmat(&p, end, m->d_ff, m->dim);
        lw->w2 = map_qmat(&p, end, m->dim, m->d_ff);
    }
    m->norm_f = map_fvec(&p, end, m->dim);
}

static inline float dot_i8_f32(const int8_t *row, const float *x, int cols) {
#ifdef __ARM_NEON
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    float32x4_t acc2 = vdupq_n_f32(0.0f);
    float32x4_t acc3 = vdupq_n_f32(0.0f);
    int c = 0;
    for (; c + 16 <= cols; c += 16) {
        int8x16_t q8 = vld1q_s8(row + c);
        int16x8_t q16_lo = vmovl_s8(vget_low_s8(q8));
        int16x8_t q16_hi = vmovl_s8(vget_high_s8(q8));
        float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16_lo)));
        float32x4_t f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16_lo)));
        float32x4_t f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16_hi)));
        float32x4_t f3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16_hi)));
        acc0 = vfmaq_f32(acc0, f0, vld1q_f32(x + c));
        acc1 = vfmaq_f32(acc1, f1, vld1q_f32(x + c + 4));
        acc2 = vfmaq_f32(acc2, f2, vld1q_f32(x + c + 8));
        acc3 = vfmaq_f32(acc3, f3, vld1q_f32(x + c + 12));
    }
    float32x4_t sum4 = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
    float acc = vaddvq_f32(sum4);
    for (; c < cols; c++) acc += (float)row[c] * x[c];
    return acc;
#else
    float acc = 0.0f;
    for (int c = 0; c < cols; c++) acc += (float)row[c] * x[c];
    return acc;
#endif
}

static int g_num_threads = 4;

static void qmatvec(float *out, const QMat *m, const float *x) {
    const int rows = m->rows;
    const int cols = m->cols;
    const float inv127 = 1.0f / 127.0f;
#ifdef __APPLE__
    if (g_num_threads > 1 && rows >= 8192) {
        int chunks = g_num_threads;
        if (chunks > 8) chunks = 8;
        int per = (rows + chunks - 1) / chunks;
        dispatch_apply((size_t)chunks, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t t) {
            int r0 = (int)t * per;
            int r1 = r0 + per;
            if (r1 > rows) r1 = rows;
            for (int r = r0; r < r1; r++) {
                const int8_t *row = m->q + (size_t)r * (size_t)cols;
                out[r] = dot_i8_f32(row, x, cols) * (m->scales[r] * inv127);
            }
        });
        return;
    }
#endif
    for (int r = 0; r < rows; r++) {
        const int8_t *row = m->q + (size_t)r * (size_t)cols;
        out[r] = dot_i8_f32(row, x, cols) * (m->scales[r] * inv127);
    }
}

static void rmsnorm(float *out, const float *x, const float *w, int n) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)n + 1e-5f);
    for (int i = 0; i < n; i++) out[i] = x[i] * inv * w[i];
}

static void rope_inplace(float *v, int n_heads, int hd, int pos, const float *cos_row, const float *sin_row) {
    int half = hd / 2;
    for (int h = 0; h < n_heads; h++) {
        float *hv = v + h * hd;
        for (int i = 0; i < half; i++) {
            float c = cos_row[i], s = sin_row[i];
            float v0 = hv[2 * i], v1 = hv[2 * i + 1];
            hv[2 * i] = v0 * c - v1 * s;
            hv[2 * i + 1] = v0 * s + v1 * c;
        }
    }
    (void)pos;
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
    const char *thr_env = getenv("DICK_LM_THREADS");
    if (thr_env && thr_env[0]) {
        int nt = atoi(thr_env);
        if (nt >= 1 && nt <= 16) g_num_threads = nt;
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
    int half_hd = HD / 2;

    // Precompute RoPE sin/cos table once
    float *rope_cos = (float *)malloc((size_t)S * (size_t)half_hd * sizeof(float));
    float *rope_sin = (float *)malloc((size_t)S * (size_t)half_hd * sizeof(float));
    for (int pos = 0; pos < S; pos++) {
        for (int i = 0; i < half_hd; i++) {
            float freq = 1.0f / powf(10000.0f, (float)(2 * i) / (float)HD);
            float ang = (float)pos * freq;
            rope_cos[(size_t)pos * (size_t)half_hd + i] = cosf(ang);
            rope_sin[(size_t)pos * (size_t)half_hd + i] = sinf(ang);
        }
    }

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
        const int8_t *erow = m.tok_emb.q + (size_t)token * (size_t)D;
        float esc = m.tok_emb.scales[token] / 127.0f;
        for (int d = 0; d < D; d++) x[d] = (float)erow[d] * esc;
        const float *cr = rope_cos + (size_t)pos * (size_t)half_hd;
        const float *sr = rope_sin + (size_t)pos * (size_t)half_hd;

        for (int l = 0; l < L; l++) {
            LayerWeights *lw = &m.layers[l];
            rmsnorm(xb, x, lw->norm1, D);
            qmatvec(q, &lw->wq, xb);
            qmatvec(k, &lw->wk, xb);
            qmatvec(v, &lw->wv, xb);
            rope_inplace(q, H, HD, pos, cr, sr);
            rope_inplace(k, KVH, HD, pos, cr, sr);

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
                hb[i] = (v1 / (1.0f + expf(-v1))) * hb2[i];
            }
            qmatvec(xb2, &lw->w2, hb);
            for (int d = 0; d < D; d++) x[d] += xb2[d];
        }

        if (pos < n_prompt - 1) {
            token = prompt[pos + 1];
        } else {
            rmsnorm(xb, x, m.norm_f, D);
            qmatvec(logits, &m.tok_emb, xb);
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
