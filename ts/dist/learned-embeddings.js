/**
 * Compact Int8-Quantized Learned Semantic Embedding Loader for `@commandagi/neurosymbolic-harness`.
 *
 * Loads the GPU-trained token embedding table (`dick_embeddings_v1.bin` + `dick_vocab_v1.json`)
 * exported by `training/train_dick_gb10.py` (~2.1 MB for 32,768 × 64 int8 vectors),
 * giving `NeurosymbolicHarness` real learned lexical & relational semantics in < 15 ms
 * with zero PyTorch / ONNX runtime dependencies!
 */
import { hashTextEmbedding, l2Normalize } from "./graph.js";
const TOKEN_RE = /[a-z0-9_+#]+/g;
export class LearnedTokenEmbeddings {
    dim;
    vocabSize;
    tokToId = new Map();
    weightsInt8;
    scales;
    idf;
    constructor(vocabJson, rawInt8Bytes) {
        this.dim = vocabJson.dim;
        this.vocabSize = vocabJson.vocab.length;
        for (let i = 0; i < vocabJson.vocab.length; i++) {
            this.tokToId.set(vocabJson.vocab[i], i);
        }
        const buf = rawInt8Bytes instanceof Uint8Array
            ? new Int8Array(rawInt8Bytes.buffer, rawInt8Bytes.byteOffset, rawInt8Bytes.byteLength)
            : new Int8Array(rawInt8Bytes);
        if (buf.length < this.vocabSize * this.dim) {
            throw new Error(`LearnedTokenEmbeddings: buffer too small (${buf.length} < ${this.vocabSize * this.dim})`);
        }
        this.weightsInt8 = buf;
        this.scales = Float32Array.from(vocabJson.scales);
        this.idf = new Map(Object.entries(vocabJson.idf ?? {}));
    }
    hasToken(tok) {
        return this.tokToId.has(tok.toLowerCase());
    }
    /** Embed arbitrary text via IDF-weighted dequantized GPU-trained token vectors (fallback to hash for OOV). */
    embedText(text) {
        const dim = this.dim;
        const acc = new Float32Array(dim);
        const toks = text.toLowerCase().match(TOKEN_RE) ?? [];
        let matched = 0;
        for (const tok of toks) {
            const id = this.tokToId.get(tok);
            if (id === undefined || id === 0)
                continue;
            const w = this.idf.get(tok) ?? 1.0;
            const scale = (this.scales[id] / 127.0) * w;
            const offset = id * dim;
            for (let d = 0; d < dim; d++) {
                acc[d] += this.weightsInt8[offset + d] * scale;
            }
            matched++;
        }
        if (matched === 0) {
            return hashTextEmbedding(text, dim);
        }
        return l2Normalize(acc);
    }
    /**
     * Embed text with All-but-the-Top per-token mean centering & unit-norm projection
     * (exact mathematical match to `discover_motifs_cegis.py` isotropic motif space!).
     */
    embedTextCentered(text, meanVector) {
        const dim = this.dim;
        const acc = new Float32Array(dim);
        const toks = (text.toLowerCase().match(TOKEN_RE) ?? []).slice(0, 24);
        let matched = 0;
        for (const tok of toks) {
            const id = this.tokToId.get(tok);
            if (id === undefined || id === 0)
                continue;
            const w = this.idf.get(tok) ?? 1.0;
            const scale = this.scales[id] / 127.0;
            const offset = id * dim;
            let normSq = 0;
            const centered = new Float32Array(dim);
            for (let d = 0; d < dim; d++) {
                const v = this.weightsInt8[offset + d] * scale - (meanVector ? meanVector[d] : 0);
                centered[d] = v;
                normSq += v * v;
            }
            const invNorm = normSq > 1e-12 ? 1.0 / Math.sqrt(normSq) : 1.0;
            for (let d = 0; d < dim; d++) {
                acc[d] += centered[d] * invNorm * w;
            }
            matched++;
        }
        if (matched === 0) {
            return new Float32Array(dim); // Zero vector for pure OOV — prevents false similarity!
        }
        return l2Normalize(acc);
    }
    /** Compute cosine similarity between two texts in the GPU-trained embedding space. */
    similarity(a, b) {
        const va = this.embedText(a);
        const vb = this.embedText(b);
        let dot = 0;
        for (let i = 0; i < this.dim; i++)
            dot += va[i] * vb[i];
        return dot;
    }
    /** Return top-K nearest vocabulary words to a query text (great for inspecting learned semantics!). */
    nearestWords(query, k = 8, excludeExact = true) {
        const q = this.embedText(query);
        const qToks = new Set(query.toLowerCase().match(TOKEN_RE) ?? []);
        const dim = this.dim;
        const top = [];
        for (const [word, id] of this.tokToId.entries()) {
            if (id === 0)
                continue;
            if (excludeExact && qToks.has(word))
                continue;
            const scale = this.scales[id] / 127.0;
            const off = id * dim;
            let dot = 0;
            for (let d = 0; d < dim; d++)
                dot += q[d] * (this.weightsInt8[off + d] * scale);
            if (top.length < k || dot > top[top.length - 1].score) {
                top.push({ word, score: Number(dot.toFixed(4)) });
                top.sort((x, y) => y.score - x.score);
                if (top.length > k)
                    top.pop();
            }
        }
        return top;
    }
    /** Create a drop-in `NeuralBackend` for `NeurosymbolicHarness` so textual/UX/world nodes use GPU-trained embeddings! */
    asNeuralBackend() {
        return {
            embedNode: (node) => {
                if (node.modality === "image" || node.modality === "saccade" || node.modality === "motor" || node.modality === "video") {
                    return null; // Preserve visual/motor continuous vectors
                }
                const text = `${node.label ?? ""} ${String(node.attrs.description ?? "")}`.trim();
                if (!text)
                    return null;
                return this.embedText(text);
            },
        };
    }
}
//# sourceMappingURL=learned-embeddings.js.map