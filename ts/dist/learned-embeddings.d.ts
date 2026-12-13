/**
 * Compact Int8-Quantized Learned Semantic Embedding Loader for `@commandagi/neurosymbolic-harness`.
 *
 * Loads the GPU-trained token embedding table (`dick_embeddings_v1.bin` + `dick_vocab_v1.json`)
 * exported by `training/train_dick_gb10.py` (~2.1 MB for 32,768 × 64 int8 vectors),
 * giving `NeurosymbolicHarness` real learned lexical & relational semantics in < 15 ms
 * with zero PyTorch / ONNX runtime dependencies!
 */
import type { NeuralBackend } from "./neural.js";
export interface LearnedVocabJson {
    dim: number;
    vocab: string[];
    scales: number[];
    idf?: Record<string, number>;
}
export declare class LearnedTokenEmbeddings {
    readonly dim: number;
    readonly vocabSize: number;
    private readonly tokToId;
    private readonly weightsInt8;
    private readonly scales;
    private readonly idf;
    constructor(vocabJson: LearnedVocabJson, rawInt8Bytes: Uint8Array | ArrayBuffer);
    hasToken(tok: string): boolean;
    /** Embed arbitrary text via IDF-weighted dequantized GPU-trained token vectors (fallback to hash for OOV). */
    embedText(text: string): Float32Array;
    /**
     * Embed text with All-but-the-Top per-token mean centering & unit-norm projection
     * (exact mathematical match to `discover_motifs_cegis.py` isotropic motif space!).
     */
    embedTextCentered(text: string, meanVector?: Float32Array | number[]): Float32Array;
    /** Compute cosine similarity between two texts in the GPU-trained embedding space. */
    similarity(a: string, b: string): number;
    /** Return top-K nearest vocabulary words to a query text (great for inspecting learned semantics!). */
    nearestWords(query: string, k?: number, excludeExact?: boolean): Array<{
        word: string;
        score: number;
    }>;
    /** Create a drop-in `NeuralBackend` for `NeurosymbolicHarness` so textual/UX/world nodes use GPU-trained embeddings! */
    asNeuralBackend(): NeuralBackend;
}
//# sourceMappingURL=learned-embeddings.d.ts.map