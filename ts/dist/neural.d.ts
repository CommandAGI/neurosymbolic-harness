/**
 * Low-Rank Neural Subsymbolic Associator.
 *
 * Models subsymbolic relationships & cross-modal associations over any `OmniGraph`
 * with O(|E| * d * r) complexity instead of O(|V|^2 * d) dense attention:
 *
 *   - Per-edge-type factorized projections:  W_r = U_r @ V_r   (rank r << dim d)
 *   - Sparse typed message passing with residual LayerNorm + SiLU
 *   - Cross-modal bilinear association discovery (links e.g. parsed noun phrase <->
 *     saccade image embedding <-> UX control <-> image tensor patch via `neural_assoc` edges)
 *   - Learnable continuous readout head for motor/control/tensor outputs
 *   - Online reward-weighted contrastive updates so subsymbolic associations improve with experience
 *   - Optional external `NeuralBackend` hook (CLIP, DINO, LLM/VLM embeddings or escalation)
 */
import { OmniGraph, type GraphNode } from "./graph.js";
export interface NeuralConfig {
    /** Embedding dimension d (default 32). */
    dim?: number;
    /** Low-rank bottleneck r << d (default 8). */
    rank?: number;
    /** Message-passing hops over sparse typed edges (default 2). */
    hops?: number;
    /** Minimum association score to emit a cross-modal `neural_assoc` edge (default 0.35). */
    assocThreshold?: number;
    /** Maximum cross-modal association edges per source node (default 3). */
    topKAssoc?: number;
    /** Seed for deterministic initialization (default 42). */
    seed?: number;
}
/** Optional external neural model bridge (researchers can plug in PyTorch/CLIP/VLM/etc.). */
export interface NeuralBackend {
    embedNode?(node: GraphNode): Promise<Float32Array | number[] | null> | Float32Array | number[] | null;
    scorePair?(a: GraphNode, b: GraphNode): Promise<number | null> | number | null;
}
export interface SerializedAssociator {
    version: 1;
    dim: number;
    rank: number;
    hops: number;
    assocThreshold: number;
    topKAssoc: number;
    assocP: number[];
    assocQ: number[];
    readoutW: number[];
    readoutDim: number;
    edgeFactors: Record<string, {
        u: number[];
        v: number[];
    }>;
}
/** Project or pad an arbitrary-dim node vector into fixed model dimension `dim`. */
export declare function fitVectorDim(vec: Float32Array | undefined, dim: number, fallbackLabel?: string): Float32Array;
export declare class LowRankTypedAssociator {
    readonly dim: number;
    readonly rank: number;
    readonly hops: number;
    readonly assocThreshold: number;
    readonly topKAssoc: number;
    /** Cross-modal bilinear association low-rank factors: score(a, b) = (P a) . (Q b) + cos(a, b). */
    private assocP;
    private assocQ;
    /** Continuous output readout head: readoutDim x dim. */
    private readoutDim;
    private readoutW;
    /** Per-edge-type factorized message-passing weights: U (dim x rank), V (rank x dim). */
    private readonly edgeFactors;
    private readonly seed;
    constructor(cfg?: NeuralConfig);
    private factorForEdgeType;
    /**
     * Sparse low-rank typed message passing:
     *   h_v^(t+1) = LayerNorm(h_v^(t) + 0.35 * SiLU(mean_{(u,v,r)} U_r (V_r h_u^(t))))
     * Runs in O(hops * |E| * dim * rank) time.
     */
    propagate(graph: OmniGraph, customHops?: number): Map<string, Float32Array>;
    /** Low-rank bilinear + cosine neural affinity between two node embeddings in [-1, 1]. */
    scorePairVectors(a: Float32Array, b: Float32Array): number;
    /**
     * Subsymbolic cross-modal association discovery.
     * Links semantically/subsymbolically aligned nodes across modalities (e.g. a parsed
     * sentence NP/V <-> UX button, parse NP <-> saccade fixation, query <-> image patch,
     * parse NP <-> world tool) with typed `neural_assoc` edges.
     */
    discoverAssociations(graph: OmniGraph, embeddings: Map<string, Float32Array>, opts?: {
        threshold?: number;
        topK?: number;
        backend?: NeuralBackend;
    }): Promise<number>;
    /** Continuous neural readout head: maps pooled subgraph vector -> continuous control tensor. */
    projectOutputTensor(pooled: Float32Array, outDim?: number): Float32Array;
    /**
     * Online reward-weighted low-rank update on `(assocP, assocQ)`.
     * Pulls positive `(a, b)` embeddings closer in the low-rank subspace when `reward > 0`,
     * and pushes them apart when `reward < 0`.
     */
    updateAssociationPair(a: Float32Array, b: Float32Array, reward: number, lr?: number): void;
    toJSON(): SerializedAssociator;
    static fromJSON(raw: SerializedAssociator): LowRankTypedAssociator;
}
//# sourceMappingURL=neural.d.ts.map