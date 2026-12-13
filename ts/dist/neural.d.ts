/**
 * Low-Rank Neural Subsymbolic Associator with Sub-Quadratic ANN Retrieval,
 * Exact FLOP Counting, and Strict Parameter Provenance Tracking.
 *
 * Complexity:
 *   - Sparse typed message passing:  O(hops * |E| * d * r)
 *   - Pre-cached low-rank projection: O((|V_s| + |V_t|) * d * r)
 *   - Multi-probe Hyperplane LSH ANN + lexical inverted index retrieval:
 *     O(|V_s| * C_bucket * r) instead of O(|V_s| * |V_t| * d * r)!
 *
 * Provenance:
 *   Tracks `trainingUpdates` (`assocUpdates`, `readoutUpdates`, `edgeFactorUpdates`)
 *   explicitly so `inspectArchitecture()` distinguishes randomly initialized untrained
 *   weights from empirically trained parameters!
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
    /** Weight of neural bilinear similarity vs lexical/symbolic matching (0 = pure symbolic mode, default 1). */
    neuralWeight?: number;
    /** Seed for deterministic initialization (default 42). */
    seed?: number;
}
export interface NeuralBackend {
    embedNode?(node: GraphNode): Promise<Float32Array | number[] | null> | Float32Array | number[] | null;
    scorePair?(a: GraphNode, b: GraphNode): Promise<number | null> | number | null;
}
export interface NeuralProvenance {
    assocUpdates: number;
    readoutUpdates: number;
    edgeFactorUpdates: number;
}
export interface FlopBreakdown {
    messagePassingFlops: number;
    projectionFlops: number;
    associationFlops: number;
    readoutFlops: number;
    totalFlops: number;
    /** Reference FLOPs for one dense self-attention layer: 2 * |V|^2 * d. */
    denseAttentionReferenceFlops: number;
    annCandidatesEvaluated: number;
    exhaustivePairsWouldBe: number;
}
export interface SerializedAssociator {
    version: 2;
    dim: number;
    rank: number;
    hops: number;
    assocThreshold: number;
    topKAssoc: number;
    neuralWeight: number;
    assocP: number[];
    assocQ: number[];
    readoutW: number[];
    readoutDim: number;
    edgeFactors: Record<string, {
        u: number[];
        v: number[];
    }>;
    provenance: NeuralProvenance;
}
export declare function fitVectorDim(vec: Float32Array | undefined, dim: number, fallbackLabel?: string): Float32Array;
/**
 * Multi-Probe Signed Random-Hyperplane LSH Index over compact r-dimensional projected vectors,
 * paired with an inverted lexical token index for named targets.
 * Guarantees sub-quadratic candidate retrieval when target graph size grows.
 */
export declare class LowRankAnnIndex {
    private readonly rank;
    private readonly numTables;
    private readonly bits;
    private readonly planes;
    private readonly tables;
    private readonly tokenIndex;
    private readonly items;
    constructor(rank: number, opts?: {
        numTables?: number;
        bits?: number;
        seed?: number;
    });
    private hashProjected;
    add(node: GraphNode, raw: Float32Array, proj: Float32Array): void;
    /** Retrieve deduplicated candidate target indices via multi-probe LSH + lexical inverted index. */
    queryCandidates(proj: Float32Array, label: string, maxCandidates?: number): Array<{
        node: GraphNode;
        raw: Float32Array;
        proj: Float32Array;
    }>;
}
export declare class LowRankTypedAssociator {
    readonly dim: number;
    readonly rank: number;
    readonly hops: number;
    readonly assocThreshold: number;
    readonly topKAssoc: number;
    readonly neuralWeight: number;
    private assocP;
    private assocQ;
    private readoutDim;
    private readoutW;
    private readonly edgeFactors;
    private readonly seed;
    readonly provenance: NeuralProvenance;
    constructor(cfg?: NeuralConfig);
    private factorForEdgeType;
    /** Project a single vector through P or Q into normalized r-dim subspace: O(d * r). */
    private projectRank;
    /**
     * Sparse low-rank typed message passing with cached per-(edgeType, srcNode) low-rank
     * source projections and exact FLOP counting.
     * Complexity: O(hops * (|V|*types + |E|) * d * r) -> ~2x fewer FLOPs on typed sparse graphs.
     * Supports optional `onlyEdgeTypes` for incremental refinement over newly added edges.
     */
    propagateWithStats(graph: OmniGraph, customHops?: number, opts?: {
        initialEmbeddings?: Map<string, Float32Array>;
        onlyEdgeTypes?: Set<string>;
    }): {
        embeddings: Map<string, Float32Array>;
        flops: number;
    };
    propagate(graph: OmniGraph, customHops?: number): Map<string, Float32Array>;
    scorePairVectors(a: Float32Array, b: Float32Array): number;
    /**
     * Sub-quadratic cross-modal association discovery:
     *  1. Pre-projects all target embeddings via Q ONCE: O(|V_t| * d * r)
     *  2. Indexes targets in `LowRankAnnIndex` (multi-probe LSH + lexical inverted index)
     *  3. Pre-projects each source via P ONCE: O(|V_s| * d * r)
     *  4. Scores ONLY retrieved ANN candidates in r-dim space: O(|V_s| * C_bucket * (r + d))
     */
    discoverAssociations(graph: OmniGraph, embeddings: Map<string, Float32Array>, opts?: {
        threshold?: number;
        topK?: number;
        maxCandidates?: number;
        backend?: NeuralBackend;
    }): Promise<{
        added: number;
        projectionFlops: number;
        associationFlops: number;
        candidatesEvaluated: number;
        exhaustivePairs: number;
    }>;
    projectOutputTensor(pooled: Float32Array, outDim?: number): {
        values: Float32Array;
        flops: number;
    };
    /** Online reward-weighted low-rank update on `(assocP, assocQ)` with explicit provenance tracking. */
    updateAssociationPair(a: Float32Array, b: Float32Array, reward: number, lr?: number): void;
    /** Online supervised gradient step on the continuous readout head `readoutW`. */
    updateReadout(pooled: Float32Array, target: readonly number[], lr?: number): number;
    toJSON(): SerializedAssociator;
    static fromJSON(raw: SerializedAssociator | Record<string, any>): LowRankTypedAssociator;
}
//# sourceMappingURL=neural.d.ts.map