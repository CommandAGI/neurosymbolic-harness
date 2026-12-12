/**
 * Neurosymbolic Subgraph Matcher, Hierarchical Graph Coarsener & Coarse Symbolic Planner.
 *
 * Bridges subsymbolic neural associations with coarse-grained symbolic structure:
 *   1. `matchMotifs`: constrained backtracking unification pruned by symbolic types,
 *      modalities, edges, and `expr` guards, scored continuously by neural affinity +
 *      motif prototype similarity + empirical utility.
 *   2. `coarsenGraph`: collapses matched subgraphs into supernodes of a compact
 *      low-rank `CoarseSupergraph` G_coarse, reporting explicit effective-rank reduction.
 *   3. `planCoarse`: selects & chains coarse supernodes into an executable omni-modal
 *      plan and decodes concrete outputs (`action | tool | saccade | tensor | tokens | graph | plan`).
 */
import { OmniGraph, type GraphNode } from "./graph.js";
import { type Motif, type OutputModality, type SubgraphLibrary } from "./library.js";
import { LowRankTypedAssociator } from "./neural.js";
export interface MotifMatch {
    motif: Motif;
    /** Mapping from pattern variable name (`vp`, `target`, `fix`, ...) to concrete GraphNode. */
    bindings: Record<string, GraphNode>;
    /** Matched node IDs in the fine-grained OmniGraph. */
    nodeIds: string[];
    /** Edge weights along matched edges (especially soft `neural_assoc` edges). */
    edgeWeights: number[];
    /** Symbolic structural satisfaction score in [0, 1]. */
    symbolicScore: number;
    /** Neural subsymbolic association + prototype similarity score in [0, 1]. */
    neuralScore: number;
    /** Combined ranking score used for coarse selection. */
    score: number;
    /** Pooled neural embedding of all bound nodes in this motif instance. */
    pooledEmbedding: Float32Array;
}
export interface CoarseSupernode {
    id: string;
    motifId: string;
    motifName: string;
    outputKind: OutputModality;
    score: number;
    coveredNodeIds: string[];
    match: MotifMatch;
}
export interface CoarseSupergraph {
    graph: OmniGraph;
    supernodes: CoarseSupernode[];
    /** Explicit effective-rank compression telemetry. */
    rankMetrics: {
        fineNodes: number;
        fineEdges: number;
        fineDensePairs: number;
        coarseNodes: number;
        coarseEdges: number;
        /** Ratio of dense fine search space (N^2) to coarse planning space (max(1, |M|)). */
        effectiveRankReduction: number;
    };
}
export interface DecodedOutput {
    kind: OutputModality;
    payload: Record<string, unknown>;
    motifId: string;
    motifName: string;
    score: number;
    symbolicScore: number;
    neuralScore: number;
    boundNodes: Record<string, string>;
}
/**
 * Neurosymbolic subgraph matching over `graph` using all motifs in `library`.
 * Uses variable-ordering pruning (most constrained pattern nodes first) + edge adjacency
 * lookup so matching stays sub-millisecond even on large image/token graphs.
 */
export declare function matchMotifs(graph: OmniGraph, library: SubgraphLibrary, embeddings: Map<string, Float32Array>, opts?: {
    outputModes?: OutputModality[];
    maxMatchesPerMotif?: number;
    maxTotalMatches?: number;
}): MotifMatch[];
/**
 * Coarsen the fine-grained OmniGraph into a low-rank Motif Supergraph `G_coarse`.
 * Each matched motif collapses into a single supernode; inter-motif dependencies
 * (shared fine nodes, temporal order, spatial proximity) become coarse edges.
 */
export declare function coarsenGraph(fineGraph: OmniGraph, matches: MotifMatch[]): CoarseSupergraph;
/**
 * Decode a matched motif into a concrete omni-modal output (`action | tool | saccade | tensor | tokens | graph | plan`).
 */
export declare function decodeMotifMatch(match: MotifMatch, associator: LowRankTypedAssociator): DecodedOutput;
/**
 * Coarse-grained symbolic planner over `CoarseSupergraph`.
 * Greedily selects a non-redundant ordered set of top coarse supernodes (disjoint output
 * targets unless multi-step chaining is requested) and decodes their omni-modal outputs.
 */
export declare function planCoarse(coarse: CoarseSupergraph, associator: LowRankTypedAssociator, opts?: {
    maxSteps?: number;
    minScore?: number;
}): DecodedOutput[];
//# sourceMappingURL=planner.d.ts.map