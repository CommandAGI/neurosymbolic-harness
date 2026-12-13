/**
 * Compiled Neurosymbolic Subgraph Matcher, O(sum|m|) Graph Coarsener,
 * World-Dynamics Model F_theta(G_t, m) -> G_{t+1}, and Multi-Step Counterfactual Planner.
 *
 * Addresses every major architectural gap:
 *   1. Uses pre-compiled `CompiledMotifPlan` (pre-parsed ExprAst + static join ordering).
 *   2. `coarsenGraph` builds `shares_support` edges via an inverted node-support map in O(sum|m|),
 *      and reports honest metrics (true Roy-Vetterli spectral effective rank + apples-to-apples
 *      graphNodeCompressionRatio = |V_fine| / |V_coarse|).
 *   3. `WorldDynamicsModel` applies a matched motif's symbolic `effects` + neural propagation
 *      to roll a persistent world graph forward: G_{t+1} = F_theta(G_t, m).
 *   4. `planMultiStep` performs goal-conditioned counterfactual beam search over multi-step
 *      motif chains with precondition checking, uncertainty penalization, and goal verification.
 */
import { OmniGraph, type GraphNode } from "./graph.js";
import { type Motif, type OutputModality, type SubgraphLibrary } from "./library.js";
import { LowRankTypedAssociator } from "./neural.js";
export interface MotifMatch {
    motif: Motif;
    bindings: Record<string, GraphNode>;
    nodeIds: string[];
    edgeWeights: number[];
    symbolicScore: number;
    neuralScore: number;
    score: number;
    uncertainty: number;
    pooledEmbedding: Float32Array;
}
export interface CoarseSupernode {
    id: string;
    motifId: string;
    motifName: string;
    outputKind: OutputModality;
    score: number;
    uncertainty: number;
    coveredNodeIds: string[];
    match: MotifMatch;
}
export interface CoarseMetrics {
    fineNodes: number;
    fineEdges: number;
    coarseNodes: number;
    coarseEdges: number;
    /** Apples-to-apples node compression ratio: |V_fine| / max(1, |V_coarse|). */
    graphNodeCompressionRatio: number;
    /** True spectral effective rank (Roy & Vetterli 2007) of the fine node embedding matrix. */
    fineSpectralEffectiveRank: number;
    /** True spectral effective rank of the coarse supernode embedding matrix. */
    coarseSpectralEffectiveRank: number;
}
export interface CoarseSupergraph {
    graph: OmniGraph;
    supernodes: CoarseSupernode[];
    metrics: CoarseMetrics;
}
export interface DecodedOutput {
    kind: OutputModality;
    payload: Record<string, unknown>;
    motifId: string;
    motifName: string;
    score: number;
    symbolicScore: number;
    neuralScore: number;
    uncertainty: number;
    boundNodes: Record<string, string>;
    readoutFlops: number;
}
export interface CounterfactualPlan {
    steps: DecodedOutput[];
    predictedStates: OmniGraph[];
    goalSatisfied: boolean;
    totalValue: number;
    totalUncertainty: number;
    nodesExpanded: number;
}
/**
 * Compiled neurosymbolic subgraph matching over `graph` using pre-compiled motif plans.
 * Evaluates node guards, edge adjacency constraints, global guards, AND skill preconditions.
 */
export declare function matchMotifs(graph: OmniGraph, library: SubgraphLibrary, embeddings: Map<string, Float32Array>, opts?: {
    outputModes?: OutputModality[];
    maxMatchesPerMotif?: number;
    maxTotalMatches?: number;
    neuralWeight?: number;
}): MotifMatch[];
/**
 * Coarsen fine-grained `OmniGraph` into a compact Motif Supergraph `G_coarse`.
 * Builds `shares_support` edges via an inverted node->supernodes index in O(sum|m|)
 * and reports honest spectral effective rank + apples-to-apples node compression ratio.
 */
export declare function coarsenGraph(fineGraph: OmniGraph, matches: MotifMatch[], fineEmbeddings?: Map<string, Float32Array>): CoarseSupergraph;
/**
 * Recurrent World Transition Model: G_{t+1} = F_theta(G_t, match).
 * Applies symbolic motif `effects` (updating node attributes / edges cleanly via `applyDelta`)
 * and advances neural state embeddings one hop so counterfactual lookahead sees real next states.
 */
export declare class WorldDynamicsModel {
    private readonly associator;
    constructor(associator: LowRankTypedAssociator);
    predictNextState(graph: OmniGraph, match: MotifMatch): {
        nextGraph: OmniGraph;
        changedNodes: string[];
    };
}
export declare function decodeMotifMatch(match: MotifMatch, associator: LowRankTypedAssociator): DecodedOutput;
/** Single-step coarse selection (fast path when horizon === 1 and no goal-conditioned rollout is needed). */
export declare function planCoarse(coarse: CoarseSupergraph, associator: LowRankTypedAssociator, opts?: {
    maxSteps?: number;
    minScore?: number;
}): DecodedOutput[];
/**
 * True Goal-Conditioned Multi-Step Counterfactual Beam Planner over `WorldDynamicsModel` F_theta.
 *
 * Searches forward over multi-step motif trajectories:
 *   G_0 --(m_1)--> G_1 --(m_2)--> ... --(m_k)--> G_k
 * respecting preconditions & predicted symbolic+neural state transitions, penalizing
 * transition uncertainty, and terminating as soon as `goalPredicate(G_k)` is satisfied.
 */
export declare function planMultiStep(params: {
    initialGraph: OmniGraph;
    library: SubgraphLibrary;
    associator: LowRankTypedAssociator;
    goalPredicate: (graph: OmniGraph) => boolean;
    horizon?: number;
    beamWidth?: number;
    uncertaintyPenalty?: number;
    outputModes?: OutputModality[];
}): CounterfactualPlan;
//# sourceMappingURL=planner.d.ts.map