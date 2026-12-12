/**
 * Unified `NeurosymbolicHarness` — Omni-Input, Omni-Output, Low-Rank Graph Execution.
 *
 * Replaces narrow single-modality harnesses with one clean pipeline:
 *
 *   Any Input (image tensor wall, saccade graph, token string, formal parse tree,
 *              UX graph, world/device graph, or multi-modal bundle)
 *        │
 *        ▼  1. Omni-Modal Input Encoding (`encodeOmniInput`)
 *   Sparse Typed Attributed OmniGraph G = (V, E, tau_V, tau_E, X_V, X_E)
 *        │
 *        ▼  2. Neural Subsymbolic Association (`LowRankTypedAssociator`)
 *   Factorized O(|E|*d*r) message passing + cross-modal `neural_assoc` edges
 *        │
 *        ▼  3. Neurosymbolic Motif Matching + Graph Coarsening (`SubgraphLibrary`)
 *   Compact Coarse Supergraph G_coarse (collapses effective rank of search space)
 *        │
 *        ▼  4. Coarse Symbolic Planning + Omni-Modal Output Decoding
 *   Action | Tool | Saccade | Tensor | Tokens | Graph | Plan (+ optional neural backstop)
 *        │
 *        ▼  5. Online Learning (`learn` / `induceFromTrace`)
 *   Updates neural association factors + motif prototypes + induces new symbolic motifs
 */
import { type OmniInput } from "./encoders.js";
import { OmniGraph, type EffectiveRankStats } from "./graph.js";
import { SubgraphLibrary, type Motif, type MotifOutputTemplate, type OutputModality, type SerializedSubgraphLibrary } from "./library.js";
import { LowRankTypedAssociator, type NeuralBackend, type NeuralConfig, type SerializedAssociator } from "./neural.js";
import { type CoarseSupergraph, type DecodedOutput, type MotifMatch } from "./planner.js";
export interface BackstopHandler {
    (ctx: {
        input: OmniGraph | OmniInput;
        graph: OmniGraph;
        coarse: CoarseSupergraph;
        bestScore: number;
    }): Promise<DecodedOutput | null> | DecodedOutput | null;
}
export interface NeurosymbolicHarnessOptions {
    id?: string;
    name?: string;
    neural?: NeuralConfig;
    associator?: LowRankTypedAssociator | SerializedAssociator;
    library?: SubgraphLibrary | SerializedSubgraphLibrary;
    backend?: NeuralBackend;
    /** Minimum score before escalating to `backstop` (default 0.45). */
    confidenceThreshold?: number;
    /** Optional external neural/VLM/LLM backstop when no library motif is confident enough. */
    backstop?: BackstopHandler;
    /** Maximum planned coarse steps per decide() call (default 1). */
    maxPlanSteps?: number;
}
export interface DecideOptions {
    outputModes?: OutputModality[];
    maxSteps?: number;
    minScore?: number;
    /** Include full fine graph + coarse supergraph in telemetry (default false to keep responses light). */
    includeGraphs?: boolean;
}
export interface NeurosymbolicDecision {
    /** Primary decoded omni-modal output (or null if nothing matched and no backstop answered). */
    output: DecodedOutput | null;
    /** All selected outputs when `maxSteps > 1` (or single-element list `[output]`). */
    outputs: DecodedOutput[];
    /** Whether the decision came from the fast neurosymbolic library or escalated to the neural backstop. */
    source: "neurosymbolic" | "backstop" | "none";
    /** Confidence score in [0, 1]. */
    confidence: number;
    /** Latency of the full encode -> associate -> match -> coarsen -> plan pipeline in ms. */
    latencyMs: number;
    /** Fine-graph sparsity & coarse-supergraph effective rank reduction stats. */
    telemetry: {
        fine: EffectiveRankStats;
        coarse: CoarseSupergraph["rankMetrics"];
        associationsAdded: number;
        matchedMotifs: Array<{
            motifId: string;
            motifName: string;
            outputKind: OutputModality;
            score: number;
        }>;
    };
    /** Internal trace handle you can pass straight into `harness.learn(decision.trace, reward)`. */
    trace: DecisionTrace;
    graph?: OmniGraph;
    coarse?: CoarseSupergraph;
}
export interface DecisionTrace {
    graph: OmniGraph;
    embeddings: Map<string, Float32Array>;
    topMatch: MotifMatch | null;
    output: DecodedOutput | null;
    step: number;
}
export interface HarnessSnapshot {
    version: 1;
    id: string;
    name: string;
    step: number;
    confidenceThreshold: number;
    associator: SerializedAssociator;
    library: SerializedSubgraphLibrary;
}
export declare class NeurosymbolicHarness {
    readonly id: string;
    readonly name: string;
    readonly associator: LowRankTypedAssociator;
    readonly library: SubgraphLibrary;
    readonly backend?: NeuralBackend;
    readonly confidenceThreshold: number;
    readonly backstop?: BackstopHandler;
    readonly maxPlanSteps: number;
    private _step;
    constructor(opts?: NeurosymbolicHarnessOptions);
    get stepCount(): number;
    /**
     * Run the full omni-modal neurosymbolic decision pipeline on ANY input structure.
     */
    decide(input: OmniGraph | OmniInput, opts?: DecideOptions): Promise<NeurosymbolicDecision>;
    /**
     * Online neurosymbolic learning from outcome feedback:
     *  - Updates the matched motif's utility & neural prototype embedding.
     *  - Updates the low-rank neural associator `(assocP, assocQ)` on cross-modal edges in the trace.
     *  - Optionally induces a brand-new symbolic motif when `induce` is provided (e.g. after backstop success).
     */
    learn(trace: DecisionTrace, feedback: {
        success: boolean;
        reward?: number;
        lr?: number;
        /** When supplied (e.g. a backstop or expert demonstration succeeded), induce a new reusable motif. */
        induce?: {
            activeNodeIds: string[];
            output: MotifOutputTemplate;
            name?: string;
            domain?: string;
        };
    }): {
        updatedMotif: Motif | null;
        inducedMotif?: {
            motif: Motif;
            merged: boolean;
        };
    };
    /** Directly induce a reusable motif from an explicit input + expert output demonstration. */
    induceFromDemonstration(params: {
        input: OmniGraph | OmniInput;
        activeNodeIds: string[];
        output: MotifOutputTemplate;
        name?: string;
        domain?: string;
        reward?: number;
    }): Promise<{
        motif: Motif;
        merged: boolean;
    }>;
    snapshot(): HarnessSnapshot;
    static restore(snap: HarnessSnapshot, opts?: {
        backend?: NeuralBackend;
        backstop?: BackstopHandler;
    }): NeurosymbolicHarness;
    clone(overrides?: Partial<NeurosymbolicHarnessOptions>): NeurosymbolicHarness;
}
export declare function createNeurosymbolicHarness(opts?: NeurosymbolicHarnessOptions): NeurosymbolicHarness;
//# sourceMappingURL=harness.d.ts.map