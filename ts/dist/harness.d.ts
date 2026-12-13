/**
 * Unified `NeurosymbolicHarness` — Persistent Recurrent World Graph, Sub-Quadratic Low-Rank
 * Neural Association, Counterfactual Multi-Step Planning, and Autonomous Causal Induction.
 */
import { type OmniInput } from "./encoders.js";
import { OmniGraph, type EffectiveRankStats, type GraphDelta } from "./graph.js";
import { SubgraphLibrary, type Motif, type MotifOutputTemplate, type OutputModality, type SerializedSubgraphLibrary } from "./library.js";
import { LowRankTypedAssociator, type FlopBreakdown, type NeuralBackend, type NeuralConfig, type SerializedAssociator } from "./neural.js";
import { WorldDynamicsModel, type CoarseMetrics, type CoarseSupergraph, type CounterfactualPlan, type DecodedOutput, type MotifMatch } from "./planner.js";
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
    backstop?: BackstopHandler;
    /** Maximum planned steps per single-step decide() call (default 1). */
    maxPlanSteps?: number;
    /** Enable persistent recurrent world graph across steps (default false; true in `large`). */
    persistentWorld?: boolean;
    /** Default multi-step lookahead horizon (default 1; 4 in `large`). */
    defaultHorizon?: number;
    /** Default beam width for multi-step counterfactual planning (default 4). */
    beamWidth?: number;
    /** Autonomously induce reusable motifs when backstop succeeds in `learn()` (default true). */
    autoInduce?: boolean;
}
export interface DecideOptions {
    outputModes?: OutputModality[];
    maxSteps?: number;
    minScore?: number;
    /** Optional goal predicate: triggers multi-step counterfactual beam search over F_theta! */
    goalPredicate?: (graph: OmniGraph) => boolean;
    horizon?: number;
    beamWidth?: number;
    includeGraphs?: boolean;
}
export interface LatencyBreakdownMs {
    encode: number;
    propagate: number;
    associate: number;
    match: number;
    coarsen: number;
    plan: number;
    total: number;
}
export interface NeurosymbolicDecision {
    output: DecodedOutput | null;
    outputs: DecodedOutput[];
    source: "neurosymbolic" | "backstop" | "none";
    confidence: number;
    latencyMs: number;
    latencyBreakdownMs: LatencyBreakdownMs;
    telemetry: {
        fine: EffectiveRankStats;
        coarse: CoarseMetrics;
        flops: FlopBreakdown;
        associationsAdded: number;
        matchedMotifs: Array<{
            motifId: string;
            motifName: string;
            outputKind: OutputModality;
            score: number;
            uncertainty: number;
        }>;
    };
    plan?: CounterfactualPlan;
    trace: DecisionTrace;
    graph?: OmniGraph;
    coarse?: CoarseSupergraph;
}
export interface DecisionTrace {
    graph: OmniGraph;
    embeddings: Map<string, Float32Array>;
    source: "neurosymbolic" | "backstop" | "none";
    /** Only populated when `source === "neurosymbolic"` so credit assignment never miscredits a backstop step! */
    executedMatch: MotifMatch | null;
    topMatch: MotifMatch | null;
    output: DecodedOutput | null;
    step: number;
}
export interface HarnessSnapshot {
    version: 2;
    id: string;
    name: string;
    step: number;
    confidenceThreshold: number;
    persistentWorld: boolean;
    defaultHorizon: number;
    beamWidth: number;
    autoInduce: boolean;
    associator: SerializedAssociator;
    library: SerializedSubgraphLibrary;
}
export declare class NeurosymbolicHarness {
    readonly id: string;
    readonly name: string;
    readonly associator: LowRankTypedAssociator;
    readonly library: SubgraphLibrary;
    readonly dynamics: WorldDynamicsModel;
    readonly backend?: NeuralBackend;
    readonly confidenceThreshold: number;
    readonly backstop?: BackstopHandler;
    readonly maxPlanSteps: number;
    readonly persistentWorld: boolean;
    readonly defaultHorizon: number;
    readonly beamWidth: number;
    readonly autoInduce: boolean;
    private _worldState;
    private _step;
    constructor(opts?: NeurosymbolicHarnessOptions);
    get stepCount(): number;
    get worldState(): OmniGraph | null;
    /** Incrementally update the persistent recurrent world graph with new observations/deltas. */
    observeDelta(delta: GraphDelta): OmniGraph;
    resetWorld(): void;
    decide(input: OmniGraph | OmniInput, opts?: DecideOptions): Promise<NeurosymbolicDecision>;
    /** Convenience entry point for multi-step goal-conditioned counterfactual planning. */
    plan(input: OmniGraph | OmniInput, goalPredicate: (graph: OmniGraph) => boolean, opts?: {
        horizon?: number;
        beamWidth?: number;
        outputModes?: OutputModality[];
    }): Promise<CounterfactualPlan>;
    /**
     * Online neurosymbolic learning with STRICT CREDIT ASSIGNMENT & AUTONOMOUS CAUSAL INDUCTION:
     *  - When `trace.source === "neurosymbolic"`: updates ONLY `trace.executedMatch` + its `neural_assoc` edges.
     *  - When `trace.source === "backstop"`: NEVER falsely credits `trace.topMatch`! Instead, if `success`
     *    and `autoInduce`, autonomously extracts the causally relevant subgraph (via `extractCausalSubgraph`
     *    from `trace.graph`, `trace.output`, and optional `graphAfter`) and consolidates it into a reusable motif!
     */
    learn(trace: DecisionTrace, feedback: {
        success: boolean;
        reward?: number;
        lr?: number;
        /** Post-execution world graph (enables autonomous effect inference during causal induction!). */
        graphAfter?: OmniGraph | null;
        /** Explicitly provide activeNodeIds/output to override autonomous causal extraction. */
        induce?: {
            activeNodeIds: string[];
            output: MotifOutputTemplate;
            name?: string;
            domain?: string;
        };
        /** Set false to disable autonomous backstop-to-motif consolidation on this step. */
        autoInduce?: boolean;
    }): {
        updatedMotif: Motif | null;
        inducedMotif?: {
            motif: Motif;
            merged: boolean;
        };
        creditedSource: DecisionTrace["source"];
    };
    induceFromDemonstration(params: {
        input: OmniGraph | OmniInput;
        activeNodeIds?: string[];
        output: MotifOutputTemplate;
        graphAfter?: OmniGraph | null;
        name?: string;
        domain?: string;
        reward?: number;
    }): Promise<{
        motif: Motif;
        merged: boolean;
    }>;
    snapshot(): HarnessSnapshot;
    static restore(snap: HarnessSnapshot | Record<string, any>, opts?: {
        backend?: NeuralBackend;
        backstop?: BackstopHandler;
    }): NeurosymbolicHarness;
    clone(overrides?: Partial<NeurosymbolicHarnessOptions>): NeurosymbolicHarness;
}
export declare function createNeurosymbolicHarness(opts?: NeurosymbolicHarnessOptions): NeurosymbolicHarness;
//# sourceMappingURL=harness.d.ts.map