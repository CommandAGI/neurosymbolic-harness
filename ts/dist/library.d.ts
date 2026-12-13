/**
 * Pre-Provided + Learnable Subgraph Motif Library (`SubgraphLibrary`).
 *
 * Motifs are the coarse-grained symbolic building blocks of the neurosymbolic harness.
 * Each motif pairs:
 *   - **Symbolic structure:** typed pattern nodes, edge constraints, optional `expr` guards,
 *     and structured omni-modal output templates (`action | tool | saccade | tensor | tokens | graph | plan`).
 *   - **Subsymbolic neural prior:** a learnable prototype embedding vector + empirical
 *     utility / reward statistics updated online from experience.
 *
 * The library ships with omni-modal built-in motifs and supports online/offline
 * **subgraph induction** (`induceMotif`), outcome tracking (`recordOutcome`), drift pruning
 * (`prune`), and portable JSON serialization shared verbatim between TypeScript and Python.
 */
import { type ExprAst } from "./expr.js";
import { OmniGraph, type ModalityKind } from "./graph.js";
export type OutputModality = "action" | "tool" | "saccade" | "tensor" | "tokens" | "dialogue" | "frame" | "graph" | "plan";
/** Symbolic state transition effect applied by `WorldDynamicsModel` F_theta(G_t, m) -> G_{t+1}. */
export type MotifEffect = {
    op: "set_attr";
    targetVar: string;
    key: string;
    value: unknown;
} | {
    op: "add_edge";
    srcVar: string;
    dstVar: string;
    edgeType: string;
    weight?: number;
} | {
    op: "mark_goal_done";
    targetVar?: string;
};
export interface CompiledMotifPlan {
    motif: Motif;
    orderedVars: MotifPatternNode[];
    nodeGuards: Map<string, ExprAst>;
    globalGuard?: ExprAst;
    preconditionAsts: ExprAst[];
    /** For each ordered variable index i, pattern edges connecting var[i] to already-bound vars[0..i-1]. */
    edgesAtDepth: MotifPatternEdge[][];
}
export interface MotifPatternNode {
    /** Pattern slot name (used in edge refs, guards, and `{slot.path}` templates). */
    var: string;
    /** Allowed node types (empty/omitted matches any type). */
    types?: string[];
    /** Allowed modalities (empty/omitted matches any modality). */
    modalities?: ModalityKind[];
    /** Exact or substring attribute predicates. */
    attrEq?: Record<string, unknown>;
    /** Optional symbolic expression guard evaluated with `{ [var]: node }`. */
    guard?: string;
    /** Optional subsymbolic prototype embedding for neural soft matching. */
    prototype?: number[];
    /** Minimum cosine similarity to `prototype` if present (default 0.3). */
    minSim?: number;
}
export interface MotifPatternEdge {
    src: string;
    dst: string;
    /** Allowed edge types (empty/omitted matches any edge type). */
    types?: string[];
    /** Minimum edge weight (useful for soft `neural_assoc` edges). */
    minWeight?: number;
}
export interface MotifOutputTemplate {
    kind: OutputModality;
    /** Template payload interpolated with `{var.field}` bindings. */
    template: Record<string, unknown>;
    /** Optional witness guard expression predicting post-condition or validity. */
    witness?: string;
}
export interface MotifStats {
    matches: number;
    successes: number;
    failures: number;
    avgReward: number;
    utility: number;
    /** Calibrated transition uncertainty in [0, 1] (decreases with consistent successes). */
    uncertainty: number;
    origin: "builtin" | "induced" | "imported";
    /** Explicit provenance flag: true once this motif's neural prototype has been updated from experience. */
    prototypeUpdatedByExperience: boolean;
    /** True when an induced motif passed out-of-sample / perturbation generalization validation. */
    validated?: boolean;
    createdAt: number;
    updatedAt: number;
}
export interface Motif {
    id: string;
    name: string;
    description?: string;
    domain: string;
    pattern: {
        nodes: MotifPatternNode[];
        edges: MotifPatternEdge[];
        /** Global symbolic guard evaluated across all bound pattern variables. */
        guard?: string;
    };
    /** Optional initiation preconditions evaluated over the bound state before executing this skill. */
    preconditions?: string[];
    /** Expected symbolic state-transition effects on the persistent world graph G_t -> G_{t+1}. */
    effects?: MotifEffect[];
    /** Optional termination condition expression evaluated on G_{t+1}. */
    termination?: string;
    output: MotifOutputTemplate;
    /** Learnable neural prototype embedding of the matched motif's pooled representation. */
    prototype?: number[];
    /** Base priority weight (0..1) combined with neural score and empirical utility. */
    priority: number;
    /** If true, motif is only selected when its output kind is explicitly requested or no higher-priority motif applies. */
    fallbackOnly?: boolean;
    stats: MotifStats;
}
export interface SerializedSubgraphLibrary {
    version: 1;
    dim: number;
    motifs: Motif[];
}
export declare function createBuiltinMotifs(dim?: number): Motif[];
/** Compile a motif's symbolic guards, preconditions, and join ordering ONCE for fast runtime execution. */
export declare function compileMotifPlan(motif: Motif): CompiledMotifPlan;
/**
 * Autonomously discover the causally relevant subgraph in `graphBefore` that explains an
 * executed `output` (and optional post-state `graphAfter`) without needing manually supplied node IDs!
 */
export declare function extractCausalSubgraph(params: {
    graphBefore: OmniGraph;
    output: {
        kind: OutputModality;
        payload: Record<string, unknown>;
    };
    graphAfter?: OmniGraph | null;
    maxNodes?: number;
}): {
    activeNodeIds: string[];
    inferredEffects: MotifEffect[];
};
export declare class SubgraphLibrary {
    readonly dim: number;
    private readonly _motifs;
    private readonly _compiled;
    private _inducedSeq;
    constructor(opts?: {
        dim?: number;
        motifs?: Motif[];
        includeBuiltins?: boolean;
    });
    get size(): number;
    list(): Motif[];
    listCompiled(): CompiledMotifPlan[];
    get(id: string): Motif | undefined;
    getCompiled(id: string): CompiledMotifPlan | undefined;
    add(motif: Motif): Motif;
    remove(id: string): boolean;
    /**
     * Update a motif's empirical utility & neural prototype embedding from rollout feedback.
     * Uses exponential moving average (EMA) on both reward and prototype vector.
     */
    recordOutcome(motifId: string, opts: {
        success: boolean;
        reward?: number;
        observedEmbedding?: Float32Array;
        alpha?: number;
    }): Motif | null;
    /**
     * Induce a brand-new reusable symbolic+neural Motif from a concrete successful subgraph trace!
     *
     * 1. Extracts the active induced subgraph over `activeNodeIds` from `graph`.
     * 2. Lifts concrete nodes into typed pattern variables (`n0`, `n1`, ...), parameterizing
     *    concrete literal values in `output.template` into `{nK.label}` / `{nK.spatial.x}` slots.
     * 3. Pools the subgraph's embeddings into a learnable motif `prototype`.
     * 4. If an induced motif with identical structural signature and high prototype similarity (> 0.88)
     *    already exists, merges into it (reinforcing utility + EMA prototype) instead of duplicating.
     */
    induceMotif(params: {
        graph: OmniGraph;
        activeNodeIds: string[];
        output: MotifOutputTemplate;
        embeddings?: Map<string, Float32Array>;
        effects?: MotifEffect[];
        preconditions?: string[];
        termination?: string;
        name?: string;
        domain?: string;
        reward?: number;
        priority?: number;
        validated?: boolean;
    }): {
        motif: Motif;
        merged: boolean;
    };
    /** Remove low-utility/drifting induced motifs that repeatedly failed. */
    prune(opts?: {
        minUtility?: number;
        minTrials?: number;
        includeBuiltins?: boolean;
    }): string[];
    private structuralSignature;
    toJSON(): SerializedSubgraphLibrary;
    static fromJSON(raw: SerializedSubgraphLibrary): SubgraphLibrary;
}
//# sourceMappingURL=library.d.ts.map