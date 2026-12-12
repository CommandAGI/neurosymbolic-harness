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

import { encodeOmniInput, type OmniInput } from "./encoders.js";
import { OmniGraph, type EffectiveRankStats } from "./graph.js";
import {
  SubgraphLibrary,
  type Motif,
  type MotifOutputTemplate,
  type OutputModality,
  type SerializedSubgraphLibrary,
} from "./library.js";
import {
  LowRankTypedAssociator,
  type NeuralBackend,
  type NeuralConfig,
  type SerializedAssociator,
} from "./neural.js";
import {
  coarsenGraph,
  matchMotifs,
  planCoarse,
  type CoarseSupergraph,
  type DecodedOutput,
  type MotifMatch,
} from "./planner.js";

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
    matchedMotifs: Array<{ motifId: string; motifName: string; outputKind: OutputModality; score: number }>;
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

export class NeurosymbolicHarness {
  readonly id: string;
  readonly name: string;
  readonly associator: LowRankTypedAssociator;
  readonly library: SubgraphLibrary;
  readonly backend?: NeuralBackend;
  readonly confidenceThreshold: number;
  readonly backstop?: BackstopHandler;
  readonly maxPlanSteps: number;
  private _step = 0;

  constructor(opts: NeurosymbolicHarnessOptions = {}) {
    this.id = opts.id ?? "neurosymbolic-1.0";
    this.name = opts.name ?? "Unified Neurosymbolic Harness";
    const dim =
      opts.associator && "dim" in opts.associator
        ? opts.associator.dim
        : opts.neural?.dim ?? (opts.library && "dim" in opts.library ? opts.library.dim : 32);
    this.associator =
      opts.associator instanceof LowRankTypedAssociator
        ? opts.associator
        : opts.associator
          ? LowRankTypedAssociator.fromJSON(opts.associator)
          : new LowRankTypedAssociator({ ...opts.neural, dim });
    this.library =
      opts.library instanceof SubgraphLibrary
        ? opts.library
        : opts.library
          ? SubgraphLibrary.fromJSON(opts.library)
          : new SubgraphLibrary({ dim });
    this.backend = opts.backend;
    this.confidenceThreshold = opts.confidenceThreshold ?? 0.45;
    this.backstop = opts.backstop;
    this.maxPlanSteps = opts.maxPlanSteps ?? 1;
  }

  get stepCount(): number {
    return this._step;
  }

  /**
   * Run the full omni-modal neurosymbolic decision pipeline on ANY input structure.
   */
  async decide(input: OmniGraph | OmniInput, opts: DecideOptions = {}): Promise<NeurosymbolicDecision> {
    const t0 = performance.now();
    const dim = this.associator.dim;

    // 1. Lift any raw modality or multi-modal bundle into one typed attributed OmniGraph
    const graph = encodeOmniInput(input, { dim });

    // Optional external node embeddings
    if (this.backend?.embedNode) {
      for (const node of graph.nodes()) {
        const ext = await this.backend.embedNode(node);
        if (ext) node.vec = ext instanceof Float32Array ? ext : Float32Array.from(ext);
      }
    }

    // 2. Low-rank sparse typed message passing + cross-modal neural association discovery
    const embeddings = this.associator.propagate(graph);
    const associationsAdded = await this.associator.discoverAssociations(graph, embeddings, {
      backend: this.backend,
    });
    // One refinement hop over newly discovered cross-modal `neural_assoc` edges
    const refined = associationsAdded > 0 ? this.associator.propagate(graph, 1) : embeddings;

    // 3. Neurosymbolic motif matching + hierarchical coarsening into G_coarse
    const outputModes =
      opts.outputModes ??
      (!(input instanceof OmniGraph) && Array.isArray(input.outputModes)
        ? (input.outputModes as OutputModality[])
        : undefined);
    const matches = matchMotifs(graph, this.library, refined, { outputModes });
    const coarse = coarsenGraph(graph, matches);

    // 4. Coarse-grained symbolic planning & omni-modal output decoding
    const maxSteps = opts.maxSteps ?? this.maxPlanSteps;
    const minScore = opts.minScore ?? 0.2;
    let outputs = planCoarse(coarse, this.associator, { maxSteps, minScore });
    let source: NeurosymbolicDecision["source"] = outputs.length > 0 ? "neurosymbolic" : "none";
    let primary = outputs[0] ?? null;

    // 5. Optional neural/VLM backstop escalation if below confidence threshold
    if ((!primary || primary.score < this.confidenceThreshold) && this.backstop) {
      const fallback = await this.backstop({
        input,
        graph,
        coarse,
        bestScore: primary?.score ?? 0,
      });
      if (fallback) {
        primary = fallback;
        outputs = [fallback];
        source = "backstop";
      }
    }

    const step = ++this._step;
    const latencyMs = Number((performance.now() - t0).toFixed(3));
    const trace: DecisionTrace = {
      graph,
      embeddings: refined,
      topMatch: matches[0] ?? null,
      output: primary,
      step,
    };

    return {
      output: primary,
      outputs,
      source,
      confidence: primary?.score ?? 0,
      latencyMs,
      telemetry: {
        fine: graph.effectiveRankStats(),
        coarse: coarse.rankMetrics,
        associationsAdded,
        matchedMotifs: matches.slice(0, 8).map((m) => ({
          motifId: m.motif.id,
          motifName: m.motif.name,
          outputKind: m.motif.output.kind,
          score: m.score,
        })),
      },
      trace,
      ...(opts.includeGraphs ? { graph, coarse } : {}),
    };
  }

  /**
   * Online neurosymbolic learning from outcome feedback:
   *  - Updates the matched motif's utility & neural prototype embedding.
   *  - Updates the low-rank neural associator `(assocP, assocQ)` on cross-modal edges in the trace.
   *  - Optionally induces a brand-new symbolic motif when `induce` is provided (e.g. after backstop success).
   */
  learn(
    trace: DecisionTrace,
    feedback: {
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
    },
  ): { updatedMotif: Motif | null; inducedMotif?: { motif: Motif; merged: boolean } } {
    const reward = feedback.reward ?? (feedback.success ? 1.0 : -0.75);
    const lr = feedback.lr ?? 0.06;

    // 1. Update matched motif prototype + empirical utility
    let updatedMotif: Motif | null = null;
    if (trace.topMatch) {
      updatedMotif = this.library.recordOutcome(trace.topMatch.motif.id, {
        success: feedback.success,
        reward,
        observedEmbedding: trace.topMatch.pooledEmbedding,
      });

      // 2. Update low-rank neural associator on every cross-modal `neural_assoc` edge in the matched subgraph
      const boundSet = new Set(trace.topMatch.nodeIds);
      for (const e of trace.graph.edges()) {
        if (e.type !== "neural_assoc") continue;
        if (!boundSet.has(e.src) || !boundSet.has(e.dst)) continue;
        const a = trace.embeddings.get(e.src);
        const b = trace.embeddings.get(e.dst);
        if (a && b) this.associator.updateAssociationPair(a, b, reward, lr);
      }
    }

    // 3. Optionally induce a brand-new reusable symbolic+neural motif into the library
    let inducedMotif: { motif: Motif; merged: boolean } | undefined;
    if (feedback.induce && feedback.success) {
      inducedMotif = this.library.induceMotif({
        graph: trace.graph,
        activeNodeIds: feedback.induce.activeNodeIds,
        output: feedback.induce.output,
        embeddings: trace.embeddings,
        name: feedback.induce.name,
        domain: feedback.induce.domain,
        reward,
      });
    }

    return { updatedMotif, ...(inducedMotif ? { inducedMotif } : {}) };
  }

  /** Directly induce a reusable motif from an explicit input + expert output demonstration. */
  async induceFromDemonstration(params: {
    input: OmniGraph | OmniInput;
    activeNodeIds: string[];
    output: MotifOutputTemplate;
    name?: string;
    domain?: string;
    reward?: number;
  }): Promise<{ motif: Motif; merged: boolean }> {
    const graph = encodeOmniInput(params.input, { dim: this.associator.dim });
    const embeddings = this.associator.propagate(graph);
    await this.associator.discoverAssociations(graph, embeddings, { backend: this.backend });
    const refined = this.associator.propagate(graph, 1);
    return this.library.induceMotif({
      graph,
      activeNodeIds: params.activeNodeIds,
      output: params.output,
      embeddings: refined,
      name: params.name,
      domain: params.domain,
      reward: params.reward ?? 1.0,
    });
  }

  snapshot(): HarnessSnapshot {
    return {
      version: 1,
      id: this.id,
      name: this.name,
      step: this._step,
      confidenceThreshold: this.confidenceThreshold,
      associator: this.associator.toJSON(),
      library: this.library.toJSON(),
    };
  }

  static restore(snap: HarnessSnapshot, opts: { backend?: NeuralBackend; backstop?: BackstopHandler } = {}): NeurosymbolicHarness {
    const h = new NeurosymbolicHarness({
      id: snap.id,
      name: snap.name,
      confidenceThreshold: snap.confidenceThreshold,
      associator: LowRankTypedAssociator.fromJSON(snap.associator),
      library: SubgraphLibrary.fromJSON(snap.library),
      backend: opts.backend,
      backstop: opts.backstop,
    });
    h._step = snap.step ?? 0;
    return h;
  }

  clone(overrides: Partial<NeurosymbolicHarnessOptions> = {}): NeurosymbolicHarness {
    const snap = this.snapshot();
    return NeurosymbolicHarness.restore(
      {
        ...snap,
        id: overrides.id ?? snap.id,
        name: overrides.name ?? snap.name,
        confidenceThreshold: overrides.confidenceThreshold ?? snap.confidenceThreshold,
      },
      { backend: overrides.backend ?? this.backend, backstop: overrides.backstop ?? this.backstop },
    );
  }
}

export function createNeurosymbolicHarness(opts?: NeurosymbolicHarnessOptions): NeurosymbolicHarness {
  return new NeurosymbolicHarness(opts);
}
