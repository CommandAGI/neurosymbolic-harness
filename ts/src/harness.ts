/**
 * Unified `NeurosymbolicHarness` — Persistent Recurrent World Graph, Sub-Quadratic Low-Rank
 * Neural Association, Counterfactual Multi-Step Planning, and Autonomous Causal Induction.
 */

import { encodeOmniInput, type OmniInput } from "./encoders.js";
import { OmniGraph, composeGraphs, type EffectiveRankStats, type GraphDelta } from "./graph.js";
import {
  SubgraphLibrary,
  extractCausalSubgraph,
  type Motif,
  type MotifOutputTemplate,
  type OutputModality,
  type SerializedSubgraphLibrary,
} from "./library.js";
import {
  LowRankTypedAssociator,
  type FlopBreakdown,
  type NeuralBackend,
  type NeuralConfig,
  type SerializedAssociator,
} from "./neural.js";
import {
  WorldDynamicsModel,
  coarsenGraph,
  matchMotifs,
  planCoarse,
  planMultiStep,
  type CoarseMetrics,
  type CoarseSupergraph,
  type CounterfactualPlan,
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
    matchedMotifs: Array<{ motifId: string; motifName: string; outputKind: OutputModality; score: number; uncertainty: number }>;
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

export class NeurosymbolicHarness {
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
  private _worldState: OmniGraph | null = null;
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
    this.dynamics = new WorldDynamicsModel(this.associator);
    this.backend = opts.backend;
    this.confidenceThreshold = opts.confidenceThreshold ?? 0.45;
    this.backstop = opts.backstop;
    this.maxPlanSteps = opts.maxPlanSteps ?? 1;
    this.persistentWorld = opts.persistentWorld ?? false;
    this.defaultHorizon = opts.defaultHorizon ?? 1;
    this.beamWidth = opts.beamWidth ?? 4;
    this.autoInduce = opts.autoInduce ?? true;
  }

  get stepCount(): number {
    return this._step;
  }

  get worldState(): OmniGraph | null {
    return this._worldState;
  }

  /** Incrementally update the persistent recurrent world graph with new observations/deltas. */
  observeDelta(delta: GraphDelta): OmniGraph {
    if (!this._worldState) this._worldState = new OmniGraph({ id: `${this.id}:world` });
    return this._worldState.applyDelta(delta);
  }

  resetWorld(): void {
    this._worldState = null;
  }

  async decide(input: OmniGraph | OmniInput, opts: DecideOptions = {}): Promise<NeurosymbolicDecision> {
    const tStart = performance.now();
    const dim = this.associator.dim;

    // 1. Encode input (and optionally fuse with persistent recurrent world state)
    const tEnc0 = performance.now();
    const encoded = encodeOmniInput(input, { dim });
    const graph =
      this.persistentWorld && this._worldState
        ? composeGraphs([{ graph: this._worldState.clone() }, { graph: encoded }], { id: "omni_recurrent" })
        : encoded;
    if (this.backend?.embedNode) {
      for (const node of graph.nodes()) {
        const ext = await this.backend.embedNode(node);
        if (ext) node.vec = ext instanceof Float32Array ? ext : Float32Array.from(ext);
      }
    }
    const tEnc = performance.now() - tEnc0;

    // 2. Sparse low-rank typed message passing
    const tProp0 = performance.now();
    const prop1 = this.associator.propagateWithStats(graph);
    let messagePassingFlops = prop1.flops;
    const tProp1 = performance.now() - tProp0;

    // 3. Sub-quadratic LSH ANN + lexical cross-modal association discovery
    const tAssoc0 = performance.now();
    const assocStats = await this.associator.discoverAssociations(graph, prop1.embeddings, {
      backend: this.backend,
    });
    const tAssoc = performance.now() - tAssoc0;

    // 1 incremental refinement hop ONLY along newly added cross-modal `neural_assoc` edges
    const tRef0 = performance.now();
    let refined = prop1.embeddings;
    if (assocStats.added > 0 && this.associator.neuralWeight > 0) {
      const prop2 = this.associator.propagateWithStats(graph, 1, {
        initialEmbeddings: prop1.embeddings,
        onlyEdgeTypes: new Set(["neural_assoc"]),
      });
      refined = prop2.embeddings;
      messagePassingFlops += prop2.flops;
    }
    const tProp = tProp1 + (performance.now() - tRef0);

    // 4. Compiled neurosymbolic motif matching
    const tMatch0 = performance.now();
    const outputModes =
      opts.outputModes ??
      (!(input instanceof OmniGraph) && Array.isArray(input.outputModes)
        ? (input.outputModes as OutputModality[])
        : undefined);
    const matches = matchMotifs(graph, this.library, refined, {
      outputModes,
      neuralWeight: this.associator.neuralWeight,
    });
    const tMatch = performance.now() - tMatch0;

    // 5. O(sum|m|) graph coarsening + real spectral effective rank
    const tCoarse0 = performance.now();
    const coarse = coarsenGraph(graph, matches, refined);
    const tCoarse = performance.now() - tCoarse0;

    // 6. Planning: goal-conditioned counterfactual multi-step search OR fast coarse selection
    const tPlan0 = performance.now();
    let cfPlan: CounterfactualPlan | undefined;
    let outputs: DecodedOutput[];
    const horizon = opts.horizon ?? this.defaultHorizon;
    if (opts.goalPredicate) {
      cfPlan = planMultiStep({
        initialGraph: graph,
        library: this.library,
        associator: this.associator,
        goalPredicate: opts.goalPredicate,
        horizon: Math.max(2, horizon),
        beamWidth: opts.beamWidth ?? this.beamWidth,
        outputModes,
      });
      outputs = cfPlan.steps.length > 0 ? cfPlan.steps : planCoarse(coarse, this.associator, { maxSteps: opts.maxSteps ?? this.maxPlanSteps, minScore: opts.minScore ?? 0.2 });
    } else {
      outputs = planCoarse(coarse, this.associator, {
        maxSteps: opts.maxSteps ?? this.maxPlanSteps,
        minScore: opts.minScore ?? 0.2,
      });
    }
    let source: NeurosymbolicDecision["source"] = outputs.length > 0 ? "neurosymbolic" : "none";
    let primary = outputs[0] ?? null;
    let executedMatch: MotifMatch | null =
      source === "neurosymbolic" && primary
        ? (matches.find((m) => m.motif.id === primary!.motifId) ?? matches[0] ?? null)
        : null;

    // 7. Optional backstop escalation if below confidence threshold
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
        executedMatch = null; // Strict credit assignment: backstop acted, NOT a library motif!
      }
    }
    const tPlan = performance.now() - tPlan0;

    // Advance persistent world state via F_theta when enabled
    if (this.persistentWorld) {
      this._worldState = executedMatch ? this.dynamics.predictNextState(graph, executedMatch).nextGraph : graph.clone();
    }

    const readoutFlops = outputs.reduce((s, o) => s + (o.readoutFlops ?? 0), 0);
    const totalFlops = messagePassingFlops + assocStats.projectionFlops + assocStats.associationFlops + readoutFlops;
    const fineStats = graph.effectiveRankStats();
    const flops: FlopBreakdown = {
      messagePassingFlops,
      projectionFlops: assocStats.projectionFlops,
      associationFlops: assocStats.associationFlops,
      readoutFlops,
      totalFlops,
      // Standard single-layer dense self-attention FLOPs: Q,K,V,O (8*N*d^2) + QK^T & AV (4*N^2*d)
      denseAttentionReferenceFlops: 4 * fineStats.nodeCount * fineStats.nodeCount * dim + 8 * fineStats.nodeCount * dim * dim,
      annCandidatesEvaluated: assocStats.candidatesEvaluated,
      exhaustivePairsWouldBe: assocStats.exhaustivePairs,
    };

    const step = ++this._step;
    const totalMs = Number((performance.now() - tStart).toFixed(3));
    const trace: DecisionTrace = {
      graph,
      embeddings: refined,
      source,
      executedMatch,
      topMatch: matches[0] ?? null,
      output: primary,
      step,
    };

    return {
      output: primary,
      outputs,
      source,
      confidence: primary?.score ?? 0,
      latencyMs: totalMs,
      latencyBreakdownMs: {
        encode: Number(tEnc.toFixed(3)),
        propagate: Number(tProp.toFixed(3)),
        associate: Number(tAssoc.toFixed(3)),
        match: Number(tMatch.toFixed(3)),
        coarsen: Number(tCoarse.toFixed(3)),
        plan: Number(tPlan.toFixed(3)),
        total: totalMs,
      },
      telemetry: {
        fine: fineStats,
        coarse: coarse.metrics,
        flops,
        associationsAdded: assocStats.added,
        matchedMotifs: matches.slice(0, 8).map((m) => ({
          motifId: m.motif.id,
          motifName: m.motif.name,
          outputKind: m.motif.output.kind,
          score: m.score,
          uncertainty: m.uncertainty,
        })),
      },
      ...(cfPlan ? { plan: cfPlan } : {}),
      trace,
      ...(opts.includeGraphs ? { graph, coarse } : {}),
    };
  }

  /** Convenience entry point for multi-step goal-conditioned counterfactual planning. */
  async plan(
    input: OmniGraph | OmniInput,
    goalPredicate: (graph: OmniGraph) => boolean,
    opts: { horizon?: number; beamWidth?: number; outputModes?: OutputModality[] } = {},
  ): Promise<CounterfactualPlan> {
    const dec = await this.decide(input, {
      goalPredicate,
      horizon: opts.horizon ?? Math.max(3, this.defaultHorizon),
      beamWidth: opts.beamWidth ?? this.beamWidth,
      outputModes: opts.outputModes,
    });
    return (
      dec.plan ?? {
        steps: dec.outputs,
        predictedStates: [dec.trace.graph],
        goalSatisfied: goalPredicate(dec.trace.graph),
        totalValue: dec.confidence,
        totalUncertainty: 0,
        nodesExpanded: 1,
      }
    );
  }

  /**
   * Online neurosymbolic learning with STRICT CREDIT ASSIGNMENT & AUTONOMOUS CAUSAL INDUCTION:
   *  - When `trace.source === "neurosymbolic"`: updates ONLY `trace.executedMatch` + its `neural_assoc` edges.
   *  - When `trace.source === "backstop"`: NEVER falsely credits `trace.topMatch`! Instead, if `success`
   *    and `autoInduce`, autonomously extracts the causally relevant subgraph (via `extractCausalSubgraph`
   *    from `trace.graph`, `trace.output`, and optional `graphAfter`) and consolidates it into a reusable motif!
   */
  learn(
    trace: DecisionTrace,
    feedback: {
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
    },
  ): { updatedMotif: Motif | null; inducedMotif?: { motif: Motif; merged: boolean }; creditedSource: DecisionTrace["source"] } {
    const reward = feedback.reward ?? (feedback.success ? 1.0 : -0.75);
    const lr = feedback.lr ?? 0.06;

    // 1. Credit ONLY the actually executed neurosymbolic motif (never miscredit a backstop step!)
    let updatedMotif: Motif | null = null;
    if (trace.source === "neurosymbolic" && trace.executedMatch) {
      updatedMotif = this.library.recordOutcome(trace.executedMatch.motif.id, {
        success: feedback.success,
        reward,
        observedEmbedding: trace.executedMatch.pooledEmbedding,
      });

      const boundSet = new Set(trace.executedMatch.nodeIds);
      for (const e of trace.graph.edges()) {
        if (e.type !== "neural_assoc") continue;
        if (!boundSet.has(e.src) || !boundSet.has(e.dst)) continue;
        const a = trace.embeddings.get(e.src);
        const b = trace.embeddings.get(e.dst);
        if (a && b) this.associator.updateAssociationPair(a, b, reward, lr);
      }
    }

    // 2. Explicit OR autonomous causal subgraph induction (e.g. consolidating a successful backstop!)
    let inducedMotif: { motif: Motif; merged: boolean } | undefined;
    if (feedback.success && feedback.induce) {
      inducedMotif = this.library.induceMotif({
        graph: trace.graph,
        activeNodeIds: feedback.induce.activeNodeIds,
        output: feedback.induce.output,
        embeddings: trace.embeddings,
        name: feedback.induce.name,
        domain: feedback.induce.domain,
        reward,
      });
    } else if (
      feedback.success &&
      trace.source === "backstop" &&
      trace.output &&
      (feedback.autoInduce ?? this.autoInduce)
    ) {
      const { activeNodeIds, inferredEffects } = extractCausalSubgraph({
        graphBefore: trace.graph,
        output: { kind: trace.output.kind, payload: trace.output.payload },
        graphAfter: feedback.graphAfter,
      });
      if (activeNodeIds.length > 0) {
        // Also reinforce neural association across any causal bridge in the extracted subgraph
        const activeSet = new Set(activeNodeIds);
        for (const e of trace.graph.edges()) {
          if (e.type === "neural_assoc" && activeSet.has(e.src) && activeSet.has(e.dst)) {
            const a = trace.embeddings.get(e.src);
            const b = trace.embeddings.get(e.dst);
            if (a && b) this.associator.updateAssociationPair(a, b, reward, lr);
          }
        }
        inducedMotif = this.library.induceMotif({
          graph: trace.graph,
          activeNodeIds,
          output: { kind: trace.output.kind, template: structuredClone(trace.output.payload) },
          embeddings: trace.embeddings,
          effects: inferredEffects,
          name: `Consolidated ${trace.output.kind} skill`,
          domain: "consolidated",
          reward,
        });
      }
    }

    return {
      updatedMotif,
      ...(inducedMotif ? { inducedMotif } : {}),
      creditedSource: trace.source,
    };
  }

  async induceFromDemonstration(params: {
    input: OmniGraph | OmniInput;
    activeNodeIds?: string[];
    output: MotifOutputTemplate;
    graphAfter?: OmniGraph | null;
    name?: string;
    domain?: string;
    reward?: number;
  }): Promise<{ motif: Motif; merged: boolean }> {
    const graph = encodeOmniInput(params.input, { dim: this.associator.dim });
    const prop = this.associator.propagateWithStats(graph);
    await this.associator.discoverAssociations(graph, prop.embeddings, { backend: this.backend });
    const refined = this.associator.neuralWeight > 0 ? this.associator.propagate(graph, 1) : prop.embeddings;

    let activeNodeIds = params.activeNodeIds;
    let inferredEffects = undefined;
    if (!activeNodeIds || activeNodeIds.length === 0) {
      const causal = extractCausalSubgraph({
        graphBefore: graph,
        output: { kind: params.output.kind, payload: params.output.template },
        graphAfter: params.graphAfter,
      });
      activeNodeIds = causal.activeNodeIds;
      inferredEffects = causal.inferredEffects;
    }

    return this.library.induceMotif({
      graph,
      activeNodeIds,
      output: params.output,
      embeddings: refined,
      effects: inferredEffects,
      name: params.name,
      domain: params.domain,
      reward: params.reward ?? 1.0,
    });
  }

  snapshot(): HarnessSnapshot {
    return {
      version: 2,
      id: this.id,
      name: this.name,
      step: this._step,
      confidenceThreshold: this.confidenceThreshold,
      persistentWorld: this.persistentWorld,
      defaultHorizon: this.defaultHorizon,
      beamWidth: this.beamWidth,
      autoInduce: this.autoInduce,
      associator: this.associator.toJSON(),
      library: this.library.toJSON(),
    };
  }

  static restore(snap: HarnessSnapshot | Record<string, any>, opts: { backend?: NeuralBackend; backstop?: BackstopHandler } = {}): NeurosymbolicHarness {
    const h = new NeurosymbolicHarness({
      id: snap.id,
      name: snap.name,
      confidenceThreshold: snap.confidenceThreshold,
      persistentWorld: snap.persistentWorld ?? false,
      defaultHorizon: snap.defaultHorizon ?? 1,
      beamWidth: snap.beamWidth ?? 4,
      autoInduce: snap.autoInduce ?? true,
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
        persistentWorld: overrides.persistentWorld ?? snap.persistentWorld,
        defaultHorizon: overrides.defaultHorizon ?? snap.defaultHorizon,
        beamWidth: overrides.beamWidth ?? snap.beamWidth,
        autoInduce: overrides.autoInduce ?? snap.autoInduce,
      },
      { backend: overrides.backend ?? this.backend, backstop: overrides.backstop ?? this.backstop },
    );
  }
}

export function createNeurosymbolicHarness(opts?: NeurosymbolicHarnessOptions): NeurosymbolicHarness {
  return new NeurosymbolicHarness(opts);
}
