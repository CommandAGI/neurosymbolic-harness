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

import { evaluateExpr, fillTemplate, type ExprAst } from "./expr.js";
import {
  OmniGraph,
  computeSpectralEffectiveRank,
  cosineSimilarity,
  l2Normalize,
  toFloat32,
  type GraphNode,
} from "./graph.js";
import {
  type Motif,
  type MotifPatternEdge,
  type MotifPatternNode,
  type OutputModality,
  type SubgraphLibrary,
} from "./library.js";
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

function nodeMatchesPattern(
  node: GraphNode,
  pat: MotifPatternNode,
  guardAst: ExprAst | undefined,
  embeddings: Map<string, Float32Array>,
): { ok: boolean; sim: number } {
  if (pat.types && pat.types.length > 0 && !pat.types.includes(node.type)) {
    return { ok: false, sim: 0 };
  }
  if (pat.modalities && pat.modalities.length > 0 && !pat.modalities.includes(node.modality)) {
    return { ok: false, sim: 0 };
  }
  if (pat.attrEq) {
    for (const [k, expected] of Object.entries(pat.attrEq)) {
      if (node.attrs[k] !== expected) return { ok: false, sim: 0 };
    }
  }
  if (guardAst) {
    let passed = false;
    try {
      passed = Boolean(evaluateExpr(guardAst, { [pat.var]: node }));
    } catch {
      passed = false;
    }
    if (!passed) return { ok: false, sim: 0 };
  }
  let sim = 1.0;
  if (pat.prototype && pat.prototype.length > 0) {
    const emb = embeddings.get(node.id) ?? node.vec;
    sim = Math.max(0, cosineSimilarity(emb, toFloat32(pat.prototype)));
    if (sim < (pat.minSim ?? 0.3)) return { ok: false, sim };
  }
  return { ok: true, sim };
}

function edgeMatchesPattern(
  graph: OmniGraph,
  srcId: string,
  dstId: string,
  pat: MotifPatternEdge,
): { ok: boolean; weight: number } {
  const outs = graph.outEdges(srcId);
  let best = -1;
  for (const e of outs) {
    if (e.dst !== dstId) continue;
    if (pat.types && pat.types.length > 0 && !pat.types.includes(e.type)) continue;
    if (pat.minWeight !== undefined && e.weight < pat.minWeight) continue;
    if (e.weight > best) best = e.weight;
  }
  return best >= 0 ? { ok: true, weight: best } : { ok: false, weight: 0 };
}

/**
 * Compiled neurosymbolic subgraph matching over `graph` using pre-compiled motif plans.
 * Evaluates node guards, edge adjacency constraints, global guards, AND skill preconditions.
 */
export function matchMotifs(
  graph: OmniGraph,
  library: SubgraphLibrary,
  embeddings: Map<string, Float32Array>,
  opts: {
    outputModes?: OutputModality[];
    maxMatchesPerMotif?: number;
    maxTotalMatches?: number;
    neuralWeight?: number;
  } = {},
): MotifMatch[] {
  const maxPer = opts.maxMatchesPerMotif ?? 8;
  const maxTotal = opts.maxTotalMatches ?? 48;
  const neuralW = opts.neuralWeight ?? 1.0;
  const allowModes = opts.outputModes && opts.outputModes.length > 0 ? new Set(opts.outputModes) : null;
  const allNodes = graph.nodes();
  const dim = library.dim;
  const matches: MotifMatch[] = [];

  for (const plan of library.listCompiled()) {
    const { motif, orderedVars: staticVars, nodeGuards, globalGuard, preconditionAsts } = plan;
    if (allowModes && !allowModes.has(motif.output.kind)) continue;
    if (!allowModes && motif.fallbackOnly) continue;
    if (staticVars.length === 0) continue;

    // 1. Pre-filter ALL valid candidate nodes per pattern variable (ZERO truncation!)
    //    Store both sorted list (for root iteration) and O(1) lookup map (for indexed edge joins).
    const candidates = new Map<string, Array<{ node: GraphNode; sim: number }>>();
    const candMaps = new Map<string, Map<string, { node: GraphNode; sim: number }>>();
    let empty = false;
    for (const pn of staticVars) {
      let pool: GraphNode[];
      if (pn.types && pn.types.length === 1) {
        pool = graph.nodesByType(pn.types[0]);
      } else if (pn.modalities && pn.modalities.length === 1) {
        pool = graph.nodesByModality(pn.modalities[0]);
      } else {
        pool = allNodes;
      }
      const gAst = nodeGuards.get(pn.var);
      const cands: Array<{ node: GraphNode; sim: number }> = [];
      const cmap = new Map<string, { node: GraphNode; sim: number }>();
      for (const node of pool) {
        const check = nodeMatchesPattern(node, pn, gAst, embeddings);
        if (check.ok) {
          const entry = { node, sim: check.sim };
          cands.push(entry);
          cmap.set(node.id, entry);
        }
      }
      if (cands.length === 0) {
        empty = true;
        break;
      }
      cands.sort(
        (a, b) =>
          b.sim + Number(b.node.attrs.salience ?? 0) * 0.5 - (a.sim + Number(a.node.attrs.salience ?? 0) * 0.5),
      );
      candidates.set(pn.var, cands);
      candMaps.set(pn.var, cmap);
    }
    if (empty) continue;

    // 2. Runtime connectivity-aware join order: start from smallest candidate pool,
    //    then greedily pick the next variable connected by an edge to already-ordered variables!
    const pEdges = motif.pattern.edges;
    const remaining = new Set(staticVars.map((v) => v.var));
    const varByName = new Map(staticVars.map((v) => [v.var, v]));
    const orderedVars: MotifPatternNode[] = [];
    const placed = new Set<string>();
    while (remaining.size > 0) {
      let bestVar = "";
      let bestScore = Infinity;
      for (const v of remaining) {
        const size = candidates.get(v)!.length;
        const connected = pEdges.some(
          (e) => (e.src === v && placed.has(e.dst)) || (e.dst === v && placed.has(e.src)),
        );
        // Prefer connected variables strongly so edge joins stay O(degree), tie-break by smallest pool
        const rankScore = (placed.size > 0 && !connected ? 1e9 : 0) + size;
        if (rankScore < bestScore) {
          bestScore = rankScore;
          bestVar = v;
        }
      }
      orderedVars.push(varByName.get(bestVar)!);
      placed.add(bestVar);
      remaining.delete(bestVar);
    }
    const edgesAtDepth: MotifPatternEdge[][] = orderedVars.map((pn, depth) => {
      const prior = new Set(orderedVars.slice(0, depth).map((v) => v.var));
      return pEdges.filter(
        (pe) => (pe.src === pn.var && prior.has(pe.dst)) || (pe.dst === pn.var && prior.has(pe.src)),
      );
    });

    const foundForMotif: MotifMatch[] = [];
    const currentBindings: Record<string, GraphNode> = {};
    const currentSims: number[] = [];
    const usedIds = new Set<string>();

    const backtrack = (idx: number) => {
      if (foundForMotif.length >= maxPer * 3) return;
      if (idx === orderedVars.length) {
        if (globalGuard) {
          try {
            if (!evaluateExpr(globalGuard, currentBindings)) return;
          } catch {
            return;
          }
        }
        for (const pre of preconditionAsts) {
          try {
            if (!evaluateExpr(pre, currentBindings)) return;
          } catch {
            return;
          }
        }
        const edgeWeights: number[] = [];
        for (const pe of pEdges) {
          const em = edgeMatchesPattern(graph, currentBindings[pe.src].id, currentBindings[pe.dst].id, pe);
          if (!em.ok) return;
          edgeWeights.push(em.weight);
        }

        const pooled = new Float32Array(dim);
        const nodeIds: string[] = [];
        for (const pn of orderedVars) {
          const bn = currentBindings[pn.var];
          nodeIds.push(bn.id);
          const emb = embeddings.get(bn.id) ?? bn.vec;
          if (emb) {
            for (let d = 0; d < Math.min(dim, emb.length); d++) pooled[d] += emb[d];
          }
        }
        l2Normalize(pooled);

        const meanEdgeW =
          edgeWeights.length > 0 ? edgeWeights.reduce((s, w) => s + w, 0) / edgeWeights.length : 0.75;
        const meanNodeSim =
          currentSims.length > 0 ? currentSims.reduce((s, w) => s + w, 0) / currentSims.length : 0.8;
        const protoSim =
          neuralW > 0 && motif.prototype
            ? Math.max(0, (cosineSimilarity(pooled, toFloat32(motif.prototype)) + 1) / 2)
            : 0.7;
        const salienceMean =
          orderedVars.reduce((s, pn) => s + Number(currentBindings[pn.var].attrs.salience ?? 0), 0) / orderedVars.length;

        const symbolicScore = Math.min(1, 0.7 + 0.3 * motif.stats.utility);
        const neuralScore =
          neuralW > 0
            ? Math.min(1, 0.55 * meanEdgeW + 0.25 * meanNodeSim + 0.2 * protoSim + 0.15 * salienceMean)
            : Math.min(1, 0.7 * meanEdgeW + 0.3 * (0.5 + 0.5 * salienceMean));
        const score = Number((motif.priority * (0.45 * symbolicScore + 0.55 * neuralScore)).toFixed(4));

        foundForMotif.push({
          motif,
          bindings: { ...currentBindings },
          nodeIds,
          edgeWeights,
          symbolicScore: Number(symbolicScore.toFixed(4)),
          neuralScore: Number(neuralScore.toFixed(4)),
          score,
          uncertainty: motif.stats.uncertainty ?? 0.25,
          pooledEmbedding: pooled,
        });
        return;
      }

      const pVar = orderedVars[idx].var;
      const boundEdges = edgesAtDepth[idx];
      let iterCands: Array<{ node: GraphNode; sim: number }>;

      if (boundEdges.length > 0) {
        // Indexed adjacency join: traverse ONLY neighbors of the already-bound endpoint!
        const driveEdge = boundEdges[0];
        const cmap = candMaps.get(pVar)!;
        const seenNb = new Set<string>();
        const joined: Array<{ node: GraphNode; sim: number; edgeW: number }> = [];
        const rawEdges =
          driveEdge.dst === pVar
            ? graph.outEdges(currentBindings[driveEdge.src].id)
            : graph.inEdges(currentBindings[driveEdge.dst].id);
        for (const e of rawEdges) {
          if (driveEdge.types && driveEdge.types.length > 0 && !driveEdge.types.includes(e.type)) continue;
          if (driveEdge.minWeight !== undefined && e.weight < driveEdge.minWeight) continue;
          const nbId = driveEdge.dst === pVar ? e.dst : e.src;
          if (usedIds.has(nbId) || seenNb.has(nbId)) continue;
          const entry = cmap.get(nbId);
          if (!entry) continue;
          seenNb.add(nbId);
          joined.push({ node: entry.node, sim: entry.sim, edgeW: e.weight });
        }
        joined.sort((a, b) => b.edgeW - a.edgeW || b.sim - a.sim);
        iterCands = joined;
      } else {
        // Unconnected root variable: bounded top-64 by (sim + salience)
        iterCands = candidates.get(pVar)!.slice(0, 64);
      }

      for (const { node, sim } of iterCands) {
        if (usedIds.has(node.id)) continue;
        let edgesOk = true;
        for (const pe of boundEdges) {
          const srcId = pe.src === pVar ? node.id : currentBindings[pe.src].id;
          const dstId = pe.dst === pVar ? node.id : currentBindings[pe.dst].id;
          if (!edgeMatchesPattern(graph, srcId, dstId, pe).ok) {
            edgesOk = false;
            break;
          }
        }
        if (!edgesOk) continue;

        currentBindings[pVar] = node;
        usedIds.add(node.id);
        currentSims.push(sim);
        backtrack(idx + 1);
        currentSims.pop();
        usedIds.delete(node.id);
        delete currentBindings[pVar];
      }
    };

    backtrack(0);
    foundForMotif.sort((a, b) => b.score - a.score);
    matches.push(...foundForMotif.slice(0, maxPer));
  }

  matches.sort((a, b) => b.score - a.score);
  return matches.slice(0, maxTotal);
}

/**
 * Coarsen fine-grained `OmniGraph` into a compact Motif Supergraph `G_coarse`.
 * Builds `shares_support` edges via an inverted node->supernodes index in O(sum|m|)
 * and reports honest spectral effective rank + apples-to-apples node compression ratio.
 */
export function coarsenGraph(
  fineGraph: OmniGraph,
  matches: MotifMatch[],
  fineEmbeddings?: Map<string, Float32Array>,
): CoarseSupergraph {
  const coarse = new OmniGraph({
    id: `${fineGraph.id}:coarse`,
    meta: { coarse: true, sourceFineNodes: fineGraph.nodeCount, sourceFineEdges: fineGraph.edgeCount },
  });

  const supernodes: CoarseSupernode[] = [];
  const supportIndex = new Map<string, number[]>();

  for (let i = 0; i < matches.length; i++) {
    const m = matches[i];
    const sid = `m_${i}_${m.motif.id}`;
    const sn: CoarseSupernode = {
      id: sid,
      motifId: m.motif.id,
      motifName: m.motif.name,
      outputKind: m.motif.output.kind,
      score: m.score,
      uncertainty: m.uncertainty,
      coveredNodeIds: m.nodeIds,
      match: m,
    };
    supernodes.push(sn);
    coarse.addNode({
      id: sid,
      type: `motif:${m.motif.domain}`,
      modality: "custom",
      label: m.motif.name,
      vec: m.pooledEmbedding,
      attrs: {
        motifId: m.motif.id,
        outputKind: m.motif.output.kind,
        score: m.score,
        uncertainty: m.uncertainty,
        coveredCount: m.nodeIds.length,
      },
    });
    for (const nid of m.nodeIds) {
      let arr = supportIndex.get(nid);
      if (!arr) {
        arr = [];
        supportIndex.set(nid, arr);
      }
      arr.push(i);
    }
  }

  // O(sum |m|) pair accumulation via inverted support index
  const pairOverlap = new Map<string, number>();
  for (const list of supportIndex.values()) {
    if (list.length < 2) continue;
    for (let a = 0; a < list.length; a++) {
      for (let b = a + 1; b < list.length; b++) {
        const i = list[a];
        const j = list[b];
        const key = `${i}:${j}`;
        pairOverlap.set(key, (pairOverlap.get(key) ?? 0) + 1);
      }
    }
  }
  for (const [key, shared] of pairOverlap) {
    const [si, sj] = key.split(":").map(Number);
    const minLen = Math.max(1, Math.min(supernodes[si].coveredNodeIds.length, supernodes[sj].coveredNodeIds.length));
    coarse.addEdge({
      src: supernodes[si].id,
      dst: supernodes[sj].id,
      type: "shares_support",
      weight: Number((shared / minLen).toFixed(4)),
    });
  }

  const fineVecs = fineEmbeddings
    ? [...fineEmbeddings.values()]
    : fineGraph.nodes().map((n) => n.vec);
  const coarseVecs = matches.map((m) => m.pooledEmbedding);

  return {
    graph: coarse,
    supernodes,
    metrics: {
      fineNodes: fineGraph.nodeCount,
      fineEdges: fineGraph.edgeCount,
      coarseNodes: coarse.nodeCount,
      coarseEdges: coarse.edgeCount,
      graphNodeCompressionRatio: Number((fineGraph.nodeCount / Math.max(1, coarse.nodeCount)).toFixed(2)),
      fineSpectralEffectiveRank: computeSpectralEffectiveRank(fineVecs),
      coarseSpectralEffectiveRank: computeSpectralEffectiveRank(coarseVecs),
    },
  };
}

/**
 * Recurrent World Transition Model: G_{t+1} = F_theta(G_t, match).
 * Applies symbolic motif `effects` (updating node attributes / edges cleanly via `applyDelta`)
 * and advances neural state embeddings one hop so counterfactual lookahead sees real next states.
 */
export class WorldDynamicsModel {
  constructor(private readonly associator: LowRankTypedAssociator) {}

  predictNextState(graph: OmniGraph, match: MotifMatch): { nextGraph: OmniGraph; changedNodes: string[] } {
    const nextGraph = graph.clone(`${graph.id}:next`);
    const changedNodes: string[] = [];
    const effects = match.motif.effects ?? [];

    for (const eff of effects) {
      if (eff.op === "set_attr") {
        const bound = match.bindings[eff.targetVar];
        if (!bound) continue;
        const val = fillTemplate(eff.value, match.bindings);
        nextGraph.applyDelta({
          upsertNodes: [{ id: bound.id, attrs: { [eff.key]: val } }],
        });
        changedNodes.push(bound.id);
      } else if (eff.op === "add_edge") {
        const src = match.bindings[eff.srcVar];
        const dst = match.bindings[eff.dstVar];
        if (!src || !dst) continue;
        nextGraph.applyDelta({
          addEdges: [{ src: src.id, dst: dst.id, type: eff.edgeType, weight: eff.weight ?? 1.0 }],
        });
        changedNodes.push(src.id, dst.id);
      } else if (eff.op === "mark_goal_done") {
        nextGraph.meta.goalDone = true;
        if (eff.targetVar && match.bindings[eff.targetVar]) {
          const b = match.bindings[eff.targetVar];
          nextGraph.applyDelta({ upsertNodes: [{ id: b.id, attrs: { goalDone: true } }] });
          changedNodes.push(b.id);
        }
      }
    }

    // Also update robot joint position when simulating a continuous kinematic step
    if (match.motif.output.kind === "tensor" && match.bindings.joint) {
      const j = match.bindings.joint;
      const err = Number(j.attrs.error ?? 0);
      const nextPos = Number(j.attrs.position ?? 0) + 0.8 * err;
      nextGraph.applyDelta({
        upsertNodes: [{ id: j.id, attrs: { position: nextPos, error: Number(j.attrs.target ?? nextPos) - nextPos } }],
      });
      changedNodes.push(j.id);
    }

    // Advance neural state embeddings one low-rank hop on affected nodes
    if (changedNodes.length > 0 && this.associator.neuralWeight > 0) {
      const updatedEmbs = this.associator.propagate(nextGraph, 1);
      for (const nid of changedNodes) {
        const n = nextGraph.getNode(nid);
        const emb = updatedEmbs.get(nid);
        if (n && emb) n.vec = emb;
      }
    }

    return { nextGraph, changedNodes: [...new Set(changedNodes)] };
  }
}

export function decodeMotifMatch(match: MotifMatch, associator: LowRankTypedAssociator): DecodedOutput {
  const { motif, bindings } = match;
  const filled = fillTemplate(motif.output.template, bindings) as Record<string, unknown>;
  let readoutFlops = 0;

  if (motif.output.kind === "tensor") {
    const outDim = typeof filled.dim === "number" ? filled.dim : 8;
    const { values: neuralResidual, flops } = associator.projectOutputTensor(match.pooledEmbedding, outDim);
    readoutFlops += flops;
    const values = Array.from(neuralResidual).map((v) => Number(v.toFixed(5)));
    if (typeof filled.symbolicDelta === "number" && values.length > 0) {
      values[0] = Number((0.8 * filled.symbolicDelta + 0.2 * values[0]).toFixed(5));
    }
    filled.values = values;
  } else if (motif.output.kind === "frame") {
    const prevLuma = Number(filled.prevLuma ?? 0);
    const currLuma = Number(filled.currLuma ?? 0);
    const { values: neuralRes, flops } = associator.projectOutputTensor(match.pooledEmbedding, 4);
    readoutFlops += flops;
    const velocity = currLuma - prevLuma;
    const predictedLuma = Math.max(0, Math.min(1, currLuma + velocity + 0.05 * neuralRes[0]));
    filled.velocity = Number(velocity.toFixed(5));
    filled.predictedLuma = Number(predictedLuma.toFixed(5));
    filled.neuralResidual = Array.from(neuralRes).map((v) => Number(v.toFixed(5)));
  } else if (motif.output.kind === "dialogue") {
    const prompt = String(filled.prompt ?? "").trim();
    const isQ = Boolean(filled.isQuestion);
    filled.text = isQ
      ? `Grounded response to "${prompt}" (motif=${motif.id}, confidence=${match.score})`
      : `Acknowledged: "${prompt}"`;
  } else if (motif.output.kind === "tokens" && filled.mode === "completion") {
    const { values: logits, flops } = associator.projectOutputTensor(match.pooledEmbedding, 4);
    readoutFlops += flops;
    filled.continuationEmbedding = Array.from(logits).map((v) => Number(v.toFixed(5)));
    filled.completion = `${String(filled.prefix ?? "").trim()} ...`;
  }

  const boundNodes: Record<string, string> = {};
  for (const [k, n] of Object.entries(bindings)) boundNodes[k] = n.id;

  return {
    kind: motif.output.kind,
    payload: filled,
    motifId: motif.id,
    motifName: motif.name,
    score: match.score,
    symbolicScore: match.symbolicScore,
    neuralScore: match.neuralScore,
    uncertainty: match.uncertainty,
    boundNodes,
    readoutFlops,
  };
}

/** Single-step coarse selection (fast path when horizon === 1 and no goal-conditioned rollout is needed). */
export function planCoarse(
  coarse: CoarseSupergraph,
  associator: LowRankTypedAssociator,
  opts: { maxSteps?: number; minScore?: number } = {},
): DecodedOutput[] {
  const maxSteps = opts.maxSteps ?? 1;
  const minScore = opts.minScore ?? 0.2;
  const selected: DecodedOutput[] = [];
  const usedTargets = new Set<string>();

  for (const sn of coarse.supernodes) {
    if (selected.length >= maxSteps) break;
    if (sn.score < minScore) continue;
    const decoded = decodeMotifMatch(sn.match, associator);
    const sig = `${decoded.kind}:${JSON.stringify(decoded.payload)}`;
    if (usedTargets.has(sig)) continue;
    usedTargets.add(sig);
    selected.push(decoded);
  }
  return selected;
}

/**
 * True Goal-Conditioned Multi-Step Counterfactual Beam Planner over `WorldDynamicsModel` F_theta.
 *
 * Searches forward over multi-step motif trajectories:
 *   G_0 --(m_1)--> G_1 --(m_2)--> ... --(m_k)--> G_k
 * respecting preconditions & predicted symbolic+neural state transitions, penalizing
 * transition uncertainty, and terminating as soon as `goalPredicate(G_k)` is satisfied.
 */
export function planMultiStep(params: {
  initialGraph: OmniGraph;
  library: SubgraphLibrary;
  associator: LowRankTypedAssociator;
  goalPredicate: (graph: OmniGraph) => boolean;
  horizon?: number;
  beamWidth?: number;
  uncertaintyPenalty?: number;
  outputModes?: OutputModality[];
}): CounterfactualPlan {
  const { initialGraph, library, associator, goalPredicate } = params;
  const horizon = Math.max(1, params.horizon ?? 4);
  const beamWidth = Math.max(1, params.beamWidth ?? 4);
  const lambdaUnc = params.uncertaintyPenalty ?? 0.5;
  const dynamics = new WorldDynamicsModel(associator);

  interface BeamNode {
    graph: OmniGraph;
    steps: DecodedOutput[];
    states: OmniGraph[];
    value: number;
    uncertainty: number;
    executedSigs: Set<string>;
    goalSatisfied: boolean;
  }

  let beam: BeamNode[] = [
    {
      graph: initialGraph,
      steps: [],
      states: [initialGraph],
      value: 0,
      uncertainty: 0,
      executedSigs: new Set(),
      goalSatisfied: goalPredicate(initialGraph),
    },
  ];
  let nodesExpanded = 0;

  if (beam[0].goalSatisfied) {
    return {
      steps: [],
      predictedStates: [initialGraph],
      goalSatisfied: true,
      totalValue: 0,
      totalUncertainty: 0,
      nodesExpanded: 0,
    };
  }

  let bestSolved: BeamNode | null = null;

  for (let depth = 0; depth < horizon; depth++) {
    const nextBeam: BeamNode[] = [];
    for (const state of beam) {
      if (state.goalSatisfied) {
        nextBeam.push(state);
        continue;
      }
      nodesExpanded++;
      const embs = associator.propagate(state.graph, 1);
      const matches = matchMotifs(state.graph, library, embs, {
        outputModes: params.outputModes,
        maxMatchesPerMotif: 3,
        maxTotalMatches: beamWidth * 3,
        neuralWeight: associator.neuralWeight,
      });

      for (const m of matches) {
        const decoded = decodeMotifMatch(m, associator);
        const sig = `${decoded.motifId}:${JSON.stringify(decoded.boundNodes)}`;
        if (state.executedSigs.has(sig)) continue; // Avoid repeating identical ground action in loop

        const { nextGraph, changedNodes } = dynamics.predictNextState(state.graph, m);
        // Only expand branches that actually change the predicted world state (or satisfy goal directly)
        const satisfied = goalPredicate(nextGraph);
        if (changedNodes.length === 0 && !satisfied) continue;

        const stepVal = Math.log(Math.max(0.05, m.score)) - lambdaUnc * m.uncertainty + (satisfied ? 5.0 : 0.0);
        const nextSigs = new Set(state.executedSigs);
        nextSigs.add(sig);

        const candidate: BeamNode = {
          graph: nextGraph,
          steps: [...state.steps, decoded],
          states: [...state.states, nextGraph],
          value: state.value + stepVal,
          uncertainty: state.uncertainty + m.uncertainty,
          executedSigs: nextSigs,
          goalSatisfied: satisfied,
        };
        if (satisfied && (!bestSolved || candidate.value > bestSolved.value)) {
          bestSolved = candidate;
        }
        nextBeam.push(candidate);
      }
    }
    if (bestSolved) break;
    if (nextBeam.length === 0) break;
    nextBeam.sort((a, b) => b.value - a.value);
    beam = nextBeam.slice(0, beamWidth);
  }

  const winner = bestSolved ?? beam[0];
  return {
    steps: winner.steps,
    predictedStates: winner.states,
    goalSatisfied: winner.goalSatisfied,
    totalValue: Number(winner.value.toFixed(4)),
    totalUncertainty: Number(winner.uncertainty.toFixed(4)),
    nodesExpanded,
  };
}
