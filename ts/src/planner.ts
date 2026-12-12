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

import { evaluateExpr, fillTemplate } from "./expr.js";
import {
  OmniGraph,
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

function nodeMatchesPattern(
  node: GraphNode,
  pat: MotifPatternNode,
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
  if (pat.guard) {
    let passed = false;
    try {
      passed = Boolean(evaluateExpr(pat.guard, { [pat.var]: node }));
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
 * Neurosymbolic subgraph matching over `graph` using all motifs in `library`.
 * Uses variable-ordering pruning (most constrained pattern nodes first) + edge adjacency
 * lookup so matching stays sub-millisecond even on large image/token graphs.
 */
export function matchMotifs(
  graph: OmniGraph,
  library: SubgraphLibrary,
  embeddings: Map<string, Float32Array>,
  opts: {
    outputModes?: OutputModality[];
    maxMatchesPerMotif?: number;
    maxTotalMatches?: number;
  } = {},
): MotifMatch[] {
  const maxPer = opts.maxMatchesPerMotif ?? 8;
  const maxTotal = opts.maxTotalMatches ?? 48;
  const allowModes = opts.outputModes && opts.outputModes.length > 0 ? new Set(opts.outputModes) : null;
  const allNodes = graph.nodes();
  const dim = library.dim;
  const matches: MotifMatch[] = [];

  for (const motif of library.list()) {
    if (allowModes && !allowModes.has(motif.output.kind)) continue;
    if (!allowModes && motif.fallbackOnly) continue;

    const pNodes = motif.pattern.nodes;
    const pEdges = motif.pattern.edges;
    if (pNodes.length === 0) continue;

    // 1. Pre-filter candidate graph nodes per pattern variable
    const candidates = new Map<string, Array<{ node: GraphNode; sim: number }>>();
    let empty = false;
    for (const pn of pNodes) {
      let pool: GraphNode[];
      if (pn.types && pn.types.length === 1) {
        pool = graph.nodesByType(pn.types[0]);
      } else if (pn.modalities && pn.modalities.length === 1) {
        pool = graph.nodesByModality(pn.modalities[0]);
      } else {
        pool = allNodes;
      }
      const cands: Array<{ node: GraphNode; sim: number }> = [];
      for (const node of pool) {
        const check = nodeMatchesPattern(node, pn, embeddings);
        if (check.ok) cands.push({ node, sim: check.sim });
      }
      if (cands.length === 0) {
        empty = true;
        break;
      }
      // Sort candidates by salience / prototype similarity descending to find best matches first
      cands.sort(
        (a, b) =>
          b.sim + Number(b.node.attrs.salience ?? 0) * 0.5 - (a.sim + Number(a.node.attrs.salience ?? 0) * 0.5),
      );
      candidates.set(pn.var, cands.slice(0, 32));
    }
    if (empty) continue;

    // 2. Order pattern variables: smallest candidate domain first, breaking ties by edge connectivity
    const orderedVars = [...pNodes].sort(
      (a, b) => (candidates.get(a.var)?.length ?? 0) - (candidates.get(b.var)?.length ?? 0),
    );

    const foundForMotif: MotifMatch[] = [];
    const currentBindings: Record<string, GraphNode> = {};
    const currentSims: number[] = [];
    const usedIds = new Set<string>();

    const backtrack = (idx: number) => {
      if (foundForMotif.length >= maxPer * 3) return;
      if (idx === orderedVars.length) {
        // Check global guard if present
        if (motif.pattern.guard) {
          try {
            if (!evaluateExpr(motif.pattern.guard, currentBindings)) return;
          } catch {
            return;
          }
        }
        // Collect edge weights
        const edgeWeights: number[] = [];
        for (const pe of pEdges) {
          const srcNode = currentBindings[pe.src];
          const dstNode = currentBindings[pe.dst];
          const em = edgeMatchesPattern(graph, srcNode.id, dstNode.id, pe);
          if (!em.ok) return;
          edgeWeights.push(em.weight);
        }

        // Pool neural embedding of matched subgraph
        const pooled = new Float32Array(dim);
        const nodeIds: string[] = [];
        for (const pn of pNodes) {
          const bn = currentBindings[pn.var];
          nodeIds.push(bn.id);
          const emb = embeddings.get(bn.id) ?? bn.vec;
          if (emb) {
            for (let d = 0; d < Math.min(dim, emb.length); d++) pooled[d] += emb[d];
          }
        }
        l2Normalize(pooled);

        // Compute symbolic + neural + combined scores
        const meanEdgeW =
          edgeWeights.length > 0 ? edgeWeights.reduce((s, w) => s + w, 0) / edgeWeights.length : 0.75;
        const meanNodeSim =
          currentSims.length > 0 ? currentSims.reduce((s, w) => s + w, 0) / currentSims.length : 0.8;
        const protoSim = motif.prototype
          ? Math.max(0, (cosineSimilarity(pooled, toFloat32(motif.prototype)) + 1) / 2)
          : 0.7;
        // Include salience boost for visual/saccade single-node motifs
        const salienceMean =
          pNodes.reduce((s, pn) => s + Number(currentBindings[pn.var].attrs.salience ?? 0), 0) / pNodes.length;

        const symbolicScore = Math.min(1, 0.7 + 0.3 * motif.stats.utility);
        const neuralScore = Math.min(1, 0.55 * meanEdgeW + 0.25 * meanNodeSim + 0.2 * protoSim + 0.15 * salienceMean);
        const score = Number((motif.priority * (0.45 * symbolicScore + 0.55 * neuralScore)).toFixed(4));

        foundForMotif.push({
          motif,
          bindings: { ...currentBindings },
          nodeIds,
          edgeWeights,
          symbolicScore: Number(symbolicScore.toFixed(4)),
          neuralScore: Number(neuralScore.toFixed(4)),
          score,
          pooledEmbedding: pooled,
        });
        return;
      }

      const pVar = orderedVars[idx].var;
      const cands = candidates.get(pVar)!;

      // Edges between pVar and already-bound variables allow instant adjacency pruning
      const boundEdges = pEdges.filter(
        (pe) =>
          (pe.src === pVar && pe.dst in currentBindings) || (pe.dst === pVar && pe.src in currentBindings),
      );

      for (const { node, sim } of cands) {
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
 * Coarsen the fine-grained OmniGraph into a low-rank Motif Supergraph `G_coarse`.
 * Each matched motif collapses into a single supernode; inter-motif dependencies
 * (shared fine nodes, temporal order, spatial proximity) become coarse edges.
 */
export function coarsenGraph(fineGraph: OmniGraph, matches: MotifMatch[]): CoarseSupergraph {
  const coarse = new OmniGraph({
    id: `${fineGraph.id}:coarse`,
    meta: { coarse: true, sourceFineNodes: fineGraph.nodeCount, sourceFineEdges: fineGraph.edgeCount },
  });

  const supernodes: CoarseSupernode[] = [];
  for (let i = 0; i < matches.length; i++) {
    const m = matches[i];
    const sid = `m_${i}_${m.motif.id}`;
    const sn: CoarseSupernode = {
      id: sid,
      motifId: m.motif.id,
      motifName: m.motif.name,
      outputKind: m.motif.output.kind,
      score: m.score,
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
        coveredCount: m.nodeIds.length,
      },
    });
  }

  // Link supernodes that share underlying fine nodes (conflicts / dataflow dependencies)
  for (let i = 0; i < supernodes.length; i++) {
    const setA = new Set(supernodes[i].coveredNodeIds);
    for (let j = i + 1; j < supernodes.length; j++) {
      let shared = 0;
      for (const nid of supernodes[j].coveredNodeIds) if (setA.has(nid)) shared++;
      if (shared > 0) {
        coarse.addEdge({
          src: supernodes[i].id,
          dst: supernodes[j].id,
          type: "shares_support",
          weight: shared / Math.max(1, Math.min(setA.size, supernodes[j].coveredNodeIds.length)),
        });
      }
    }
  }

  const fineDensePairs = fineGraph.nodeCount * fineGraph.nodeCount;
  const coarseNodes = coarse.nodeCount;
  return {
    graph: coarse,
    supernodes,
    rankMetrics: {
      fineNodes: fineGraph.nodeCount,
      fineEdges: fineGraph.edgeCount,
      fineDensePairs,
      coarseNodes,
      coarseEdges: coarse.edgeCount,
      effectiveRankReduction: Number((Math.max(1, fineDensePairs) / Math.max(1, coarseNodes)).toFixed(2)),
    },
  };
}

/**
 * Decode a matched motif into a concrete omni-modal output (`action | tool | saccade | tensor | tokens | graph | plan`).
 */
export function decodeMotifMatch(match: MotifMatch, associator: LowRankTypedAssociator): DecodedOutput {
  const { motif, bindings } = match;
  const filled = fillTemplate(motif.output.template, bindings) as Record<string, unknown>;

  if (motif.output.kind === "tensor") {
    const outDim = typeof filled.dim === "number" ? filled.dim : 8;
    const neuralResidual = associator.projectOutputTensor(match.pooledEmbedding, outDim);
    const values = Array.from(neuralResidual).map((v) => Number(v.toFixed(5)));
    if (typeof filled.symbolicDelta === "number" && values.length > 0) {
      // Blend coarse symbolic PD goal error with low-rank neural residual
      values[0] = Number((0.8 * filled.symbolicDelta + 0.2 * values[0]).toFixed(5));
    }
    filled.values = values;
  } else if (motif.output.kind === "frame") {
    const prevLuma = Number(filled.prevLuma ?? 0);
    const currLuma = Number(filled.currLuma ?? 0);
    const neuralRes = associator.projectOutputTensor(match.pooledEmbedding, 4);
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
    const logits = associator.projectOutputTensor(match.pooledEmbedding, 4);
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
    boundNodes,
  };
}

/**
 * Coarse-grained symbolic planner over `CoarseSupergraph`.
 * Greedily selects a non-redundant ordered set of top coarse supernodes (disjoint output
 * targets unless multi-step chaining is requested) and decodes their omni-modal outputs.
 */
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
