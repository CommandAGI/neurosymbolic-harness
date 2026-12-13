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

import { OmniGraph, cosineSimilarity, hashString, hashTextEmbedding, l2Normalize, type GraphNode } from "./graph.js";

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
  edgeFactors: Record<string, { u: number[]; v: number[] }>;
  provenance: NeuralProvenance;
}

function makeRng(seed: number): () => number {
  let s = (seed >>> 0) || 0x9e3779b9;
  return () => {
    s ^= s << 13;
    s ^= s >>> 17;
    s ^= s << 5;
    return ((s >>> 0) / 0xffffffff) * 2 - 1;
  };
}

function silu(x: number): number {
  return x / (1 + Math.exp(-Math.max(-20, Math.min(20, x))));
}

function layerNorm(v: Float32Array): Float32Array {
  const n = v.length;
  let mean = 0;
  for (let i = 0; i < n; i++) mean += v[i];
  mean /= n;
  let varSum = 0;
  for (let i = 0; i < n; i++) {
    const d = v[i] - mean;
    varSum += d * d;
  }
  const inv = 1 / Math.sqrt(varSum / n + 1e-5);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = (v[i] - mean) * inv;
  return out;
}

export function fitVectorDim(vec: Float32Array | undefined, dim: number, fallbackLabel?: string): Float32Array {
  if (!vec || vec.length === 0) {
    return fallbackLabel ? hashTextEmbedding(fallbackLabel, dim) : new Float32Array(dim);
  }
  if (vec.length === dim) return l2Normalize(new Float32Array(vec));
  const out = new Float32Array(dim);
  if (vec.length < dim) {
    out.set(vec);
  } else {
    for (let i = 0; i < vec.length; i++) {
      const bucket = i % dim;
      const sign = ((i * 2654435761) >>> 31) ? -1 : 1;
      out[bucket] += sign * vec[i];
    }
  }
  return l2Normalize(out);
}

/**
 * Multi-Probe Signed Random-Hyperplane LSH Index over compact r-dimensional projected vectors,
 * paired with an inverted lexical token index for named targets.
 * Guarantees sub-quadratic candidate retrieval when target graph size grows.
 */
export class LowRankAnnIndex {
  private readonly rank: number;
  private readonly numTables: number;
  private readonly bits: number;
  private readonly planes: Float32Array[]; // numTables * bits * rank
  private readonly tables: Array<Map<number, number[]>>;
  private readonly tokenIndex = new Map<string, number[]>();
  private readonly items: Array<{ node: GraphNode; raw: Float32Array; proj: Float32Array }> = [];

  constructor(rank: number, opts: { numTables?: number; bits?: number; seed?: number } = {}) {
    this.rank = rank;
    this.numTables = opts.numTables ?? 4;
    this.bits = opts.bits ?? 5;
    const rng = makeRng(opts.seed ?? 1337);
    this.planes = [];
    this.tables = [];
    for (let t = 0; t < this.numTables; t++) {
      const mat = new Float32Array(this.bits * rank);
      for (let i = 0; i < mat.length; i++) mat[i] = rng();
      this.planes.push(mat);
      this.tables.push(new Map());
    }
  }

  private hashProjected(tableIdx: number, proj: Float32Array): { code: number; weakestBit: number } {
    const mat = this.planes[tableIdx];
    let code = 0;
    let weakestBit = 0;
    let minAbs = Infinity;
    for (let b = 0; b < this.bits; b++) {
      let dot = 0;
      const row = b * this.rank;
      for (let r = 0; r < this.rank; r++) dot += mat[row + r] * proj[r];
      if (dot >= 0) code |= 1 << b;
      const a = Math.abs(dot);
      if (a < minAbs) {
        minAbs = a;
        weakestBit = b;
      }
    }
    return { code, weakestBit };
  }

  add(node: GraphNode, raw: Float32Array, proj: Float32Array): void {
    const idx = this.items.length;
    this.items.push({ node, raw, proj });
    for (let t = 0; t < this.numTables; t++) {
      const { code } = this.hashProjected(t, proj);
      let bucket = this.tables[t].get(code);
      if (!bucket) {
        bucket = [];
        this.tables[t].set(code, bucket);
      }
      bucket.push(idx);
    }
    const lbl = String(node.label ?? "").toLowerCase();
    if (lbl) {
      for (const w of lbl.split(/[^a-z0-9]+/).filter((x) => x.length > 1)) {
        let arr = this.tokenIndex.get(w);
        if (!arr) {
          arr = [];
          this.tokenIndex.set(w, arr);
        }
        arr.push(idx);
      }
    }
  }

  /** Retrieve deduplicated candidate target indices via multi-probe LSH + lexical inverted index. */
  queryCandidates(proj: Float32Array, label: string, maxCandidates = 48): Array<{ node: GraphNode; raw: Float32Array; proj: Float32Array }> {
    // For tiny target graphs (<= 48), evaluating all pre-projected r-dim targets is already faster than hashing.
    if (this.items.length <= maxCandidates) return this.items;

    const seen = new Set<number>();
    const out: Array<{ node: GraphNode; raw: Float32Array; proj: Float32Array }> = [];
    const pushIdx = (idx: number) => {
      if (seen.has(idx)) return;
      seen.add(idx);
      out.push(this.items[idx]);
    };

    // 1. Exact lexical token hits first (O(tokens))
    if (label) {
      for (const w of label.toLowerCase().split(/[^a-z0-9]+/).filter((x) => x.length > 1)) {
        for (const idx of this.tokenIndex.get(w) ?? []) {
          pushIdx(idx);
          if (out.length >= maxCandidates) return out;
        }
      }
    }

    // 2. Multi-probe LSH buckets (primary code + 1-bit flip along weakest margin)
    for (let t = 0; t < this.numTables; t++) {
      const { code, weakestBit } = this.hashProjected(t, proj);
      for (const probeCode of [code, code ^ (1 << weakestBit)]) {
        for (const idx of this.tables[t].get(probeCode) ?? []) {
          pushIdx(idx);
          if (out.length >= maxCandidates) return out;
        }
      }
    }

    return out;
  }
}

export class LowRankTypedAssociator {
  readonly dim: number;
  readonly rank: number;
  readonly hops: number;
  readonly assocThreshold: number;
  readonly topKAssoc: number;
  readonly neuralWeight: number;

  private assocP: Float32Array; // rank x dim
  private assocQ: Float32Array; // rank x dim
  private readoutDim = 8;
  private readoutW: Float32Array;
  private readonly edgeFactors = new Map<string, { u: Float32Array; v: Float32Array }>();
  private readonly seed: number;
  readonly provenance: NeuralProvenance = { assocUpdates: 0, readoutUpdates: 0, edgeFactorUpdates: 0 };

  constructor(cfg: NeuralConfig = {}) {
    this.dim = cfg.dim ?? 32;
    this.rank = Math.min(this.dim, cfg.rank ?? 8);
    this.hops = cfg.hops ?? 2;
    this.assocThreshold = cfg.assocThreshold ?? 0.35;
    this.topKAssoc = cfg.topKAssoc ?? 3;
    this.neuralWeight = cfg.neuralWeight ?? 1.0;
    this.seed = cfg.seed ?? 42;

    const rng = makeRng(this.seed);
    const scale = 1 / Math.sqrt(this.dim);
    this.assocP = new Float32Array(this.rank * this.dim);
    this.assocQ = new Float32Array(this.rank * this.dim);
    for (let r = 0; r < this.rank; r++) {
      for (let d = 0; d < this.dim; d++) {
        const eye = d % this.rank === r ? 0.5 : 0;
        this.assocP[r * this.dim + d] = eye + rng() * scale * 0.25;
        this.assocQ[r * this.dim + d] = eye + rng() * scale * 0.25;
      }
    }
    this.readoutW = new Float32Array(this.readoutDim * this.dim);
    for (let i = 0; i < this.readoutW.length; i++) this.readoutW[i] = rng() * scale;
  }

  private factorForEdgeType(edgeType: string): { u: Float32Array; v: Float32Array } {
    let f = this.edgeFactors.get(edgeType);
    if (f) return f;
    const rng = makeRng(hashString(edgeType, this.seed));
    const scale = 1 / Math.sqrt(this.dim * this.rank);
    const u = new Float32Array(this.dim * this.rank);
    const v = new Float32Array(this.rank * this.dim);
    for (let i = 0; i < u.length; i++) u[i] = rng() * scale;
    for (let i = 0; i < v.length; i++) v[i] = rng() * scale;
    f = { u, v };
    this.edgeFactors.set(edgeType, f);
    return f;
  }

  /** Project a single vector through P or Q into normalized r-dim subspace: O(d * r). */
  private projectRank(mat: Float32Array, vec: Float32Array): Float32Array {
    const dim = this.dim;
    const rank = this.rank;
    const out = new Float32Array(rank);
    for (let r = 0; r < rank; r++) {
      let acc = 0;
      const row = r * dim;
      for (let d = 0; d < dim; d++) acc += mat[row + d] * (vec[d] ?? 0);
      out[r] = acc;
    }
    return l2Normalize(out);
  }

  /**
   * Sparse low-rank typed message passing with cached per-(edgeType, srcNode) low-rank
   * source projections and exact FLOP counting.
   * Complexity: O(hops * (|V|*types + |E|) * d * r) -> ~2x fewer FLOPs on typed sparse graphs.
   * Supports optional `onlyEdgeTypes` for incremental refinement over newly added edges.
   */
  propagateWithStats(
    graph: OmniGraph,
    customHops?: number,
    opts: { initialEmbeddings?: Map<string, Float32Array>; onlyEdgeTypes?: Set<string> } = {},
  ): { embeddings: Map<string, Float32Array>; flops: number } {
    const dim = this.dim;
    const rank = this.rank;
    const hops = this.neuralWeight === 0 ? 0 : (customHops ?? this.hops);

    let current = new Map<string, Float32Array>();
    for (const node of graph.nodes()) {
      current.set(node.id, opts.initialEmbeddings?.get(node.id) ?? fitVectorDim(node.vec, dim, node.label ?? node.type));
    }
    if (hops <= 0) return { embeddings: current, flops: 0 };

    let flops = 0;
    const onlyTypes = opts.onlyEdgeTypes;
    for (let step = 0; step < hops; step++) {
      const next = new Map<string, Float32Array>();
      // Cache V_t @ h[src] per (edgeType, srcId) so multi-neighbor sources are projected ONCE
      const srcProjCache = new Map<string, Float32Array>();
      for (const node of graph.nodes()) {
        const selfVec = current.get(node.id)!;
        const incoming = onlyTypes
          ? graph.inEdges(node.id).filter((e) => onlyTypes.has(e.type))
          : graph.inEdges(node.id);
        if (incoming.length === 0) {
          next.set(node.id, selfVec);
          continue;
        }
        // Aggregate in r-dim per edge type, then lift U_t @ agg_r ONCE per edge type!
        const aggByType = new Map<string, Float32Array>();
        let weightSum = 0;
        for (const e of incoming) {
          const srcVec = current.get(e.src);
          if (!srcVec) continue;
          const { v } = this.factorForEdgeType(e.type);
          const cacheKey = `${e.type}\0${e.src}`;
          let tmpR = srcProjCache.get(cacheKey);
          if (!tmpR) {
            tmpR = new Float32Array(rank);
            for (let r = 0; r < rank; r++) {
              let acc = 0;
              const row = r * dim;
              for (let d = 0; d < dim; d++) acc += v[row + d] * srcVec[d];
              tmpR[r] = acc;
            }
            srcProjCache.set(cacheKey, tmpR);
            flops += 2 * dim * rank;
          }
          const w = e.weight;
          weightSum += Math.abs(w);
          let typeAcc = aggByType.get(e.type);
          if (!typeAcc) {
            typeAcc = new Float32Array(rank);
            aggByType.set(e.type, typeAcc);
          }
          for (let r = 0; r < rank; r++) typeAcc[r] += w * tmpR[r];
          flops += 2 * rank;
        }
        const agg = new Float32Array(dim);
        for (const [etype, typeAcc] of aggByType.entries()) {
          const { u } = this.factorForEdgeType(etype);
          for (let d = 0; d < dim; d++) {
            let acc = 0;
            const row = d * rank;
            for (let r = 0; r < rank; r++) acc += u[row + r] * typeAcc[r];
            agg[d] += acc;
          }
          flops += 2 * dim * rank;
        }
        const invW = weightSum > 1e-6 ? 1 / weightSum : 1;
        const combined = new Float32Array(dim);
        for (let d = 0; d < dim; d++) combined[d] = selfVec[d] + 0.35 * silu(agg[d] * invW);
        next.set(node.id, l2Normalize(layerNorm(combined)));
      }
      current = next;
    }
    return { embeddings: current, flops };
  }

  propagate(graph: OmniGraph, customHops?: number): Map<string, Float32Array> {
    return this.propagateWithStats(graph, customHops).embeddings;
  }

  scorePairVectors(a: Float32Array, b: Float32Array): number {
    if (this.neuralWeight === 0) return 0;
    const pa = this.projectRank(this.assocP, a);
    const qb = this.projectRank(this.assocQ, b);
    let bCos = 0;
    for (let r = 0; r < this.rank; r++) bCos += pa[r] * qb[r];
    const rawCos = cosineSimilarity(a, b);
    return this.neuralWeight * (0.55 * rawCos + 0.45 * bCos);
  }

  /**
   * Sub-quadratic cross-modal association discovery:
   *  1. Pre-projects all target embeddings via Q ONCE: O(|V_t| * d * r)
   *  2. Indexes targets in `LowRankAnnIndex` (multi-probe LSH + lexical inverted index)
   *  3. Pre-projects each source via P ONCE: O(|V_s| * d * r)
   *  4. Scores ONLY retrieved ANN candidates in r-dim space: O(|V_s| * C_bucket * (r + d))
   */
  async discoverAssociations(
    graph: OmniGraph,
    embeddings: Map<string, Float32Array>,
    opts: { threshold?: number; topK?: number; maxCandidates?: number; backend?: NeuralBackend } = {},
  ): Promise<{ added: number; projectionFlops: number; associationFlops: number; candidatesEvaluated: number; exhaustivePairs: number }> {
    const threshold = opts.threshold ?? this.assocThreshold;
    const topK = opts.topK ?? this.topKAssoc;
    const maxCandidates = opts.maxCandidates ?? 48;
    const nodes = graph.nodes();
    if (nodes.length < 2) {
      return { added: 0, projectionFlops: 0, associationFlops: 0, candidatesEvaluated: 0, exhaustivePairs: 0 };
    }

    const sourceMods = new Set(["parse_tree", "tokens", "custom", "dialogue"]);
    const targetMods = new Set(["ux", "saccade", "image", "video", "world", "skill", "motor"]);
    const skipTypes = new Set(["parse_s", "parse_vp", "parse_pp", "parse_det", "parse_p"]);

    const sources = nodes.filter((n) => sourceMods.has(n.modality) && !skipTypes.has(n.type));
    const targets = nodes.filter((n) => targetMods.has(n.modality));
    const exhaustivePairs = sources.length * targets.length;
    if (sources.length === 0 || targets.length === 0) {
      return { added: 0, projectionFlops: 0, associationFlops: 0, candidatesEvaluated: 0, exhaustivePairs: 0 };
    }

    let projectionFlops = 0;
    let associationFlops = 0;
    let candidatesEvaluated = 0;

    // 1. Pre-project every target ONCE and build LSH + lexical ANN index
    const ann = new LowRankAnnIndex(this.rank, { seed: this.seed + 7 });
    for (const dst of targets) {
      const dstVec = embeddings.get(dst.id) ?? fitVectorDim(dst.vec, this.dim, dst.label);
      const qProj = this.neuralWeight > 0 ? this.projectRank(this.assocQ, dstVec) : new Float32Array(this.rank);
      if (this.neuralWeight > 0) projectionFlops += 2 * this.dim * this.rank;
      ann.add(dst, dstVec, qProj);
    }

    let added = 0;
    for (const src of sources) {
      const srcVec = embeddings.get(src.id) ?? fitVectorDim(src.vec, this.dim, src.label);
      const pProj = this.neuralWeight > 0 ? this.projectRank(this.assocP, srcVec) : new Float32Array(this.rank);
      if (this.neuralWeight > 0) projectionFlops += 2 * this.dim * this.rank;
      const srcLabel = String(src.label ?? "").toLowerCase().trim();

      const cands = ann.queryCandidates(pProj, srcLabel, maxCandidates);
      const scored: Array<{ dst: GraphNode; score: number }> = [];

      for (const cand of cands) {
        if (src.id === cand.node.id) continue;
        candidatesEvaluated++;

        let score = 0;
        if (this.neuralWeight > 0) {
          let bCos = 0;
          for (let r = 0; r < this.rank; r++) bCos += pProj[r] * cand.proj[r];
          const rawCos = cosineSimilarity(srcVec, cand.raw);
          associationFlops += 2 * (this.rank + this.dim);
          score = this.neuralWeight * (0.55 * rawCos + 0.45 * bCos);
        }

        if (opts.backend?.scorePair) {
          const ext = await opts.backend.scorePair(src, cand.node);
          if (typeof ext === "number" && Number.isFinite(ext)) {
            score = 0.35 * score + 0.65 * ext;
          }
        }

        // Exact/token symbolic lexical alignment (works even in pure-symbolic neuralWeight=0 mode!)
        const dstLabel = String(cand.node.label ?? "").toLowerCase().trim();
        if (srcLabel && dstLabel) {
          if (srcLabel === dstLabel) {
            score = Math.max(score, 0.96);
          } else if (dstLabel.includes(srcLabel) || srcLabel.includes(dstLabel)) {
            score = Math.min(1, Math.max(score + 0.32, this.neuralWeight === 0 ? 0.65 : 0));
          } else {
            const sWords = srcLabel.split(/[\s_-]+/).filter((w) => w.length > 1);
            const dWords = new Set(dstLabel.split(/[\s_-]+/).filter((w) => w.length > 1));
            const overlap = sWords.filter((w) => dWords.has(w)).length;
            if (overlap > 0 && sWords.length > 0) {
              const frac = overlap / sWords.length;
              score = Math.min(1, Math.max(score + 0.25 * frac, this.neuralWeight === 0 ? 0.45 * frac : 0));
            }
          }
        }

        if (score >= threshold) {
          scored.push({ dst: cand.node, score });
        }
      }

      scored.sort((a, b) => b.score - a.score);
      for (const { dst, score } of scored.slice(0, topK)) {
        graph.addEdge({
          src: src.id,
          dst: dst.id,
          type: "neural_assoc",
          weight: Number(score.toFixed(4)),
          attrs: { subsymbolic: this.neuralWeight > 0, score: Number(score.toFixed(4)) },
        });
        added++;
      }
    }

    return { added, projectionFlops, associationFlops, candidatesEvaluated, exhaustivePairs };
  }

  projectOutputTensor(pooled: Float32Array, outDim = this.readoutDim): { values: Float32Array; flops: number } {
    const dim = this.dim;
    const out = new Float32Array(outDim);
    for (let o = 0; o < outDim; o++) {
      let acc = 0;
      const row = (o % this.readoutDim) * dim;
      for (let d = 0; d < dim; d++) acc += this.readoutW[row + d] * (pooled[d] ?? 0);
      out[o] = Math.tanh(acc);
    }
    return { values: out, flops: 2 * outDim * dim };
  }

  /** Online reward-weighted low-rank update on `(assocP, assocQ)` with explicit provenance tracking. */
  updateAssociationPair(a: Float32Array, b: Float32Array, reward: number, lr = 0.05): void {
    if (this.neuralWeight === 0) return;
    const dim = this.dim;
    const rank = this.rank;
    const step = lr * Math.max(-1, Math.min(1, reward));
    if (Math.abs(step) < 1e-6) return;

    const pa = new Float32Array(rank);
    const qb = new Float32Array(rank);
    for (let r = 0; r < rank; r++) {
      const row = r * dim;
      let sa = 0;
      let sb = 0;
      for (let d = 0; d < dim; d++) {
        sa += this.assocP[row + d] * (a[d] ?? 0);
        sb += this.assocQ[row + d] * (b[d] ?? 0);
      }
      pa[r] = sa;
      qb[r] = sb;
    }

    for (let r = 0; r < rank; r++) {
      const row = r * dim;
      for (let d = 0; d < dim; d++) {
        this.assocP[row + d] += step * qb[r] * (a[d] ?? 0);
        this.assocQ[row + d] += step * pa[r] * (b[d] ?? 0);
      }
    }
    this.provenance.assocUpdates += 1;
  }

  /** Online supervised gradient step on the continuous readout head `readoutW`. */
  updateReadout(pooled: Float32Array, target: readonly number[], lr = 0.05): number {
    if (this.neuralWeight === 0) return 0;
    const dim = this.dim;
    const outDim = Math.min(this.readoutDim, target.length);
    const { values } = this.projectOutputTensor(pooled, outDim);
    let mse = 0;
    for (let o = 0; o < outDim; o++) {
      const err = target[o] - values[o];
      mse += err * err;
      const dTanh = 1 - values[o] * values[o];
      const grad = lr * err * dTanh;
      const row = o * dim;
      for (let d = 0; d < dim; d++) {
        this.readoutW[row + d] += grad * (pooled[d] ?? 0);
      }
    }
    this.provenance.readoutUpdates += 1;
    return outDim > 0 ? mse / outDim : 0;
  }

  toJSON(): SerializedAssociator {
    const edgeFactors: Record<string, { u: number[]; v: number[] }> = {};
    for (const [k, f] of this.edgeFactors) {
      edgeFactors[k] = { u: Array.from(f.u), v: Array.from(f.v) };
    }
    return {
      version: 2,
      dim: this.dim,
      rank: this.rank,
      hops: this.hops,
      assocThreshold: this.assocThreshold,
      topKAssoc: this.topKAssoc,
      neuralWeight: this.neuralWeight,
      assocP: Array.from(this.assocP),
      assocQ: Array.from(this.assocQ),
      readoutW: Array.from(this.readoutW),
      readoutDim: this.readoutDim,
      edgeFactors,
      provenance: { ...this.provenance },
    };
  }

  static fromJSON(raw: SerializedAssociator | Record<string, any>): LowRankTypedAssociator {
    const a = new LowRankTypedAssociator({
      dim: raw.dim,
      rank: raw.rank,
      hops: raw.hops,
      assocThreshold: raw.assocThreshold,
      topKAssoc: raw.topKAssoc,
      neuralWeight: raw.neuralWeight ?? 1.0,
    });
    a.assocP = Float32Array.from(raw.assocP);
    a.assocQ = Float32Array.from(raw.assocQ);
    a.readoutDim = raw.readoutDim;
    a.readoutW = Float32Array.from(raw.readoutW);
    for (const [k, f] of Object.entries(raw.edgeFactors ?? {})) {
      const ff = f as { u: number[]; v: number[] };
      a.edgeFactors.set(k, { u: Float32Array.from(ff.u), v: Float32Array.from(ff.v) });
    }
    if (raw.provenance) {
      a.provenance.assocUpdates = Number(raw.provenance.assocUpdates ?? 0);
      a.provenance.readoutUpdates = Number(raw.provenance.readoutUpdates ?? 0);
      a.provenance.edgeFactorUpdates = Number(raw.provenance.edgeFactorUpdates ?? 0);
    }
    return a;
  }
}
