/**
 * Low-Rank Neural Subsymbolic Associator.
 *
 * Models subsymbolic relationships & cross-modal associations over any `OmniGraph`
 * with O(|E| * d * r) complexity instead of O(|V|^2 * d) dense attention:
 *
 *   - Per-edge-type factorized projections:  W_r = U_r @ V_r   (rank r << dim d)
 *   - Sparse typed message passing with residual LayerNorm + SiLU
 *   - Cross-modal bilinear association discovery (links e.g. parsed noun phrase <->
 *     saccade image embedding <-> UX control <-> image tensor patch via `neural_assoc` edges)
 *   - Learnable continuous readout head for motor/control/tensor outputs
 *   - Online reward-weighted contrastive updates so subsymbolic associations improve with experience
 *   - Optional external `NeuralBackend` hook (CLIP, DINO, LLM/VLM embeddings or escalation)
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
  /** Seed for deterministic initialization (default 42). */
  seed?: number;
}

/** Optional external neural model bridge (researchers can plug in PyTorch/CLIP/VLM/etc.). */
export interface NeuralBackend {
  embedNode?(node: GraphNode): Promise<Float32Array | number[] | null> | Float32Array | number[] | null;
  scorePair?(a: GraphNode, b: GraphNode): Promise<number | null> | number | null;
}

export interface SerializedAssociator {
  version: 1;
  dim: number;
  rank: number;
  hops: number;
  assocThreshold: number;
  topKAssoc: number;
  assocP: number[];
  assocQ: number[];
  readoutW: number[];
  readoutDim: number;
  edgeFactors: Record<string, { u: number[]; v: number[] }>;
}

/** Deterministic xorshift32 PRNG for reproducible low-rank weight initialization. */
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

/** Project or pad an arbitrary-dim node vector into fixed model dimension `dim`. */
export function fitVectorDim(vec: Float32Array | undefined, dim: number, fallbackLabel?: string): Float32Array {
  if (!vec || vec.length === 0) {
    return fallbackLabel ? hashTextEmbedding(fallbackLabel, dim) : new Float32Array(dim);
  }
  if (vec.length === dim) return l2Normalize(new Float32Array(vec));
  const out = new Float32Array(dim);
  if (vec.length < dim) {
    out.set(vec);
  } else {
    // Deterministic signed random-projection folding (preserves inner products by Johnson-Lindenstrauss)
    for (let i = 0; i < vec.length; i++) {
      const bucket = i % dim;
      const sign = ((i * 2654435761) >>> 31) ? -1 : 1;
      out[bucket] += sign * vec[i];
    }
  }
  return l2Normalize(out);
}

export class LowRankTypedAssociator {
  readonly dim: number;
  readonly rank: number;
  readonly hops: number;
  readonly assocThreshold: number;
  readonly topKAssoc: number;

  /** Cross-modal bilinear association low-rank factors: score(a, b) = (P a) . (Q b) + cos(a, b). */
  private assocP: Float32Array; // rank x dim
  private assocQ: Float32Array; // rank x dim
  /** Continuous output readout head: readoutDim x dim. */
  private readoutDim = 8;
  private readoutW: Float32Array;
  /** Per-edge-type factorized message-passing weights: U (dim x rank), V (rank x dim). */
  private readonly edgeFactors = new Map<string, { u: Float32Array; v: Float32Array }>();
  private readonly seed: number;

  constructor(cfg: NeuralConfig = {}) {
    this.dim = cfg.dim ?? 32;
    this.rank = Math.min(this.dim, cfg.rank ?? 8);
    this.hops = cfg.hops ?? 2;
    this.assocThreshold = cfg.assocThreshold ?? 0.35;
    this.topKAssoc = cfg.topKAssoc ?? 3;
    this.seed = cfg.seed ?? 42;

    const rng = makeRng(this.seed);
    const scale = 1 / Math.sqrt(this.dim);
    this.assocP = new Float32Array(this.rank * this.dim);
    this.assocQ = new Float32Array(this.rank * this.dim);
    for (let r = 0; r < this.rank; r++) {
      for (let d = 0; d < this.dim; d++) {
        // Initialize near identity projection on leading subspace + small orthogonal noise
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

  /**
   * Sparse low-rank typed message passing:
   *   h_v^(t+1) = LayerNorm(h_v^(t) + 0.35 * SiLU(mean_{(u,v,r)} U_r (V_r h_u^(t))))
   * Runs in O(hops * |E| * dim * rank) time.
   */
  propagate(graph: OmniGraph, customHops?: number): Map<string, Float32Array> {
    const dim = this.dim;
    const rank = this.rank;
    const hops = customHops ?? this.hops;

    let current = new Map<string, Float32Array>();
    for (const node of graph.nodes()) {
      current.set(node.id, fitVectorDim(node.vec, dim, node.label ?? node.type));
    }

    const tmpR = new Float32Array(rank);
    for (let step = 0; step < hops; step++) {
      const next = new Map<string, Float32Array>();
      for (const node of graph.nodes()) {
        const selfVec = current.get(node.id)!;
        const incoming = graph.inEdges(node.id);
        if (incoming.length === 0) {
          next.set(node.id, selfVec);
          continue;
        }
        const agg = new Float32Array(dim);
        let weightSum = 0;
        for (const e of incoming) {
          const srcVec = current.get(e.src);
          if (!srcVec) continue;
          const { u, v } = this.factorForEdgeType(e.type);
          // z = V_r @ srcVec   (rank)
          for (let r = 0; r < rank; r++) {
            let acc = 0;
            const row = r * dim;
            for (let d = 0; d < dim; d++) acc += v[row + d] * srcVec[d];
            tmpR[r] = acc;
          }
          // agg += w * (U_r @ z)   (dim)
          const w = e.weight;
          weightSum += Math.abs(w);
          for (let d = 0; d < dim; d++) {
            let acc = 0;
            const row = d * rank;
            for (let r = 0; r < rank; r++) acc += u[row + r] * tmpR[r];
            agg[d] += w * acc;
          }
        }
        const invW = weightSum > 1e-6 ? 1 / weightSum : 1;
        const combined = new Float32Array(dim);
        for (let d = 0; d < dim; d++) {
          combined[d] = selfVec[d] + 0.35 * silu(agg[d] * invW);
        }
        next.set(node.id, l2Normalize(layerNorm(combined)));
      }
      current = next;
    }
    return current;
  }

  /** Low-rank bilinear + cosine neural affinity between two node embeddings in [-1, 1]. */
  scorePairVectors(a: Float32Array, b: Float32Array): number {
    const dim = this.dim;
    const rank = this.rank;
    let bilinear = 0;
    let normPa = 0;
    let normQb = 0;
    for (let r = 0; r < rank; r++) {
      let pa = 0;
      let qb = 0;
      const row = r * dim;
      for (let d = 0; d < dim; d++) {
        pa += this.assocP[row + d] * (a[d] ?? 0);
        qb += this.assocQ[row + d] * (b[d] ?? 0);
      }
      bilinear += pa * qb;
      normPa += pa * pa;
      normQb += qb * qb;
    }
    const bCos = Math.sqrt(normPa) * Math.sqrt(normQb) > 1e-8 ? bilinear / (Math.sqrt(normPa) * Math.sqrt(normQb)) : 0;
    const rawCos = cosineSimilarity(a, b);
    return 0.55 * rawCos + 0.45 * bCos;
  }

  /**
   * Subsymbolic cross-modal association discovery.
   * Links semantically/subsymbolically aligned nodes across modalities (e.g. a parsed
   * sentence NP/V <-> UX button, parse NP <-> saccade fixation, query <-> image patch,
   * parse NP <-> world tool) with typed `neural_assoc` edges.
   */
  async discoverAssociations(
    graph: OmniGraph,
    embeddings: Map<string, Float32Array>,
    opts: { threshold?: number; topK?: number; backend?: NeuralBackend } = {},
  ): Promise<number> {
    const threshold = opts.threshold ?? this.assocThreshold;
    const topK = opts.topK ?? this.topKAssoc;
    const nodes = graph.nodes();
    if (nodes.length < 2) return 0;

    // Only cross-modal source anchors (language, parse_tree, query) -> perceptual/world targets (ux, saccade, image, world)
    const sourceMods = new Set(["parse_tree", "tokens", "custom"]);
    const targetMods = new Set(["ux", "saccade", "image", "world", "skill", "motor"]);

    const sources = nodes.filter(
      (n) =>
        sourceMods.has(n.modality) &&
        !["parse_s", "parse_vp", "parse_pp", "parse_det", "parse_p"].includes(n.type),
    );
    const targets = nodes.filter((n) => targetMods.has(n.modality));
    if (sources.length === 0 || targets.length === 0) return 0;

    let added = 0;
    for (const src of sources) {
      const srcVec = embeddings.get(src.id) ?? fitVectorDim(src.vec, this.dim, src.label);
      const srcLabel = String(src.label ?? "").toLowerCase().trim();
      const scored: Array<{ dst: GraphNode; score: number }> = [];

      for (const dst of targets) {
        if (src.id === dst.id) continue;
        const dstVec = embeddings.get(dst.id) ?? fitVectorDim(dst.vec, this.dim, dst.label);
        let score = this.scorePairVectors(srcVec, dstVec);

        // Optional external neural scorer
        if (opts.backend?.scorePair) {
          const ext = await opts.backend.scorePair(src, dst);
          if (typeof ext === "number" && Number.isFinite(ext)) {
            score = 0.35 * score + 0.65 * ext;
          }
        }

        // Subsymbolic lexical-overlap tie-breaker for named symbolic/UX/world nodes
        const dstLabel = String(dst.label ?? "").toLowerCase().trim();
        if (srcLabel && dstLabel) {
          if (srcLabel === dstLabel) score = Math.max(score, 0.96);
          else if (dstLabel.includes(srcLabel) || srcLabel.includes(dstLabel)) {
            score = Math.min(1, score + 0.32);
          } else {
            const sWords = srcLabel.split(/[\s_-]+/).filter((w) => w.length > 1);
            const dWords = new Set(dstLabel.split(/[\s_-]+/).filter((w) => w.length > 1));
            const overlap = sWords.filter((w) => dWords.has(w)).length;
            if (overlap > 0 && sWords.length > 0) {
              score = Math.min(1, score + 0.25 * (overlap / sWords.length));
            }
          }
        }

        if (score >= threshold) {
          scored.push({ dst, score });
        }
      }

      scored.sort((a, b) => b.score - a.score);
      for (const { dst, score } of scored.slice(0, topK)) {
        graph.addEdge({
          src: src.id,
          dst: dst.id,
          type: "neural_assoc",
          weight: Number(score.toFixed(4)),
          attrs: { subsymbolic: true, score: Number(score.toFixed(4)) },
        });
        added++;
      }
    }
    return added;
  }

  /** Continuous neural readout head: maps pooled subgraph vector -> continuous control tensor. */
  projectOutputTensor(pooled: Float32Array, outDim = this.readoutDim): Float32Array {
    const dim = this.dim;
    const out = new Float32Array(outDim);
    for (let o = 0; o < outDim; o++) {
      let acc = 0;
      const row = (o % this.readoutDim) * dim;
      for (let d = 0; d < dim; d++) acc += this.readoutW[row + d] * (pooled[d] ?? 0);
      out[o] = Math.tanh(acc);
    }
    return out;
  }

  /**
   * Online reward-weighted low-rank update on `(assocP, assocQ)`.
   * Pulls positive `(a, b)` embeddings closer in the low-rank subspace when `reward > 0`,
   * and pushes them apart when `reward < 0`.
   */
  updateAssociationPair(a: Float32Array, b: Float32Array, reward: number, lr = 0.05): void {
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

    // Gradient of (P a) . (Q b) w.r.t P is qb (x) a, and w.r.t Q is pa (x) b
    for (let r = 0; r < rank; r++) {
      const row = r * dim;
      for (let d = 0; d < dim; d++) {
        this.assocP[row + d] += step * qb[r] * (a[d] ?? 0);
        this.assocQ[row + d] += step * pa[r] * (b[d] ?? 0);
      }
    }
  }

  toJSON(): SerializedAssociator {
    const edgeFactors: Record<string, { u: number[]; v: number[] }> = {};
    for (const [k, f] of this.edgeFactors) {
      edgeFactors[k] = { u: Array.from(f.u), v: Array.from(f.v) };
    }
    return {
      version: 1,
      dim: this.dim,
      rank: this.rank,
      hops: this.hops,
      assocThreshold: this.assocThreshold,
      topKAssoc: this.topKAssoc,
      assocP: Array.from(this.assocP),
      assocQ: Array.from(this.assocQ),
      readoutW: Array.from(this.readoutW),
      readoutDim: this.readoutDim,
      edgeFactors,
    };
  }

  static fromJSON(raw: SerializedAssociator): LowRankTypedAssociator {
    const a = new LowRankTypedAssociator({
      dim: raw.dim,
      rank: raw.rank,
      hops: raw.hops,
      assocThreshold: raw.assocThreshold,
      topKAssoc: raw.topKAssoc,
    });
    a.assocP = Float32Array.from(raw.assocP);
    a.assocQ = Float32Array.from(raw.assocQ);
    a.readoutDim = raw.readoutDim;
    a.readoutW = Float32Array.from(raw.readoutW);
    for (const [k, f] of Object.entries(raw.edgeFactors ?? {})) {
      a.edgeFactors.set(k, { u: Float32Array.from(f.u), v: Float32Array.from(f.v) });
    }
    return a;
  }
}
