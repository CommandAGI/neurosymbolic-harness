/**
 * OmniGraph — Universal Typed Attributed Graph with Dense Subsymbolic Embeddings.
 *
 * Every input and output modality — a solid wall of image tensors, a foveated saccade
 * graph of image embeddings, a 1D string graph of token embeddings, a tree graph of
 * token embeddings from a formally parsed sentence, a GUI/UX accessibility graph, a
 * robotics kinematic tree, or a CommandAGI world/skill DAG — lifts into this one
 * sparse typed attributed graph representation:
 *
 *   G = (V, E, tau_V, tau_E, X_V, X_E)
 *
 * Sparse typed neighborhoods + motif coarsening collapse the search space's effective
 * rank from O(|V|^2) dense all-pairs interactions down to O(|E| + |M|).
 */

export type ModalityKind =
  | "image"
  | "video"
  | "saccade"
  | "tokens"
  | "dialogue"
  | "parse_tree"
  | "ux"
  | "world"
  | "skill"
  | "audio"
  | "motor"
  | "custom";

export interface SpatialCoords {
  x: number;
  y: number;
  w?: number;
  h?: number;
  z?: number;
  scale?: number;
}

export interface GraphNode {
  id: string;
  type: string;
  modality: ModalityKind;
  label?: string;
  attrs: Record<string, unknown>;
  /** Dense subsymbolic embedding vector (arbitrary dim, projected to model dim on demand). */
  vec?: Float32Array;
  spatial?: SpatialCoords;
  /** Optional timestamp / sequence step. */
  t?: number;
}

export interface GraphEdge {
  id: string;
  src: string;
  dst: string;
  type: string;
  weight: number;
  attrs: Record<string, unknown>;
  /** Optional edge feature tensor (e.g. relative saccade vector [dx, dy, dscale, dt]). */
  vec?: Float32Array;
}

export interface SerializedGraphNode {
  id: string;
  type: string;
  modality: ModalityKind;
  label?: string;
  attrs?: Record<string, unknown>;
  vec?: number[];
  spatial?: SpatialCoords;
  t?: number;
}

export interface SerializedGraphEdge {
  id?: string;
  src: string;
  dst: string;
  type: string;
  weight?: number;
  attrs?: Record<string, unknown>;
  vec?: number[];
}

export interface SerializedOmniGraph {
  version: 1;
  id?: string;
  meta?: Record<string, unknown>;
  nodes: SerializedGraphNode[];
  edges: SerializedGraphEdge[];
}

export interface EffectiveRankStats {
  nodeCount: number;
  edgeCount: number;
  /** Number of all-pairs interactions dense attention would compute: N * N. */
  densePairs: number;
  /** Sparsity ratio: |E| / max(1, N^2). */
  edgeDensity: number;
  /** Honest ratio of dense pairs to actual sparse edges: max(1, N^2) / max(1, |E|). */
  sparseEdgeReduction: number;
  /** True spectral effective rank (Roy & Vetterli 2007): exp(H(sigma / sum(sigma))) of node embedding matrix. */
  spectralEffectiveRank: number;
  /** Estimated in-memory byte footprint of node embeddings and graph structure. */
  estimatedMemoryBytes: number;
  avgDegree: number;
  modalities: ModalityKind[];
  nodeTypes: Record<string, number>;
  edgeTypes: Record<string, number>;
}

export interface GraphDelta {
  upsertNodes?: Array<{
    id: string;
    type?: string;
    modality?: ModalityKind;
    label?: string;
    attrs?: Record<string, unknown>;
    vec?: Float32Array | readonly number[];
    spatial?: SpatialCoords;
    t?: number;
  }>;
  removeNodeIds?: string[];
  addEdges?: Array<{
    id?: string;
    src: string;
    dst: string;
    type: string;
    weight?: number;
    attrs?: Record<string, unknown>;
    vec?: Float32Array | readonly number[];
  }>;
  removeEdges?: Array<{ src: string; dst: string; type?: string }>;
}

/**
 * Compute the true spectral effective rank (Roy & Vetterli, 2007) of a set of vectors:
 *   erank(X) = exp( -sum_i p_i ln(p_i) ),  where p_i = sigma_i / sum_j sigma_j
 * Uses cyclic Jacobi eigendecomposition on the compact d x d Gram matrix G = X^T X.
 * Runs in O(N d^2 + d^3) — sub-millisecond for d <= 64.
 */
export function computeSpectralEffectiveRank(vectors: readonly (Float32Array | undefined)[], maxDim = 32): number {
  const valid = vectors.filter((v): v is Float32Array => Boolean(v && v.length > 0));
  if (valid.length === 0) return 0;
  if (valid.length === 1) return 1;
  const d = Math.min(maxDim, valid[0].length);
  // Build symmetric d x d Gram matrix G = X^T X
  const G = new Float64Array(d * d);
  for (const v of valid) {
    const n = Math.min(d, v.length);
    for (let i = 0; i < n; i++) {
      const vi = v[i];
      if (vi === 0) continue;
      const row = i * d;
      for (let j = i; j < n; j++) {
        G[row + j] += vi * v[j];
      }
    }
  }
  for (let i = 0; i < d; i++) {
    for (let j = 0; j < i; j++) G[i * d + j] = G[j * d + i];
  }

  // Cyclic Jacobi rotations to diagonalize symmetric positive-semidefinite G
  const maxSweeps = 12;
  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let offNorm = 0;
    for (let p = 0; p < d - 1; p++) {
      for (let q = p + 1; q < d; q++) {
        const gpq = G[p * d + q];
        offNorm += gpq * gpq;
        if (Math.abs(gpq) < 1e-10) continue;
        const gpp = G[p * d + p];
        const gqq = G[q * d + q];
        const tau = (gqq - gpp) / (2 * gpq);
        const t = tau >= 0 ? 1 / (tau + Math.sqrt(1 + tau * tau)) : -1 / (-tau + Math.sqrt(1 + tau * tau));
        const c = 1 / Math.sqrt(1 + t * t);
        const s = t * c;
        G[p * d + p] = gpp - t * gpq;
        G[q * d + q] = gqq + t * gpq;
        G[p * d + q] = 0;
        G[q * d + p] = 0;
        for (let r = 0; r < d; r++) {
          if (r === p || r === q) continue;
          const grp = G[r * d + p];
          const grq = G[r * d + q];
          const nrp = c * grp - s * grq;
          const nrq = s * grp + c * grq;
          G[r * d + p] = nrp;
          G[p * d + r] = nrp;
          G[r * d + q] = nrq;
          G[q * d + r] = nrq;
        }
      }
    }
    if (offNorm < 1e-12) break;
  }

  // Singular values sigma_i = sqrt(max(0, lambda_i))
  const sigmas: number[] = [];
  let sumSigma = 0;
  for (let i = 0; i < d; i++) {
    const lam = G[i * d + i];
    if (lam > 1e-12) {
      const s = Math.sqrt(lam);
      sigmas.push(s);
      sumSigma += s;
    }
  }
  if (sumSigma <= 1e-12) return 0;
  let entropy = 0;
  for (const s of sigmas) {
    const p = s / sumSigma;
    if (p > 1e-12) entropy -= p * Math.log(p);
  }
  return Number(Math.exp(entropy).toFixed(4));
}

/** Convert any numeric array or typed array into a Float32Array copy. */
export function toFloat32(v: Float32Array | readonly number[] | undefined | null): Float32Array | undefined {
  if (!v) return undefined;
  if (v instanceof Float32Array) return new Float32Array(v);
  return Float32Array.from(v);
}

/** Deterministic FNV-1a hash used for reproducible feature hashing when external neural encoders are absent. */
export function hashString(s: string, seed = 2166136261): number {
  let h = seed >>> 0;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h >>> 0;
}

/**
 * Fast, deterministic character n-gram + word semantic hashing into a normalized Float32Array.
 * Gives zero-dependency subsymbolic lexical similarity (e.g. "Submit" ~ "submit_btn", "Save" ~ "Saving")
 * whenever an external neural embedding model is not supplied.
 */
export function hashTextEmbedding(text: string, dim = 32): Float32Array {
  const out = new Float32Array(dim);
  const clean = String(text ?? "")
    .toLowerCase()
    .replace(/[^a-z0-9\s_-]+/g, " ")
    .trim();
  if (!clean) return out;
  const words = clean.split(/[\s_-]+/).filter(Boolean);
  for (const w of words) {
    // Whole-word hash (high weight)
    const wh = hashString(`w:${w}`);
    out[wh % dim] += (wh & 1 ? 1 : -1) * 1.5;
    const wh2 = hashString(`w2:${w}`, 0x811c9dc5 ^ 0x5bd1e995);
    out[wh2 % dim] += (wh2 & 1 ? 1 : -1) * 1.0;
    // Character 3-grams for morphological & typo tolerance
    const padded = `^${w}$`;
    for (let i = 0; i <= padded.length - 3; i++) {
      const gram = padded.slice(i, i + 3);
      const gh = hashString(`g:${gram}`);
      out[gh % dim] += (gh & 1 ? 1 : -1) * 0.45;
    }
  }
  return l2Normalize(out);
}

export function l2Normalize(vec: Float32Array): Float32Array {
  let sumSq = 0;
  for (let i = 0; i < vec.length; i++) sumSq += vec[i] * vec[i];
  const norm = Math.sqrt(sumSq);
  if (norm > 1e-8) {
    for (let i = 0; i < vec.length; i++) vec[i] /= norm;
  }
  return vec;
}

export function cosineSimilarity(a: Float32Array | undefined, b: Float32Array | undefined): number {
  if (!a || !b || a.length === 0 || b.length === 0) return 0;
  const n = Math.min(a.length, b.length);
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < n; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  return denom > 1e-8 ? dot / denom : 0;
}

export class OmniGraph {
  readonly id: string;
  readonly meta: Record<string, unknown>;
  private readonly _nodes = new Map<string, GraphNode>();
  private readonly _edges = new Map<string, GraphEdge>();
  private readonly _out = new Map<string, GraphEdge[]>();
  private readonly _in = new Map<string, GraphEdge[]>();
  private readonly _byType = new Map<string, Set<string>>();
  private readonly _byModality = new Map<ModalityKind, Set<string>>();
  private _edgeSeq = 0;

  constructor(opts: { id?: string; meta?: Record<string, unknown> } = {}) {
    this.id = opts.id ?? "graph";
    this.meta = { ...(opts.meta ?? {}) };
  }

  get nodeCount(): number {
    return this._nodes.size;
  }

  get edgeCount(): number {
    return this._edges.size;
  }

  addNode(input: {
    id: string;
    type: string;
    modality?: ModalityKind;
    label?: string;
    attrs?: Record<string, unknown>;
    vec?: Float32Array | readonly number[];
    spatial?: SpatialCoords;
    t?: number;
  }): GraphNode {
    const node: GraphNode = {
      id: input.id,
      type: input.type,
      modality: input.modality ?? "custom",
      ...(input.label !== undefined ? { label: input.label } : {}),
      attrs: { ...(input.attrs ?? {}) },
      ...(input.vec ? { vec: toFloat32(input.vec) } : {}),
      ...(input.spatial ? { spatial: { ...input.spatial } } : {}),
      ...(input.t !== undefined ? { t: input.t } : {}),
    };
    const prev = this._nodes.get(node.id);
    if (prev) {
      this._byType.get(prev.type)?.delete(node.id);
      this._byModality.get(prev.modality)?.delete(node.id);
    }
    this._nodes.set(node.id, node);
    if (!this._out.has(node.id)) this._out.set(node.id, []);
    if (!this._in.has(node.id)) this._in.set(node.id, []);
    let tset = this._byType.get(node.type);
    if (!tset) {
      tset = new Set();
      this._byType.set(node.type, tset);
    }
    tset.add(node.id);
    let mset = this._byModality.get(node.modality);
    if (!mset) {
      mset = new Set();
      this._byModality.set(node.modality, mset);
    }
    mset.add(node.id);
    return node;
  }

  addEdge(input: {
    id?: string;
    src: string;
    dst: string;
    type: string;
    weight?: number;
    attrs?: Record<string, unknown>;
    vec?: Float32Array | readonly number[];
  }): GraphEdge {
    if (!this._nodes.has(input.src)) throw new Error(`OmniGraph.addEdge: missing src node "${input.src}"`);
    if (!this._nodes.has(input.dst)) throw new Error(`OmniGraph.addEdge: missing dst node "${input.dst}"`);
    const id = input.id ?? `e_${++this._edgeSeq}`;
    const edge: GraphEdge = {
      id,
      src: input.src,
      dst: input.dst,
      type: input.type,
      weight: input.weight ?? 1.0,
      attrs: { ...(input.attrs ?? {}) },
      ...(input.vec ? { vec: toFloat32(input.vec) } : {}),
    };
    this._edges.set(id, edge);
    this._out.get(edge.src)!.push(edge);
    this._in.get(edge.dst)!.push(edge);
    return edge;
  }

  hasNode(id: string): boolean {
    return this._nodes.has(id);
  }

  getNode(id: string): GraphNode | undefined {
    return this._nodes.get(id);
  }

  nodes(): GraphNode[] {
    return [...this._nodes.values()];
  }

  edges(): GraphEdge[] {
    return [...this._edges.values()];
  }

  outEdges(nodeId: string, edgeType?: string): GraphEdge[] {
    const list = this._out.get(nodeId) ?? [];
    return edgeType ? list.filter((e) => e.type === edgeType) : list;
  }

  inEdges(nodeId: string, edgeType?: string): GraphEdge[] {
    const list = this._in.get(nodeId) ?? [];
    return edgeType ? list.filter((e) => e.type === edgeType) : list;
  }

  nodesByType(type: string): GraphNode[] {
    const ids = this._byType.get(type);
    if (!ids) return [];
    const out: GraphNode[] = [];
    for (const id of ids) {
      const n = this._nodes.get(id);
      if (n) out.push(n);
    }
    return out;
  }

  nodesByModality(modality: ModalityKind): GraphNode[] {
    const ids = this._byModality.get(modality);
    if (!ids) return [];
    const out: GraphNode[] = [];
    for (const id of ids) {
      const n = this._nodes.get(id);
      if (n) out.push(n);
    }
    return out;
  }

  /** Extract the induced subgraph over `nodeIds` (plus optional 1-hop context). */
  inducedSubgraph(nodeIds: Iterable<string>, opts: { expandHops?: number; id?: string } = {}): OmniGraph {
    const keep = new Set<string>(nodeIds);
    const hops = opts.expandHops ?? 0;
    for (let h = 0; h < hops; h++) {
      for (const nid of [...keep]) {
        for (const e of this.outEdges(nid)) keep.add(e.dst);
        for (const e of this.inEdges(nid)) keep.add(e.src);
      }
    }
    const sub = new OmniGraph({ id: opts.id ?? `${this.id}:sub`, meta: { ...this.meta } });
    for (const nid of keep) {
      const n = this._nodes.get(nid);
      if (n) sub.addNode(n);
    }
    for (const e of this._edges.values()) {
      if (keep.has(e.src) && keep.has(e.dst)) {
        sub.addEdge(e);
      }
    }
    return sub;
  }

  clone(id?: string): OmniGraph {
    const g = new OmniGraph({ id: id ?? this.id, meta: structuredClone(this.meta) });
    for (const n of this._nodes.values()) g.addNode({ ...n, attrs: structuredClone(n.attrs) });
    for (const e of this._edges.values()) g.addEdge({ ...e, attrs: structuredClone(e.attrs) });
    return g;
  }

  /** Incrementally apply a `GraphDelta` (for persistent recurrent world graphs without full rebuilds). */
  applyDelta(delta: GraphDelta): this {
    for (const rid of delta.removeNodeIds ?? []) {
      const prev = this._nodes.get(rid);
      if (!prev) continue;
      this._byType.get(prev.type)?.delete(rid);
      this._byModality.get(prev.modality)?.delete(rid);
      this._nodes.delete(rid);
      for (const e of [...(this._out.get(rid) ?? []), ...(this._in.get(rid) ?? [])]) {
        this._edges.delete(e.id);
        const outArr = this._out.get(e.src);
        if (outArr) this._out.set(e.src, outArr.filter((x) => x.id !== e.id));
        const inArr = this._in.get(e.dst);
        if (inArr) this._in.set(e.dst, inArr.filter((x) => x.id !== e.id));
      }
      this._out.delete(rid);
      this._in.delete(rid);
    }
    for (const rem of delta.removeEdges ?? []) {
      const outs = this._out.get(rem.src);
      if (!outs) continue;
      for (const e of [...outs]) {
        if (e.dst === rem.dst && (!rem.type || e.type === rem.type)) {
          this._edges.delete(e.id);
          this._out.set(e.src, (this._out.get(e.src) ?? []).filter((x) => x.id !== e.id));
          this._in.set(e.dst, (this._in.get(e.dst) ?? []).filter((x) => x.id !== e.id));
        }
      }
    }
    for (const u of delta.upsertNodes ?? []) {
      const existing = this._nodes.get(u.id);
      if (existing) {
        this.addNode({
          id: existing.id,
          type: u.type ?? existing.type,
          modality: u.modality ?? existing.modality,
          label: u.label !== undefined ? u.label : existing.label,
          attrs: { ...existing.attrs, ...(u.attrs ?? {}) },
          vec: u.vec !== undefined ? u.vec : existing.vec,
          spatial: u.spatial !== undefined ? { ...(existing.spatial ?? { x: 0, y: 0 }), ...u.spatial } : existing.spatial,
          t: u.t !== undefined ? u.t : existing.t,
        });
      } else {
        this.addNode({
          id: u.id,
          type: u.type ?? "entity",
          modality: u.modality ?? "custom",
          label: u.label,
          attrs: u.attrs,
          vec: u.vec,
          spatial: u.spatial,
          t: u.t,
        });
      }
    }
    for (const e of delta.addEdges ?? []) {
      if (this._nodes.has(e.src) && this._nodes.has(e.dst)) {
        this.addEdge(e);
      }
    }
    return this;
  }

  effectiveRankStats(): EffectiveRankStats {
    const nodeCount = this._nodes.size;
    const edgeCount = this._edges.size;
    const densePairs = nodeCount * nodeCount;
    const edgeDensity = densePairs > 0 ? edgeCount / densePairs : 0;
    const sparseEdgeReduction = edgeCount > 0 ? densePairs / edgeCount : 1;
    const nodeTypes: Record<string, number> = {};
    for (const [k, s] of this._byType) nodeTypes[k] = s.size;
    const edgeTypes: Record<string, number> = {};
    let memBytes = 0;
    const vecs: Array<Float32Array | undefined> = [];
    for (const n of this._nodes.values()) {
      vecs.push(n.vec);
      memBytes += 96 + (n.vec ? n.vec.byteLength : 0);
    }
    for (const e of this._edges.values()) {
      edgeTypes[e.type] = (edgeTypes[e.type] ?? 0) + 1;
      memBytes += 64 + (e.vec ? e.vec.byteLength : 0);
    }
    return {
      nodeCount,
      edgeCount,
      densePairs,
      edgeDensity: Number(edgeDensity.toFixed(6)),
      sparseEdgeReduction: Number(sparseEdgeReduction.toFixed(2)),
      spectralEffectiveRank: computeSpectralEffectiveRank(vecs),
      estimatedMemoryBytes: memBytes,
      avgDegree: nodeCount > 0 ? Number((edgeCount / nodeCount).toFixed(3)) : 0,
      modalities: [...this._byModality.keys()],
      nodeTypes,
      edgeTypes,
    };
  }

  toJSON(): SerializedOmniGraph {
    return {
      version: 1,
      id: this.id,
      meta: structuredClone(this.meta),
      nodes: this.nodes().map((n) => ({
        id: n.id,
        type: n.type,
        modality: n.modality,
        ...(n.label !== undefined ? { label: n.label } : {}),
        ...(Object.keys(n.attrs).length ? { attrs: structuredClone(n.attrs) } : {}),
        ...(n.vec ? { vec: Array.from(n.vec) } : {}),
        ...(n.spatial ? { spatial: { ...n.spatial } } : {}),
        ...(n.t !== undefined ? { t: n.t } : {}),
      })),
      edges: this.edges().map((e) => ({
        id: e.id,
        src: e.src,
        dst: e.dst,
        type: e.type,
        weight: e.weight,
        ...(Object.keys(e.attrs).length ? { attrs: structuredClone(e.attrs) } : {}),
        ...(e.vec ? { vec: Array.from(e.vec) } : {}),
      })),
    };
  }

  static fromJSON(raw: SerializedOmniGraph): OmniGraph {
    const g = new OmniGraph({ id: raw.id, meta: raw.meta });
    for (const n of raw.nodes ?? []) {
      g.addNode({
        id: n.id,
        type: n.type,
        modality: n.modality,
        label: n.label,
        attrs: n.attrs,
        vec: n.vec,
        spatial: n.spatial,
        t: n.t,
      });
    }
    for (const e of raw.edges ?? []) {
      g.addEdge({
        id: e.id,
        src: e.src,
        dst: e.dst,
        type: e.type,
        weight: e.weight,
        attrs: e.attrs,
        vec: e.vec,
      });
    }
    return g;
  }
}

/**
 * Compose multiple modality graphs into one unified heterogeneous OmniGraph.
 * Optionally namespaces node IDs with `<prefix>:` when collisions would occur.
 */
export function composeGraphs(
  parts: Array<{ prefix?: string; graph: OmniGraph }>,
  opts: { id?: string; meta?: Record<string, unknown> } = {},
): OmniGraph {
  const out = new OmniGraph({ id: opts.id ?? "omni", meta: { ...(opts.meta ?? {}) } });
  for (const part of parts) {
    const pfx = part.prefix ? `${part.prefix}:` : "";
    for (const [k, v] of Object.entries(part.graph.meta)) {
      if (!(k in out.meta)) out.meta[k] = structuredClone(v);
    }
    for (const n of part.graph.nodes()) {
      const nid = pfx && !n.id.startsWith(pfx) ? `${pfx}${n.id}` : n.id;
      out.addNode({ ...n, id: nid, attrs: structuredClone(n.attrs) });
    }
    for (const e of part.graph.edges()) {
      const src = pfx && !e.src.startsWith(pfx) ? `${pfx}${e.src}` : e.src;
      const dst = pfx && !e.dst.startsWith(pfx) ? `${pfx}${e.dst}` : e.dst;
      out.addEdge({
        src,
        dst,
        type: e.type,
        weight: e.weight,
        attrs: structuredClone(e.attrs),
        vec: e.vec,
      });
    }
  }
  return out;
}
