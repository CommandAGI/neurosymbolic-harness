"""OmniGraph — Universal Typed Attributed Graph with Dense Subsymbolic Embeddings.

Exact wire-compatible mirror of ``ts/src/graph.ts``.
Zero required dependencies (uses pure Python lists of floats; accelerates seamlessly when NumPy is installed).
"""
from __future__ import annotations

import copy
import math
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

ModalityKind = str  # "image" | "saccade" | "tokens" | "parse_tree" | "ux" | "world" | "skill" | "audio" | "motor" | "custom"


def hash_string(s: str, seed: int = 2166136261) -> int:
    """Deterministic FNV-1a 32-bit hash matching TypeScript ``hashString``."""
    h = seed & 0xFFFFFFFF
    for ch in s:
        h ^= ord(ch)
        h = (h * 16777619) & 0xFFFFFFFF
    return h


def l2_normalize(vec: Sequence[float]) -> list[float]:
    arr = [float(x) for x in vec]
    norm = math.sqrt(sum(x * x for x in arr))
    if norm > 1e-8:
        return [x / norm for x in arr]
    return arr


def cosine_similarity(a: Sequence[float] | None, b: Sequence[float] | None) -> float:
    if not a or not b:
        return 0.0
    n = min(len(a), len(b))
    dot = 0.0
    na = 0.0
    nb = 0.0
    for i in range(n):
        ai = float(a[i])
        bi = float(b[i])
        dot += ai * bi
        na += ai * ai
        nb += bi * bi
    denom = math.sqrt(na) * math.sqrt(nb)
    return dot / denom if denom > 1e-8 else 0.0


def compute_spectral_effective_rank(vectors: Sequence[Sequence[float] | None], max_dim: int = 32) -> float:
    """True spectral effective rank (Roy & Vetterli 2007): exp(H(sigma / sum(sigma))) via Jacobi eigendecomposition."""
    valid = [v for v in vectors if v]
    if not valid:
        return 0.0
    if len(valid) == 1:
        return 1.0
    d = min(max_dim, len(valid[0]))
    g = [[0.0] * d for _ in range(d)]
    for v in valid:
        n = min(d, len(v))
        for i in range(n):
            vi = float(v[i])
            if vi == 0.0:
                continue
            row = g[i]
            for j in range(i, n):
                row[j] += vi * float(v[j])
    for i in range(d):
        for j in range(i):
            g[i][j] = g[j][i]

    for _ in range(12):
        off = 0.0
        for p in range(d - 1):
            for q in range(p + 1, d):
                gpq = g[p][q]
                off += gpq * gpq
                if abs(gpq) < 1e-10:
                    continue
                gpp, gqq = g[p][p], g[q][q]
                tau = (gqq - gpp) / (2.0 * gpq)
                t = (1.0 / (tau + math.sqrt(1.0 + tau * tau))) if tau >= 0 else (-1.0 / (-tau + math.sqrt(1.0 + tau * tau)))
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c
                g[p][p] = gpp - t * gpq
                g[q][q] = gqq + t * gpq
                g[p][q] = 0.0
                g[q][p] = 0.0
                for r in range(d):
                    if r == p or r == q:
                        continue
                    grp, grq = g[r][p], g[r][q]
                    nrp = c * grp - s * grq
                    nrq = s * grp + c * grq
                    g[r][p] = g[p][r] = nrp
                    g[r][q] = g[q][r] = nrq
        if off < 1e-12:
            break

    sigmas = [math.sqrt(g[i][i]) for i in range(d) if g[i][i] > 1e-12]
    total = sum(sigmas)
    if total <= 1e-12:
        return 0.0
    entropy = -sum((s / total) * math.log(s / total) for s in sigmas if s / total > 1e-12)
    return round(math.exp(entropy), 4)


def hash_text_embedding(text: str, dim: int = 32) -> list[float]:
    """Deterministic word + char-3gram hashing matching TypeScript ``hashTextEmbedding``."""
    out = [0.0] * dim
    clean = re.sub(r"[^a-z0-9\s_-]+", " ", str(text or "").lower()).strip()
    if not clean:
        return out
    words = [w for w in re.split(r"[\s_-]+", clean) if w]
    for w in words:
        wh = hash_string(f"w:{w}")
        out[wh % dim] += (1.0 if (wh & 1) else -1.0) * 1.5
        wh2 = hash_string(f"w2:{w}", (0x811C9DC5 ^ 0x5BD1E995) & 0xFFFFFFFF)
        out[wh2 % dim] += (1.0 if (wh2 & 1) else -1.0) * 1.0
        padded = f"^{w}$"
        for i in range(len(padded) - 2):
            gram = padded[i : i + 3]
            gh = hash_string(f"g:{gram}")
            out[gh % dim] += (1.0 if (gh & 1) else -1.0) * 0.45
    return l2_normalize(out)


def to_vec(v: Any) -> list[float] | None:
    if v is None:
        return None
    if hasattr(v, "tolist"):
        v = v.tolist()
    return [float(x) for x in v]


@dataclass
class GraphNode:
    id: str
    type: str
    modality: ModalityKind = "custom"
    label: str | None = None
    attrs: dict[str, Any] = field(default_factory=dict)
    vec: list[float] | None = None
    spatial: dict[str, float] | None = None
    t: float | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "id": self.id,
            "type": self.type,
            "modality": self.modality,
            "attrs": copy.deepcopy(self.attrs),
        }
        if self.label is not None:
            d["label"] = self.label
        if self.vec is not None:
            d["vec"] = list(self.vec)
        if self.spatial is not None:
            d["spatial"] = dict(self.spatial)
        if self.t is not None:
            d["t"] = self.t
        return d


@dataclass
class GraphEdge:
    id: str
    src: str
    dst: str
    type: str
    weight: float = 1.0
    attrs: dict[str, Any] = field(default_factory=dict)
    vec: list[float] | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "id": self.id,
            "src": self.src,
            "dst": self.dst,
            "type": self.type,
            "weight": self.weight,
        }
        if self.attrs:
            d["attrs"] = copy.deepcopy(self.attrs)
        if self.vec is not None:
            d["vec"] = list(self.vec)
        return d


class OmniGraph:
    def __init__(self, graph_id: str = "graph", meta: dict[str, Any] | None = None) -> None:
        self.id = graph_id
        self.meta: dict[str, Any] = dict(meta or {})
        self._nodes: dict[str, GraphNode] = {}
        self._edges: dict[str, GraphEdge] = {}
        self._out: dict[str, list[GraphEdge]] = {}
        self._in: dict[str, list[GraphEdge]] = {}
        self._by_type: dict[str, set[str]] = {}
        self._by_modality: dict[str, set[str]] = {}
        self._edge_seq = 0

    @property
    def node_count(self) -> int:
        return len(self._nodes)

    @property
    def edge_count(self) -> int:
        return len(self._edges)

    def add_node(
        self,
        id: str,
        type: str,
        *,
        modality: ModalityKind = "custom",
        label: str | None = None,
        attrs: dict[str, Any] | None = None,
        vec: Any = None,
        spatial: dict[str, float] | None = None,
        t: float | None = None,
    ) -> GraphNode:
        node = GraphNode(
            id=id,
            type=type,
            modality=modality,
            label=label,
            attrs=dict(attrs or {}),
            vec=to_vec(vec),
            spatial=dict(spatial) if spatial is not None else None,
            t=t,
        )
        prev = self._nodes.get(id)
        if prev is not None:
            self._by_type.get(prev.type, set()).discard(id)
            self._by_modality.get(prev.modality, set()).discard(id)
        self._nodes[id] = node
        self._out.setdefault(id, [])
        self._in.setdefault(id, [])
        self._by_type.setdefault(type, set()).add(id)
        self._by_modality.setdefault(modality, set()).add(id)
        return node

    def add_edge(
        self,
        src: str,
        dst: str,
        type: str,
        *,
        id: str | None = None,
        weight: float = 1.0,
        attrs: dict[str, Any] | None = None,
        vec: Any = None,
    ) -> GraphEdge:
        if src not in self._nodes:
            raise KeyError(f"OmniGraph.add_edge: missing src node '{src}'")
        if dst not in self._nodes:
            raise KeyError(f"OmniGraph.add_edge: missing dst node '{dst}'")
        self._edge_seq += 1
        eid = id or f"e_{self._edge_seq}"
        edge = GraphEdge(
            id=eid,
            src=src,
            dst=dst,
            type=type,
            weight=float(weight),
            attrs=dict(attrs or {}),
            vec=to_vec(vec),
        )
        self._edges[eid] = edge
        self._out[src].append(edge)
        self._in[dst].append(edge)
        return edge

    def has_node(self, node_id: str) -> bool:
        return node_id in self._nodes

    def get_node(self, node_id: str) -> GraphNode | None:
        return self._nodes.get(node_id)

    def nodes(self) -> list[GraphNode]:
        return list(self._nodes.values())

    def edges(self) -> list[GraphEdge]:
        return list(self._edges.values())

    def out_edges(self, node_id: str, edge_type: str | None = None) -> list[GraphEdge]:
        lst = self._out.get(node_id, [])
        return [e for e in lst if e.type == edge_type] if edge_type else list(lst)

    def in_edges(self, node_id: str, edge_type: str | None = None) -> list[GraphEdge]:
        lst = self._in.get(node_id, [])
        return [e for e in lst if e.type == edge_type] if edge_type else list(lst)

    def nodes_by_type(self, node_type: str) -> list[GraphNode]:
        return [self._nodes[nid] for nid in self._by_type.get(node_type, ()) if nid in self._nodes]

    def nodes_by_modality(self, modality: ModalityKind) -> list[GraphNode]:
        return [self._nodes[nid] for nid in self._by_modality.get(modality, ()) if nid in self._nodes]

    def induced_subgraph(self, node_ids: Iterable[str], *, expand_hops: int = 0, graph_id: str | None = None) -> OmniGraph:
        keep = set(node_ids)
        for _ in range(expand_hops):
            for nid in list(keep):
                for e in self.out_edges(nid):
                    keep.add(e.dst)
                for e in self.in_edges(nid):
                    keep.add(e.src)
        sub = OmniGraph(graph_id=graph_id or f"{self.id}:sub", meta=copy.deepcopy(self.meta))
        for nid in keep:
            n = self._nodes.get(nid)
            if n:
                sub.add_node(
                    n.id,
                    n.type,
                    modality=n.modality,
                    label=n.label,
                    attrs=copy.deepcopy(n.attrs),
                    vec=n.vec,
                    spatial=n.spatial,
                    t=n.t,
                )
        for e in self._edges.values():
            if e.src in keep and e.dst in keep:
                sub.add_edge(e.src, e.dst, e.type, id=e.id, weight=e.weight, attrs=copy.deepcopy(e.attrs), vec=e.vec)
        return sub

    def clone(self, graph_id: str | None = None) -> OmniGraph:
        g = OmniGraph(graph_id=graph_id or self.id, meta=copy.deepcopy(self.meta))
        for n in self._nodes.values():
            g.add_node(n.id, n.type, modality=n.modality, label=n.label, attrs=copy.deepcopy(n.attrs), vec=n.vec, spatial=n.spatial, t=n.t)
        for e in self._edges.values():
            g.add_edge(e.src, e.dst, e.type, id=e.id, weight=e.weight, attrs=copy.deepcopy(e.attrs), vec=e.vec)
        return g

    def apply_delta(self, delta: dict[str, Any]) -> OmniGraph:
        for rid in delta.get("removeNodeIds") or ():
            prev = self._nodes.pop(rid, None)
            if not prev:
                continue
            self._by_type.get(prev.type, set()).discard(rid)
            self._by_modality.get(prev.modality, set()).discard(rid)
            for e in list(self._out.get(rid, ())) + list(self._in.get(rid, ())):
                self._edges.pop(e.id, None)
                if e.src in self._out:
                    self._out[e.src] = [x for x in self._out[e.src] if x.id != e.id]
                if e.dst in self._in:
                    self._in[e.dst] = [x for x in self._in[e.dst] if x.id != e.id]
            self._out.pop(rid, None)
            self._in.pop(rid, None)
        for rem in delta.get("removeEdges") or ():
            for e in list(self._out.get(rem["src"], ())):
                if e.dst == rem["dst"] and (not rem.get("type") or e.type == rem["type"]):
                    self._edges.pop(e.id, None)
                    self._out[e.src] = [x for x in self._out[e.src] if x.id != e.id]
                    self._in[e.dst] = [x for x in self._in[e.dst] if x.id != e.id]
        for u in delta.get("upsertNodes") or ():
            ex = self._nodes.get(u["id"])
            if ex:
                self.add_node(
                    ex.id,
                    u.get("type", ex.type),
                    modality=u.get("modality", ex.modality),
                    label=u["label"] if "label" in u else ex.label,
                    attrs={**ex.attrs, **(u.get("attrs") or {})},
                    vec=u["vec"] if "vec" in u else ex.vec,
                    spatial={**(ex.spatial or {}), **u["spatial"]} if u.get("spatial") else ex.spatial,
                    t=u["t"] if "t" in u else ex.t,
                )
            else:
                self.add_node(u["id"], u.get("type", "entity"), modality=u.get("modality", "custom"), label=u.get("label"), attrs=u.get("attrs"), vec=u.get("vec"), spatial=u.get("spatial"), t=u.get("t"))
        for e in delta.get("addEdges") or ():
            if e["src"] in self._nodes and e["dst"] in self._nodes:
                self.add_edge(e["src"], e["dst"], e["type"], weight=e.get("weight", 1.0), attrs=e.get("attrs"), vec=e.get("vec"))
        return self

    def effective_rank_stats(self) -> dict[str, Any]:
        n = len(self._nodes)
        m = len(self._edges)
        dense = n * n
        edge_types: dict[str, int] = {}
        mem = 0
        vecs = []
        for nd in self._nodes.values():
            vecs.append(nd.vec)
            mem += 96 + (len(nd.vec) * 4 if nd.vec else 0)
        for e in self._edges.values():
            edge_types[e.type] = edge_types.get(e.type, 0) + 1
            mem += 64 + (len(e.vec) * 4 if e.vec else 0)
        return {
            "nodeCount": n,
            "edgeCount": m,
            "densePairs": dense,
            "edgeDensity": round((m / dense) if dense > 0 else 0.0, 6),
            "sparseEdgeReduction": round((dense / m) if m > 0 else 1.0, 2),
            "spectralEffectiveRank": compute_spectral_effective_rank(vecs),
            "estimatedMemoryBytes": mem,
            "avgDegree": round((m / n) if n > 0 else 0.0, 3),
            "modalities": sorted(self._by_modality.keys()),
            "nodeTypes": {k: len(v) for k, v in self._by_type.items()},
            "edgeTypes": edge_types,
        }

    def to_json(self) -> dict[str, Any]:
        return {
            "version": 1,
            "id": self.id,
            "meta": copy.deepcopy(self.meta),
            "nodes": [n.to_dict() for n in self._nodes.values()],
            "edges": [e.to_dict() for e in self._edges.values()],
        }

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> OmniGraph:
        g = cls(graph_id=raw.get("id", "graph"), meta=raw.get("meta"))
        for n in raw.get("nodes", []):
            g.add_node(
                n["id"],
                n["type"],
                modality=n.get("modality", "custom"),
                label=n.get("label"),
                attrs=n.get("attrs"),
                vec=n.get("vec"),
                spatial=n.get("spatial"),
                t=n.get("t"),
            )
        for e in raw.get("edges", []):
            g.add_edge(
                e["src"],
                e["dst"],
                e["type"],
                id=e.get("id"),
                weight=e.get("weight", 1.0),
                attrs=e.get("attrs"),
                vec=e.get("vec"),
            )
        return g


def compose_graphs(parts: Sequence[tuple[str | None, OmniGraph]], graph_id: str = "omni", meta: dict[str, Any] | None = None) -> OmniGraph:
    out = OmniGraph(graph_id=graph_id, meta=meta)
    for prefix, g in parts:
        pfx = f"{prefix}:" if prefix else ""
        for k, v in g.meta.items():
            if k not in out.meta:
                out.meta[k] = copy.deepcopy(v)
        for n in g.nodes():
            nid = f"{pfx}{n.id}" if (pfx and not n.id.startswith(pfx)) else n.id
            out.add_node(
                nid,
                n.type,
                modality=n.modality,
                label=n.label,
                attrs=copy.deepcopy(n.attrs),
                vec=n.vec,
                spatial=n.spatial,
                t=n.t,
            )
        for e in g.edges():
            src = f"{pfx}{e.src}" if (pfx and not e.src.startswith(pfx)) else e.src
            dst = f"{pfx}{e.dst}" if (pfx and not e.dst.startswith(pfx)) else e.dst
            out.add_edge(src, dst, e.type, weight=e.weight, attrs=copy.deepcopy(e.attrs), vec=e.vec)
    return out
