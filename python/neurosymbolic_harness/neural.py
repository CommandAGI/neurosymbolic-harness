"""Low-Rank Typed Neural Subsymbolic Associator (exact wire-compatible mirror of ``ts/src/neural.ts``)."""
from __future__ import annotations

import math
import re
from typing import Any, Callable, Sequence

from .graph import GraphNode, OmniGraph, cosine_similarity, hash_string, hash_text_embedding, l2_normalize


def _make_rng(seed: int) -> Callable[[], float]:
    s = (seed & 0xFFFFFFFF) or 0x9E3779B9

    def nxt() -> float:
        nonlocal s
        s = (s ^ ((s << 13) & 0xFFFFFFFF)) & 0xFFFFFFFF
        s = (s ^ (s >> 17)) & 0xFFFFFFFF
        s = (s ^ ((s << 5) & 0xFFFFFFFF)) & 0xFFFFFFFF
        return (s / 0xFFFFFFFF) * 2.0 - 1.0

    return nxt


def _silu(x: float) -> float:
    x = max(-20.0, min(20.0, x))
    return x / (1.0 + math.exp(-x))


def _layer_norm(v: list[float]) -> list[float]:
    n = len(v)
    mean = sum(v) / n
    var = sum((x - mean) ** 2 for x in v) / n
    inv = 1.0 / math.sqrt(var + 1e-5)
    return [(x - mean) * inv for x in v]


def fit_vector_dim(vec: Sequence[float] | None, dim: int, fallback_label: str | None = None) -> list[float]:
    if not vec:
        return hash_text_embedding(fallback_label, dim) if fallback_label else [0.0] * dim
    if len(vec) == dim:
        return l2_normalize(vec)
    out = [0.0] * dim
    if len(vec) < dim:
        for i, val in enumerate(vec):
            out[i] = float(val)
    else:
        for i, val in enumerate(vec):
            sign = -1.0 if (((i * 2654435761) & 0xFFFFFFFF) >> 31) else 1.0
            out[i % dim] += sign * float(val)
    return l2_normalize(out)


class LowRankTypedAssociator:
    def __init__(
        self,
        *,
        dim: int = 32,
        rank: int = 8,
        hops: int = 2,
        assoc_threshold: float = 0.35,
        top_k_assoc: int = 3,
        seed: int = 42,
    ) -> None:
        self.dim = dim
        self.rank = min(dim, rank)
        self.hops = hops
        self.assoc_threshold = assoc_threshold
        self.top_k_assoc = top_k_assoc
        self._seed = seed
        self.readout_dim = 8

        rng = _make_rng(seed)
        scale = 1.0 / math.sqrt(dim)
        self.assoc_p = [0.0] * (self.rank * dim)
        self.assoc_q = [0.0] * (self.rank * dim)
        for r in range(self.rank):
            for d in range(dim):
                eye = 0.5 if (d % self.rank == r) else 0.0
                self.assoc_p[r * dim + d] = eye + rng() * scale * 0.25
                self.assoc_q[r * dim + d] = eye + rng() * scale * 0.25
        self.readout_w = [rng() * scale for _ in range(self.readout_dim * dim)]
        self._edge_factors: dict[str, tuple[list[float], list[float]]] = {}

    def _factor_for_edge(self, edge_type: str) -> tuple[list[float], list[float]]:
        f = self._edge_factors.get(edge_type)
        if f is not None:
            return f
        rng = _make_rng(hash_string(edge_type, self._seed))
        scale = 1.0 / math.sqrt(self.dim * self.rank)
        u = [rng() * scale for _ in range(self.dim * self.rank)]
        v = [rng() * scale for _ in range(self.rank * self.dim)]
        self._edge_factors[edge_type] = (u, v)
        return u, v

    def propagate(self, graph: OmniGraph, custom_hops: int | None = None) -> dict[str, list[float]]:
        dim, rank = self.dim, self.rank
        hops = self.hops if custom_hops is None else custom_hops
        current = {n.id: fit_vector_dim(n.vec, dim, n.label or n.type) for n in graph.nodes()}
        tmp_r = [0.0] * rank
        for _ in range(hops):
            nxt: dict[str, list[float]] = {}
            for node in graph.nodes():
                self_vec = current[node.id]
                incoming = graph.in_edges(node.id)
                if not incoming:
                    nxt[node.id] = self_vec
                    continue
                agg = [0.0] * dim
                w_sum = 0.0
                for e in incoming:
                    src_vec = current.get(e.src)
                    if src_vec is None:
                        continue
                    u, v = self._factor_for_edge(e.type)
                    for r in range(rank):
                        row = r * dim
                        tmp_r[r] = sum(v[row + d] * src_vec[d] for d in range(dim))
                    w = e.weight
                    w_sum += abs(w)
                    for d in range(dim):
                        row = d * rank
                        agg[d] += w * sum(u[row + r] * tmp_r[r] for r in range(rank))
                inv_w = (1.0 / w_sum) if w_sum > 1e-6 else 1.0
                combined = [self_vec[d] + 0.35 * _silu(agg[d] * inv_w) for d in range(dim)]
                nxt[node.id] = l2_normalize(_layer_norm(combined))
            current = nxt
        return current

    def score_pair_vectors(self, a: Sequence[float], b: Sequence[float]) -> float:
        dim, rank = self.dim, self.rank
        bilinear = 0.0
        npa = 0.0
        nqb = 0.0
        for r in range(rank):
            row = r * dim
            pa = sum(self.assoc_p[row + d] * (a[d] if d < len(a) else 0.0) for d in range(dim))
            qb = sum(self.assoc_q[row + d] * (b[d] if d < len(b) else 0.0) for d in range(dim))
            bilinear += pa * qb
            npa += pa * pa
            nqb += qb * qb
        denom = math.sqrt(npa) * math.sqrt(nqb)
        b_cos = bilinear / denom if denom > 1e-8 else 0.0
        return 0.55 * cosine_similarity(a, b) + 0.45 * b_cos

    def discover_associations(
        self,
        graph: OmniGraph,
        embeddings: dict[str, list[float]],
        *,
        threshold: float | None = None,
        top_k: int | None = None,
        score_pair_fn: Callable[[GraphNode, GraphNode], float | None] | None = None,
    ) -> int:
        thresh = self.assoc_threshold if threshold is None else threshold
        k = self.top_k_assoc if top_k is None else top_k
        nodes = graph.nodes()
        if len(nodes) < 2:
            return 0
        src_mods = {"parse_tree", "tokens", "custom"}
        dst_mods = {"ux", "saccade", "image", "world", "skill", "motor"}
        skip_types = {"parse_s", "parse_vp", "parse_pp", "parse_det", "parse_p"}
        sources = [n for n in nodes if n.modality in src_mods and n.type not in skip_types]
        targets = [n for n in nodes if n.modality in dst_mods]
        if not sources or not targets:
            return 0

        added = 0
        for src in sources:
            svec = embeddings.get(src.id) or fit_vector_dim(src.vec, self.dim, src.label)
            slabel = (src.label or "").lower().strip()
            scored: list[tuple[GraphNode, float]] = []
            for dst in targets:
                if src.id == dst.id:
                    continue
                dvec = embeddings.get(dst.id) or fit_vector_dim(dst.vec, self.dim, dst.label)
                score = self.score_pair_vectors(svec, dvec)
                if score_pair_fn is not None:
                    ext = score_pair_fn(src, dst)
                    if ext is not None:
                        score = 0.35 * score + 0.65 * float(ext)
                dlabel = (dst.label or "").lower().strip()
                if slabel and dlabel:
                    if slabel == dlabel:
                        score = max(score, 0.96)
                    elif slabel in dlabel or dlabel in slabel:
                        score = min(1.0, score + 0.32)
                    else:
                        sw = [w for w in re.split(r"[\s_-]+", slabel) if len(w) > 1]
                        dw = {w for w in re.split(r"[\s_-]+", dlabel) if len(w) > 1}
                        overlap = sum(1 for w in sw if w in dw)
                        if overlap and sw:
                            score = min(1.0, score + 0.25 * (overlap / len(sw)))
                if score >= thresh:
                    scored.append((dst, score))
            scored.sort(key=lambda pair: pair[1], reverse=True)
            for dst, score in scored[:k]:
                rounded = round(score, 4)
                graph.add_edge(src.id, dst.id, "neural_assoc", weight=rounded, attrs={"subsymbolic": True, "score": rounded})
                added += 1
        return added

    def project_output_tensor(self, pooled: Sequence[float], out_dim: int | None = None) -> list[float]:
        od = out_dim or self.readout_dim
        out = []
        for o in range(od):
            row = (o % self.readout_dim) * self.dim
            acc = sum(self.readout_w[row + d] * (pooled[d] if d < len(pooled) else 0.0) for d in range(self.dim))
            out.append(math.tanh(acc))
        return out

    def update_association_pair(self, a: Sequence[float], b: Sequence[float], reward: float, lr: float = 0.05) -> None:
        step = lr * max(-1.0, min(1.0, reward))
        if abs(step) < 1e-6:
            return
        dim, rank = self.dim, self.rank
        pa = [sum(self.assoc_p[r * dim + d] * (a[d] if d < len(a) else 0.0) for d in range(dim)) for r in range(rank)]
        qb = [sum(self.assoc_q[r * dim + d] * (b[d] if d < len(b) else 0.0) for d in range(dim)) for r in range(rank)]
        for r in range(rank):
            row = r * dim
            for d in range(dim):
                ad = a[d] if d < len(a) else 0.0
                bd = b[d] if d < len(b) else 0.0
                self.assoc_p[row + d] += step * qb[r] * ad
                self.assoc_q[row + d] += step * pa[r] * bd

    def to_json(self) -> dict[str, Any]:
        return {
            "version": 1,
            "dim": self.dim,
            "rank": self.rank,
            "hops": self.hops,
            "assocThreshold": self.assoc_threshold,
            "topKAssoc": self.top_k_assoc,
            "assocP": list(self.assoc_p),
            "assocQ": list(self.assoc_q),
            "readoutW": list(self.readout_w),
            "readoutDim": self.readout_dim,
            "edgeFactors": {k: {"u": list(u), "v": list(v)} for k, (u, v) in self._edge_factors.items()},
        }

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> LowRankTypedAssociator:
        a = cls(
            dim=int(raw["dim"]),
            rank=int(raw["rank"]),
            hops=int(raw.get("hops", 2)),
            assoc_threshold=float(raw.get("assocThreshold", 0.35)),
            top_k_assoc=int(raw.get("topKAssoc", 3)),
        )
        a.assoc_p = [float(x) for x in raw["assocP"]]
        a.assoc_q = [float(x) for x in raw["assocQ"]]
        a.readout_w = [float(x) for x in raw["readoutW"]]
        a.readout_dim = int(raw.get("readoutDim", 8))
        for k, f in (raw.get("edgeFactors") or {}).items():
            a._edge_factors[k] = ([float(x) for x in f["u"]], [float(x) for x in f["v"]])
        return a
