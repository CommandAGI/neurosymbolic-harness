"""Low-Rank Neural Subsymbolic Associator with Sub-Quadratic ANN Retrieval,
Exact FLOP Counting, and Strict Parameter Provenance Tracking (mirror of ``ts/src/neural.ts``)."""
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


class LowRankAnnIndex:
    """Multi-probe signed random-hyperplane LSH + lexical inverted index over r-dim projected vectors."""

    def __init__(self, rank: int, *, num_tables: int = 4, bits: int = 5, seed: int = 1337) -> None:
        self.rank = rank
        self.num_tables = num_tables
        self.bits = bits
        rng = _make_rng(seed)
        self.planes = [[rng() for _ in range(bits * rank)] for _ in range(num_tables)]
        self.tables: list[dict[int, list[int]]] = [{} for _ in range(num_tables)]
        self.token_index: dict[str, list[int]] = {}
        self.items: list[tuple[GraphNode, list[float], list[float]]] = []

    def _hash(self, t: int, proj: list[float]) -> tuple[int, int]:
        mat = self.planes[t]
        code = 0
        weakest = 0
        min_abs = float("inf")
        for b in range(self.bits):
            row = b * self.rank
            dot = sum(mat[row + r] * proj[r] for r in range(self.rank))
            if dot >= 0.0:
                code |= 1 << b
            if abs(dot) < min_abs:
                min_abs = abs(dot)
                weakest = b
        return code, weakest

    def add(self, node: GraphNode, raw: list[float], proj: list[float]) -> None:
        idx = len(self.items)
        self.items.append((node, raw, proj))
        for t in range(self.num_tables):
            code, _ = self._hash(t, proj)
            self.tables[t].setdefault(code, []).append(idx)
        if node.label:
            for w in re.split(r"[^a-z0-9]+", node.label.lower()):
                if len(w) > 1:
                    self.token_index.setdefault(w, []).append(idx)

    def query_candidates(self, proj: list[float], label: str, max_candidates: int = 48) -> list[tuple[GraphNode, list[float], list[float]]]:
        if len(self.items) <= max_candidates:
            return self.items
        seen: set[int] = set()
        out: list[tuple[GraphNode, list[float], list[float]]] = []

        def push(idx: int) -> bool:
            if idx in seen:
                return False
            seen.add(idx)
            out.append(self.items[idx])
            return len(out) >= max_candidates

        if label:
            for w in re.split(r"[^a-z0-9]+", label.lower()):
                if len(w) > 1:
                    for idx in self.token_index.get(w, ()):
                        if push(idx):
                            return out
        for t in range(self.num_tables):
            code, weakest = self._hash(t, proj)
            for pc in (code, code ^ (1 << weakest)):
                for idx in self.tables[t].get(pc, ()):
                    if push(idx):
                        return out
        return out


class LowRankTypedAssociator:
    def __init__(
        self,
        *,
        dim: int = 32,
        rank: int = 8,
        hops: int = 2,
        assoc_threshold: float = 0.35,
        top_k_assoc: int = 3,
        neural_weight: float = 1.0,
        seed: int = 42,
    ) -> None:
        self.dim = dim
        self.rank = min(dim, rank)
        self.hops = hops
        self.assoc_threshold = assoc_threshold
        self.top_k_assoc = top_k_assoc
        self.neural_weight = float(neural_weight)
        self._seed = seed
        self.readout_dim = 8
        self.provenance: dict[str, int] = {"assocUpdates": 0, "readoutUpdates": 0, "edgeFactorUpdates": 0}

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

    def _project_rank(self, mat: list[float], vec: Sequence[float]) -> list[float]:
        dim, rank = self.dim, self.rank
        out = [sum(mat[r * dim + d] * (vec[d] if d < len(vec) else 0.0) for d in range(dim)) for r in range(rank)]
        return l2_normalize(out)

    def propagate_with_stats(
        self,
        graph: OmniGraph,
        custom_hops: int | None = None,
        *,
        initial_embeddings: dict[str, list[float]] | None = None,
        only_edge_types: set[str] | None = None,
    ) -> tuple[dict[str, list[float]], int]:
        dim, rank = self.dim, self.rank
        hops = 0 if self.neural_weight == 0 else (self.hops if custom_hops is None else custom_hops)
        current = {
            n.id: (initial_embeddings[n.id] if (initial_embeddings and n.id in initial_embeddings) else fit_vector_dim(n.vec, dim, n.label or n.type))
            for n in graph.nodes()
        }
        if hops <= 0:
            return current, 0
        flops = 0
        for _ in range(hops):
            nxt: dict[str, list[float]] = {}
            src_proj_cache: dict[tuple[str, str], list[float]] = {}
            for node in graph.nodes():
                self_vec = current[node.id]
                incoming = [e for e in graph.in_edges(node.id) if e.type in only_edge_types] if only_edge_types else graph.in_edges(node.id)
                if not incoming:
                    nxt[node.id] = self_vec
                    continue
                agg_by_type: dict[str, list[float]] = {}
                w_sum = 0.0
                for e in incoming:
                    src_vec = current.get(e.src)
                    if src_vec is None:
                        continue
                    _, v = self._factor_for_edge(e.type)
                    ckey = (e.type, e.src)
                    tmp_r = src_proj_cache.get(ckey)
                    if tmp_r is None:
                        tmp_r = [sum(v[r * dim + d] * src_vec[d] for d in range(dim)) for r in range(rank)]
                        src_proj_cache[ckey] = tmp_r
                        flops += 2 * dim * rank
                    w = e.weight
                    w_sum += abs(w)
                    type_acc = agg_by_type.get(e.type)
                    if type_acc is None:
                        type_acc = [0.0] * rank
                        agg_by_type[e.type] = type_acc
                    for r in range(rank):
                        type_acc[r] += w * tmp_r[r]
                    flops += 2 * rank
                agg = [0.0] * dim
                for etype, type_acc in agg_by_type.items():
                    u, _ = self._factor_for_edge(etype)
                    for d in range(dim):
                        row = d * rank
                        agg[d] += sum(u[row + r] * type_acc[r] for r in range(rank))
                    flops += 2 * dim * rank
                inv_w = (1.0 / w_sum) if w_sum > 1e-6 else 1.0
                combined = [self_vec[d] + 0.35 * _silu(agg[d] * inv_w) for d in range(dim)]
                nxt[node.id] = l2_normalize(_layer_norm(combined))
            current = nxt
        return current, flops

    def propagate(self, graph: OmniGraph, custom_hops: int | None = None) -> dict[str, list[float]]:
        embs, _ = self.propagate_with_stats(graph, custom_hops)
        return embs

    def score_pair_vectors(self, a: Sequence[float], b: Sequence[float]) -> float:
        if self.neural_weight == 0:
            return 0.0
        pa = self._project_rank(self.assoc_p, a)
        qb = self._project_rank(self.assoc_q, b)
        b_cos = sum(pa[r] * qb[r] for r in range(self.rank))
        return self.neural_weight * (0.55 * cosine_similarity(a, b) + 0.45 * b_cos)

    def discover_associations(
        self,
        graph: OmniGraph,
        embeddings: dict[str, list[float]],
        *,
        threshold: float | None = None,
        top_k: int | None = None,
        max_candidates: int = 48,
        score_pair_fn: Callable[[GraphNode, GraphNode], float | None] | None = None,
    ) -> dict[str, int]:
        thresh = self.assoc_threshold if threshold is None else threshold
        k = self.top_k_assoc if top_k is None else top_k
        nodes = graph.nodes()
        if len(nodes) < 2:
            return {"added": 0, "projectionFlops": 0, "associationFlops": 0, "candidatesEvaluated": 0, "exhaustivePairs": 0}
        src_mods = {"parse_tree", "tokens", "custom", "dialogue"}
        dst_mods = {"ux", "saccade", "image", "video", "world", "skill", "motor"}
        skip_types = {"parse_s", "parse_vp", "parse_pp", "parse_det", "parse_p"}
        sources = [n for n in nodes if n.modality in src_mods and n.type not in skip_types]
        targets = [n for n in nodes if n.modality in dst_mods]
        exh = len(sources) * len(targets)
        if not sources or not targets:
            return {"added": 0, "projectionFlops": 0, "associationFlops": 0, "candidatesEvaluated": 0, "exhaustivePairs": 0}

        proj_flops = 0
        assoc_flops = 0
        cands_eval = 0
        ann = LowRankAnnIndex(self.rank, seed=self._seed + 7)
        for dst in targets:
            dvec = embeddings.get(dst.id) or fit_vector_dim(dst.vec, self.dim, dst.label)
            qproj = self._project_rank(self.assoc_q, dvec) if self.neural_weight > 0 else [0.0] * self.rank
            if self.neural_weight > 0:
                proj_flops += 2 * self.dim * self.rank
            ann.add(dst, dvec, qproj)

        added = 0
        for src in sources:
            svec = embeddings.get(src.id) or fit_vector_dim(src.vec, self.dim, src.label)
            pproj = self._project_rank(self.assoc_p, svec) if self.neural_weight > 0 else [0.0] * self.rank
            if self.neural_weight > 0:
                proj_flops += 2 * self.dim * self.rank
            slabel = (src.label or "").lower().strip()
            cands = ann.query_candidates(pproj, slabel, max_candidates)
            scored: list[tuple[GraphNode, float]] = []
            for dst, dvec, qproj in cands:
                if src.id == dst.id:
                    continue
                cands_eval += 1
                score = 0.0
                if self.neural_weight > 0:
                    b_cos = sum(pproj[r] * qproj[r] for r in range(self.rank))
                    score = self.neural_weight * (0.55 * cosine_similarity(svec, dvec) + 0.45 * b_cos)
                    assoc_flops += 2 * (self.rank + self.dim)
                if score_pair_fn is not None:
                    ext = score_pair_fn(src, dst)
                    if ext is not None:
                        score = 0.35 * score + 0.65 * float(ext)
                dlabel = (dst.label or "").lower().strip()
                if slabel and dlabel:
                    if slabel == dlabel:
                        score = max(score, 0.96)
                    elif slabel in dlabel or dlabel in slabel:
                        score = min(1.0, max(score + 0.32, 0.65 if self.neural_weight == 0 else 0.0))
                    else:
                        sw = [w for w in re.split(r"[\s_-]+", slabel) if len(w) > 1]
                        dw = {w for w in re.split(r"[\s_-]+", dlabel) if len(w) > 1}
                        overlap = sum(1 for w in sw if w in dw)
                        if overlap and sw:
                            frac = overlap / len(sw)
                            score = min(1.0, max(score + 0.25 * frac, (0.45 * frac) if self.neural_weight == 0 else 0.0))
                if score >= thresh:
                    scored.append((dst, score))
            scored.sort(key=lambda pair: pair[1], reverse=True)
            for dst, score in scored[:k]:
                rounded = round(score, 4)
                graph.add_edge(src.id, dst.id, "neural_assoc", weight=rounded, attrs={"subsymbolic": self.neural_weight > 0, "score": rounded})
                added += 1
        return {
            "added": added,
            "projectionFlops": proj_flops,
            "associationFlops": assoc_flops,
            "candidatesEvaluated": cands_eval,
            "exhaustivePairs": exh,
        }

    def project_output_tensor(self, pooled: Sequence[float], out_dim: int | None = None) -> tuple[list[float], int]:
        od = out_dim or self.readout_dim
        out = []
        for o in range(od):
            row = (o % self.readout_dim) * self.dim
            acc = sum(self.readout_w[row + d] * (pooled[d] if d < len(pooled) else 0.0) for d in range(self.dim))
            out.append(math.tanh(acc))
        return out, 2 * od * self.dim

    def update_association_pair(self, a: Sequence[float], b: Sequence[float], reward: float, lr: float = 0.05) -> None:
        if self.neural_weight == 0:
            return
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
        self.provenance["assocUpdates"] += 1

    def to_json(self) -> dict[str, Any]:
        return {
            "version": 2,
            "dim": self.dim,
            "rank": self.rank,
            "hops": self.hops,
            "assocThreshold": self.assoc_threshold,
            "topKAssoc": self.top_k_assoc,
            "neuralWeight": self.neural_weight,
            "assocP": list(self.assoc_p),
            "assocQ": list(self.assoc_q),
            "readoutW": list(self.readout_w),
            "readoutDim": self.readout_dim,
            "edgeFactors": {k: {"u": list(u), "v": list(v)} for k, (u, v) in self._edge_factors.items()},
            "provenance": dict(self.provenance),
        }

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> LowRankTypedAssociator:
        a = cls(
            dim=int(raw["dim"]),
            rank=int(raw["rank"]),
            hops=int(raw.get("hops", 2)),
            assoc_threshold=float(raw.get("assocThreshold", 0.35)),
            top_k_assoc=int(raw.get("topKAssoc", 3)),
            neural_weight=float(raw.get("neuralWeight", 1.0)),
        )
        a.assoc_p = [float(x) for x in raw["assocP"]]
        a.assoc_q = [float(x) for x in raw["assocQ"]]
        a.readout_w = [float(x) for x in raw["readoutW"]]
        a.readout_dim = int(raw.get("readoutDim", 8))
        for k, f in (raw.get("edgeFactors") or {}).items():
            a._edge_factors[k] = ([float(x) for x in f["u"]], [float(x) for x in f["v"]])
        if raw.get("provenance"):
            a.provenance.update({k: int(v) for k, v in raw["provenance"].items()})
        return a
