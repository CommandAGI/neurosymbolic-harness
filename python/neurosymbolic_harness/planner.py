"""Compiled Neurosymbolic Matcher, O(sum|m|) Coarsener, World Dynamics F_theta, and Multi-Step Planner (Python mirror)."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from .expr import evaluate_expr, fill_template
from .graph import GraphNode, OmniGraph, compute_spectral_effective_rank, cosine_similarity, l2_normalize
from .library import SubgraphLibrary
from .neural import LowRankTypedAssociator


@dataclass
class MotifMatch:
    motif: dict[str, Any]
    bindings: dict[str, GraphNode]
    node_ids: list[str]
    edge_weights: list[float]
    symbolic_score: float
    neural_score: float
    score: float
    uncertainty: float
    pooled_embedding: list[float]


def _node_matches(node: GraphNode, pat: dict[str, Any], embeddings: dict[str, list[float]]) -> tuple[bool, float]:
    types = pat.get("types")
    if types and node.type not in types:
        return False, 0.0
    mods = pat.get("modalities")
    if mods and node.modality not in mods:
        return False, 0.0
    for k, expected in (pat.get("attrEq") or {}).items():
        if node.attrs.get(k) != expected:
            return False, 0.0
    guard = pat.get("guard")
    if guard:
        try:
            if not evaluate_expr(guard, {pat["var"]: node}):
                return False, 0.0
        except Exception:
            return False, 0.0
    sim = 1.0
    proto = pat.get("prototype")
    if proto:
        emb = embeddings.get(node.id) or node.vec
        sim = max(0.0, cosine_similarity(emb, proto))
        if sim < float(pat.get("minSim", 0.3)):
            return False, sim
    return True, sim


def _edge_matches(graph: OmniGraph, src_id: str, dst_id: str, pat: dict[str, Any]) -> tuple[bool, float]:
    best = -1.0
    types = pat.get("types")
    min_w = pat.get("minWeight")
    for e in graph.out_edges(src_id):
        if e.dst != dst_id:
            continue
        if types and e.type not in types:
            continue
        if min_w is not None and e.weight < float(min_w):
            continue
        if e.weight > best:
            best = e.weight
    return (True, best) if best >= 0.0 else (False, 0.0)


def match_motifs(
    graph: OmniGraph,
    library: SubgraphLibrary,
    embeddings: dict[str, list[float]],
    *,
    output_modes: Sequence[str] | None = None,
    max_per_motif: int = 8,
    max_total: int = 48,
    neural_weight: float = 1.0,
) -> list[MotifMatch]:
    allow = set(output_modes) if output_modes else None
    all_nodes = graph.nodes()
    dim = library.dim
    matches: list[MotifMatch] = []

    for motif in library.list():
        out_kind = motif["output"]["kind"]
        if allow is not None and out_kind not in allow:
            continue
        if allow is None and motif.get("fallbackOnly"):
            continue
        p_nodes = motif["pattern"]["nodes"]
        p_edges = motif["pattern"]["edges"]
        if not p_nodes:
            continue

        cands_map: dict[str, list[tuple[GraphNode, float]]] = {}
        cand_lookup: dict[str, dict[str, tuple[GraphNode, float]]] = {}
        empty = False
        for pn in p_nodes:
            types = pn.get("types") or []
            mods = pn.get("modalities") or []
            pool = graph.nodes_by_type(types[0]) if len(types) == 1 else graph.nodes_by_modality(mods[0]) if len(mods) == 1 else all_nodes
            cands = []
            cmap: dict[str, tuple[GraphNode, float]] = {}
            for node in pool:
                ok, sim = _node_matches(node, pn, embeddings)
                if ok:
                    cands.append((node, sim))
                    cmap[node.id] = (node, sim)
            if not cands:
                empty = True
                break
            cands.sort(key=lambda pair: pair[1] + float(pair[0].attrs.get("salience", 0.0)) * 0.5, reverse=True)
            cands_map[pn["var"]] = cands
            cand_lookup[pn["var"]] = cmap
        if empty:
            continue

        remaining = {pn["var"]: pn for pn in p_nodes}
        ordered: list[dict[str, Any]] = []
        placed: set[str] = set()
        while remaining:
            best_v = min(
                remaining.keys(),
                key=lambda v: (
                    (0 if (not placed or any((e["src"] == v and e["dst"] in placed) or (e["dst"] == v and e["src"] in placed) for e in p_edges)) else 10**9)
                    + len(cands_map[v])
                ),
            )
            ordered.append(remaining.pop(best_v))
            placed.add(best_v)

        found: list[MotifMatch] = []
        bindings: dict[str, GraphNode] = {}
        sims: list[float] = []
        used: set[str] = set()

        def backtrack(idx: int) -> None:
            if len(found) >= max_per_motif * 3:
                return
            if idx == len(ordered):
                g_guard = motif["pattern"].get("guard")
                if g_guard:
                    try:
                        if not evaluate_expr(g_guard, bindings):
                            return
                    except Exception:
                        return
                for pre in motif.get("preconditions") or ():
                    try:
                        if not evaluate_expr(pre, bindings):
                            return
                    except Exception:
                        return
                eweights: list[float] = []
                for pe in p_edges:
                    ok, w = _edge_matches(graph, bindings[pe["src"]].id, bindings[pe["dst"]].id, pe)
                    if not ok:
                        return
                    eweights.append(w)
                pooled = [0.0] * dim
                nids = []
                for pn in p_nodes:
                    bn = bindings[pn["var"]]
                    nids.append(bn.id)
                    emb = embeddings.get(bn.id) or bn.vec
                    if emb:
                        for d in range(min(dim, len(emb))):
                            pooled[d] += emb[d]
                pooled = l2_normalize(pooled)

                mean_ew = (sum(eweights) / len(eweights)) if eweights else 0.75
                mean_sim = (sum(sims) / len(sims)) if sims else 0.8
                proto = motif.get("prototype")
                proto_sim = max(0.0, (cosine_similarity(pooled, proto) + 1.0) / 2.0) if (neural_weight > 0 and proto) else 0.7
                sal_mean = sum(float(bindings[pn["var"]].attrs.get("salience", 0.0)) for pn in p_nodes) / len(p_nodes)

                sym_score = min(1.0, 0.7 + 0.3 * float(motif["stats"]["utility"]))
                neu_score = (
                    min(1.0, 0.55 * mean_ew + 0.25 * mean_sim + 0.2 * proto_sim + 0.15 * sal_mean)
                    if neural_weight > 0
                    else min(1.0, 0.7 * mean_ew + 0.3 * (0.5 + 0.5 * sal_mean))
                )
                score = round(float(motif["priority"]) * (0.45 * sym_score + 0.55 * neu_score), 4)
                found.append(
                    MotifMatch(
                        motif=motif,
                        bindings=dict(bindings),
                        node_ids=nids,
                        edge_weights=eweights,
                        symbolic_score=round(sym_score, 4),
                        neural_score=round(neu_score, 4),
                        score=score,
                        uncertainty=float(motif["stats"].get("uncertainty", 0.25)),
                        pooled_embedding=pooled,
                    )
                )
                return

            pvar = ordered[idx]["var"]
            bound_edges = [pe for pe in p_edges if (pe["src"] == pvar and pe["dst"] in bindings) or (pe["dst"] == pvar and pe["src"] in bindings)]
            if bound_edges:
                drive = bound_edges[0]
                cmap = cand_lookup[pvar]
                seen_nb: set[str] = set()
                joined: list[tuple[float, GraphNode, float]] = []
                raw_edges = graph.out_edges(bindings[drive["src"]].id) if drive["dst"] == pvar else graph.in_edges(bindings[drive["dst"]].id)
                etypes = drive.get("types")
                min_w = drive.get("minWeight")
                for e in raw_edges:
                    if etypes and e.type not in etypes:
                        continue
                    if min_w is not None and e.weight < float(min_w):
                        continue
                    nb_id = e.dst if drive["dst"] == pvar else e.src
                    if nb_id in used or nb_id in seen_nb or nb_id not in cmap:
                        continue
                    seen_nb.add(nb_id)
                    nb_node, nb_sim = cmap[nb_id]
                    joined.append((e.weight, nb_node, nb_sim))
                joined.sort(key=lambda t: (t[0], t[2]), reverse=True)
                iter_cands = [(n, s) for _, n, s in joined]
            else:
                iter_cands = cands_map[pvar][:64]

            for node, sim in iter_cands:
                if node.id in used:
                    continue
                ok_edges = True
                for pe in bound_edges:
                    s_id = node.id if pe["src"] == pvar else bindings[pe["src"]].id
                    d_id = node.id if pe["dst"] == pvar else bindings[pe["dst"]].id
                    if not _edge_matches(graph, s_id, d_id, pe)[0]:
                        ok_edges = False
                        break
                if not ok_edges:
                    continue
                bindings[pvar] = node
                used.add(node.id)
                sims.append(sim)
                backtrack(idx + 1)
                sims.pop()
                used.remove(node.id)
                del bindings[pvar]

        backtrack(0)
        found.sort(key=lambda m: m.score, reverse=True)
        matches.extend(found[:max_per_motif])

    matches.sort(key=lambda m: m.score, reverse=True)
    return matches[:max_total]


def coarsen_graph(fine_graph: OmniGraph, matches: Sequence[MotifMatch], fine_embeddings: dict[str, list[float]] | None = None) -> dict[str, Any]:
    coarse = OmniGraph(
        graph_id=f"{fine_graph.id}:coarse",
        meta={"coarse": True, "sourceFineNodes": fine_graph.node_count, "sourceFineEdges": fine_graph.edge_count},
    )
    supernodes = []
    support_idx: dict[str, list[int]] = {}
    for i, m in enumerate(matches):
        sid = f"m_{i}_{m.motif['id']}"
        sn = {
            "id": sid,
            "motifId": m.motif["id"],
            "motifName": m.motif["name"],
            "outputKind": m.motif["output"]["kind"],
            "score": m.score,
            "uncertainty": m.uncertainty,
            "coveredNodeIds": list(m.node_ids),
            "match": m,
        }
        supernodes.append(sn)
        coarse.add_node(
            sid,
            f"motif:{m.motif['domain']}",
            modality="custom",
            label=m.motif["name"],
            vec=m.pooled_embedding,
            attrs={"motifId": m.motif["id"], "outputKind": m.motif["output"]["kind"], "score": m.score, "uncertainty": m.uncertainty, "coveredCount": len(m.node_ids)},
        )
        for nid in m.node_ids:
            support_idx.setdefault(nid, []).append(i)

    overlap: dict[tuple[int, int], int] = {}
    for lst in support_idx.values():
        if len(lst) < 2:
            continue
        for a in range(len(lst)):
            for b in range(a + 1, len(lst)):
                key = (lst[a], lst[b])
                overlap[key] = overlap.get(key, 0) + 1
    for (si, sj), shared in overlap.items():
        min_len = max(1, min(len(supernodes[si]["coveredNodeIds"]), len(supernodes[sj]["coveredNodeIds"])))
        coarse.add_edge(supernodes[si]["id"], supernodes[sj]["id"], "shares_support", weight=round(shared / min_len, 4))

    fine_vecs = list(fine_embeddings.values()) if fine_embeddings is not None else [n.vec for n in fine_graph.nodes()]
    coarse_vecs = [m.pooled_embedding for m in matches]
    return {
        "graph": coarse,
        "supernodes": supernodes,
        "metrics": {
            "fineNodes": fine_graph.node_count,
            "fineEdges": fine_graph.edge_count,
            "coarseNodes": coarse.node_count,
            "coarseEdges": coarse.edge_count,
            "graphNodeCompressionRatio": round(fine_graph.node_count / max(1, coarse.node_count), 2),
            "fineSpectralEffectiveRank": compute_spectral_effective_rank(fine_vecs),
            "coarseSpectralEffectiveRank": compute_spectral_effective_rank(coarse_vecs),
        },
    }


class WorldDynamicsModel:
    """Recurrent World Transition Model: G_{t+1} = F_theta(G_t, match)."""

    def __init__(self, associator: LowRankTypedAssociator) -> None:
        self.associator = associator

    def predict_next_state(self, graph: OmniGraph, match: MotifMatch) -> tuple[OmniGraph, list[str]]:
        nxt = graph.clone(f"{graph.id}:next")
        changed: list[str] = []
        for eff in match.motif.get("effects") or ():
            op = eff.get("op")
            if op == "set_attr":
                b = match.bindings.get(eff["targetVar"])
                if not b:
                    continue
                val = fill_template(eff["value"], match.bindings)
                nxt.apply_delta({"upsertNodes": [{"id": b.id, "attrs": {eff["key"]: val}}]})
                changed.append(b.id)
            elif op == "add_edge":
                s = match.bindings.get(eff["srcVar"])
                d = match.bindings.get(eff["dstVar"])
                if s and d:
                    nxt.apply_delta({"addEdges": [{"src": s.id, "dst": d.id, "type": eff["edgeType"], "weight": eff.get("weight", 1.0)}]})
                    changed.extend([s.id, d.id])
            elif op == "mark_goal_done":
                nxt.meta["goalDone"] = True
                tv = eff.get("targetVar")
                if tv and tv in match.bindings:
                    b = match.bindings[tv]
                    nxt.apply_delta({"upsertNodes": [{"id": b.id, "attrs": {"goalDone": True}}]})
                    changed.append(b.id)
        if changed and self.associator.neural_weight > 0:
            embs = self.associator.propagate(nxt, custom_hops=1)
            for nid in set(changed):
                nd = nxt.get_node(nid)
                if nd and nid in embs:
                    nd.vec = embs[nid]
        return nxt, list(dict.fromkeys(changed))


def decode_motif_match(match: MotifMatch, associator: LowRankTypedAssociator) -> dict[str, Any]:
    filled = fill_template(match.motif["output"]["template"], match.bindings)
    kind = match.motif["output"]["kind"]
    readout_flops = 0
    if kind == "tensor":
        od = int(filled.get("dim", 8))
        raw_vals, rflops = associator.project_output_tensor(match.pooled_embedding, od)
        readout_flops += rflops
        vals = [round(v, 5) for v in raw_vals]
        if isinstance(filled.get("symbolicDelta"), (int, float)) and vals:
            vals[0] = round(0.8 * float(filled["symbolicDelta"]) + 0.2 * vals[0], 5)
        filled["values"] = vals
    elif kind == "frame":
        prev_l = float(filled.get("prevLuma", 0.0))
        curr_l = float(filled.get("currLuma", 0.0))
        raw_res, rflops = associator.project_output_tensor(match.pooled_embedding, 4)
        readout_flops += rflops
        nres = [round(v, 5) for v in raw_res]
        vel = curr_l - prev_l
        filled["velocity"] = round(vel, 5)
        filled["predictedLuma"] = round(max(0.0, min(1.0, curr_l + vel + 0.05 * nres[0])), 5)
        filled["neuralResidual"] = nres
    elif kind == "dialogue":
        prompt = str(filled.get("prompt", "")).strip()
        is_q = bool(filled.get("isQuestion", False))
        filled["text"] = f'Grounded response to "{prompt}" (motif={match.motif["id"]}, confidence={match.score})' if is_q else f'Acknowledged: "{prompt}"'
    elif kind == "tokens" and filled.get("mode") == "completion":
        raw_l, rflops = associator.project_output_tensor(match.pooled_embedding, 4)
        readout_flops += rflops
        filled["continuationEmbedding"] = [round(v, 5) for v in raw_l]
        filled["completion"] = f'{str(filled.get("prefix", "")).strip()} ...'
    return {
        "kind": kind,
        "payload": filled,
        "motifId": match.motif["id"],
        "motifName": match.motif["name"],
        "score": match.score,
        "symbolicScore": match.symbolic_score,
        "neuralScore": match.neural_score,
        "uncertainty": match.uncertainty,
        "boundNodes": {k: n.id for k, n in match.bindings.items()},
        "readoutFlops": readout_flops,
    }


def plan_coarse(coarse: dict[str, Any], associator: LowRankTypedAssociator, *, max_steps: int = 1, min_score: float = 0.2) -> list[dict[str, Any]]:
    selected = []
    seen = set()
    for sn in coarse["supernodes"]:
        if len(selected) >= max_steps:
            break
        if sn["score"] < min_score:
            continue
        dec = decode_motif_match(sn["match"], associator)
        sig = f"{dec['kind']}:{json.dumps(dec['payload'], sort_keys=True)}"
        if sig in seen:
            continue
        seen.add(sig)
        selected.append(dec)
    return selected


def plan_multi_step(
    *,
    initial_graph: OmniGraph,
    library: SubgraphLibrary,
    associator: LowRankTypedAssociator,
    goal_predicate: Callable[[OmniGraph], bool],
    horizon: int = 4,
    beam_width: int = 4,
    uncertainty_penalty: float = 0.5,
    output_modes: Sequence[str] | None = None,
) -> dict[str, Any]:
    dynamics = WorldDynamicsModel(associator)
    if goal_predicate(initial_graph):
        return {"steps": [], "predictedStates": [initial_graph], "goalSatisfied": True, "totalValue": 0.0, "totalUncertainty": 0.0, "nodesExpanded": 0}

    beam: list[dict[str, Any]] = [
        {"graph": initial_graph, "steps": [], "states": [initial_graph], "value": 0.0, "uncertainty": 0.0, "sigs": set(), "done": False}
    ]
    nodes_expanded = 0
    best_solved = None

    for _ in range(max(1, horizon)):
        nxt_beam: list[dict[str, Any]] = []
        for st in beam:
            if st["done"]:
                nxt_beam.append(st)
                continue
            nodes_expanded += 1
            embs = associator.propagate(st["graph"], custom_hops=1)
            matches = match_motifs(st["graph"], library, embs, output_modes=output_modes, max_per_motif=3, max_total=beam_width * 3, neural_weight=associator.neural_weight)
            for m in matches:
                dec = decode_motif_match(m, associator)
                sig = f"{dec['motifId']}:{json.dumps(dec['boundNodes'], sort_keys=True)}"
                if sig in st["sigs"]:
                    continue
                nxt_g, changed = dynamics.predict_next_state(st["graph"], m)
                sat = goal_predicate(nxt_g)
                if not changed and not sat:
                    continue
                val = math.log(max(0.05, m.score)) - uncertainty_penalty * m.uncertainty + (5.0 if sat else 0.0)
                cand = {
                    "graph": nxt_g,
                    "steps": [*st["steps"], dec],
                    "states": [*st["states"], nxt_g],
                    "value": st["value"] + val,
                    "uncertainty": st["uncertainty"] + m.uncertainty,
                    "sigs": st["sigs"] | {sig},
                    "done": sat,
                }
                if sat and (best_solved is None or cand["value"] > best_solved["value"]):
                    best_solved = cand
                nxt_beam.append(cand)
        if best_solved is not None or not nxt_beam:
            break
        nxt_beam.sort(key=lambda x: x["value"], reverse=True)
        beam = nxt_beam[:beam_width]

    winner = best_solved or beam[0]
    return {
        "steps": winner["steps"],
        "predictedStates": winner["states"],
        "goalSatisfied": winner["done"],
        "totalValue": round(winner["value"], 4),
        "totalUncertainty": round(winner["uncertainty"], 4),
        "nodesExpanded": nodes_expanded,
    }
