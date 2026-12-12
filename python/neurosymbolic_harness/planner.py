"""Neurosymbolic Subgraph Matcher, Graph Coarsener & Coarse Symbolic Planner (mirror of ``ts/src/planner.ts``)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from .expr import evaluate_expr, fill_template
from .graph import GraphNode, OmniGraph, cosine_similarity, l2_normalize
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
        empty = False
        for pn in p_nodes:
            types = pn.get("types") or []
            mods = pn.get("modalities") or []
            if len(types) == 1:
                pool = graph.nodes_by_type(types[0])
            elif len(mods) == 1:
                pool = graph.nodes_by_modality(mods[0])
            else:
                pool = all_nodes
            cands = []
            for node in pool:
                ok, sim = _node_matches(node, pn, embeddings)
                if ok:
                    cands.append((node, sim))
            if not cands:
                empty = True
                break
            cands.sort(key=lambda pair: pair[1] + float(pair[0].attrs.get("salience", 0.0)) * 0.5, reverse=True)
            cands_map[pn["var"]] = cands[:32]
        if empty:
            continue

        ordered = sorted(p_nodes, key=lambda pn: len(cands_map[pn["var"]]))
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
                proto_sim = max(0.0, (cosine_similarity(pooled, proto) + 1.0) / 2.0) if proto else 0.7
                sal_mean = sum(float(bindings[pn["var"]].attrs.get("salience", 0.0)) for pn in p_nodes) / len(p_nodes)

                sym_score = min(1.0, 0.7 + 0.3 * float(motif["stats"]["utility"]))
                neu_score = min(1.0, 0.55 * mean_ew + 0.25 * mean_sim + 0.2 * proto_sim + 0.15 * sal_mean)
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
                        pooled_embedding=pooled,
                    )
                )
                return

            pvar = ordered[idx]["var"]
            bound_edges = [pe for pe in p_edges if (pe["src"] == pvar and pe["dst"] in bindings) or (pe["dst"] == pvar and pe["src"] in bindings)]
            for node, sim in cands_map[pvar]:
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


def coarsen_graph(fine_graph: OmniGraph, matches: Sequence[MotifMatch]) -> dict[str, Any]:
    coarse = OmniGraph(
        graph_id=f"{fine_graph.id}:coarse",
        meta={"coarse": True, "sourceFineNodes": fine_graph.node_count, "sourceFineEdges": fine_graph.edge_count},
    )
    supernodes = []
    for i, m in enumerate(matches):
        sid = f"m_{i}_{m.motif['id']}"
        sn = {
            "id": sid,
            "motifId": m.motif["id"],
            "motifName": m.motif["name"],
            "outputKind": m.motif["output"]["kind"],
            "score": m.score,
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
            attrs={"motifId": m.motif["id"], "outputKind": m.motif["output"]["kind"], "score": m.score, "coveredCount": len(m.node_ids)},
        )

    for i in range(len(supernodes)):
        set_a = set(supernodes[i]["coveredNodeIds"])
        for j in range(i + 1, len(supernodes)):
            shared = sum(1 for nid in supernodes[j]["coveredNodeIds"] if nid in set_a)
            if shared > 0:
                coarse.add_edge(supernodes[i]["id"], supernodes[j]["id"], "shares_support", weight=shared / max(1, min(len(set_a), len(supernodes[j]["coveredNodeIds"]))))

    dense = fine_graph.node_count * fine_graph.node_count
    cn = coarse.node_count
    return {
        "graph": coarse,
        "supernodes": supernodes,
        "rankMetrics": {
            "fineNodes": fine_graph.node_count,
            "fineEdges": fine_graph.edge_count,
            "fineDensePairs": dense,
            "coarseNodes": cn,
            "coarseEdges": coarse.edge_count,
            "effectiveRankReduction": round(max(1, dense) / max(1, cn), 2),
        },
    }


def decode_motif_match(match: MotifMatch, associator: LowRankTypedAssociator) -> dict[str, Any]:
    filled = fill_template(match.motif["output"]["template"], match.bindings)
    kind = match.motif["output"]["kind"]
    if kind == "tensor":
        od = int(filled.get("dim", 8))
        vals = [round(v, 5) for v in associator.project_output_tensor(match.pooled_embedding, od)]
        if isinstance(filled.get("symbolicDelta"), (int, float)) and vals:
            vals[0] = round(0.8 * float(filled["symbolicDelta"]) + 0.2 * vals[0], 5)
        filled["values"] = vals
    elif kind == "frame":
        prev_l = float(filled.get("prevLuma", 0.0))
        curr_l = float(filled.get("currLuma", 0.0))
        nres = [round(v, 5) for v in associator.project_output_tensor(match.pooled_embedding, 4)]
        vel = curr_l - prev_l
        filled["velocity"] = round(vel, 5)
        filled["predictedLuma"] = round(max(0.0, min(1.0, curr_l + vel + 0.05 * nres[0])), 5)
        filled["neuralResidual"] = nres
    elif kind == "dialogue":
        prompt = str(filled.get("prompt", "")).strip()
        is_q = bool(filled.get("isQuestion", False))
        filled["text"] = f'Grounded response to "{prompt}" (motif={match.motif["id"]}, confidence={match.score})' if is_q else f'Acknowledged: "{prompt}"'
    elif kind == "tokens" and filled.get("mode") == "completion":
        filled["continuationEmbedding"] = [round(v, 5) for v in associator.project_output_tensor(match.pooled_embedding, 4)]
        filled["completion"] = f'{str(filled.get("prefix", "")).strip()} ...'
    return {
        "kind": match.motif["output"]["kind"],
        "payload": filled,
        "motifId": match.motif["id"],
        "motifName": match.motif["name"],
        "score": match.score,
        "symbolicScore": match.symbolic_score,
        "neuralScore": match.neural_score,
        "boundNodes": {k: n.id for k, n in match.bindings.items()},
    }


def plan_coarse(
    coarse: dict[str, Any],
    associator: LowRankTypedAssociator,
    *,
    max_steps: int = 1,
    min_score: float = 0.2,
) -> list[dict[str, Any]]:
    import json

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
