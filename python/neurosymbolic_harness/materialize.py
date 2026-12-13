"""Graph-to-Code Materializer & Architectural Telemetry Inspector (exact mirror of ``ts/src/materialize.ts``).

Compiles any ``NeurosymbolicHarness`` (coarse symbolic subgraph motifs + embedded
low-rank numerical constants) into readable, standalone Python or TypeScript source code
where every process motif materializes as a semantically named function.
"""
from __future__ import annotations

import json
import re
from typing import Any, Callable

from .harness import NeurosymbolicHarness


def inspect_architecture(harness: NeurosymbolicHarness) -> dict[str, Any]:
    snap = harness.snapshot()
    motifs = harness.library.list()
    builtin = induced = p_nodes = p_edges = guards = preconditions = effects = hand_consts = emp_proto = mod_exp = ind_struct = 0
    domains: dict[str, int] = {}
    outputs: dict[str, int] = {}

    for m in motifs:
        domains[m["domain"]] = domains.get(m["domain"], 0) + 1
        ok = m["output"]["kind"]
        outputs[ok] = outputs.get(ok, 0) + 1
        p_nodes += len(m["pattern"]["nodes"])
        p_edges += len(m["pattern"]["edges"])
        preconditions += len(m.get("preconditions") or ())
        effects += len(m.get("effects") or ())
        if m["pattern"].get("guard"):
            guards += 1
        for pn in m["pattern"]["nodes"]:
            if pn.get("guard"):
                guards += 1
            if pn.get("minSim") is not None:
                hand_consts += 1
        for pe in m["pattern"]["edges"]:
            if pe.get("minWeight") is not None:
                hand_consts += 1
        hand_consts += 1
        plen = len(m.get("prototype") or ())
        if m["stats"]["origin"] == "induced":
            induced += 1
            ind_struct += 1 + len(m["pattern"]["nodes"]) + len(m["pattern"]["edges"]) + len(m.get("effects") or ())
            emp_proto += plen
            mod_exp += 1
        else:
            builtin += 1
            if m["stats"].get("prototypeUpdatedByExperience"):
                emp_proto += plen
                mod_exp += 1
            else:
                hand_consts += plen

    assoc = snap["associator"]
    prov = assoc.get("provenance") or {"assocUpdates": 0, "readoutUpdates": 0, "edgeFactorUpdates": 0}
    neural_enabled = float(assoc.get("neuralWeight", 1.0)) > 0
    ef = assoc.get("edgeFactors") or {}
    ef_params = sum(len(v["u"]) + len(v["v"]) for v in ef.values())
    assoc_params = len(assoc["assocP"]) + len(assoc["assocQ"])
    readout_params = len(assoc["readoutW"])

    init_untrained = 0
    emp_trained = emp_proto
    if neural_enabled:
        if prov.get("assocUpdates", 0) > 0:
            emp_trained += assoc_params
        else:
            init_untrained += assoc_params
        if prov.get("readoutUpdates", 0) > 0:
            emp_trained += readout_params
        else:
            init_untrained += readout_params
        if prov.get("edgeFactorUpdates", 0) > 0:
            emp_trained += ef_params
        else:
            init_untrained += ef_params

    return {
        "id": harness.id,
        "name": harness.name,
        "motifsTotal": len(motifs),
        "motifsBuiltin": builtin,
        "motifsInduced": induced,
        "patternNodesTotal": p_nodes,
        "patternEdgesTotal": p_edges,
        "guardExpressionsTotal": guards,
        "preconditionsTotal": preconditions,
        "effectsTotal": effects,
        "handAuthoredConstants": hand_consts,
        "initializedUntrainedParameters": init_untrained,
        "empiricallyTrainedParameters": emp_trained,
        "inducedSymbolicStructures": ind_struct,
        "provenance": {
            "neuralEnabled": neural_enabled,
            "assocUpdates": int(prov.get("assocUpdates", 0)),
            "readoutUpdates": int(prov.get("readoutUpdates", 0)),
            "edgeFactorUpdates": int(prov.get("edgeFactorUpdates", 0)),
            "motifsModifiedByExperience": mod_exp,
            "motifsAutonomouslyInduced": induced,
            "persistentWorld": harness.persistent_world,
            "defaultHorizon": harness.default_horizon,
        },
        "embeddingDim": assoc["dim"],
        "associatorRank": assoc["rank"],
        "edgeFactorCount": len(ef),
        "domains": domains,
        "outputModalities": outputs,
        "snapshotBytes": len(json.dumps(snap)),
    }


def _snake(text: str) -> str:
    words = [w.lower() for w in re.sub(r"[^A-Za-z0-9]+", " ", text).strip().split() if w]
    out = "_".join(words) or "process_motif"
    return f"m_{out}" if out[0].isdigit() else out


def materialize_to_python(
    harness: NeurosymbolicHarness,
    *,
    semantic_namer: Callable[[dict[str, Any]], dict[str, str]] | None = None,
    module_title: str | None = None,
) -> dict[str, Any]:
    """Compile a NeurosymbolicHarness into standalone Python code with semantically named motif functions."""
    report = inspect_architecture(harness)
    snap = harness.snapshot()
    motifs = harness.library.list()
    used: set[str] = set()
    fns: list[str] = []
    calls: list[str] = []

    lines = [
        f'"""Materialized Neurosymbolic Process Codebase — {module_title or harness.name} ({harness.id})',
        "",
        f"Motifs: {report['motifsTotal']} ({report['motifsBuiltin']} builtin, {report['motifsInduced']} induced)",
        f"Hand-Authored Constants: {report['handAuthoredConstants']} | Untrained Init: {report['initializedUntrainedParameters']} | Empirically Trained: {report['empiricallyTrainedParameters']}",
        '"""',
        "from __future__ import annotations",
        "from neurosymbolic_harness import LowRankTypedAssociator, NeurosymbolicHarness, SubgraphLibrary",
        "",
        f"ARCHITECTURE_REPORT = {report!r}",
        f"EMBEDDED_ASSOCIATOR = {snap['associator']!r}",
        "",
    ]

    for m in motifs:
        named = semantic_namer(m) if semantic_namer else {}
        base = _snake(named.get("fnName") or m.get("name") or m["id"])
        fn = base
        idx = 2
        while fn in used:
            fn = f"{base}_{idx}"
            idx += 1
        used.add(fn)
        fns.append(fn)
        calls.append(f"{fn}()")
        doc = named.get("doc") or m.get("description") or f"Process motif ({m['domain']} -> {m['output']['kind']})"
        proto = [round(float(x), 5) for x in (m.get("prototype") or ())]
        # Emit compiled native Python guard predicate alongside motif specification
        guard_lines = [f"def check_{fn}(bindings: dict) -> bool:"]
        for pn in m["pattern"]["nodes"]:
            v = pn["var"]
            guard_lines.append(f"    if {v!r} not in bindings: return False")
            if pn.get("types"):
                guard_lines.append(f"    if bindings[{v!r}].type not in {tuple(pn['types'])!r}: return False")
            if pn.get("modalities"):
                guard_lines.append(f"    if bindings[{v!r}].modality not in {tuple(pn['modalities'])!r}: return False")
        guard_lines.append("    return True")
        guard_lines.append("")
        lines.extend(guard_lines)
        lines.extend([
            f"def {fn}() -> dict:",
            f'    """{doc}"""',
            f"    prototype_const = {proto!r}",
            "    return {",
            f'        "id": {m["id"]!r},',
            f'        "name": {m["name"]!r},',
            f'        "domain": {m["domain"]!r},',
            f'        "priority": {m["priority"]!r},',
            *(('        "fallbackOnly": True,',) if m.get("fallbackOnly") else ()),
            f'        "pattern": {m["pattern"]!r},',
            f'        "output": {m["output"]!r},',
            '        "prototype": prototype_const,',
            f'        "stats": {m["stats"]!r},',
            "    }",
            "",
        ])

    lines.extend([
        "def create_materialized_harness() -> NeurosymbolicHarness:",
        f"    motifs = [{', '.join(calls)}]",
        f"    library = SubgraphLibrary(dim={report['embeddingDim']}, motifs=motifs, include_builtins=False)",
        "    associator = LowRankTypedAssociator.from_json(EMBEDDED_ASSOCIATOR)",
        f"    return NeurosymbolicHarness(harness_id={harness.id!r}, name={harness.name!r}, confidence_threshold={harness.confidenceThreshold if hasattr(harness, 'confidenceThreshold') else harness.confidence_threshold!r}, library=library, associator=associator)",
        "",
        "def run(inp):",
        "    return create_materialized_harness().decide(inp)",
        "",
    ])
    return {"code": "\n".join(lines), "report": report, "functions": fns}
