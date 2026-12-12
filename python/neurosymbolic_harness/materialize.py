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
    builtin = induced = p_nodes = p_edges = guards = hand_consts = induced_proto = 0
    domains: dict[str, int] = {}
    outputs: dict[str, int] = {}

    for m in motifs:
        domains[m["domain"]] = domains.get(m["domain"], 0) + 1
        ok = m["output"]["kind"]
        outputs[ok] = outputs.get(ok, 0) + 1
        p_nodes += len(m["pattern"]["nodes"])
        p_edges += len(m["pattern"]["edges"])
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
        if m["stats"]["origin"] == "induced":
            induced += 1
            induced_proto += len(m.get("prototype") or ())
        else:
            builtin += 1
            hand_consts += len(m.get("prototype") or ())

    assoc = snap["associator"]
    ef = assoc.get("edgeFactors") or {}
    ef_params = sum(len(v["u"]) + len(v["v"]) for v in ef.values())
    learned = len(assoc["assocP"]) + len(assoc["assocQ"]) + len(assoc["readoutW"]) + ef_params + induced_proto

    return {
        "id": harness.id,
        "name": harness.name,
        "motifsTotal": len(motifs),
        "motifsBuiltin": builtin,
        "motifsInduced": induced,
        "patternNodesTotal": p_nodes,
        "patternEdgesTotal": p_edges,
        "guardExpressionsTotal": guards,
        "handAuthoredConstants": hand_consts,
        "learnedParameters": learned,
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
        f"Hand-Authored Constants: {report['handAuthoredConstants']} | Learned Parameters: {report['learnedParameters']}",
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
