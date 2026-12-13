"""Comprehensive Python + Cross-Runtime Interop tests for ``neurosymbolic_harness``."""
from __future__ import annotations

import json
import pathlib
import subprocess

from neurosymbolic_harness import (
    NeurosymbolicHarness,
    OmniGraph,
    create_variant,
    from_image_tensor,
    from_parse_tree,
    from_saccade_graph,
    from_token_string,
    inspect_architecture,
    materialize_to_python,
)


def test_image_tensor_wall_saccade_and_localization():
    h, w, c = 8, 8, 3
    pixels = [0.05] * (h * w * c)
    idx = (3 * w + 5) * c
    pixels[idx : idx + 3] = [0.95, 0.15, 0.1]

    g = from_image_tensor(pixels, height=h, width=w, channels=c, pyramid_levels=2)
    stats = g.effective_rank_stats()
    assert stats["nodeCount"] > 64
    assert stats["sparseEdgeReduction"] > 10
    assert stats["spectralEffectiveRank"] >= 1.0

    harness = NeurosymbolicHarness()
    sac = harness.decide({"image": {"data": pixels, "height": h, "width": w, "channels": c, "pyramidLevels": 1}})
    assert sac["source"] == "neurosymbolic"
    assert sac["output"]["kind"] == "saccade"

    target = g.get_node("p_5_3")
    assert target is not None and target.vec is not None
    loc = harness.decide({
        "image": {"data": pixels, "height": h, "width": w, "channels": c, "pyramidLevels": 1},
        "queryEmbedding": target.vec,
        "queryLabel": "bright target",
    })
    assert loc["output"]["kind"] == "action"
    assert loc["output"]["payload"]["x"] == 5.5
    assert loc["output"]["payload"]["y"] == 3.5


def test_saccade_graph_and_parse_tree_and_tokens():
    target_emb = [0.0] * 32
    target_emb[2] = 1.0
    bg_emb = [0.0] * 32
    bg_emb[14] = 1.0

    sg = from_saccade_graph([
        {"id": "f0", "x": 50, "y": 50, "scale": 1, "t": 0, "embedding": bg_emb, "label": "bg"},
        {"id": "f1", "x": 320, "y": 240, "scale": 2, "t": 1, "embedding": target_emb, "label": "buy button"},
    ])
    assert any(e.type == "saccade_next" for e in sg.edges())

    harness = NeurosymbolicHarness()
    dec = harness.decide({
        "saccades": [
            {"id": "f0", "x": 50, "y": 50, "scale": 1, "t": 0, "embedding": bg_emb, "label": "bg"},
            {"id": "f1", "x": 320, "y": 240, "scale": 2, "t": 1, "embedding": target_emb, "label": "buy button"},
        ],
        "queryEmbedding": target_emb,
    })
    assert dec["output"]["kind"] == "action"
    assert dec["output"]["payload"]["x"] == 320.0
    assert dec["output"]["payload"]["y"] == 240.0

    tg = from_token_string("run benchmark suite now")
    assert any(e.type == "skip_2" for e in tg.edges())
    tdec = harness.decide({"tokens": "run benchmark"})
    assert tdec["output"]["kind"] == "tokens"
    assert tdec["output"]["payload"]["text"] == "run benchmark"

    pt = from_parse_tree('Type "alpha" into the Email field')
    assert any(n.label == "alpha" for n in pt.nodes_by_type("parse_lit"))

    ux_dec = harness.decide({
        "sentence": 'Type "alpha" into the Email field',
        "ux": {
            "nodes": [
                {"id": "inp_email", "role": "textbox", "label": "Email field", "bounds": {"x": 100, "y": 50, "width": 200, "height": 30}}
            ]
        },
    })
    assert ux_dec["output"]["kind"] == "action"
    assert ux_dec["output"]["payload"]["kind"] == "type"
    assert ux_dec["output"]["payload"]["text"] == "alpha"


def test_cross_runtime_python_to_typescript_library_interop(tmp_path: pathlib.Path):
    """Induce a motif in Python, export snapshot JSON, load and run it verbatim in TypeScript/Node!"""
    harness = NeurosymbolicHarness()
    demo = OmniGraph("demo")
    demo.add_node("sensor_a", "thermal_alert", modality="world", label="overheat_bay_1", attrs={"temp": 92}, vec=[1.0] + [0.0] * 31)
    demo.add_node("valve_a", "coolant_valve", modality="world", label="valve_bay_1", vec=[0.0, 1.0] + [0.0] * 30)
    demo.add_edge("sensor_a", "valve_a", "cooled_by", weight=1.0)

    motif, merged = harness.library.induce_motif(
        graph=demo,
        active_node_ids=["sensor_a", "valve_a"],
        output={"kind": "tool", "template": {"tool": "open_valve", "valve": "valve_bay_1", "alert": "overheat_bay_1"}},
        name="Auto-cool thermal alert",
        domain="industrial",
    )
    assert not merged

    snap_file = tmp_path / "snapshot.json"
    snap_file.write_text(json.dumps(harness.snapshot()), encoding="utf-8")

    repo_root = pathlib.Path(__file__).resolve().parents[2]
    node_script = f"""
    import {{ readFileSync }} from 'node:fs';
    import {{ NeurosymbolicHarness, OmniGraph }} from '{(repo_root / 'ts' / 'dist' / 'index.js').as_posix()}';
    const snap = JSON.parse(readFileSync({json.dumps(str(snap_file))}, 'utf8'));
    const h = NeurosymbolicHarness.restore(snap);
    const g = new OmniGraph({{ id: 'live' }});
    g.addNode({{ id: 's2', type: 'thermal_alert', modality: 'world', label: 'overheat_bay_7', vec: [1, ...Array(31).fill(0)] }});
    g.addNode({{ id: 'v2', type: 'coolant_valve', modality: 'world', label: 'valve_bay_7', vec: [0, 1, ...Array(30).fill(0)] }});
    g.addEdge({{ src: 's2', dst: 'v2', type: 'cooled_by', weight: 1 }});
    const dec = await h.decide(g);
    console.log(JSON.stringify(dec.output));
    """
    proc = subprocess.run(["node", "--input-type=module", "-e", node_script], capture_output=True, text=True, check=True)
    out = json.loads(proc.stdout.strip())
    assert out["kind"] == "tool"
    assert out["payload"]["tool"] == "open_valve"
    assert out["payload"]["valve"] == "valve_bay_7"
    assert out["payload"]["alert"] == "overheat_bay_7"
    assert out["motifId"] == motif["id"]


def test_materialize_to_executable_python_module():
    h = NeurosymbolicHarness()
    rep = inspect_architecture(h)
    assert rep["motifsTotal"] == 14
    assert rep["handAuthoredConstants"] > 0
    assert rep["initializedUntrainedParameters"] > 0
    assert rep["empiricallyTrainedParameters"] == 0

    mat = materialize_to_python(h, module_title="Compiled Cognitive Codebase")
    ns: dict = {}
    exec(mat["code"], ns)
    dec = ns["run"]({
        "sentence": "Click the Save button",
        "ux": {"nodes": [{"id": "b1", "role": "button", "label": "Save", "bounds": {"x": 20, "y": 40, "width": 80, "height": 30}}]},
    })
    assert dec["output"]["kind"] == "action"
    assert dec["output"]["payload"]["kind"] == "click"
    assert dec["output"]["payload"]["x"] == 60.0


def test_text_completion_conversation_robot_control_and_video_next_frame():
    h = NeurosymbolicHarness()

    comp = h.decide({"tokens": "neural graph symbolic"})
    assert comp["output"]["kind"] == "tokens"
    assert comp["output"]["payload"]["mode"] == "completion"

    dlg = h.decide({"conversation": [{"role": "user", "text": "Can you deploy staging?"}]})
    assert dlg["output"]["kind"] == "dialogue"
    assert dlg["output"]["payload"]["isQuestion"] is True

    rob = h.decide({
        "robot": {
            "controlMode": "torque",
            "joints": [{"id": "j0", "position": 0.1, "target": 0.8}],
            "goalPose": [0.4, 0.2, 0.5],
        }
    })
    assert rob["output"]["kind"] == "tensor"
    assert rob["output"]["payload"]["controlMode"] == "torque"
    assert len(rob["output"]["payload"]["values"]) == 8

    vid = h.decide({
        "video": [
            {"height": 4, "width": 4, "channels": 1, "data": [0.2] * 16},
            {"height": 4, "width": 4, "channels": 1, "data": [0.45] * 16},
        ]
    })
    assert vid["output"]["kind"] == "frame"
    assert vid["output"]["payload"]["predictedLuma"] > 0.6


def test_variants_provenance_and_multistep_counterfactual_planning():
    small = create_variant("small")
    s_rep = inspect_architecture(small)
    assert s_rep["initializedUntrainedParameters"] == 0
    assert s_rep["empiricallyTrainedParameters"] == 0

    large = create_variant("large")
    ux = {
        "nodes": [
            {"id": "inp_email", "role": "textbox", "label": "Email field", "value": "", "bounds": {"x": 100, "y": 100, "width": 220, "height": 32}},
            {"id": "btn_submit", "role": "button", "label": "Submit", "bounds": {"x": 180, "y": 150, "width": 100, "height": 32}},
        ]
    }
    dec = large.decide(
        {"sentence": 'Type "bob@example.com" into the Email field', "ux": ux},
        goal_predicate=lambda g: bool((g.get_node("ux:btn_submit") and g.get_node("ux:btn_submit").attrs.get("submitted") is True)),
        horizon=4,
    )
    assert dec["plan"]["goalSatisfied"] is True
    assert len(dec["plan"]["steps"]) == 2
    assert dec["plan"]["steps"][0]["payload"]["kind"] == "type"
    assert dec["plan"]["steps"][1]["payload"]["kind"] == "click"



