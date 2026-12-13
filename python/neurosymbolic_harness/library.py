"""Pre-Provided + Learnable Subgraph Motif Library (exact wire-compatible mirror of ``ts/src/library.ts``)."""
from __future__ import annotations

import copy
import time
from typing import Any, Sequence

from .graph import OmniGraph, cosine_similarity, hash_text_embedding, l2_normalize


def create_builtin_motifs(dim: int = 32) -> list[dict[str, Any]]:
    def stats(utility: float = 0.7) -> dict[str, Any]:
        return {
            "matches": 0,
            "successes": 0,
            "failures": 0,
            "avgReward": utility,
            "utility": utility,
            "uncertainty": round(1.0 - utility * 0.6, 3),
            "origin": "builtin",
            "prototypeUpdatedByExperience": False,
            "createdAt": 0,
            "updatedAt": 0,
        }

    return [
        {
            "id": "gui-type-into-field",
            "name": "Type Text Into Associated GUI Field",
            "description": "Matches a parsed type/enter/fill command with literal value and prepositional target associated with a UX input.",
            "domain": "gui",
            "priority": 0.94,
            "pattern": {
                "nodes": [
                    {"var": "vp", "types": ["parse_vp"], "modalities": ["parse_tree"]},
                    {"var": "verb", "types": ["parse_v"], "modalities": ["parse_tree"], "guard": 'in(verb.label, ["type","enter","write","fill","input","set"])'},
                    {"var": "val", "types": ["parse_lit", "parse_np"], "modalities": ["parse_tree"]},
                    {"var": "pp", "types": ["parse_pp"], "modalities": ["parse_tree"]},
                    {"var": "field_np", "types": ["parse_np"], "modalities": ["parse_tree"]},
                    {"var": "target", "modalities": ["ux"], "guard": "eq(target.attrs.enabled, true)"},
                ],
                "edges": [
                    {"src": "vp", "dst": "verb", "types": ["syn_verb"]},
                    {"src": "vp", "dst": "val", "types": ["syn_value", "syn_obj"]},
                    {"src": "vp", "dst": "pp", "types": ["syn_pp"]},
                    {"src": "pp", "dst": "field_np", "types": ["syn_target", "syn_prep_obj"]},
                    {"src": "field_np", "dst": "target", "types": ["neural_assoc"], "minWeight": 0.35},
                ],
            },
            "preconditions": ["eq(target.attrs.enabled, true)"],
            "effects": [
                {"op": "set_attr", "targetVar": "target", "key": "value", "value": "{val.label}"},
                {"op": "set_attr", "targetVar": "target", "key": "hasValue", "value": True},
            ],
            "termination": "eq(target.attrs.hasValue, true)",
            "output": {
                "kind": "action",
                "template": {
                    "kind": "type",
                    "text": "{val.label}",
                    "x": "{target.spatial.x}",
                    "y": "{target.spatial.y}",
                    "target": {"interaction": "{target.attrs.interaction}", "label": "{target.label}", "role": "{target.attrs.role}"},
                },
            },
            "prototype": hash_text_embedding("type enter text input field gui", dim),
            "stats": stats(0.88),
        },
        {
            "id": "gui-click-target",
            "name": "Click Associated GUI Control",
            "description": "Matches a parsed click/open/select verb-object phrase associated with an enabled UX control.",
            "domain": "gui",
            "priority": 0.9,
            "pattern": {
                "nodes": [
                    {"var": "vp", "types": ["parse_vp"], "modalities": ["parse_tree"]},
                    {"var": "verb", "types": ["parse_v"], "modalities": ["parse_tree"], "guard": 'in(verb.label, ["click","press","tap","open","launch","select","choose","submit","save","close","focus"])'},
                    {"var": "obj", "types": ["parse_np"], "modalities": ["parse_tree"]},
                    {"var": "target", "modalities": ["ux"], "guard": "eq(target.attrs.enabled, true)"},
                ],
                "edges": [
                    {"src": "vp", "dst": "verb", "types": ["syn_verb"]},
                    {"src": "vp", "dst": "obj", "types": ["syn_obj"]},
                    {"src": "obj", "dst": "target", "types": ["neural_assoc"], "minWeight": 0.35},
                ],
            },
            "preconditions": ["eq(target.attrs.enabled, true)"],
            "effects": [
                {"op": "set_attr", "targetVar": "target", "key": "clicked", "value": True},
                {"op": "set_attr", "targetVar": "target", "key": "activated", "value": True},
            ],
            "termination": "eq(target.attrs.clicked, true)",
            "output": {
                "kind": "action",
                "template": {
                    "kind": "click",
                    "x": "{target.spatial.x}",
                    "y": "{target.spatial.y}",
                    "target": {"interaction": "{target.attrs.interaction}", "label": "{target.label}", "role": "{target.attrs.role}"},
                },
            },
            "prototype": hash_text_embedding("click press open select button gui", dim),
            "stats": stats(0.86),
        },
        {
            "id": "gui-submit-filled-form",
            "name": "Submit Filled Form",
            "description": "Coarse GUI motif: an already-filled input adjacent to an enabled Submit/Save/Send button.",
            "domain": "gui",
            "priority": 0.65,
            "pattern": {
                "nodes": [
                    {"var": "field", "types": ["ux_input"], "modalities": ["ux"], "guard": "eq(field.attrs.hasValue, true)"},
                    {"var": "btn", "types": ["ux_control"], "modalities": ["ux"], "guard": 'and(eq(btn.attrs.enabled, true), or(contains(btn.label, "submit"), contains(btn.label, "save"), contains(btn.label, "send"), contains(btn.label, "confirm")))'},
                ],
                "edges": [{"src": "field", "dst": "btn", "types": ["ux_near"]}],
            },
            "preconditions": ["eq(field.attrs.hasValue, true)", "eq(btn.attrs.enabled, true)"],
            "effects": [
                {"op": "set_attr", "targetVar": "btn", "key": "submitted", "value": True},
                {"op": "set_attr", "targetVar": "field", "key": "submitted", "value": True},
                {"op": "mark_goal_done", "targetVar": "btn"},
            ],
            "termination": "eq(btn.attrs.submitted, true)",
            "output": {
                "kind": "action",
                "template": {"kind": "click", "x": "{btn.spatial.x}", "y": "{btn.spatial.y}", "target": {"interaction": "{btn.attrs.interaction}", "label": "{btn.label}"}},
            },
            "prototype": hash_text_embedding("submit save send form button", dim),
            "stats": stats(0.72),
        },
        {
            "id": "parse-tree-tool-call",
            "name": "Invoke Associated World Tool / Device",
            "description": "Matches a formally parsed verb-object phrase associated with a CommandAGI tool or device node.",
            "domain": "tool",
            "priority": 0.91,
            "pattern": {
                "nodes": [
                    {"var": "vp", "types": ["parse_vp"], "modalities": ["parse_tree"]},
                    {"var": "verb", "types": ["parse_v"], "modalities": ["parse_tree"]},
                    {"var": "obj", "types": ["parse_np"], "modalities": ["parse_tree"]},
                    {"var": "tool", "types": ["tool", "device"], "modalities": ["world"]},
                ],
                "edges": [
                    {"src": "vp", "dst": "verb", "types": ["syn_verb"]},
                    {"src": "vp", "dst": "obj", "types": ["syn_obj"]},
                    {"src": "obj", "dst": "tool", "types": ["neural_assoc"], "minWeight": 0.35},
                ],
            },
            "output": {
                "kind": "tool",
                "template": {"tool": "{tool.attrs.name}", "toolId": "{tool.id}", "args": {"verb": "{verb.label}", "target": "{obj.label}"}},
            },
            "prototype": hash_text_embedding("run invoke execute tool device world", dim),
            "stats": stats(0.85),
        },
        {
            "id": "saccade-to-action",
            "name": "Act On Associated Saccade Fixation",
            "description": "Grounds a parsed phrase or query embedding directly onto a foveated saccade fixation without requiring a UX tree.",
            "domain": "saccade",
            "priority": 0.87,
            "pattern": {
                "nodes": [
                    {"var": "anchor", "types": ["parse_np", "query", "token"], "modalities": ["parse_tree", "custom", "tokens"]},
                    {"var": "fix", "types": ["saccade_fixation"], "modalities": ["saccade"]},
                ],
                "edges": [{"src": "anchor", "dst": "fix", "types": ["neural_assoc"], "minWeight": 0.38}],
            },
            "output": {
                "kind": "action",
                "template": {"kind": "click", "x": "{fix.spatial.x}", "y": "{fix.spatial.y}", "scale": "{fix.spatial.scale}", "target": {"label": "{fix.label}", "fixationId": "{fix.id}"}},
            },
            "prototype": hash_text_embedding("saccade fixation gaze visual target click", dim),
            "stats": stats(0.82),
        },
        {
            "id": "image-patch-localize",
            "name": "Localize Query In Image Tensor Wall",
            "description": "Grounds a query embedding or parsed phrase onto the best-associated spatial patch in a solid wall of image tensors.",
            "domain": "vision",
            "priority": 0.84,
            "pattern": {
                "nodes": [
                    {"var": "anchor", "types": ["query", "parse_np", "token"], "modalities": ["custom", "parse_tree", "tokens"]},
                    {"var": "patch", "types": ["image_patch", "image_region"], "modalities": ["image"]},
                ],
                "edges": [{"src": "anchor", "dst": "patch", "types": ["neural_assoc"], "minWeight": 0.35}],
            },
            "output": {
                "kind": "action",
                "template": {
                    "kind": "click",
                    "x": "{patch.spatial.x}",
                    "y": "{patch.spatial.y}",
                    "target": {"label": "{patch.label}", "patchId": "{patch.id}", "gx": "{patch.attrs.gx}", "gy": "{patch.attrs.gy}"},
                },
            },
            "prototype": hash_text_embedding("image tensor patch localize spatial region", dim),
            "stats": stats(0.8),
        },
        {
            "id": "saccade-foveate-salient",
            "name": "Active-Vision Saccade To Salient Region",
            "description": "Directs the next foveated saccade toward the highest-salience visual patch or peripheral fixation.",
            "domain": "saccade",
            "priority": 0.52,
            "pattern": {
                "nodes": [
                    {"var": "region", "types": ["image_patch", "image_region", "saccade_fixation"], "modalities": ["image", "saccade"], "guard": "gt(region.attrs.salience, 0.15)"}
                ],
                "edges": [],
            },
            "output": {
                "kind": "saccade",
                "template": {"x": "{region.spatial.x}", "y": "{region.spatial.y}", "scale": "{region.spatial.scale}", "salience": "{region.attrs.salience}", "sourceNode": "{region.id}"},
            },
            "prototype": hash_text_embedding("foveate saccade salient visual patch look", dim),
            "stats": stats(0.68),
        },
        {
            "id": "token-sequence-command",
            "name": "Extract Command Pair From Token String Graph",
            "description": "Matches an action token followed by an argument token in a 1D token-embedding string graph.",
            "domain": "language",
            "priority": 0.62,
            "pattern": {
                "nodes": [
                    {"var": "head", "types": ["token"], "modalities": ["tokens"], "guard": 'in(head.attrs.lower, ["click","open","run","find","summarize","reply","emit","say","go","select"])'},
                    {"var": "arg", "types": ["token"], "modalities": ["tokens"]},
                ],
                "edges": [{"src": "head", "dst": "arg", "types": ["next"]}],
            },
            "output": {
                "kind": "tokens",
                "template": {"tokens": ["{head.label}", "{arg.label}"], "text": "{head.label} {arg.label}"},
            },
            "prototype": hash_text_embedding("token sequence command emit reply", dim),
            "stats": stats(0.7),
        },
        {
            "id": "graph-rewrite-associate",
            "name": "Cross-Modal Grounding Graph Rewrite",
            "description": "Emits a structured graph delta linking an abstract language/query node to its grounded perceptual/world target.",
            "domain": "omni",
            "priority": 0.5,
            "fallbackOnly": True,
            "pattern": {
                "nodes": [
                    {"var": "src", "modalities": ["parse_tree", "tokens", "custom"]},
                    {"var": "dst", "modalities": ["ux", "saccade", "image", "world", "motor"]},
                ],
                "edges": [{"src": "src", "dst": "dst", "types": ["neural_assoc"], "minWeight": 0.35}],
            },
            "output": {
                "kind": "graph",
                "template": {"addEdges": [{"src": "{src.id}", "dst": "{dst.id}", "type": "grounded_in"}]},
            },
            "prototype": hash_text_embedding("graph rewrite ground link association", dim),
            "stats": stats(0.65),
        },
        {
            "id": "dialogue-respond",
            "name": "Conversational Dialogue Turn Response",
            "description": "Matches the latest user turn in a multi-turn conversation graph and produces a grounded conversational response.",
            "domain": "dialogue",
            "priority": 0.85,
            "pattern": {
                "nodes": [
                    {"var": "turn", "types": ["dialogue_turn"], "modalities": ["dialogue"], "guard": 'and(eq(turn.attrs.role, "user"), eq(turn.attrs.isLatest, true))'}
                ],
                "edges": [],
            },
            "output": {
                "kind": "dialogue",
                "template": {"role": "assistant", "inReplyTo": "{turn.id}", "isQuestion": "{turn.attrs.isQuestion}", "prompt": "{turn.attrs.text}"},
            },
            "prototype": hash_text_embedding("conversation dialogue chat reply assistant answer", dim),
            "stats": stats(0.8),
        },
        {
            "id": "robot-kinematic-control",
            "name": "Robot Kinematic Joint & Goal Control",
            "description": "Matches a robot joint targeting a goal pose and emits continuous joint delta/velocity control combining symbolic PD error with low-rank neural residual.",
            "domain": "control",
            "priority": 0.89,
            "pattern": {
                "nodes": [
                    {"var": "joint", "types": ["robot_joint"], "modalities": ["motor"]},
                    {"var": "goal", "types": ["robot_goal"], "modalities": ["motor"]},
                ],
                "edges": [{"src": "joint", "dst": "goal", "types": ["targets_goal"]}],
            },
            "output": {
                "kind": "tensor",
                "template": {"controlMode": "{joint.attrs.controlMode}", "jointId": "{joint.id}", "symbolicDelta": "{joint.attrs.error}", "poseDelta": "{goal.attrs.poseDelta}", "dim": 8},
            },
            "prototype": hash_text_embedding("robot joint kinematic motor torque velocity control", dim),
            "stats": stats(0.84),
        },
        {
            "id": "vision-next-frame-predict",
            "name": "Vision Next-Frame Patch Predictor",
            "description": "Matches consecutive spatio-temporal video frame patches linked by temporal_next and extrapolates the next-frame tensor via temporal velocity + neural residual.",
            "domain": "vision",
            "priority": 0.88,
            "pattern": {
                "nodes": [
                    {"var": "prev", "types": ["video_patch"], "modalities": ["video"]},
                    {"var": "curr", "types": ["video_patch_latest"], "modalities": ["video"]},
                ],
                "edges": [{"src": "prev", "dst": "curr", "types": ["temporal_next"]}],
            },
            "output": {
                "kind": "frame",
                "template": {"patchKey": "{curr.attrs.patchKey}", "gx": "{curr.attrs.gx}", "gy": "{curr.attrs.gy}", "prevLuma": "{prev.attrs.luma}", "currLuma": "{curr.attrs.luma}"},
            },
            "prototype": hash_text_embedding("video vision next frame predict motion patch", dim),
            "stats": stats(0.82),
        },
        {
            "id": "text-completion-continue",
            "name": "Text Completion Next-Token Continuation",
            "description": "Matches any trailing token pair in a 1D token-embedding string graph to emit a next-token continuation & context vector.",
            "domain": "language",
            "priority": 0.56,
            "pattern": {
                "nodes": [
                    {"var": "prev", "types": ["token"], "modalities": ["tokens"]},
                    {"var": "last", "types": ["token"], "modalities": ["tokens"]},
                ],
                "edges": [{"src": "prev", "dst": "last", "types": ["next"]}],
            },
            "output": {
                "kind": "tokens",
                "template": {"mode": "completion", "prefix": "{prev.label} {last.label}", "anchorToken": "{last.label}"},
            },
            "prototype": hash_text_embedding("text completion next token continue language", dim),
            "stats": stats(0.68),
        },
        {
            "id": "continuous-control-readout",
            "name": "Continuous Neural Control Tensor Readout",
            "description": "Pools active perceptual/motor subgraph embeddings through the neural readout head to emit a continuous control vector.",
            "domain": "control",
            "priority": 0.48,
            "fallbackOnly": True,
            "pattern": {
                "nodes": [{"var": "state", "modalities": ["motor", "image", "saccade", "world", "ux"]}],
                "edges": [],
            },
            "output": {"kind": "tensor", "template": {"sourceNode": "{state.id}", "dim": 8}},
            "prototype": hash_text_embedding("continuous control motor tensor readout", dim),
            "stats": stats(0.65),
        },
    ]


class SubgraphLibrary:
    def __init__(self, *, dim: int = 32, motifs: Sequence[dict[str, Any]] | None = None, include_builtins: bool = True) -> None:
        self.dim = dim
        self._motifs: dict[str, dict[str, Any]] = {}
        self._induced_seq = 0
        if include_builtins:
            for m in create_builtin_motifs(dim):
                self._motifs[m["id"]] = copy.deepcopy(m)
        for m in motifs or ():
            self._motifs[m["id"]] = copy.deepcopy(m)

    def __len__(self) -> int:
        return len(self._motifs)

    def list(self) -> list[dict[str, Any]]:
        return list(self._motifs.values())

    def get(self, motif_id: str) -> dict[str, Any] | None:
        return self._motifs.get(motif_id)

    def add(self, motif: dict[str, Any]) -> dict[str, Any]:
        c = copy.deepcopy(motif)
        self._motifs[c["id"]] = c
        return c

    def remove(self, motif_id: str) -> bool:
        return self._motifs.pop(motif_id, None) is not None

    def record_outcome(
        self,
        motif_id: str,
        *,
        success: bool,
        reward: float | None = None,
        observed_embedding: Sequence[float] | None = None,
        alpha: float = 0.2,
    ) -> dict[str, Any] | None:
        m = self._motifs.get(motif_id)
        if m is None:
            return None
        r = reward if reward is not None else (1.0 if success else -0.5)
        st = m["stats"]
        st["matches"] += 1
        if success:
            st["successes"] += 1
        else:
            st["failures"] += 1
        st["avgReward"] = (1.0 - alpha) * st["avgReward"] + alpha * r
        total = st["successes"] + st["failures"] + 2
        sr = (st["successes"] + 1) / total
        st["utility"] = max(0.05, min(1.0, 0.6 * sr + 0.4 * max(0.0, min(1.0, (st["avgReward"] + 1.0) / 2.0))))
        st["uncertainty"] = round(((sr * (1.0 - sr)) / (total + 1)) ** 0.5, 4)
        st["updatedAt"] = int(time.time() * 1000)
        if observed_embedding is not None and success:
            prev = m.get("prototype") or [0.0] * self.dim
            nxt = [(1.0 - alpha) * (prev[i] if i < len(prev) else 0.0) + alpha * (observed_embedding[i] if i < len(observed_embedding) else 0.0) for i in range(self.dim)]
            m["prototype"] = l2_normalize(nxt)
            st["prototypeUpdatedByExperience"] = True
        return m

    def induce_motif(
        self,
        *,
        graph: OmniGraph,
        active_node_ids: Sequence[str],
        output: dict[str, Any],
        embeddings: dict[str, list[float]] | None = None,
        name: str | None = None,
        domain: str = "learned",
        reward: float = 1.0,
        priority: float = 0.92,
    ) -> tuple[dict[str, Any], bool]:
        sub = graph.induced_subgraph(active_node_ids)
        sub_nodes = sub.nodes()
        if not sub_nodes:
            raise ValueError("induce_motif: active_node_ids matched no nodes in graph")
        id_to_var: dict[str, str] = {}
        pooled = [0.0] * self.dim
        for i, n in enumerate(sub_nodes):
            id_to_var[n.id] = f"n{i}"
            emb = (embeddings or {}).get(n.id) or n.vec
            if emb:
                for d in range(min(self.dim, len(emb))):
                    pooled[d] += emb[d]

        pat_edges = [
            {
                "src": id_to_var[e.src],
                "dst": id_to_var[e.dst],
                "types": [e.type],
                **({"minWeight": max(0.25, e.weight * 0.65)} if e.type == "neural_assoc" else {}),
            }
            for e in sub.edges()
        ]

        parameterized_vars: set[str] = set()

        def parameterize(val: Any) -> Any:
            if isinstance(val, str):
                for n in sub_nodes:
                    v = id_to_var[n.id]
                    if n.label and val == n.label:
                        parameterized_vars.add(v)
                        return f"{{{v}.label}}"
                    if val == n.id:
                        parameterized_vars.add(v)
                        return f"{{{v}.id}}"
                    if n.attrs.get("interaction") and val == n.attrs["interaction"]:
                        parameterized_vars.add(v)
                        return f"{{{v}.attrs.interaction}}"
                return val
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                for n in sub_nodes:
                    v = id_to_var[n.id]
                    if n.spatial and abs(float(val) - float(n.spatial["x"])) < 1e-4:
                        parameterized_vars.add(v)
                        return f"{{{v}.spatial.x}}"
                    if n.spatial and abs(float(val) - float(n.spatial["y"])) < 1e-4:
                        parameterized_vars.add(v)
                        return f"{{{v}.spatial.y}}"
                return val
            if isinstance(val, list):
                return [parameterize(x) for x in val]
            if isinstance(val, dict):
                return {k: parameterize(v) for k, v in val.items()}
            return val

        param_out = {"kind": output["kind"], "template": parameterize(output["template"])}
        if output.get("witness"):
            param_out["witness"] = output["witness"]

        pat_nodes: list[dict[str, Any]] = []
        for n in sub_nodes:
            v = id_to_var[n.id]
            emb = (embeddings or {}).get(n.id) or n.vec
            pn: dict[str, Any] = {"var": v, "types": [n.type], "modalities": [n.modality]}
            if v not in parameterized_vars and emb:
                pn["prototype"] = l2_normalize(emb[: self.dim])
                pn["minSim"] = 0.25
            pat_nodes.append(pn)
        proto_vec = l2_normalize(pooled)
        sig = self._sig(pat_nodes, pat_edges, param_out["kind"])

        for existing in self._motifs.values():
            if existing["stats"]["origin"] != "induced":
                continue
            if self._sig(existing["pattern"]["nodes"], existing["pattern"]["edges"], existing["output"]["kind"]) == sig:
                if cosine_similarity(existing.get("prototype"), proto_vec) >= 0.88:
                    self.record_outcome(existing["id"], success=reward > 0, reward=reward, observed_embedding=proto_vec)
                    return existing, True

        self._induced_seq += 1
        now = int(time.time() * 1000)
        mid = f"induced_{self._induced_seq}_{now:x}"
        init_succ = 1 if reward > 0 else 0
        init_fail = 0 if reward > 0 else 1
        init_util = max(0.05, min(1.0, 0.6 * ((init_succ + 1) / (init_succ + init_fail + 2)) + 0.4 * max(0.0, min(1.0, (reward + 1.0) / 2.0))))
        motif = {
            "id": mid,
            "name": name or f"Induced {param_out['kind']} motif #{self._induced_seq}",
            "domain": domain,
            "priority": priority,
            "pattern": {"nodes": pat_nodes, "edges": pat_edges},
            "output": param_out,
            "prototype": proto_vec,
            "stats": {
                "matches": 1,
                "successes": init_succ,
                "failures": init_fail,
                "avgReward": reward,
                "utility": init_util,
                "uncertainty": 0.25,
                "origin": "induced",
                "prototypeUpdatedByExperience": True,
                "createdAt": now,
                "updatedAt": now,
            },
        }
        self._motifs[mid] = motif
        return motif, False

    def prune(self, *, min_utility: float = 0.25, min_trials: int = 5, include_builtins: bool = False) -> list[str]:
        removed = []
        for mid, m in list(self._motifs.items()):
            if not include_builtins and m["stats"]["origin"] == "builtin":
                continue
            if m["stats"]["matches"] >= min_trials and m["stats"]["utility"] < min_utility:
                del self._motifs[mid]
                removed.append(mid)
        return removed

    @staticmethod
    def _sig(nodes: list[dict[str, Any]], edges: list[dict[str, Any]], out_kind: str) -> str:
        ns = ",".join(sorted(f"{'|'.join(n.get('modalities') or ())}:{'|'.join(n.get('types') or ())}" for n in nodes))
        es = ",".join(sorted("|".join(e.get("types") or ()) for e in edges))
        return f"{out_kind}::{ns}::{es}"

    def to_json(self) -> dict[str, Any]:
        return {"version": 1, "dim": self.dim, "motifs": [copy.deepcopy(m) for m in self._motifs.values()]}

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> SubgraphLibrary:
        return cls(dim=int(raw.get("dim", 32)), motifs=raw.get("motifs", []), include_builtins=False)
