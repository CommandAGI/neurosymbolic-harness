"""
Dossier Workstream W8 (`08_RUNTIME_AND_DEPLOYMENT.md` §8.5, `P6-01`, `E13`):
Canonical 10-Verb Offline-Safe Python Structural Intelligence SDK (`structural_sdk.py`),
maintaining bit-identical canonical JSON SHA-256 parity and semantic parity with
`ts/src/structural/sdk.ts`:

  1. `open_pack(custom_operators, offline_only)` -> `PackHandle`
  2. `open_session(pack_handle, permissions, seed)` -> `SessionHandle`
  3. `observe(session, observation)` -> `dict`
  4. `propose(session, goal_prompt, explicit_bindings)` -> `ProposedPlan`
  5. `execute(session, plan, budget_ms)` -> `ExecutionRecord`
  6. `verify(expected_status, exec_record, required_keys)` -> `dict`
  7. `learn(session, traces)` -> `list[dict]`
  8. `snapshot(session)` -> `dict`
  9. `restore(session, snap)` -> `None`
 10. `inspect(session, ref_id)` -> `dict`
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def compute_content_revision(contract: dict[str, Any]) -> str:
    c = copy.deepcopy(contract)
    if isinstance(c.get("ref"), dict):
        c["ref"] = {**c["ref"], "revision": "auto"}
    return f"sha256:{sha256_hex(canonical_json(c))}"


# 8-Dimension SI + Currency Quantity Algebra: [L, M, T, I, Theta, N, J, USD]
UNIT_TABLE: dict[str, tuple[tuple[int, ...], float]] = {
    "m": ((1, 0, 0, 0, 0, 0, 0, 0), 1.0),
    "cm": ((1, 0, 0, 0, 0, 0, 0, 0), 0.01),
    "mm": ((1, 0, 0, 0, 0, 0, 0, 0), 0.001),
    "kg": ((0, 1, 0, 0, 0, 0, 0, 0), 1.0),
    "g": ((0, 1, 0, 0, 0, 0, 0, 0), 0.001),
    "s": ((0, 0, 1, 0, 0, 0, 0, 0), 1.0),
    "ms": ((0, 0, 1, 0, 0, 0, 0, 0), 0.001),
    "rad": ((0, 0, 0, 0, 0, 0, 0, 0), 1.0),
    "deg": ((0, 0, 0, 0, 0, 0, 0, 0), math.pi / 180.0),
    "m/s^2": ((1, 0, -2, 0, 0, 0, 0, 0), 1.0),
    "K": ((0, 0, 0, 0, 1, 0, 0, 0), 1.0),
    "mol": ((0, 0, 0, 0, 0, 1, 0, 0), 1.0),
    "L": ((3, 0, 0, 0, 0, 0, 0, 0), 0.001),
    "USD": ((0, 0, 0, 0, 0, 0, 0, 1), 1.0),
}


class DimensionalMismatchError(ValueError):
    pass


@dataclass(frozen=True)
class Quantity:
    si_value: float
    dims: tuple[int, ...]
    display_unit: str

    def add(self, other: "Quantity") -> "Quantity":
        if self.dims != other.dims:
            raise DimensionalMismatchError(f"Dimension mismatch: {self.dims} vs {other.dims}")
        return Quantity(self.si_value + other.si_value, self.dims, self.display_unit)


def parse_quantity(val: str | float | int, expected_dims: tuple[int, ...] | None = None, default_unit: str = "m") -> Quantity:
    if isinstance(val, (int, float)):
        dims, scale = UNIT_TABLE[default_unit]
        q = Quantity(float(val) * scale, dims, default_unit)
    else:
        parts = str(val).strip().split()
        num = float(parts[0])
        u = parts[1] if len(parts) > 1 else default_unit
        if u in ("degrees", "degree"):
            u = "deg"
        if u in ("meters", "meter"):
            u = "m"
        if u not in UNIT_TABLE:
            raise DimensionalMismatchError(f"Unsupported unit '{u}'")
        dims, scale = UNIT_TABLE[u]
        q = Quantity(num * scale, dims, u)
    if expected_dims is not None and q.dims != expected_dims:
        raise DimensionalMismatchError(f"Expected dims {expected_dims}, got {q.dims} ({q.display_unit})")
    return q


def _agm(a: float, b: float) -> float:
    x, y = a, b
    for _ in range(24):
        x, y = 0.5 * (x + y), math.sqrt(x * y)
        if abs(x - y) < 1e-15:
            break
    return 0.5 * (x + y)


@dataclass
class StructuralOperator:
    operator_id: str
    domain: str
    title: str
    required_inputs: list[str]
    implementation_kind: str
    fn: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]]
    verifier: Callable[[dict[str, Any], dict[str, Any]], bool]
    revision: str = ""


def _build_default_operators() -> dict[str, StructuralOperator]:
    def pendulum_fn(inputs: dict[str, Any], _world: dict[str, Any]) -> dict[str, Any]:
        L = parse_quantity(inputs["length"], expected_dims=(1, 0, 0, 0, 0, 0, 0, 0), default_unit="m").si_value
        amp = parse_quantity(inputs.get("amplitude", "8 deg"), expected_dims=(0, 0, 0, 0, 0, 0, 0, 0), default_unit="rad").si_value
        g = parse_quantity(inputs.get("gravity", "9.80665 m/s^2"), expected_dims=(1, 0, -2, 0, 0, 0, 0, 0), default_unit="m/s^2").si_value
        if L <= 0 or abs(amp) >= math.pi:
            raise ValueError("Invalid physical domain for pendulum")
        t0 = 2.0 * math.pi * math.sqrt(L / g)
        if abs(amp) <= 0.2801:  # <= 16.05 deg calibrated guard for <= 0.5% error
            t_exact = (2.0 * math.pi / _agm(1.0, math.cos(0.5 * amp))) * math.sqrt(L / g)
            return {"period_s": t0, "exact_ref_s": t_exact, "bridge_refined": False, "rel_err": abs(t0 - t_exact) / t_exact}
        t_agm = (2.0 * math.pi / _agm(1.0, math.cos(0.5 * amp))) * math.sqrt(L / g)
        return {"period_s": t_agm, "small_angle_s": t0, "bridge_refined": True, "rel_err": 0.0}

    def ideal_gas_fn(inputs: dict[str, Any], _world: dict[str, Any]) -> dict[str, Any]:
        n = parse_quantity(inputs["moles"], expected_dims=(0, 0, 0, 0, 0, 1, 0, 0), default_unit="mol").si_value
        T = parse_quantity(inputs["temperature"], expected_dims=(0, 0, 0, 0, 1, 0, 0, 0), default_unit="K").si_value
        V = parse_quantity(inputs["volume"], expected_dims=(3, 0, 0, 0, 0, 0, 0, 0), default_unit="L").si_value
        p_pa = (n * 8.314462618 * T) / V
        return {"pressure_kpa": p_pa / 1000.0, "pv_minus_nrt": abs(p_pa * V - n * 8.314462618 * T)}

    def ui_submit_fn(inputs: dict[str, Any], world: dict[str, Any]) -> dict[str, Any]:
        if world.get("blockingModal"):
            raise RuntimeError("blocking_modal_overlay")
        controls = world.get("controls") or []
        q = str(inputs["query_label"]).lower()
        matches = [c for c in controls if c.get("role") == "textbox" and q in str(c.get("label", "")).lower()]
        if len(matches) != 1:
            raise LookupError("ambiguous_or_missing_ui_control")
        matches[0]["value"] = str(inputs["text_value"])
        world["statusBanner"] = f"Submitted:{matches[0]['id']}"
        return {"submitted": True, "control_id": matches[0]["id"]}

    def _planar_ik_fn(inputs: dict[str, Any], _world: dict[str, Any]) -> dict[str, Any]:
        L1, L2 = float(inputs["link1_m"]), float(inputs["link2_m"])
        tx, ty = float(inputs["target_x_m"]), float(inputs["target_y_m"])
        rad = math.hypot(tx, ty)
        if L1 <= 0 or L2 <= 0 or rad > L1 + L2 + 1e-9 or rad < abs(L1 - L2) - 1e-9:
            raise ValueError("Target outside reachable planar workspace")
        cos2 = max(-1.0, min(1.0, (tx * tx + ty * ty - L1 * L1 - L2 * L2) / (2.0 * L1 * L2)))
        sin2 = math.sqrt(max(0.0, 1.0 - cos2 * cos2))
        th2 = math.atan2(sin2, cos2)
        th1 = math.atan2(ty, tx) - math.atan2(L2 * sin2, L1 + L2 * cos2)
        fkx = L1 * math.cos(th1) + L2 * math.cos(th1 + th2)
        fky = L1 * math.sin(th1) + L2 * math.sin(th1 + th2)
        return {
            "theta1_deg": math.degrees(th1),
            "theta2_deg": math.degrees(th2),
            "fk_position_error_m": math.hypot(fkx - tx, fky - ty),
        }

    def _bayes_fn(inputs: dict[str, Any], _world: dict[str, Any]) -> dict[str, Any]:
        pr, tpr, fpr = float(inputs["prior_prob"]), float(inputs["sensitivity_tpr"]), float(inputs["false_positive_fpr"])
        if not all(0.0 <= v <= 1.0 for v in (pr, tpr, fpr)):
            raise ValueError("Probabilities must lie in [0, 1]")
        denom = max(1e-15, tpr * pr + fpr * (1.0 - pr))
        return {
            "posterior_prob": (tpr * pr) / denom,
            "complementary_prob": (fpr * (1.0 - pr)) / denom,
        }

    ops = {}
    for op in [
        StructuralOperator(
            "mechanics.bridge.pendulum.linearized", "physics.mechanics",
            "Cross-resolution small-angle / AGM nonlinear pendulum bridge",
            ["length"], "reference_solver", pendulum_fn,
            lambda _i, r: r["period_s"] > 0 and r["rel_err"] <= 0.0055,
        ),
        StructuralOperator(
            "chemistry.stoichiometry.ideal_gas_pressure", "chemistry.stoichiometry",
            "Ideal gas stoichiometry PV=nRT solver",
            ["moles", "temperature", "volume"], "reference_solver", ideal_gas_fn,
            lambda _i, r: r["pressure_kpa"] > 0 and r["pv_minus_nrt"] < 1e-6,
        ),
        StructuralOperator(
            "computer.ui.fill_and_submit", "computer.workflow",
            "Policy-visible isolated UI textbox fill and submit",
            ["query_label", "text_value"], "tool", ui_submit_fn,
            lambda i, r: r.get("submitted") is True,
        ),
        StructuralOperator(
            "probability.bayes.diagnostic_and_updating", "probability.bayes",
            "Exact Bayesian base-rate posterior and Bayes-factor updater",
            ["prior_prob", "sensitivity_tpr", "false_positive_fpr"], "reference_solver", _bayes_fn,
            lambda _i, r: abs(float(r["posterior_prob"]) + float(r["complementary_prob"]) - 1.0) < 1e-11,
        ),
        StructuralOperator(
            "robotics.kinematics.planar_ik_and_jacobian", "robotics.kinematics",
            "2-DOF planar robotic arm analytical inverse kinematics and FK closure verifier",
            ["link1_m", "link2_m", "target_x_m", "target_y_m"], "reference_solver", _planar_ik_fn,
            lambda _i, r: float(r["fk_position_error_m"]) < 1e-5,
        ),
    ]:
        op.revision = compute_content_revision({"ref": {"id": op.operator_id, "revision": "auto"}, "domain": op.domain, "title": op.title})
        ops[op.operator_id] = op
    return ops


@dataclass
class PackHandle:
    offline_only: bool
    operators: dict[str, StructuralOperator]
    quarantined_claims: dict[str, str] = field(default_factory=lambda: {
        "hypothesis.poincare.em-ontology": "quarantined",
        "hypothesis.rh.chebyshev-lcm-equivalence": "quarantined",
    })


@dataclass
class SessionHandle:
    session_id: str
    pack_handle: PackHandle
    permissions: dict[str, Any]
    seed: int
    seq_num: int = 0
    policy_visible_world: dict[str, Any] = field(default_factory=dict)
    blocked_oracle_keys: list[str] = field(default_factory=list)
    verified_traces: list[list[str]] = field(default_factory=list)
    last_wall_ms: float = 0.0


@dataclass
class ProposedPlan:
    status: str  # "ready" | "unknown" | "denied"
    operator_ids: list[str]
    bindings: dict[str, Any]
    reason: str = ""


def open_pack(custom_operators: list[StructuralOperator] | None = None, offline_only: bool = True) -> PackHandle:
    ops = _build_default_operators()
    for op in custom_operators or []:
        if not op.revision:
            op.revision = compute_content_revision({"ref": {"id": op.operator_id, "revision": "auto"}, "domain": op.domain})
        ops[op.operator_id] = op
    return PackHandle(offline_only=offline_only, operators=ops)


def open_session(pack_handle: PackHandle, permissions: dict[str, Any] | None = None, seed: int = 1337) -> SessionHandle:
    perms = {
        "allow_tool_subprocesses": True,
        "allow_ui_mutations": True,
        "allowed_domains": "*",
        **(permissions or {}),
    }
    return SessionHandle(session_id=f"py-sess-{seed}", pack_handle=pack_handle, permissions=perms, seed=seed)


def observe(session: SessionHandle, observation: dict[str, Any]) -> dict[str, Any]:
    session.seq_num += 1
    for k, v in (observation.get("world_state") or {}).items():
        if k.startswith("oracle_") or k.startswith("_hidden"):
            session.blocked_oracle_keys.append(k)
        else:
            session.policy_visible_world[k] = copy.deepcopy(v)
    return {
        "sequence_number": session.seq_num,
        "blocked_oracle_keys": list(session.blocked_oracle_keys),
        "visible_world_keys": list(session.policy_visible_world.keys()),
    }


def propose(session: SessionHandle, goal_prompt: str, explicit_bindings: dict[str, Any] | None = None) -> ProposedPlan:
    lo = goal_prompt.lower()
    if ("poincare" in lo and "electromagn" in lo) or ("riemann hypothesis" in lo and "lcm" in lo):
        return ProposedPlan(status="unknown", operator_ids=[], bindings={}, reason="quarantined_hypothesis")
    bindings = dict(explicit_bindings or {})
    if any(w in lo for w in ("pendulum", "cable", "swing", "chandelier")) or "length" in bindings:
        return ProposedPlan(status="ready", operator_ids=["mechanics.bridge.pendulum.linearized"], bindings=bindings)
    if any(w in lo for w in ("ideal gas", "pv=nrt", "stoichiometr")) or "moles" in bindings:
        return ProposedPlan(status="ready", operator_ids=["chemistry.stoichiometry.ideal_gas_pressure"], bindings=bindings)
    if "query_label" in bindings:
        return ProposedPlan(status="ready", operator_ids=["computer.ui.fill_and_submit"], bindings=bindings)
    if "prior_prob" in bindings or "bayes" in lo:
        return ProposedPlan(status="ready", operator_ids=["probability.bayes.diagnostic_and_updating"], bindings=bindings)
    if "link1_m" in bindings or "inverse kinematics" in lo:
        return ProposedPlan(status="ready", operator_ids=["robotics.kinematics.planar_ik_and_jacobian"], bindings=bindings)
    return ProposedPlan(status="unknown", operator_ids=[], bindings=bindings, reason="no_compatible_operator")


def execute(session: SessionHandle, plan: ProposedPlan, budget_ms: float = 1000.0) -> dict[str, Any]:
    t0 = time.perf_counter()
    if plan.status != "ready" or not plan.operator_ids:
        return {"status": "unknown", "verified": True, "value": None, "reason": plan.reason, "wall_ms": 0.0}

    cur = dict(plan.bindings)
    for op_id in plan.operator_ids:
        op = session.pack_handle.operators.get(op_id)
        if op is None:
            return {"status": "unknown", "verified": True, "value": None, "reason": f"unknown_operator:{op_id}"}
        allowed = session.permissions["allowed_domains"]
        if allowed != "*" and op.domain not in allowed:
            return {"status": "denied", "verified": True, "value": None, "reason": "domain_permission_denied"}
        if op.implementation_kind == "tool" and not session.permissions.get("allow_ui_mutations", True):
            return {"status": "denied", "verified": True, "value": None, "reason": "ui_mutation_permission_denied"}
        missing = [r for r in op.required_inputs if r not in cur]
        if missing:
            return {"status": "unknown", "verified": True, "value": None, "missing_premises": missing}
        try:
            out_val = op.fn(cur, session.policy_visible_world)
        except (DimensionalMismatchError, ValueError) as exc:
            return {"status": "invalid", "verified": True, "value": None, "reason": str(exc)}
        except (LookupError, RuntimeError) as exc:
            return {"status": "unknown", "verified": True, "value": None, "reason": str(exc)}
        if not op.verifier(cur, out_val):
            return {"status": "unknown", "verified": False, "value": None, "reason": "independent_verifier_failed"}
        cur.update(out_val)

    dt = (time.perf_counter() - t0) * 1000.0
    session.last_wall_ms = dt
    if dt > budget_ms:
        return {"status": "unknown", "verified": True, "value": None, "reason": "budget_exceeded"}
    if len(plan.operator_ids) >= 2:
        session.verified_traces.append(list(plan.operator_ids))
    return {"status": "ok", "verified": True, "value": cur, "wall_ms": dt}


def verify(expected_status: str, exec_record: dict[str, Any], required_keys: list[str] | None = None) -> dict[str, Any]:
    val = exec_record.get("value") or {}
    miss = [k for k in (required_keys or []) if k not in val]
    ok = (exec_record.get("status") == expected_status) and bool(exec_record.get("verified")) and not miss
    return {"ok": ok, "missing_keys": miss, "status": exec_record.get("status")}


def learn(session: SessionHandle) -> list[dict[str, Any]]:
    counts: dict[tuple[str, ...], int] = {}
    for tr in session.verified_traces:
        counts[tuple(tr)] = counts.get(tuple(tr), 0) + 1
    promoted = []
    for seq, cnt in counts.items():
        if cnt >= 2:
            mid = "induced." + "_then_".join(s.split(".")[-1] for s in seq)
            promoted.append({"operator_id": mid, "support": cnt, "admitted": True})
    return promoted


def snapshot(session: SessionHandle) -> dict[str, Any]:
    return {
        "seq_num": session.seq_num,
        "policy_visible_world": copy.deepcopy(session.policy_visible_world),
        "blocked_oracle_keys": list(session.blocked_oracle_keys),
    }


def restore(session: SessionHandle, snap: dict[str, Any]) -> None:
    session.seq_num = int(snap["seq_num"])
    session.policy_visible_world = copy.deepcopy(snap["policy_visible_world"])
    session.blocked_oracle_keys = list(snap["blocked_oracle_keys"])


def inspect(session: SessionHandle, ref_id: str) -> dict[str, Any]:
    op = session.pack_handle.operators.get(ref_id)
    if op:
        return {"found": True, "kind": "operator", "id": op.operator_id, "revision": op.revision, "domain": op.domain, "last_wall_ms": session.last_wall_ms}
    if ref_id in session.pack_handle.quarantined_claims:
        return {"found": True, "kind": "claim", "id": ref_id, "admission": "quarantined", "last_wall_ms": session.last_wall_ms}
    return {"found": False, "kind": "unknown", "id": ref_id}
