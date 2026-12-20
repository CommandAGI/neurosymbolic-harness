import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 260.1: Barenblatt Cohesive Fracture Energy (#467) & Drucker-Prager Yield Demand (#468) Epistemic Audit, Repair & Follow-Ups", async () => {
  const engBb = new EpistemicComprehensionEngine();
  const rBb = await engBb.ingest(
    "A cohesive Barenblatt interface zone has cohesive shape factor 0.5, peak cohesive traction 80 MPa, and critical separation 0.15 mm. Barenblatt cohesive fracture energy is 14.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rBb.verdict, "UNDERSTOOD");
  assert.match(rBb.markdownSummary, /\b6\b/);
  assert.equal((await engBb.tryResolveClarificationAsync("Barenblatt cohesive fracture energy is 6"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engBb.tryAnswerFollowUp("What is the Barenblatt rectangular upper work?")?.answer ?? "", /\*\*12 kJ\/m2\*\*/);

  const engDp = new EpistemicComprehensionEngine();
  const rDp = await engDp.ingest(
    "A pressure-sensitive Drucker geomaterial element has octahedral shear invariant 85 MPa, friction pressure sensitivity 0.25, and first stress invariant -140 MPa. Drucker equivalent cohesive demand is 120.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rDp.verdict, "UNDERSTOOD");
  assert.match(rDp.markdownSummary, /\b50\b/);
  assert.equal((await engDp.tryResolveClarificationAsync("Drucker equivalent cohesive demand is 50"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engDp.tryAnswerFollowUp("What is the Drucker hydrostatic confinement term?")?.answer ?? "", /\*\*-35 MPa\*\*/);
});

test("Wave 260.2: Symplectic Thom Conjecture & Kronheimer-Mrowka Property P Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(
    planner.proveMathGoal("prove the symplectic Thom conjecture for genus-minimizing symplectic surfaces").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the symplectic Thom conjecture implies smooth spheres never represent classes of negative square -2").verdict,
    "FALSIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Kronheimer-Mrowka Property P theorem for non-trivial knots in S^3").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Kronheimer-Mrowka Property P holds including the trivial unknot").verdict,
    "FALSIFIED",
  );
});

test("Wave 260.3: Multi-Turn NestedDissectionGridOrder -> verify_nested_dissection_separator_order in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `NestedDissectionGridOrder` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_george_1973_nested_dissection_optimal_sparse_cholesky_fill");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_nested_dissection_separator_order()` to NestedDissectionGridOrder",
    history: [
      { role: "user", text: "implement NestedDissectionGridOrder" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_nested_dissection_vertex_separator_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_nested_dissection_separator_order() is True`], { timeout: 4000 });
});

test("Wave 260.4: Linux zone_reclaim_mode, PostgreSQL jit_above_cost, AdaBelief & Direct Solvers", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does Linux `vm.zone_reclaim_mode` trade local NUMA reclaim against remote RAM?", history: [] })?.route,
    "discourse:systems_linux_vm_zone_reclaim_mode_numa_pagecache_tradeoff",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `jit_above_cost` gate LLVM compilation on OLTP queries?", history: [] })?.route,
    "discourse:db_postgres_jit_above_cost_llvm_oltp_compilation_threshold",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `AdaBelief` scale steps by gradient prediction surprise?", history: [] })?.route,
    "discourse:ml_adabelief_gradient_prediction_surprise_variance_step",
  );
  const bb = tryGeneralCognition(
    "Compute Barenblatt cohesive fracture energy for shape factor 0.5, traction 80 MPa, and separation 0.15 mm",
  );
  assert.equal(bb?.route, "general:barenblatt_cohesive_energy");
  assert.match(bb?.answer ?? "", /\*\*6 kJ\/m²\*\*/);
  const dp = tryGeneralCognition(
    "Compute Drucker equivalent cohesive demand for shear invariant 85 MPa, sensitivity 0.25, and stress invariant -140 MPa",
  );
  assert.equal(dp?.route, "general:drucker_prager_yield");
  assert.match(dp?.answer ?? "", /\*\*50 MPa\*\*/);
});
