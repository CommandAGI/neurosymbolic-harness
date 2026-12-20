import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 267.1: Neuber Notch Hyperbola (#481) & Peterson Fatigue Notch Sensitivity (#482)", async () => {
  const engNe = new EpistemicComprehensionEngine();
  const rNe = await engNe.ingest(
    "A notched Neuber landing-gear lug has elastic concentration factor 3, nominal remote stress 200 MPa, and Young modulus 200000 MPa. Neuber local stress-strain product is 3.2.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rNe.verdict, "UNDERSTOOD");
  assert.match(rNe.markdownSummary, /1\.8/);
  assert.equal((await engNe.tryResolveClarificationAsync("Neuber local stress-strain product is 1.8"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engNe.tryAnswerFollowUp("What is the Neuber elastic peak stress?")?.answer ?? "", /\*\*600 MPa\*\*/);

  const engPt = new EpistemicComprehensionEngine();
  const rPt = await engPt.ingest(
    "A shouldered Peterson crankshaft fillet has geometric concentration factor 3.5 and notch sensitivity index 0.8. Peterson fatigue notch factor is 2.2.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rPt.verdict, "UNDERSTOOD");
  assert.match(rPt.markdownSummary, /3/);
  assert.equal((await engPt.tryResolveClarificationAsync("Peterson fatigue notch factor is 3"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engPt.tryAnswerFollowUp("What is the Peterson plasticity relief margin?")?.answer ?? "", /\*\*0\.5\*\*/);
});

test("Wave 267.2: Rasmussen s-Invariant Milnor Conjecture & Papakyriakopoulos Loop Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(
    planner.proveMathGoal("prove Rasmussen's s-invariant slice genus bound and the Milnor conjecture").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Rasmussen's s-invariant bound is an obstruction to topological locally-flat sliceness").verdict,
    "FALSIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Papakyriakopoulos's loop theorem and Dehn's lemma for 3-manifolds").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Papakyriakopoulos's loop theorem holds for 2-disks in smooth 4-manifolds").verdict,
    "FALSIFIED",
  );
});

test("Wave 267.3: Multi-Turn JacobiCyclicSymmetricEigen -> verify_jacobi_orthogonality_and_spectrum in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `JacobiCyclicSymmetricEigen` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_jacobi_1846_cyclic_givens_symmetric_eigensolver");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_jacobi_orthogonality_and_spectrum()` to JacobiCyclicSymmetricEigen",
    history: [
      { role: "user", text: "implement JacobiCyclicSymmetricEigen" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_jacobi_symmetric_eigen_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_jacobi_orthogonality_and_spectrum() is True`], { timeout: 4000 });
});

test("Wave 267.4: vm.stat_interval, PostgreSQL max_slot_wal_keep_size, FAMO & Neuber/Peterson Calculators", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does Linux `vm.stat_interval` reduce kworker CPU jitter on nohz_full cores?", history: [] })?.route,
    "discourse:systems_linux_vm_stat_interval_percpu_vmstat_fold_jitter",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `max_slot_wal_keep_size` prevent abandoned replication slots from filling pg_wal?", history: [] })?.route,
    "discourse:db_postgres_max_slot_wal_keep_size_abandoned_slot_disk_guard",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `FAMO` achieve O(1) space and time adaptive multi-task gradient weighting?", history: [] })?.route,
    "discourse:ml_famo_fast_adaptive_multitask_optimization_o1_space_time",
  );
  const ne = tryGeneralCognition("Compute Neuber local stress-strain product for elastic concentration factor 3, nominal remote stress 200 MPa, and Young modulus 200000 MPa");
  assert.equal(ne?.route, "general:neuber_notch_product");
  assert.match(ne?.answer ?? "", /\*\*1\.8 MPa\*\*/);
  const pt = tryGeneralCognition("Compute Peterson fatigue notch factor for geometric concentration factor 3.5 and notch sensitivity index 0.8");
  assert.equal(pt?.route, "general:peterson_fatigue_notch");
  assert.match(pt?.answer ?? "", /\*\*3\*\*/);
});
