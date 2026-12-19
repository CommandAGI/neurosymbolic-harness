import test from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";

test("Wave 101.1: Epistemic Birnbaum-Saunders Fatigue Variance + Mean QA & 150th-Family Roche Rigid Tidal Limit Conservation", async () => {
  const eng1 = new EpistemicComprehensionEngine();
  const r1 = await eng1.ingest(
    "A Birnbaum-Saunders distribution has shape 2 and scale 10. Birnbaum-Saunders variance is 1800.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  const fix1 = await eng1.tryResolveClarificationAsync("Birnbaum-Saunders variance is 2400");
  assert.equal(fix1?.report?.verdict, "UNDERSTOOD");
  const qa1 = eng1.tryAnswerFollowUp("Based on that Birnbaum-Saunders distribution, what is the Birnbaum-Saunders mean?");
  assert.equal(qa1?.route, "comprehension:admitted_birnbaum_saunders_mean_query");
  assert.match(qa1?.answer ?? "", /30/);

  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "A planet of radius 6000 km and density 4000 kg/m3 is orbited by a rigid moon of density 1000 kg/m3. Rigid Roche limit is 18000 km.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  const fix2 = await eng2.tryResolveClarificationAsync("Rigid Roche limit is 12000 km");
  assert.equal(fix2?.report?.verdict, "UNDERSTOOD");
});

test("Wave 101.2: Besicovitch's Constant-Multiplicity Covering Theorem & Hopf-Rinow Geodesic Completeness Theorem (+ Falsifiers)", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(
    planner.proveMathGoal("prove Besicovitch's covering theorem in R^d").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Besicovitch's covering theorem holds for unbounded radii").verdict,
    "FALSIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Hopf-Rinow geodesic completeness theorem on connected Riemannian manifolds").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Hopf-Rinow theorem holds on the punctured plane R^2 without {0}").verdict,
    "FALSIFIED",
  );
});

test("Wave 101.3: Multi-Turn Gabow Two-Stack SCC -> gabow_condensation_topo_order & Karp Minimum Mean-Weight Cycle in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "write Gabow's path-based two-stack SCC `gabow_scc(n, edges)` function in python",
    history: [],
  });
  assert.equal(t1?.route, "discourse:code_gabow_two_stack_scc");
  execFileSync("python3", ["-I", "-c", t1.pythonCodeToVerify], { timeout: 4000 });

  const t2 = tryMultiTurnDiscourse({
    prompt: "now extend Gabow with `gabow_condensation_topo_order(n, edges)` returning topological SCCs and DAG edges",
    history: [
      { role: "user", text: "write gabow_scc" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_gabow_condensation_topo_order");
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { timeout: 4000 });

  const kp = tryMultiTurnDiscourse({
    prompt: "write Karp's minimum mean-weight cycle `karp_min_mean_cycle(n, edges)` function in python",
    history: [],
  });
  assert.equal(kp?.route, "discourse:code_karp_minimum_mean_weight_cycle");
  execFileSync("python3", ["-I", "-c", kp.pythonCodeToVerify], { timeout: 4000 });
});

test("Wave 101.4: RoCEv2 PFC Pause Storms & DCQCN, PostgreSQL BRIN vs GIN vs GiST, & QuaRot / SpinQuant W4A4KV4", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how do RoCEv2 PFC pause storms occur and how does DCQCN prevent them?", history: [] })?.route,
    "discourse:systems_rocev2_pfc_storms_and_dcqcn_congestion",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "compare PostgreSQL BRIN vs GIN vs GiST index access methods", history: [] })?.route,
    "discourse:db_postgresql_brin_vs_gin_vs_gist_indexes",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how do QuaRot and SpinQuant use orthogonal Hadamard and Cayley rotations for W4A4KV4 INT4 quantization?", history: [] })?.route,
    "discourse:ml_quarot_and_spinquant_orthogonal_rotation_w4a4",
  );
});
