import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 259.1 (1,000TH TYPESCRIPT TEST MILESTONE!!): Soderberg Fatigue (#465) & Dugdale Strip-Yield CTOD (#466)", async () => {
  const engSd = new EpistemicComprehensionEngine();
  const rSd = await engSd.ingest(
    "A ductile Soderberg turbine bolt has alternating stress amplitude 72 MPa, endurance limit 240 MPa, tensile mean stress 80 MPa, and yield strength 400 MPa. Soderberg fatigue utilization ratio is 0.88.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rSd.verdict, "UNDERSTOOD");
  assert.match(rSd.markdownSummary, /0\.5/);
  assert.equal((await engSd.tryResolveClarificationAsync("Soderberg fatigue utilization ratio is 0.5"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engSd.tryAnswerFollowUp("What is the Soderberg yield safety factor?")?.answer ?? "", /\*\*2\*\*/);

  const engDg = new EpistemicComprehensionEngine();
  const rDg = await engDg.ingest(
    "An elastic-plastic Dugdale fracture panel has stress intensity 60 MPa*sqrt_m, elastic modulus 180 GPa, and strip yield strength 500 MPa. Dugdale crack-tip opening displacement is 0.15.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rDg.verdict, "UNDERSTOOD");
  assert.match(rDg.markdownSummary, /0\.04/);
  assert.equal((await engDg.tryResolveClarificationAsync("Dugdale crack-tip opening displacement is 0.04"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engDg.tryAnswerFollowUp("What is the Dugdale fracture energy release rate?")?.answer ?? "", /\*\*20 kJ\/m2\*\*/);
});

test("Wave 259.2: Freedman's Topological 4-Manifold Classification & Rochlin's Signature Congruence + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(
    planner.proveMathGoal("prove Freedman's topological 4-manifold classification theorem").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Freedman's topological 4-manifold theorem classifies smooth diffeomorphism types").verdict,
    "FALSIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Rochlin's signature theorem for smooth closed Spin 4-manifolds").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Rochlin's signature theorem holds without Spin").verdict,
    "FALSIFIED",
  );
});

test("Wave 259.3: Multi-Turn PaigeSaundersMinresSolver -> verify_minres_symmetric_indefinite_saddle in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `PaigeSaundersMinresSolver` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_paige_saunders_1975_minres_symmetric_indefinite");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_minres_symmetric_indefinite_saddle()` to PaigeSaundersMinresSolver",
    history: [
      { role: "user", text: "implement PaigeSaundersMinresSolver" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_minres_symmetric_indefinite_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_minres_symmetric_indefinite_saddle() is True`], { timeout: 4000 });
});

test("Wave 259.4: Linux tcp_pacing_ss_ratio, PostgreSQL wal_recycle, AdaSum & Direct Solvers", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does Linux `tcp_pacing_ss_ratio` pace slow-start bursts?", history: [] })?.route,
    "discourse:systems_linux_tcp_pacing_ss_ratio_slow_start_edt_rate",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `wal_recycle = off` optimize ZFS CoW WAL?", history: [] })?.route,
    "discourse:db_postgres_wal_recycle_off_zfs_arc_cow_optimization",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `AdaSum` combine parallel worker gradients via orthogonal projection?", history: [] })?.route,
    "discourse:ml_adasum_adaptive_orthogonal_gradient_sum_large_batch",
  );
  const sd = tryGeneralCognition(
    "Compute Soderberg fatigue utilization ratio for amplitude 72 MPa, endurance limit 240 MPa, mean stress 80 MPa, and yield strength 400 MPa",
  );
  assert.equal(sd?.route, "general:soderberg_fatigue_utilization");
  assert.match(sd?.answer ?? "", /\*\*0\.5\*\*/);
  const dg = tryGeneralCognition(
    "Compute Dugdale crack-tip opening displacement for stress intensity 60 MPa*sqrt_m, modulus 180 GPa, and yield strength 500 MPa",
  );
  assert.equal(dg?.route, "general:dugdale_ctod");
  assert.match(dg?.answer ?? "", /\*\*0\.04 mm\*\*/);
});
