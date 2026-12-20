import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 248.1: Mindlin Subsurface Stress (#443) & Burmister Pavement Deflection (#444) Epistemic Audit, Socratic Repair & Follow-Ups", async () => {
  const engMi = new EpistemicComprehensionEngine();
  const rMi = await engMi.ingest(
    "A deep Mindlin embedded anchor has vertical point load 900 kN, characteristic depth area 15 m2, direct Kelvin influence 0.28, and mirror halfspace influence 0.12. Mindlin subsurface vertical stress is 52.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rMi.verdict, "UNDERSTOOD");
  assert.match(rMi.markdownSummary, /\b24\b/);
  assert.equal((await engMi.tryResolveClarificationAsync("Mindlin subsurface vertical stress is 24"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engMi.tryAnswerFollowUp("What is the Mindlin combined influence factor?")?.answer ?? "", /\*\*0\.4\*\*/);

  const engBu = new EpistemicComprehensionEngine();
  const rBu = await engBu.ingest(
    "A two-layer Burmister flexible pavement has tire contact pressure 0.6 MPa, contact radius 150 mm, two-layer factor 0.6, and subgrade modulus 45 MPa. Burmister surface deflection is 4.2.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rBu.verdict, "UNDERSTOOD");
  assert.match(rBu.markdownSummary, /1\.8/);
  assert.equal((await engBu.tryResolveClarificationAsync("Burmister surface deflection is 1.8"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engBu.tryAnswerFollowUp("What is the Burmister homogeneous halfspace deflection?")?.answer ?? "", /\*\*3 mm\*\*/);
});

test("Wave 248.2: Angehrn-Siu Effective Basepoint-Freeness Theorem & Demailly Analytic Regularization + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(
    planner.proveMathGoal("prove the Angehrn-Siu effective basepoint-freeness theorem via multiplier ideals").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Angehrn-Siu basepoint-freeness theorem shows coefficient m = 1 suffices on P^2 with O(1)").verdict,
    "FALSIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Demailly's analytic regularization of closed positive (1,1)-currents").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Demailly's analytic regularization holds without any negative curvature loss on arbitrary compact manifolds").verdict,
    "FALSIFIED",
  );
});

test("Wave 248.3: Multi-Turn SamuelsonBerkowitzDivisionFreeDet -> verify_berkowitz_commutative_ring_det in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `SamuelsonBerkowitzDivisionFreeDet` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_samuelson_berkowitz_1984_division_free_toeplitz_det");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_berkowitz_commutative_ring_det()` to SamuelsonBerkowitzDivisionFreeDet",
    history: [
      { role: "user", text: "implement SamuelsonBerkowitzDivisionFreeDet" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_berkowitz_zero_pivot_division_free_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_berkowitz_commutative_ring_det() is True`], { timeout: 4000 });
});

test("Wave 248.4: IORING_SETUP_SINGLE_ISSUER, PostgreSQL enable_memoize, Liger-Kernel & Direct Solvers", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux io_uring `IORING_SETUP_SINGLE_ISSUER`", history: [] })?.route,
    "discourse:systems_linux_ioring_setup_single_issuer_lockless_ring_ownership",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `enable_memoize` speed up parameterized nested loops?", history: [] })?.route,
    "discourse:db_postgres_enable_memoize_parameterized_nested_loop_lru_cache",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `BAdam` block coordinate optimizer fine-tune 70B LLMs?", history: [] })?.route,
    "discourse:ml_badam_block_coordinate_single_block_adam_finetuning",
  );
  const mi = tryGeneralCognition(
    "Compute Mindlin subsurface vertical stress for point load 900 kN, depth area 15 m2, Kelvin influence 0.28, and halfspace influence 0.12",
  );
  assert.equal(mi?.route, "general:mindlin_subsurface_stress");
  assert.match(mi?.answer ?? "", /\*\*24 kPa\*\*/);
  const bu = tryGeneralCognition(
    "Compute Burmister surface deflection for pressure 0.6 MPa, radius 150 mm, factor 0.6, and modulus 45 MPa",
  );
  assert.equal(bu?.route, "general:burmister_pavement_deflection");
  assert.match(bu?.answer ?? "", /\*\*1\.8 mm\*\*/);
});
