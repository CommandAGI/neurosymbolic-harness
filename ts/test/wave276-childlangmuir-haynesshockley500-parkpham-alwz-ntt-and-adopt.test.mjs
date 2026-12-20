import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 276.1 (HISTORIC 500TH EPISTEMIC FAMILY MILESTONE!!): Child-Langmuir (#499) & Haynes-Shockley (#500!)", async () => {
  const engCl = new EpistemicComprehensionEngine();
  const rCl = await engCl.ingest(
    "A planar Child-Langmuir vacuum diode has perveance constant 9, anode voltage 4 V, and cathode-anode gap 3 mm. Child-Langmuir space-charge current density is 13.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rCl.verdict, "UNDERSTOOD");
  assert.match(rCl.markdownSummary, /\b8\b/);
  assert.equal((await engCl.tryResolveClarificationAsync("Child-Langmuir space-charge current density is 8"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engCl.tryAnswerFollowUp("What is the Child-Langmuir diode perveance?")?.answer ?? "", /\*\*1\*\*/);

  const engHs = new EpistemicComprehensionEngine();
  const rHs = await engHs.ingest(
    "A pulsed Haynes-Shockley germanium filament has collector distance 6 mm, sweep voltage 12 V, and minority-pulse peak arrival time 0.5 ms. Haynes-Shockley drift mobility is 9.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rHs.verdict, "UNDERSTOOD");
  assert.match(rHs.markdownSummary, /\b6\b/);
  assert.equal((await engHs.tryResolveClarificationAsync("Haynes-Shockley drift mobility is 6"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engHs.tryAnswerFollowUp("What is the Haynes-Shockley minority drift velocity?")?.answer ?? "", /\*\*12 mm\/ms\*\*/);
});

test("Wave 276.2: Park-Pham (Kahn-Kalai Expectation Threshold) & ALWZ Improved Sunflower Lemma + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(
    planner.proveMathGoal("prove the Park-Pham theorem resolving the Kahn-Kalai expectation threshold conjecture").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Kahn-Kalai expectation threshold theorem holds within a constant factor without logarithmic dependence").verdict,
    "FALSIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Alweiss-Lovett-Wu-Zhang improved sunflower lemma").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the improved sunflower bound is independent of petal count r").verdict,
    "FALSIFIED",
  );
});

test("Wave 276.3: Multi-Turn NumberTheoreticTransformNtt -> ntt_exact_poly_multiply in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `NumberTheoreticTransformNtt` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_number_theoretic_transform_mod_998244353");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `ntt_exact_poly_multiply(p, q)` to NumberTheoreticTransformNtt",
    history: [
      { role: "user", text: "implement NumberTheoreticTransformNtt" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_ntt_exact_polynomial_multiplication");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert ntt_exact_poly_multiply([1, 2, 3], [4, 5, 6]) == [4, 13, 28, 27, 18]`], {
    timeout: 4000,
  });
});

test("Wave 276.4: tcp_comp_sack_delay_ns, PostgreSQL vacuum_failsafe_age, ADOPT Optimizer & Direct Calculators", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does Linux `tcp_comp_sack_delay_ns` coalesce compressed TCP SACK bursts?", history: [] })?.route,
    "discourse:systems_linux_tcp_comp_sack_delay_ns_compressed_sack_hrt",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `vacuum_failsafe_age` prevent XID wraparound shutdown cliffs?", history: [] })?.route,
    "discourse:db_postgres_vacuum_failsafe_age_emergency_wraparound_bypass",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `ADOPT optimizer` decorrelate second-moment normalization before momentum?", history: [] })?.route,
    "discourse:ml_adopt_decorrelated_second_moment_momentum_adam_convergence",
  );
  const cl = tryGeneralCognition(
    "Compute Child-Langmuir space-charge current density for perveance constant 9, anode voltage 4 V, and cathode-anode gap 3 mm",
  );
  assert.equal(cl?.route, "general:child_langmuir_current_density");
  assert.match(cl?.answer ?? "", /\*\*8\*\*/);
  const hs = tryGeneralCognition(
    "Compute Haynes-Shockley drift mobility for collector distance 6 mm, sweep voltage 12 V, and peak arrival time 0.5 ms",
  );
  assert.equal(hs?.route, "general:haynes_shockley_drift_mobility");
  assert.match(hs?.answer ?? "", /\*\*6\*\*/);
});
