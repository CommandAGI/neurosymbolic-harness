import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 279.1: Randles-Sevcik Voltammetric Peak Current (#505) & Kohlrausch Molar Conductivity (#506)", async () => {
  const engRs = new EpistemicComprehensionEngine();
  const rRs = await engRs.ingest(
    "A reversible Randles-Sevcik glassy-carbon cyclic voltammogram has voltammetric constant 2.5, electrode area 0.4 cm2, redox concentration 5 mM, and scan-diffusion product 9. Randles-Sevcik peak current is 22.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rRs.verdict, "UNDERSTOOD");
  assert.match(rRs.markdownSummary, /15/);
  assert.equal((await engRs.tryResolveClarificationAsync("Randles-Sevcik peak current is 15"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engRs.tryAnswerFollowUp("What is the Randles-Sevcik peak current density?")?.answer ?? "", /\*\*37\.5\*\*/);

  const engKh = new EpistemicComprehensionEngine();
  const rKh = await engKh.ingest(
    "An aqueous Kohlrausch potassium-chloride strong electrolyte has limiting molar conductivity 150, Kohlrausch coefficient 90, and molar concentration 0.04 M. Kohlrausch molar conductivity is 115.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rKh.verdict, "UNDERSTOOD");
  assert.match(rKh.markdownSummary, /132/);
  assert.equal((await engKh.tryResolveClarificationAsync("Kohlrausch molar conductivity is 132"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engKh.tryAnswerFollowUp("What is the Kohlrausch interionic decrement?")?.answer ?? "", /\*\*18\*\*/);
});

test("Wave 279.2: Furstenberg-Sarkozy Square-Difference & Solymosi 4/3 Sum-Product + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(
    planner.proveMathGoal("prove the Furstenberg-Sarkozy square-difference theorem").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Sarkozy's theorem holds for shifted squares k^2 + 1").verdict,
    "FALSIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Solymosi's 4/3 sum-product inequality over R").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Solymosi's sum-product bound holds for arbitrary subsets of finite fields without subfield avoidance").verdict,
    "FALSIFIED",
  );
});

test("Wave 279.3: Multi-Turn KalmanLinearStateEstimator -> verify_kalman_joseph_psd_and_mse_reduction in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `KalmanLinearStateEstimator` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_kalman_linear_state_estimator_joseph_covariance");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_kalman_joseph_psd_and_mse_reduction()` to KalmanLinearStateEstimator",
    history: [
      { role: "user", text: "implement KalmanLinearStateEstimator" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_kalman_joseph_psd_mse_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_kalman_joseph_psd_and_mse_reduction() is True`], { timeout: 4000 });
});

test("Wave 279.4: udp_rmem_min, PostgreSQL max_pred_locks_per_relation, CAME Optimizer & Direct Calculators", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does Linux `udp_rmem_min` protect QUIC sockets under global UDP memory pressure?", history: [] })?.route,
    "discourse:systems_linux_udp_rmem_min_quic_pressure_floor_guarantee",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `max_pred_locks_per_relation` promote page SIREAD locks?", history: [] })?.route,
    "discourse:db_postgres_max_pred_locks_per_relation_ssi_table_lock_promotion",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `SPlus optimizer` stabilize Shampoo whitening via eigenbasis sign normalization?", history: [] })?.route,
    "discourse:ml_splus_stable_whitening_eigenbasis_instantaneous_sign_llm",
  );
  const rs = tryGeneralCognition(
    "Compute Randles-Sevcik peak current for voltammetric constant 2.5, electrode area 0.4 cm2, redox concentration 5 mM, and scan-diffusion product 9",
  );
  assert.equal(rs?.route, "general:randles_sevcik_peak_current");
  assert.match(rs?.answer ?? "", /\*\*15\*\*/);
  const kh = tryGeneralCognition(
    "Compute Kohlrausch molar conductivity for limiting molar conductivity 150, Kohlrausch coefficient 90, and molar concentration 0.04 M",
  );
  assert.equal(kh?.route, "general:kohlrausch_molar_conductivity");
  assert.match(kh?.answer ?? "", /\*\*132\*\*/);
});
