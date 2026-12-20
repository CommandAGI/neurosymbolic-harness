import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 228.1: Makkink Radiation Evapotranspiration (#403) & Oudin Temperature PET (#404) Epistemic Audit", async () => {
  const engMk = new EpistemicComprehensionEngine();
  const rMk = await engMk.ingest(
    "A humid-meadow Makkink lysimeter has saturation slope 0.14 kPa/K, psychrometric constant 0.06 kPa/K, and solar radiation equivalent 10 mm/d. Makkink radiation evapotranspiration is 2.1.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rMk.verdict, "UNDERSTOOD");
  assert.match(rMk.markdownSummary, /4\.15/);
  assert.equal(
    (await engMk.tryResolveClarificationAsync("Makkink radiation evapotranspiration is 4.15"))?.report?.verdict,
    "UNDERSTOOD",
  );
  assert.match(engMk.tryAnswerFollowUp("What is the Makkink slope weight?")?.answer ?? "", /\*\*0\.7\*\*/);

  const engOu = new EpistemicComprehensionEngine();
  const rOu = await engOu.ingest(
    "A lumped-catchment Oudin gauge has extraterrestrial radiation equivalent 15 mm/d and daily air temperature 15 C. Oudin potential evapotranspiration is 6.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rOu.verdict, "UNDERSTOOD");
  assert.match(rOu.markdownSummary, /\b3\b/);
  assert.equal(
    (await engOu.tryResolveClarificationAsync("Oudin potential evapotranspiration is 3"))?.report?.verdict,
    "UNDERSTOOD",
  );
  assert.match(engOu.tryAnswerFollowUp("What is the Oudin shifted temperature?")?.answer ?? "", /\*\*20 C\*\*/);
});

test("Wave 228.2: Bishop-Gromov Volume Comparison & Cheng Maximal-Diameter Sphere Rigidity + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove the Bishop-Gromov relative volume comparison theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove the Bishop-Gromov volume comparison ratio is increasing with radius").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Cheng's maximal-diameter sphere rigidity theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Cheng's maximal-diameter rigidity theorem makes real projective space isometric to S^n").verdict,
    "FALSIFIED",
  );
});

test("Wave 228.3: Multi-Turn CipollaQuadraticResidueSqrt -> verify_cipolla_high_two_adic_primes in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `CipollaQuadraticResidueSqrt` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_cipolla_1903_fp2_extension_modular_sqrt");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_cipolla_high_two_adic_primes()` to CipollaQuadraticResidueSqrt",
    history: [
      { role: "user", text: "implement CipollaQuadraticResidueSqrt" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_cipolla_ntt_fermat_high_2adic_prime_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_cipolla_high_two_adic_primes() is True`], { timeout: 4000 });
});

test("Wave 228.4: MADV_REMOVE, PostgreSQL moddatetime, ReFT Reinforced Fine-Tuning & Makkink/Oudin Solvers", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `MADV_REMOVE` shared tmpfs hole punching vs `MADV_DONTNEED`", history: [] })?.route,
    "discourse:systems_linux_madv_remove_shared_tmpfs_hole_punch_vs_madv_dontneed",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `moddatetime` C trigger update modification timestamps?", history: [] })?.route,
    "discourse:db_postgres_spi_moddatetime_before_update_c_trigger",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `ReFT` Reasoning with Reinforced Fine-Tuning for multi-path math RL", history: [] })?.route,
    "discourse:ml_reft_reasoning_with_reinforced_fine_tuning_luong",
  );
  const mk = tryGeneralCognition(
    "Compute Makkink radiation evapotranspiration for slope 0.14 kPa/K, constant 0.06 kPa/K, and radiation equivalent 10 mm/d",
  );
  assert.equal(mk?.route, "general:makkink_radiation_et");
  assert.match(mk?.answer ?? "", /\*\*4\.15 mm\/d\*\*/);
  const ou = tryGeneralCognition("Compute Oudin potential evapotranspiration for radiation equivalent 15 mm/d and temperature 15 C");
  assert.equal(ou?.route, "general:oudin_pet");
  assert.match(ou?.answer ?? "", /\*\*3 mm\/d\*\*/);
});
