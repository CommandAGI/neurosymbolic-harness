import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 230.1: Terzaghi Effective Vertical Stress (#407) & Skempton Excess Pore Pressure (#408) Epistemic Audit", async () => {
  const engTz = new EpistemicComprehensionEngine();
  const rTz = await engTz.ingest(
    "A saturated Terzaghi clay stratum has total overburden stress 240 kPa and pore water pressure 90 kPa. Terzaghi effective vertical stress is 210.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rTz.verdict, "UNDERSTOOD");
  assert.match(rTz.markdownSummary, /\b150\b/);
  assert.equal(
    (await engTz.tryResolveClarificationAsync("Terzaghi effective vertical stress is 150"))?.report?.verdict,
    "UNDERSTOOD",
  );
  assert.match(engTz.tryAnswerFollowUp("What is the Terzaghi pore pressure ratio?")?.answer ?? "", /\*\*0\.375\*\*/);

  const engSk = new EpistemicComprehensionEngine();
  const rSk = await engSk.ingest(
    "An undrained Skempton triaxial specimen has saturation coefficient 0.9, pore-pressure parameter 0.5, confining stress increment 20 kPa, and axial stress increment 60 kPa. Skempton excess pore pressure is 62.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rSk.verdict, "UNDERSTOOD");
  assert.match(rSk.markdownSummary, /\b36\b/);
  assert.equal((await engSk.tryResolveClarificationAsync("Skempton excess pore pressure is 36"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engSk.tryAnswerFollowUp("What is the Skempton deviatoric stress change?")?.answer ?? "", /\*\*40 kPa\*\*/);
});

test("Wave 230.2: Kodaira Vanishing Theorem & Serre Duality on Compact Complex Manifolds + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Kodaira's vanishing theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Kodaira's vanishing theorem holds in positive characteristic").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Serre duality on compact complex manifolds").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Serre duality on the non-compact complex plane without compact support").verdict,
    "FALSIFIED",
  );
});

test("Wave 230.3: Multi-Turn ChristofidesMetricTspApproximation -> verify_christofides_three_halves_bound in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `ChristofidesMetricTspApproximation` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_christofides_serdyukov_3_2_metric_tsp");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_christofides_three_halves_bound()` to ChristofidesMetricTspApproximation",
    history: [
      { role: "user", text: "implement ChristofidesMetricTspApproximation" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_christofides_metric_tsp_1_5_ratio_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_christofides_three_halves_bound() is True`], { timeout: 4000 });
});

test("Wave 230.4: MADV_HUGEPAGE/NOHUGEPAGE, PostgreSQL insert_username, ProcessBench & Terzaghi/Skempton Solvers", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `MADV_HUGEPAGE` and `MADV_NOHUGEPAGE` per-VMA THP tuning", history: [] })?.route,
    "discourse:systems_linux_madv_hugepage_madv_nohugepage_per_vma_thp_control",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `insert_username` audit row modifications?", history: [] })?.route,
    "discourse:db_postgres_spi_insert_username_tamper_evident_role_audit_trigger",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `ProcessBench` step-level mathematical error localization benchmark", history: [] })?.route,
    "discourse:ml_processbench_earliest_math_reasoning_error_step_localization",
  );
  const tz = tryGeneralCognition("Compute Terzaghi effective vertical stress for total stress 240 kPa and pore water pressure 90 kPa");
  assert.equal(tz?.route, "general:terzaghi_effective_stress");
  assert.match(tz?.answer ?? "", /\*\*150 kPa\*\*/);
  const sk = tryGeneralCognition(
    "Compute Skempton excess pore pressure for saturation coefficient 0.9, parameter 0.5, confining stress increment 20 kPa, and axial stress increment 60 kPa",
  );
  assert.equal(sk?.route, "general:skempton_pore_pressure");
  assert.match(sk?.answer ?? "", /\*\*36 kPa\*\*/);
});
