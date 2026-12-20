import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 241.1: Jaky At-Rest Earth Stress (#429) & Hardin Small-Strain Shear Modulus (#430!) Epistemic Audit", async () => {
  const engJk = new EpistemicComprehensionEngine();
  const rJk = await engJk.ingest(
    "A normally-consolidated Jaky sand deposit has friction sine 0.5 and effective overburden stress 180 kPa. Jaky at-rest horizontal stress is 135.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rJk.verdict, "UNDERSTOOD");
  assert.match(rJk.markdownSummary, /\b90\b/);
  assert.equal((await engJk.tryResolveClarificationAsync("Jaky at-rest horizontal stress is 90"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engJk.tryAnswerFollowUp("What is the Jaky earth pressure coefficient?")?.answer ?? "", /\*\*0\.5\*\*/);

  const engHd = new EpistemicComprehensionEngine();
  const rHd = await engHd.ingest(
    "A resonant-column Hardin soil specimen has stiffness constant 625, void ratio 1, atmospheric reference pressure 0.1 MPa, and mean effective stress 0.4 MPa. Hardin small-strain shear modulus is 260.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rHd.verdict, "UNDERSTOOD");
  assert.match(rHd.markdownSummary, /\b125\b/);
  assert.equal(
    (await engHd.tryResolveClarificationAsync("Hardin small-strain shear modulus is 125"))?.report?.verdict,
    "UNDERSTOOD",
  );
  assert.match(engHd.tryAnswerFollowUp("What is the Hardin void-ratio denominator?")?.answer ?? "", /\*\*1\*\*/);
});

test("Wave 241.2: Grothendieck-Birkhoff Splitting Theorem on P^1 & Yau's Calabi-Conjecture Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Grothendieck's splitting theorem for vector bundles over P^1").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Grothendieck's vector-bundle splitting theorem over CP^2").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Yau's Calabi-conjecture theorem on Ricci-flat Kahler metrics").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Yau's Calabi-conjecture theorem gives a Ricci-flat Kahler metric on CP^n").verdict,
    "FALSIFIED",
  );
});

test("Wave 241.3: Multi-Turn ForneyBchErrorEvaluator -> verify_forney_reed_solomon_gf16_magnitudes in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `ForneyBchErrorEvaluator` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_forney_1965_key_equation_formal_derivative_error_evaluator");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_forney_reed_solomon_gf16_magnitudes()` to ForneyBchErrorEvaluator",
    history: [
      { role: "user", text: "implement ForneyBchErrorEvaluator" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_forney_gf16_reed_solomon_3error_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_forney_reed_solomon_gf16_magnitudes() is True`], { timeout: 4000 });
});

test("Wave 241.4: PR_SET_ENDIAN, PostgreSQL adminpack, SRPO History-Resampling RL & Jaky/Hardin Solvers", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `PR_SET_ENDIAN` bi-endian PowerPC mode switching", history: [] })?.route,
    "discourse:systems_linux_pr_set_endian_powerpc_msr_le_biendian_mode",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `adminpack` confine `pg_file_write` to PGDATA?", history: [] })?.route,
    "discourse:db_postgres_adminpack_pg_file_write_superuser_datadir_confinement",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `SRPO` two-stage history-resampling RL for math and coding", history: [] })?.route,
    "discourse:ml_srpo_two_stage_history_resampling_math_and_code_rl",
  );
  const jk = tryGeneralCognition("Compute Jaky at-rest horizontal stress for friction sine 0.5 and overburden stress 180 kPa");
  assert.equal(jk?.route, "general:jaky_at_rest_stress");
  assert.match(jk?.answer ?? "", /\*\*90 kPa\*\*/);
  const hd = tryGeneralCognition(
    "Compute Hardin small-strain shear modulus for constant 625, void ratio 1, reference pressure 0.1 MPa, and effective stress 0.4 MPa",
  );
  assert.equal(hd?.route, "general:hardin_small_strain_modulus");
  assert.match(hd?.answer ?? "", /\*\*125 MPa\*\*/);
});
