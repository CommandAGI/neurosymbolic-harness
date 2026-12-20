import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 245.1: Hjulstrom Entrainment Velocity (#437) & Carman-Kozeny Pressure Gradient (#438) Epistemic Audit, Socratic Repair & Follow-Ups", async () => {
  const engHj = new EpistemicComprehensionEngine();
  const rHj = await engHj.ingest(
    "A fluvial Hjulstrom streambed has cohesive threshold coefficient 0.08 m/s, grain diameter 4 mm, and gravitational transport coefficient 0.35 m/s. Hjulstrom entrainment velocity is 0.28.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rHj.verdict, "UNDERSTOOD");
  assert.match(rHj.markdownSummary, /0\.72/);
  assert.equal((await engHj.tryResolveClarificationAsync("Hjulstrom entrainment velocity is 0.72"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engHj.tryAnswerFollowUp("What is the Hjulstrom gravitational component?")?.answer ?? "", /\*\*0\.7 m\/s\*\*/);

  const engCk = new EpistemicComprehensionEngine();
  const rCk = await engCk.ingest(
    "A porous Carman packed column has fluid viscosity 0.002 Pa*s, superficial velocity 0.05 m/s, bed porosity 0.5, and particle diameter 0.01 m. Carman pressure gradient is 145.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rCk.verdict, "UNDERSTOOD");
  assert.match(rCk.markdownSummary, /360/);
  assert.equal((await engCk.tryResolveClarificationAsync("Carman pressure gradient is 360"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engCk.tryAnswerFollowUp("What is the Carman void factor?")?.answer ?? "", /\*\*2\*\*/);
});

test("Wave 245.2: Enriques-Kodaira Classification Dichotomy & Baily-Borel Compactification + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(
    planner.proveMathGoal("prove the Enriques-Kodaira classification dichotomy for minimal compact complex surfaces").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Enriques-Kodaira classification implies all minimal compact complex surfaces are projective").verdict,
    "FALSIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Baily-Borel Satake compactification theorem for arithmetic quotients of Hermitian symmetric domains").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Baily-Borel compactification is always smooth manifold without cusp singularities").verdict,
    "FALSIFIED",
  );
});

test("Wave 245.3: Multi-Turn StrassenSevenMulBlockMatrix -> verify_strassen_seven_mul_exactness in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `StrassenSevenMulBlockMatrix` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_strassen_1969_seven_mul_subcubic_matrix_multiply");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_strassen_seven_mul_exactness()` to StrassenSevenMulBlockMatrix",
    history: [
      { role: "user", text: "implement StrassenSevenMulBlockMatrix" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_strassen_seven_mul_4x4_gemm_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_strassen_seven_mul_exactness() is True`], { timeout: 4000 });
});

test("Wave 245.4: IORING_SETUP_DEFER_TASKRUN, PostgreSQL basebackup_to_shell, Schedule-Free AdamW & Direct Solvers", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux io_uring `IORING_SETUP_DEFER_TASKRUN`", history: [] })?.route,
    "discourse:systems_linux_ioring_setup_defer_taskrun_syscall_bound_completion",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `basebackup_to_shell` stream basebackups?", history: [] })?.route,
    "discourse:db_postgres_basebackup_to_shell_server_side_streaming_target",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `Schedule-Free AdamW` eliminate cosinehorizon schedules?", history: [] })?.route,
    "discourse:ml_schedule_free_adamw_defazio_primal_dual_interpolation",
  );
  const hj = tryGeneralCognition(
    "Compute Hjulstrom entrainment velocity for cohesive threshold coefficient 0.08 m/s, grain diameter 4 mm, and gravitational transport coefficient 0.35 m/s",
  );
  assert.equal(hj?.route, "general:hjulstrom_entrainment_velocity");
  assert.match(hj?.answer ?? "", /\*\*0\.72 m\/s\*\*/);
  const ck = tryGeneralCognition(
    "Compute Carman pressure gradient for viscosity 0.002 Pa*s, superficial velocity 0.05 m/s, porosity 0.5, and particle diameter 0.01 m",
  );
  assert.equal(ck?.route, "general:carman_kozeny_gradient");
  assert.match(ck?.answer ?? "", /\*\*360 Pa\/m\*\*/);
});
