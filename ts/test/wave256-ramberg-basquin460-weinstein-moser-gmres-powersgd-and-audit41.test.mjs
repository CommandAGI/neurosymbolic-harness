import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { trySymbolicMathAndPuzzles } from "../dist/systems-and-life.js";

test("Wave 256.1 (460 UNIQUE EPISTEMIC FAMILIES & 988TH TS TEST!!): Ramberg-Osgood (#459) & Basquin Fatigue (#460)", async () => {
  const engRo = new EpistemicComprehensionEngine();
  const rRo = await engRo.ingest(
    "A strain-hardening Ramberg alloy coupon has applied stress 300 MPa, elastic modulus 150000 MPa, yield offset coefficient 0.002, reference yield stress 150 MPa, and hardening exponent 3. Ramberg total axial strain is 0.006.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rRo.verdict, "UNDERSTOOD");
  assert.match(rRo.markdownSummary, /0\.018/);
  assert.equal((await engRo.tryResolveClarificationAsync("Ramberg total axial strain is 0.018"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engRo.tryAnswerFollowUp("What is the Ramberg plastic strain component?")?.answer ?? "", /\*\*0\.016\*\*/);

  const engBq = new EpistemicComprehensionEngine();
  const rBq = await engBq.ingest(
    "A cyclic Basquin fatigue specimen has elastic fatigue ratio 0.008, fatigue ductility coefficient 0.04, reversal count 16, elastic Basquin exponent -0.25, and plastic ductility exponent -0.5. Basquin total strain amplitude is 0.032.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rBq.verdict, "UNDERSTOOD");
  assert.match(rBq.markdownSummary, /0\.014/);
  assert.equal((await engBq.tryResolveClarificationAsync("Basquin total strain amplitude is 0.014"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engBq.tryAnswerFollowUp("What is the Basquin elastic strain amplitude?")?.answer ?? "", /\*\*0\.004\*\*/);
});

test("Wave 256.2: Weinstein's Lagrangian Neighborhood Theorem & Newlander-Nirenberg Integrability Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(
    planner.proveMathGoal("prove Weinstein's Lagrangian neighborhood theorem identifying a tubular neighborhood of L with T^* L").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Weinstein's Lagrangian neighborhood theorem gives global symplectomorphism M = T^* L for every closed Lagrangian").verdict,
    "FALSIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Newlander-Nirenberg integrability theorem for involutive almost-complex structures").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Newlander-Nirenberg integrability theorem holds without vanishing Nijenhuis tensor").verdict,
    "FALSIFIED",
  );
});

test("Wave 256.3: Multi-Turn SaadGmresKrylovSolver -> verify_saad_gmres_monotone_residual in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `SaadGmresKrylovSolver` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_saad_schultz_1986_gmres_nonsymmetric_krylov");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_saad_gmres_monotone_residual()` to SaadGmresKrylovSolver",
    history: [
      { role: "user", text: "implement SaadGmresKrylovSolver" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_saad_gmres_monotone_residual_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_saad_gmres_monotone_residual() is True`], { timeout: 4000 });
});

test("Wave 256.4: sched_autogroup_enabled, PostgreSQL summarize_wal, PowerSGD, Ramberg/Basquin & Audit #41 Simplex LP + Markov + Lyapunov", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does Linux `sched_autogroup_enabled` isolate interactive TTY sessions?", history: [] })?.route,
    "discourse:systems_linux_sched_autogroup_enabled_tty_session_fairness",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `summarize_wal` power incremental pg_basebackup?", history: [] })?.route,
    "discourse:db_postgres_summarize_wal_incremental_pg_basebackup",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `PowerSGD` compress distributed all-reduce gradients?", history: [] })?.route,
    "discourse:ml_powersgd_low_rank_warm_start_error_feedback_allreduce",
  );
  const ro = tryGeneralCognition(
    "Compute Ramberg total axial strain for applied stress 300 MPa, elastic modulus 150000 MPa, offset coefficient 0.002, yield stress 150 MPa, and exponent 3",
  );
  assert.equal(ro?.route, "general:ramberg_osgood_strain");
  assert.match(ro?.answer ?? "", /\*\*0\.018\*\*/);
  const bq = tryGeneralCognition(
    "Compute Basquin total strain amplitude for fatigue ratio 0.008, ductility coefficient 0.04, reversal count 16, Basquin exponent -0.25, and ductility exponent -0.5",
  );
  assert.equal(bq?.route, "general:basquin_fatigue_strain");
  assert.match(bq?.answer ?? "", /\*\*0\.014\*\*/);

  // Live Audit #41: Primal-Dual Simplex LP, Discrete-Time Markov Stationary Distribution, & Continuous Lyapunov Equation
  const lp = trySymbolicMathAndPuzzles(
    "solve the linear program: maximize 3*x + 5*y subject to x <= 4, 2*y <= 12, 3*x + 2*y <= 18, x >= 0, y >= 0",
  );
  assert.equal(lp?.route, "math:linear_program_simplex");
  assert.match(lp?.answer ?? "", /\*\*36\*\*/);
  assert.match(lp?.answer ?? "", /x = 2, y = 6/);

  const mc2 = trySymbolicMathAndPuzzles(
    "find the stationary distribution of the Markov chain with transition matrix [[0.7, 0.3], [0.2, 0.8]]",
  );
  assert.equal(mc2?.route, "math:markov_stationary_distribution");
  assert.match(mc2?.answer ?? "", /\[2\/5, 3\/5\]/);

  const mc3 = trySymbolicMathAndPuzzles(
    "find the stationary distribution of the Markov chain with transition matrix [[0.5, 0.5, 0], [0.25, 0.5, 0.25], [0, 0.5, 0.5]]",
  );
  assert.equal(mc3?.route, "math:markov_stationary_distribution");
  assert.match(mc3?.answer ?? "", /\[1\/4, 1\/2, 1\/4\]/);

  const lyap = trySymbolicMathAndPuzzles("solve the continuous Lyapunov equation A^T P + P A = -I for A = [[-1, 1], [0, -2]]");
  assert.equal(lyap?.route, "math:continuous_lyapunov_equation");
  assert.match(lyap?.answer ?? "", /\[\[1\/2, 1\/6\], \[1\/6, 1\/3\]\]/);
});
