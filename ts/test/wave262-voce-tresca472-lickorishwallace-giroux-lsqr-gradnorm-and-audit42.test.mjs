import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { trySymbolicMathAndPuzzles } from "../dist/systems-and-life.js";

test("Wave 262.1 (472 UNIQUE EPISTEMIC FAMILIES & 1,012 TS TESTS!!): Voce Saturation (#471) & Tresca Maximum Shear (#472)", async () => {
  const engVc = new EpistemicComprehensionEngine();
  const rVc = await engVc.ingest(
    "A large-strain Voce aluminum forging has saturation stress 500 MPa, initial yield stress 200 MPa, and dislocation relaxation factor 0.4. Voce saturation flow stress is 260.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rVc.verdict, "UNDERSTOOD");
  assert.match(rVc.markdownSummary, /380/);
  assert.equal((await engVc.tryResolveClarificationAsync("Voce saturation flow stress is 380"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engVc.tryAnswerFollowUp("What is the Voce remaining hardening capacity?")?.answer ?? "", /\*\*120 MPa\*\*/);

  const engTr = new EpistemicComprehensionEngine();
  const rTr = await engTr.ingest(
    "A biaxially-pressurized Tresca steel vessel has major principal stress 245 MPa, intermediate principal stress 110 MPa, and minor principal stress -35 MPa. Tresca equivalent stress is 135.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rTr.verdict, "UNDERSTOOD");
  assert.match(rTr.markdownSummary, /280/);
  assert.equal((await engTr.tryResolveClarificationAsync("Tresca equivalent stress is 280"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engTr.tryAnswerFollowUp("What is the Tresca maximum shear stress?")?.answer ?? "", /\*\*140 MPa\*\*/);
});

test("Wave 262.2: Lickorish-Wallace Dehn Surgery Theorem & Giroux Open Book Correspondence + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(
    planner.proveMathGoal("prove the Lickorish-Wallace Dehn surgery theorem for closed orientable 3-manifolds").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Lickorish-Wallace Dehn surgery theorem includes non-orientable 3-manifolds").verdict,
    "FALSIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Giroux's open book correspondence theorem for 3D contact structures").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Giroux's open book correspondence shows both positive and negative stabilizations preserve contact isotopy").verdict,
    "FALSIFIED",
  );
});

test("Wave 262.3: Multi-Turn PaigeSaundersLsqrSolver -> verify_lsqr_normal_equation_stationarity in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `PaigeSaundersLsqrSolver` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_paige_saunders_1982_lsqr_golub_kahan_bidiagonal");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_lsqr_normal_equation_stationarity()` to PaigeSaundersLsqrSolver",
    history: [
      { role: "user", text: "implement PaigeSaundersLsqrSolver" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_lsqr_golub_kahan_least_squares_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_lsqr_normal_equation_stationarity() is True`], { timeout: 4000 });
});

test("Wave 262.4: sched_migration_cost_ns, PostgreSQL plan_cache_mode, GradNorm, Voce/Tresca & Audit #42 Sylvester + Zero-Sum Nash + CARE", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does Linux `sched_migration_cost_ns` protect cache-hot threads?", history: [] })?.route,
    "discourse:systems_linux_sched_migration_cost_ns_cache_hot_task_affinity",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `plan_cache_mode = force_custom_plan` prevent skewed partition scans?", history: [] })?.route,
    "discourse:db_postgres_plan_cache_mode_force_custom_plan_partition_skew",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `GradNorm` balance multi-task gradient norms dynamically?", history: [] })?.route,
    "discourse:ml_gradnorm_adaptive_multitask_gradient_norm_balancing",
  );
  const vc = tryGeneralCognition(
    "Compute Voce saturation flow stress for saturation stress 500 MPa, yield stress 200 MPa, and relaxation factor 0.4",
  );
  assert.equal(vc?.route, "general:voce_saturation_stress");
  assert.match(vc?.answer ?? "", /\*\*380 MPa\*\*/);
  const tr = tryGeneralCognition(
    "Compute Tresca equivalent stress for major principal stress 245 MPa and minor principal stress -35 MPa",
  );
  assert.equal(tr?.route, "general:tresca_equivalent_stress");
  assert.match(tr?.answer ?? "", /\*\*280 MPa\*\*/);

  // Live Audit #42: Sylvester Matrix Equation, Zero-Sum Matrix Game Minimax Equilibrium, & Continuous Algebraic Riccati CARE / LQR
  const sylv = trySymbolicMathAndPuzzles(
    "solve the Sylvester matrix equation A X + X B = C for A = [[1, 2], [0, 3]], B = [[4, 0], [1, 5]], and C = [[9, 18], [10, 24]]",
  );
  assert.equal(sylv?.route, "math:sylvester_matrix_equation");
  assert.match(sylv?.answer ?? "", /\[\[1, 2\], \[1, 3\]\]/);

  const game = trySymbolicMathAndPuzzles(
    "find the mixed Nash equilibrium and minimax game value of the zero-sum payoff matrix [[3, -1], [-2, 4]]",
  );
  assert.equal(game?.route, "math:zero_sum_matrix_game");
  assert.match(game?.answer ?? "", /\[3\/5, 2\/5\]/);
  assert.match(game?.answer ?? "", /\[1\/2, 1\/2\]/);

  const care = trySymbolicMathAndPuzzles(
    "solve the continuous algebraic Riccati equation A^T P + P A - P B B^T P + Q = 0 for A = [[0, 1], [0, 0]], B = [[0], [1]], Q = [[1, 0], [0, 2]]",
  );
  assert.equal(care?.route, "math:continuous_algebraic_riccati");
  assert.match(care?.answer ?? "", /\[\[2, 1\], \[1, 2\]\]/);
  assert.match(care?.answer ?? "", /\[\[1, 2\]\]/);
});
