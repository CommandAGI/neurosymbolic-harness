import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { trySymbolicMathAndPuzzles } from "../dist/systems-and-life.js";

test("Wave 250.1 (250TH WAVE MILESTONE — 448 EPISTEMIC FAMILIES & 964TH TS TEST!!): Broms Lateral Pile (#447) & Yalin Saltation (#448)", async () => {
  const engBm = new EpistemicComprehensionEngine();
  const rBm = await engBm.ingest(
    "A short Broms laterally-loaded clay pile has undrained shear strength 60 kPa, pile diameter 0.8 m, and embedment depth 4.2 m. Broms lateral pile capacity is 780.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rBm.verdict, "UNDERSTOOD");
  assert.match(rBm.markdownSummary, /1296/);
  assert.equal((await engBm.tryResolveClarificationAsync("Broms lateral pile capacity is 1296"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engBm.tryAnswerFollowUp("What is the Broms effective resistive length?")?.answer ?? "", /\*\*3 m\*\*/);

  const engYa = new EpistemicComprehensionEngine();
  const rYa = await engYa.ingest(
    "A saltating Yalin gravel riverbed has calibration constant 0.635, excess tractive stage 2.4, and logarithmic damping ratio 0.25. Yalin saltation bedload intensity is 0.48.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rYa.verdict, "UNDERSTOOD");
  assert.match(rYa.markdownSummary, /1\.143/);
  assert.equal((await engYa.tryResolveClarificationAsync("Yalin saltation bedload intensity is 1.143"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engYa.tryAnswerFollowUp("What is the Yalin undamped excess intensity?")?.answer ?? "", /\*\*1\.524\*\*/);
});

test("Wave 250.2: Nadel's Multiplier Ideal Vanishing Theorem & Bochner-Martinelli Integral Formula + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(
    planner.proveMathGoal("prove Nadel's multiplier ideal vanishing theorem on projective manifolds").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Nadel's vanishing theorem holds for merely semi-positive trivial curvature dd^c phi >= 0").verdict,
    "FALSIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Bochner-Martinelli integral representation formula on bounded domains in C^n").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Bochner-Martinelli formula kernel is holomorphic in z for n >= 2").verdict,
    "FALSIFIED",
  );
});

test("Wave 250.3: Multi-Turn GivensHessenbergQrStep -> verify_givens_hessenberg_qr_orthogonality in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `GivensHessenbergQrStep` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_givens_upper_hessenberg_quadratic_qr_step");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_givens_hessenberg_qr_orthogonality()` to GivensHessenbergQrStep",
    history: [
      { role: "user", text: "implement GivensHessenbergQrStep" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_givens_hessenberg_qr_rq_preservation_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_givens_hessenberg_qr_orthogonality() is True`], { timeout: 4000 });
});

test("Wave 250.4: IORING_REGISTER_PBUF_RING, PostgreSQL enable_presorted_aggregate, Selective Checkpointing, Broms/Yalin & Audit #40 Cauchy Residue + PDEs", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does Linux `tcp_shrink_window` retract advertised TCP receive windows?", history: [] })?.route,
    "discourse:systems_linux_tcp_shrink_window_rfc7323_rwin_retraction",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `enable_presorted_aggregate` avoid per-group sorts?", history: [] })?.route,
    "discourse:db_postgres_enable_presorted_aggregate_index_ordered_agg_args",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `Selective Activation Checkpointing` in Megatron-LM", history: [] })?.route,
    "discourse:ml_selective_activation_checkpointing_attention_softmax_vs_gemm",
  );
  const bm = tryGeneralCognition(
    "Compute Broms lateral pile capacity for shear strength 60 kPa, diameter 0.8 m, and embedment depth 4.2 m",
  );
  assert.equal(bm?.route, "general:broms_lateral_pile_capacity");
  assert.match(bm?.answer ?? "", /\*\*1296 kN\*\*/);
  const ya = tryGeneralCognition(
    "Compute Yalin saltation bedload intensity for constant 0.635, stage 2.4, and damping ratio 0.25",
  );
  assert.equal(ya?.route, "general:yalin_bedload_intensity");
  assert.match(ya?.answer ?? "", /\*\*1\.143\*\*/);

  // Live Audit #40: Cauchy Residue Complex Contour Integral, 1D Heat PDE, 1D Wave PDE, & 2D Laplace Harmonic Dirichlet PDE
  const cr = trySymbolicMathAndPuzzles(
    "use the residue theorem to compute the counterclockwise contour integral of 1 / ((z - 1) * (z - 3)) around the circle |z| = 2",
  );
  assert.equal(cr?.route, "math:cauchy_residue_contour_integral");
  assert.match(cr?.answer ?? "", /-pi\*i/);

  const heat = trySymbolicMathAndPuzzles(
    "solve the 1D heat equation u_t = 3 * u_xx on [0, pi] with u(0, t) = u(pi, t) = 0 and u(x, 0) = 4*sin(x) - 2*sin(3*x)",
  );
  assert.equal(heat?.route, "math:pde_1d_ibvp");
  assert.match(heat?.answer ?? "", /4\*exp\(-3\*t\)\*sin\(x\)/);
  assert.match(heat?.answer ?? "", /2\*exp\(-27\*t\)\*sin\(3\*x\)/);

  const wave = trySymbolicMathAndPuzzles(
    "solve the 1D wave equation u_tt = 4 * u_xx on [0, pi] with u(0, t) = u(pi, t) = 0, u(x, 0) = 3*sin(2*x), and u_t(x, 0) = 8*sin(x)",
  );
  assert.equal(wave?.route, "math:pde_1d_ibvp");
  assert.match(wave?.answer ?? "", /3\*cos\(4\*t\)\*sin\(2\*x\)/);
  assert.match(wave?.answer ?? "", /4\*sin\(2\*t\)\*sin\(x\)/);

  const lap = trySymbolicMathAndPuzzles(
    "solve the 2D Laplace equation u_xx + u_yy = 0 on [0, pi] x [0, 1] with u(0, y) = u(pi, y) = 0, u(x, 0) = 0, and u(x, 1) = 5*sin(2*x)",
  );
  assert.equal(lap?.route, "math:pde_2d_laplace");
  assert.match(lap?.answer ?? "", /sinh\(2\*y\)/);
  assert.match(lap?.answer ?? "", /sin\(2\*x\)/);
});
