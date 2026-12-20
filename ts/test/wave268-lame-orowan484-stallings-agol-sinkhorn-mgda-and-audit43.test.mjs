import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { trySymbolicMathAndPuzzles } from "../dist/systems-and-life.js";

test("Wave 268.1 (484 UNIQUE EPISTEMIC FAMILIES & 1,036 TS TESTS!!): Lame Bore Hoop Stress (#483) & Orowan Bypass Stress (#484)", async () => {
  const engLa = new EpistemicComprehensionEngine();
  const rLa = await engLa.ingest(
    "A pressurized Lame cannon barrel has internal bore pressure 60 MPa, inner radius 30 mm, and outer radius 50 mm. Lame inner hoop stress is 95.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rLa.verdict, "UNDERSTOOD");
  assert.match(rLa.markdownSummary, /127\.5/);
  assert.equal((await engLa.tryResolveClarificationAsync("Lame inner hoop stress is 127.5"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engLa.tryAnswerFollowUp("What is the Lame closed-end axial stress?")?.answer ?? "", /\*\*33\.75 MPa\*\*/);

  const engOr = new EpistemicComprehensionEngine();
  const rOr = await engOr.ingest(
    "An oxide-dispersed Orowan superalloy matrix has shear modulus 80000 MPa, Burgers vector 0.25 nm, and inter-particle spacing 100 nm. Orowan bypass shear stress is 125.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rOr.verdict, "UNDERSTOOD");
  assert.match(rOr.markdownSummary, /200/);
  assert.equal((await engOr.tryResolveClarificationAsync("Orowan bypass shear stress is 200"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engOr.tryAnswerFollowUp("What is the Orowan Taylor tensile strengthening?")?.answer ?? "", /\*\*600 MPa\*\*/);
});

test("Wave 268.2: Stallings Fibration Theorem & Agol Virtual Fibering Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(
    planner.proveMathGoal("prove Stallings's fibration theorem for compact irreducible 3-manifolds").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Stallings's fibration theorem holds without requiring ker(phi) to be finitely generated").verdict,
    "FALSIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Agol's virtual fibering theorem for closed hyperbolic 3-manifolds").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Agol's virtual fibering theorem implies elliptic spherical 3-manifolds virtually fiber over S^1").verdict,
    "FALSIFIED",
  );
});

test("Wave 268.3: Multi-Turn SinkhornKnoppEntropicOt -> verify_sinkhorn_marginal_conservation in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `SinkhornKnoppEntropicOt` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_cuturi_2013_sinkhorn_knopp_entropic_optimal_transport");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_sinkhorn_marginal_conservation()` to SinkhornKnoppEntropicOt",
    history: [
      { role: "user", text: "implement SinkhornKnoppEntropicOt" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_sinkhorn_knopp_marginal_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_sinkhorn_marginal_conservation() is True`], { timeout: 4000 });
});

test("Wave 268.4: tcp_frto, PostgreSQL track_commit_timestamp, MGDA, Lame/Orowan & Audit #43 Hungarian + Discrete Lyapunov + Interpolation", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does Linux `tcp_frto` detect spurious wireless RTO timeouts?", history: [] })?.route,
    "discourse:systems_linux_tcp_frto_rfc5682_spurious_rto_detection",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `track_commit_timestamp` support LWW logical replication conflict resolution?", history: [] })?.route,
    "discourse:db_postgres_track_commit_timestamp_pg_xact_commit_ts_conflict",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `MGDA` find a common multi-objective Pareto descent direction via Frank-Wolfe?", history: [] })?.route,
    "discourse:ml_mgda_desideri_multiple_gradient_descent_minimum_norm_hull",
  );
  const la = tryGeneralCognition("Compute Lame inner hoop stress for internal bore pressure 60 MPa, inner radius 30 mm, and outer radius 50 mm");
  assert.equal(la?.route, "general:lame_hoop_stress");
  assert.match(la?.answer ?? "", /\*\*127\.5 MPa\*\*/);
  const or = tryGeneralCognition("Compute Orowan bypass shear stress for shear modulus 80000 MPa, Burgers vector 0.25 nm, and inter-particle spacing 100 nm");
  assert.equal(or?.route, "general:orowan_bypass_stress");
  assert.match(or?.answer ?? "", /\*\*200 MPa\*\*/);

  // Live Audit #43: Hungarian Kuhn-Munkres Assignment, Discrete-Time Stein/Lyapunov, & Exact Rational Polynomial Interpolation
  const hung = trySymbolicMathAndPuzzles(
    "solve the minimum-cost assignment problem for cost matrix [[9, 2, 7, 8], [6, 4, 3, 7], [5, 8, 1, 8], [7, 6, 9, 4]]",
  );
  assert.equal(hung?.route, "math:hungarian_assignment");
  assert.match(hung?.answer ?? "", /\*\*13\*\*/);

  const dlyap = trySymbolicMathAndPuzzles(
    "solve the discrete-time Lyapunov equation A^T P A - P = -I for A = [[0.5, 0], [0.5, 0.5]]",
  );
  assert.equal(dlyap?.route, "math:discrete_lyapunov_equation");
  assert.match(dlyap?.answer ?? "", /\[\[56\/27, 4\/9\], \[4\/9, 4\/3\]\]/);

  const interp = trySymbolicMathAndPuzzles(
    "find the interpolating polynomial passing through the points (0, 1), (1, 3), (2, 7), (3, 15)",
  );
  assert.equal(interp?.route, "math:polynomial_interpolation");
  assert.match(interp?.answer ?? "", /\(1\/3\)\*x\^3 \+ \(5\/3\)\*x \+ 1/);
});
