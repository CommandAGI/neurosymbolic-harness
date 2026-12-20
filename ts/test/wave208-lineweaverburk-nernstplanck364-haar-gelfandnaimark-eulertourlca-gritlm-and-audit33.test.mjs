import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { decomposeGuiInstruction } from "../dist/computaco.js";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { trySymbolicMathAndPuzzles } from "../dist/systems-and-life.js";

test("Wave 208.1 (364th Epistemic Family!): Lineweaver-Burk Velocity + Km QA & Nernst-Planck Ionic Flux + Drift Share QA", async () => {
  const engLb = new EpistemicComprehensionEngine();
  const rLb = await engLb.ingest(
    "A Lineweaver-Burk enzyme assay has double-reciprocal slope 0.5, reciprocal intercept 0.25, and substrate molarity 2 mM. Lineweaver-Burk reaction velocity is 0.8.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rLb.verdict, "UNDERSTOOD");
  assert.match(rLb.markdownSummary, /\b2\b/);
  assert.equal((await engLb.tryResolveClarificationAsync("Lineweaver-Burk reaction velocity is 2"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engLb.tryAnswerFollowUp("What is the Lineweaver-Burk Michaelis constant?")?.answer ?? "", /\*\*2 mM\*\*/);

  const engNp = new EpistemicComprehensionEngine();
  const rNp = await engNp.ingest(
    "A nanopore Nernst-Planck channel has ion diffusivity 2, concentration gradient 5, reduced field factor 0.5, and local ion molarity 6 mM. Nernst-Planck ionic flux is 7.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rNp.verdict, "UNDERSTOOD");
  assert.match(rNp.markdownSummary, /\b16\b/);
  assert.equal((await engNp.tryResolveClarificationAsync("Nernst-Planck ionic flux is 16"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engNp.tryAnswerFollowUp("What is the Nernst-Planck electrophoretic share?")?.answer ?? "", /\*\*0\.375\*\*/);
});

test("Wave 208.2: Haar's Invariant Measure Theorem & Gelfand-Naimark Commutative C*-Algebra Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Haar's invariant measure theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Haar's measure theorem holds on an infinite-dimensional Hilbert space").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove the Gelfand-Naimark commutative C*-algebra theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove the Gelfand-Naimark commutative C*-algebra theorem maps non-commutative M_2(C) isomorphic to C_0").verdict,
    "FALSIFIED",
  );
});

test("Wave 208.3: Multi-Turn EulerTourRMQLCA -> euler_tree_geodesic_distance in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `EulerTourRMQLCA` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_berkman_vishkin_euler_tour_sparse_table_o1_lca");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `euler_tree_geodesic_distance(solver, u, v)` to EulerTourRMQLCA",
    history: [
      { role: "user", text: "implement EulerTourRMQLCA" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_euler_tour_tree_geodesic_distance");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    ["-I", "-c", `${code}\net = EulerTourRMQLCA(5, 0, [(0,1),(0,2),(1,3),(1,4)])\nassert euler_tree_geodesic_distance(et, 3, 2) == 3`],
    { timeout: 4000 },
  );
});

test("Wave 208.4: SO_RXQ_OVFL, pg_stat_io, GritLM, Nernst-Planck Solver & Audit #33 Jacobian / Arc Length / Linear Recurrence / VM ID", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux socket option `SO_RXQ_OVFL` sk_drops telemetry", history: [] })?.route,
    "discourse:systems_linux_so_rxq_ovfl_sk_drops_cmsg_drop_telemetry",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `pg_stat_io` track per-backend block evictions and extends?", history: [] })?.route,
    "discourse:db_postgres_pg_stat_io_backend_type_context_evictions_extends",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `Contextual AI GritLM` unified embedding and causal generation", history: [] })?.route,
    "discourse:ml_contextual_ai_gritlm_unified_bidirectional_embedding_causal_generation",
  );
  const cg = tryGeneralCognition(
    "Compute the Nernst-Planck ionic flux for diffusivity 2, gradient 5, factor 0.5, and molarity 6 mM",
  );
  assert.equal(cg?.route, "general:nernst_planck_ionic_flux");
  assert.match(cg?.answer ?? "", /\*\*16\*\*/);

  // Live Audit #33: symbolic Jacobian determinant (including custom (u, v) variables!), 3D arc length, 2nd-order linear recurrence, and VM ID prefix
  const jac = trySymbolicMathAndPuzzles(
    "compute the Jacobian determinant of [u^2 - v^2, 2*u*v] with respect to (u, v) at (3, 4)",
  );
  assert.equal(jac?.route, "math:jacobian_determinant");
  assert.match(jac?.answer ?? "", /\*\*100\*\*/);

  const arc = trySymbolicMathAndPuzzles(
    "compute the arc length of r(t) = [3*cos(t), 3*sin(t), 4*t] from t = 0 to 2",
  );
  assert.equal(arc?.route, "math:curve_arc_length");
  assert.match(arc?.answer ?? "", /\*\*10\*\*/);

  const rec = trySymbolicMathAndPuzzles(
    "solve the recurrence relation a_n = 5*a_{n-1} - 6*a_{n-2} with a_0 = 2 and a_1 = 5, and find a_6",
  );
  assert.equal(rec?.route, "math:linear_recurrence_2nd");
  assert.match(rec?.answer ?? "", /2\^n \+ 3\^n/);
  assert.match(rec?.answer ?? "", /\*\*793\*\*/);

  const steps = decomposeGuiInstruction('on uk_linux_abc123, open terminal and run python3 -c "print(42)"');
  assert.equal(steps.length, 2);
  assert.equal(steps[0].kind, "open_app");
});
