import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { trySymbolicMathAndPuzzles } from "../dist/systems-and-life.js";

test("Wave 244.1 (436 UNIQUE EPISTEMIC FAMILIES & 940TH TS TEST!!): Ishihara CSR (#435) & Brinch Hansen Bearing (#436)", async () => {
  const engIs = new EpistemicComprehensionEngine();
  const rIs = await engIs.ingest(
    "A level-ground Ishihara liquefaction layer has peak acceleration ratio 0.4, total vertical stress 200 kPa, effective vertical stress 100 kPa, and depth reduction factor 0.9. Ishihara cyclic stress ratio is 0.19.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rIs.verdict, "UNDERSTOOD");
  assert.match(rIs.markdownSummary, /0\.468/);
  assert.equal((await engIs.tryResolveClarificationAsync("Ishihara cyclic stress ratio is 0.468"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engIs.tryAnswerFollowUp("What is the Ishihara overburden amplification?")?.answer ?? "", /\*\*2\*\*/);

  const engBr = new EpistemicComprehensionEngine();
  const rBr = await engBr.ingest(
    "A shallow Brinch clay foundation has undrained cohesion 50 kPa, bearing factor 5.14, Brinch shape modifier 1.2, and overburden surcharge 45.8 kPa. Brinch ultimate bearing capacity is 195.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rBr.verdict, "UNDERSTOOD");
  assert.match(rBr.markdownSummary, /354\.2/);
  assert.equal((await engBr.tryResolveClarificationAsync("Brinch ultimate bearing capacity is 354.2"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engBr.tryAnswerFollowUp("What is the Brinch net cohesion term?")?.answer ?? "", /\*\*308\.4 kPa\*\*/);
});

test("Wave 244.2: Kawamata-Viehweg Vanishing Theorem & Deligne's Mixed Hodge Structure Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove the Kawamata-Viehweg vanishing theorem for nef and big Q-divisors").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove the Kawamata-Viehweg vanishing theorem for merely nef without big on P^1 x E").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Deligne's mixed Hodge structure theorem on complex algebraic varieties").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Deligne's mixed Hodge theorem forces pure weight k on non-compact C^*").verdict,
    "FALSIFIED",
  );
});

test("Wave 244.3: Multi-Turn MaekawaQuorumGridMutex -> verify_maekawa_sqrt_quorum_safety in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `MaekawaQuorumGridMutex` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_maekawa_1985_sublinear_sqrt_n_quorum_intersection_mutex");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_maekawa_sqrt_quorum_safety()` to MaekawaQuorumGridMutex",
    history: [
      { role: "user", text: "implement MaekawaQuorumGridMutex" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_maekawa_grid_quorum_pairwise_intersection_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_maekawa_sqrt_quorum_safety() is True`], { timeout: 4000 });
});

test("Wave 244.4: PR_TASK_PERF_EVENTS_DISABLE, PostgreSQL lo_manage, ReSearch, Ishihara/Brinch & Audit #39 4x4-Matrix / Surface-Area / Euler-Lagrange", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `PR_TASK_PERF_EVENTS_DISABLE` and `PR_TASK_PERF_EVENTS_ENABLE`", history: [] })?.route,
    "discourse:systems_linux_pr_task_perf_events_disable_enable_roi_pmu_bracketing",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `lo_manage` prevent orphaned Large Objects?", history: [] })?.route,
    "discourse:db_postgres_lo_extension_lo_manage_orphan_pg_largeobject_gc_trigger",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `ReSearch` Learning to Reason with Search via RL", history: [] })?.route,
    "discourse:ml_research_learning_to_reason_with_search_emergent_query_reformulation",
  );
  const is = tryGeneralCognition(
    "Compute Ishihara cyclic stress ratio for acceleration ratio 0.4, total vertical stress 200 kPa, effective vertical stress 100 kPa, and reduction factor 0.9",
  );
  assert.equal(is?.route, "general:ishihara_cyclic_stress_ratio");
  assert.match(is?.answer ?? "", /\*\*0\.468\*\*/);
  const br = tryGeneralCognition(
    "Compute Brinch ultimate bearing capacity for cohesion 50 kPa, bearing factor 5.14, modifier 1.2, and surcharge 45.8 kPa",
  );
  assert.equal(br?.route, "general:brinch_hansen_bearing");
  assert.match(br?.answer ?? "", /\*\*354\.2 kPa\*\*/);

  // Live Audit #39: 4x4 det & inverse, 4x4 symmetric eigensystem, 3D surface area & hemisphere scalar surface integral, and Euler-Lagrange
  const m4 = trySymbolicMathAndPuzzles(
    "compute the determinant and inverse of [[1, 2, 0, 0], [2, 5, 0, 0], [0, 0, 3, 1], [0, 0, 1, 1]]",
  );
  assert.equal(m4?.route, "math:matrix_nxn_det_inverse");
  assert.match(m4?.answer ?? "", /\*\*2\*\*/);
  assert.match(m4?.answer ?? "", /3\/2/);

  const eig4 = trySymbolicMathAndPuzzles(
    "compute the eigenvalues and eigenvectors of [[4, 1, 0, 0], [1, 4, 0, 0], [0, 0, 5, 2], [0, 0, 2, 5]]",
  );
  assert.equal(eig4?.route, "math:matrix_nxn_eigenvalues");
  assert.match(eig4?.answer ?? "", /\[7, 5, 3, 3\]/);

  const sa = trySymbolicMathAndPuzzles("compute the surface area of the paraboloid z = x^2 + y^2 over the disk x^2 + y^2 <= 2");
  assert.equal(sa?.route, "math:scalar_surface_integral");
  assert.match(sa?.answer ?? "", /\(13\/3\)\*pi/);

  const si = trySymbolicMathAndPuzzles("compute the scalar surface integral of z over the upper hemisphere x^2 + y^2 + z^2 = 9, z >= 0");
  assert.equal(si?.route, "math:scalar_surface_integral");
  assert.match(si?.answer ?? "", /27\*pi/);

  const el = trySymbolicMathAndPuzzles("derive the Euler-Lagrange equation for L(x, y, y') = (y')^2 + 2*x*y - y^2");
  assert.equal(el?.route, "math:euler_lagrange_equation");
  assert.match(el?.answer ?? "", /y''/);
});
