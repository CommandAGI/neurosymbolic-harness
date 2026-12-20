import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 264.1: Norton Secondary Creep (#475) & Larson-Miller Rupture Parameter (#476)", async () => {
  const engNo = new EpistemicComprehensionEngine();
  const rNo = await engNo.ingest(
    "A high-temperature Norton superalloy blade has creep prefactor 0.0002, applied tensile stress 10 MPa, and Norton stress exponent 3. Norton steady creep rate is 0.45.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rNo.verdict, "UNDERSTOOD");
  assert.match(rNo.markdownSummary, /0\.2/);
  assert.equal((await engNo.tryResolveClarificationAsync("Norton steady creep rate is 0.2"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engNo.tryAnswerFollowUp("What is the Norton doubled-stress creep rate?")?.answer ?? "", /\*\*1\.6\*\*/);

  const engLm = new EpistemicComprehensionEngine();
  const rLm = await engLm.ingest(
    "A creep-tested Larson-Miller turbine disk has absolute temperature 1000 K, log10 rupture life 4, and material constant 20. Larson-Miller rupture parameter is 31.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rLm.verdict, "UNDERSTOOD");
  assert.match(rLm.markdownSummary, /24/);
  assert.equal((await engLm.tryResolveClarificationAsync("Larson-Miller rupture parameter is 24"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engLm.tryAnswerFollowUp("What is the Larson-Miller rupture life?")?.answer ?? "", /\*\*10000 h\*\*/);
});

test("Wave 264.2: Perelman Ricci Flow Geometrization & JSJ Torus Decomposition + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(
    planner.proveMathGoal("prove Perelman's Ricci flow geometrization theorem for simply-connected closed 3-manifolds").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Perelman's geometrization theorem implies every homology 3-sphere with H_1 = 0 is homeomorphic to S^3").verdict,
    "FALSIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the JSJ torus decomposition theorem for closed orientable irreducible 3-manifolds").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the JSJ torus decomposition theorem is unique on reducible connected sums without Kneser-Milnor").verdict,
    "FALSIFIED",
  );
});

test("Wave 264.3: Multi-Turn FreundTfqmrSolver -> verify_tfqmr_smooth_quasi_minimal_convergence in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `FreundTfqmrSolver` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_freund_1993_transpose_free_qmr_tfqmr");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_tfqmr_smooth_quasi_minimal_convergence()` to FreundTfqmrSolver",
    history: [
      { role: "user", text: "implement FreundTfqmrSolver" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_freund_tfqmr_quasi_minimal_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_tfqmr_smooth_quasi_minimal_convergence() is True`], { timeout: 4000 });
});

test("Wave 264.4: page_lock_unfairness, PostgreSQL effective_io_concurrency, ASAM & Norton/Larson-Miller Calculators", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does Linux `page_lock_unfairness` prevent writer starvation on contended folios?", history: [] })?.route,
    "discourse:systems_linux_vm_page_lock_unfairness_writer_starvation_cap",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `effective_io_concurrency` control bitmap heap prefetching?", history: [] })?.route,
    "discourse:db_postgres_effective_io_concurrency_bitmap_heap_prefetch",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `ASAM` make sharpness-aware perturbation scale-invariant?", history: [] })?.route,
    "discourse:ml_asam_adaptive_scale_invariant_sharpness_aware_minimization",
  );
  const no = tryGeneralCognition("Compute Norton steady creep rate for creep prefactor 0.0002, applied tensile stress 10 MPa, and Norton stress exponent 3");
  assert.equal(no?.route, "general:norton_creep_rate");
  assert.match(no?.answer ?? "", /\*\*0\.2 1\/h\*\*/);
  const lm = tryGeneralCognition("Compute Larson-Miller rupture parameter for absolute temperature 1000 K, log10 rupture life 4, and material constant 20");
  assert.equal(lm?.route, "general:larson_miller_parameter");
  assert.match(lm?.answer ?? "", /\*\*24\*\*/);
});
