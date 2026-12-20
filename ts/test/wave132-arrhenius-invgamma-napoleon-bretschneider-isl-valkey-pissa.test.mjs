import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 132.1: Arrhenius Rate Constant & Inverse-Gamma Mean + Variance QA", async () => {
  // Ea = 24.9435 kJ/mol, T = 300 K -> 1000*24.9435/(8.3145*300) = 10 -> k = 100000 * e^-10 = 4.54 1/s
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest(
    "A chemical reaction with pre-exponential factor 100000 1/s and activation energy 24.9435 kJ/mol runs at 300 K. Arrhenius rate constant is 12.5 1/s.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /4\.54/);
  const rep1 = await eng.tryResolveClarificationAsync("Arrhenius rate constant is 4.54 1/s");
  assert.equal(rep1?.report?.verdict, "UNDERSTOOD");

  // Inverse-Gamma(alpha=5, beta=12): E[X] = 12/4 = 3, Var(X) = 144 / (16 * 3) = 3
  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "An inverse-gamma distribution with shape 5 has scale 12. Inverse-gamma mean is 4.8.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  assert.match(r2.markdownSummary, /\b3\b/);
  const rep2 = await eng2.tryResolveClarificationAsync("Inverse-gamma mean is 3");
  assert.equal(rep2?.report?.verdict, "UNDERSTOOD");
  const qa2 = eng2.tryAnswerFollowUp("What is the inverse-gamma variance?");
  assert.equal(qa2?.route, "comprehension:admitted_inverse_gamma_variance_query");
  assert.match(qa2?.answer ?? "", /= 3\b/);
});

test("Wave 132.2: Pappus-Guldinus Centroid Volume & Bretschneider's Quadrilateral Area Proofs + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove the Pappus-Guldinus centroid revolution volume theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Pappus-Guldinus holds when the planar region crosses the axis of revolution").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Bretschneider's quadrilateral area formula").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Bretschneider's formula holds without cos term for every non-cyclic quadrilateral").verdict,
    "FALSIFIED",
  );
});

test("Wave 132.3: Multi-Turn IntervalSkipList -> isl_stabbing_count & Arrhenius Direct Solver", () => {
  const i1 = tryMultiTurnDiscourse({
    prompt: "implement Hanson's `IntervalSkipList` in python",
    history: [],
  });
  assert.equal(i1?.route, "discourse:code_hanson_interval_skip_list");
  execFileSync("python3", ["-I", "-c", i1.pythonCodeToVerify], { timeout: 3000 });

  const i2 = tryMultiTurnDiscourse({
    prompt: "now extend IntervalSkipList with `isl_stabbing_count(isl, queries)`",
    history: [
      { role: "user", text: "implement IntervalSkipList in python" },
      { role: "assistant", text: i1.answer },
    ],
  });
  assert.equal(i2?.route, "discourse:code_multiturn_isl_stabbing_count");
  execFileSync("python3", ["-I", "-c", i2.pythonCodeToVerify], { timeout: 3000 });

  const ar = tryGeneralCognition(
    "Using Arrhenius law with pre-exponential factor 100000 1/s and activation energy 24.9435 kJ/mol at 300 K, find the rate constant",
  );
  assert.equal(ar?.route, "general:arrhenius_rate_constant");
  assert.match(ar?.answer ?? "", /4\.54/);
});

test("Wave 132.4: Linux process_mrelease, Valkey 8.0/8.1 & PiSSA SVD Initialization", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does Linux `process_mrelease` reap OOM victim memory?", history: [] })?.route,
    "discourse:systems_linux_process_mrelease_oom_reaping",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `Valkey` scale multi-threaded async I/O and hash tables?", history: [] })?.route,
    "discourse:db_valkey_async_io_threading_and_hashtable_overhaul",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `PiSSA` principal singular value initialization vs LoRA", history: [] })?.route,
    "discourse:ml_pissa_principal_singular_value_lora_initialization",
  );
});
