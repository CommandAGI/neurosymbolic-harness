import test from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";

test("Wave 99.1: Epistemic Gompertz Survival Median + Initial Hazard QA & Jurin Capillary Rise Conservation", async () => {
  const eng1 = new EpistemicComprehensionEngine();
  const r1 = await eng1.ingest(
    "A Gompertz distribution has frailty 0.5 and rate 0.2. Gompertz median is 8.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  const fix1 = await eng1.tryResolveClarificationAsync("Gompertz median is 4.3487");
  assert.equal(fix1?.report?.verdict, "UNDERSTOOD");
  const qa1 = eng1.tryAnswerFollowUp("Based on that Gompertz distribution, what is the Gompertz initial hazard?");
  assert.equal(qa1?.route, "comprehension:admitted_gompertz_initial_hazard_query");
  assert.match(qa1?.answer ?? "", /0\.1/);

  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "A capillary tube of radius 0.5 mm holds liquid with surface tension 72 mN/m, density 1000 kg/m3, and contact angle 0 deg. Capillary rise height is 45 mm.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  const fix2 = await eng2.tryResolveClarificationAsync("Capillary rise height is 29.3578 mm");
  assert.equal(fix2?.report?.verdict, "UNDERSTOOD");
});

test("Wave 99.2: Tverberg's Convex r-Partition Theorem & Shapley–Folkman Minkowski Sum Lemma (+ Falsifiers)", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(
    planner.proveMathGoal("prove Tverberg's convex partition theorem for (r - 1)(d + 1) + 1 points in R^d").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Tverberg's theorem holds for (r - 1)(d + 1) points").verdict,
    "FALSIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Shapley-Folkman lemma for Minkowski sums of non-convex sets in R^d").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Shapley-Folkman lemma guarantees zero non-convex summands so every y_i in S_i").verdict,
    "FALSIFIED",
  );
});

test("Wave 99.3: Multi-Turn Welzl Smallest Enclosing Disk -> welzl_support_boundary & GKQuantileSketch in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "write Welzl's randomized linear-time smallest enclosing disk `welzl_min_disk(points)` function in python",
    history: [],
  });
  assert.equal(t1?.route, "discourse:code_welzl_smallest_enclosing_disk");
  execFileSync("python3", ["-I", "-c", t1.pythonCodeToVerify], { timeout: 4000 });

  const t2 = tryMultiTurnDiscourse({
    prompt: "now extend Welzl with `welzl_support_boundary(points)` returning the disk and its boundary support points",
    history: [
      { role: "user", text: "write welzl_min_disk" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_welzl_support_boundary");
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { timeout: 4000 });

  const gk = tryMultiTurnDiscourse({
    prompt: "write Greenwald and Khanna's deterministic epsilon-approximate streaming quantile `GKQuantileSketch` class in python",
    history: [],
  });
  assert.equal(gk?.route, "discourse:code_greenwald_khanna_quantile_sketch");
  execFileSync("python3", ["-I", "-c", gk.pythonCodeToVerify], { timeout: 4000 });
});

test("Wave 99.4: Linux fscrypt + blk-crypto, Aria Deterministic Reordering OCC, & DeepSeek Engram Conditional N-Gram Memory", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does Linux fscrypt with blk-crypto inline encryption compare against dm-crypt?", history: [] })?.route,
    "discourse:systems_linux_fscrypt_blk_crypto_vs_dm_crypt",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does the Aria deterministic database (VLDB 2020) execute batches and reorder WAR dependencies without Calvin's pre-declared read/write sets?", history: [] })?.route,
    "discourse:db_aria_deterministic_reordering_occ_vs_calvin",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does DeepSeek Engram conditional N-gram memory offload static lexical lookup to Host DRAM?", history: [] })?.route,
    "discourse:ml_deepseek_engram_conditional_ngram_memory",
  );
});
