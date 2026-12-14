import test from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { SoftHardProofPlanner, tryMultiTurnDiscourse } from "../dist/index.js";

test("Wave 22: SoftHardProofPlanner proves log_a(b) and sqrt(m) irrationality via p-adic valuations and falsifies rational cases (log_4(8) = 3/2, sqrt(9) = 3)", () => {
  const planner = new SoftHardProofPlanner();

  const log23 = planner.proveMathGoal("prove that log_2(3) is irrational");
  assert.equal(log23.verdict, "HARD_VERIFIED");
  assert.match(log23.markdownSummary, /fundamental_theorem_of_arithmetic/i);

  const log612 = planner.proveMathGoal("prove that log_6(12) is irrational");
  assert.equal(log612.verdict, "HARD_VERIFIED");

  const log48 = planner.proveMathGoal("prove that log_4(8) is irrational");
  assert.equal(log48.verdict, "FALSIFIED");
  assert.match(log48.markdownSummary, /3\/2/);

  const sqrt12 = planner.proveMathGoal("prove that sqrt(12) is irrational");
  assert.equal(sqrt12.verdict, "HARD_VERIFIED");
  assert.match(sqrt12.markdownSummary, /p_adic_valuation\(p = 3\)/i);

  const sqrt9 = planner.proveMathGoal("prove that sqrt(9) is irrational");
  assert.equal(sqrt9.verdict, "FALSIFIED");
  assert.match(sqrt9.markdownSummary, /3/);
});

test("Wave 22: Calendar commute-buffer free-slot solver, top_k_frequent bucket-sort refactor, attention 1/sqrt(d_k), git reset 3-tree, and IEEE-754 NaN", () => {
  const sched = tryMultiTurnDiscourse({
    prompt:
      "i have meetings from 9:00am to 12:00pm, a 45-minute dentist appointment at 2:00pm with 20 minutes commute each way, and i finish work at 5:30pm. what is my longest uninterrupted deep-work block between 9:00am and 5:30pm?",
    history: [],
  });
  assert.equal(sched?.route, "discourse:schedule_longest_free_block");
  assert.match(sched.answer, /2h 25m \(145 min\)[\s\S]*3:05 PM – 5:30 PM/);

  const topk1 = tryMultiTurnDiscourse({
    prompt: "write a python function `top_k_frequent(nums, k)` returning the k most frequent elements",
    history: [],
  });
  assert.ok(topk1?.handled);
  const topk2 = tryMultiTurnDiscourse({
    prompt: "rewrite it in O(N) linear time using bucket sort without a heap or sorting",
    history: [
      { role: "user", text: "write top_k_frequent" },
      { role: "assistant", text: topk1.answer },
    ],
  });
  assert.equal(topk2?.route, "discourse:code_refactor_topk_bucket_sort");
  assert.ok(topk2.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", topk2.pythonCodeToVerify], { timeout: 4000, stdio: "pipe" });

  const attn = tryMultiTurnDiscourse({
    prompt: "why do transformers divide by `sqrt(d_k)` inside scaled dot-product attention `softmax(Q K^T / sqrt(d_k))`?",
    history: [],
  });
  assert.equal(attn?.route, "discourse:ml_attention_sqrt_dk_scaling");
  assert.match(attn.answer, /Var.*d_k[\s\S]*Jacobian/i);

  const gitReset = tryMultiTurnDiscourse({
    prompt: "in git, what is the difference between `git reset --soft HEAD~1`, `git reset --mixed HEAD~1`, and `git reset --hard HEAD~1`?",
    history: [],
  });
  assert.equal(gitReset?.route, "discourse:git_reset_three_modes");

  const nanEq = tryMultiTurnDiscourse({
    prompt: 'why does `float("nan") == float("nan")` return False in IEEE-754 Python and JavaScript?',
    history: [],
  });
  assert.equal(nanEq?.route, "discourse:ieee754_nan_unordered_equality");
});
