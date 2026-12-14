import assert from "node:assert/strict";
import test from "node:test";
import { execFileSync } from "node:child_process";

import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { trySolveWordProblem } from "../dist/general-cognition.js";

const KNOWN = new Set([
  "supply", "voltage", "load", "current", "power", "dissipation", "resistance",
  "primary", "uplink", "backup", "satellite", "handles", "telemetry", "link",
]);
const isKnown = (w) => KNOWN.has(String(w || "").toLowerCase());

test("Wave 26: Physical-law P=V*I & V=I*R conservation, mutual-exclusion conflicts, and disjunctive syllogism failover QA", async () => {
  // 1. P = V * I violation (12 V * 3 A = 36 W != 50 W) -> fails closed -> Socratic repair -> UNDERSTOOD!
  const engPow = new EpistemicComprehensionEngine();
  const repPowBad = await engPow.ingest(
    "Supply voltage is 12 V. Load current is 3 A. Power dissipation is 50 W.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(repPowBad.verdict, "UNDERSTOOD");
  assert.ok(repPowBad.probes.some((p) => p.kind === "physical_law_conservation" && p.passed === false));

  const powFixed = await engPow.tryResolveClarificationAsync("Power dissipation is 36 W");
  assert.equal(powFixed?.handled, true);
  assert.equal(powFixed?.report?.verdict, "UNDERSTOOD");
  assert.ok(powFixed?.report?.probes.some((p) => p.kind === "physical_law_conservation" && p.passed === true));

  // 2. Ohm's law V = I * R violation (2 A * 10 ohms = 20 V != 15 V)
  const engOhm = new EpistemicComprehensionEngine();
  const repOhmBad = await engOhm.ingest(
    "Supply voltage is 15 V. Load current is 2 A. Load resistance is 10 ohms.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(repOhmBad.verdict, "UNDERSTOOD");

  // 3. Disjunctive syllogism: Either primary uplink or backup satellite handles telemetry + Primary uplink is offline -> backup satellite!
  const engDisj = new EpistemicComprehensionEngine();
  const repDisj = await engDisj.ingest(
    "Either primary uplink or backup satellite handles telemetry. Primary uplink is offline.",
    { isKnownSymbol: isKnown },
  );
  assert.equal(repDisj.verdict, "UNDERSTOOD");
  assert.ok(repDisj.probes.some((p) => p.kind === "disjunctive_syllogism_elimination" && p.passed === true));

  const qaDisj = engDisj.tryAnswerFollowUp("Based on that rule, which link handles telemetry?");
  assert.equal(qaDisj?.route, "comprehension:admitted_disjunctive_syllogism");
  assert.match(qaDisj?.answer || "", /backup satellite/i);

  // 4. Mutual-exclusion violation when both are asserted active
  const engMutex = new EpistemicComprehensionEngine();
  const repMutex = await engMutex.ingest(
    "Primary uplink and backup satellite cannot both be active simultaneously. Primary uplink is active. Backup satellite is active.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(repMutex.verdict, "UNDERSTOOD");
  assert.ok(repMutex.gaps.some((g) => g.kind === "logical_contradiction" && /Mutual-exclusion/i.test(g.detail)));
});

test("Wave 26: Pigeonhole & Geometric Series Provers/Falsifiers, Monotonic Deque -> MedianFinder, CoW fork/CORS/Residual Jacobian, and Unit-Economics Break-Even", () => {
  const planner = new SoftHardProofPlanner();

  // 1. Pigeonhole: 13 people across 12 months -> HARD_VERIFIED; 12 people across 12 months -> FALSIFIED!
  const phOk = planner.proveMathGoal("prove that among any 13 people, at least 2 were born in the same month");
  assert.equal(phOk.verdict, "HARD_VERIFIED");
  assert.match(phOk.markdownSummary, /dirichlet_pigeonhole_principle/i);

  const phBad = planner.proveMathGoal("prove that among any 12 people, at least 2 were born in the same month");
  assert.equal(phBad.verdict, "FALSIFIED");

  // 2. Geometric series: false claim that 1 + 1/2 + 1/4 + 1/8 + ... diverges -> FALSIFIED (converges to 2);
  //    true claim that 1 + 1/2 + 1/4 + 1/8 + ... converges -> HARD_VERIFIED!
  const gsFalse = planner.proveMathGoal("prove that the infinite geometric series 1 + 1/2 + 1/4 + 1/8 + ... diverges");
  assert.equal(gsFalse.verdict, "FALSIFIED");
  assert.match(gsFalse.markdownSummary, /= 2/);

  const gsTrue = planner.proveMathGoal("prove that the infinite geometric series 1 + 1/2 + 1/4 + 1/8 + ... converges");
  assert.equal(gsTrue.verdict, "HARD_VERIFIED");

  // 3. sliding_window_maximum -> multi-turn MedianFinder
  const swm = tryMultiTurnDiscourse({
    prompt: "write a python function `sliding_window_maximum(nums, k)` in O(n) time using `collections.deque`",
    history: [],
  });
  assert.equal(swm?.route, "discourse:code_sliding_window_maximum");
  execFileSync("python3", ["-I", "-c", swm.pythonCodeToVerify], { timeout: 1500 });

  const mf = tryMultiTurnDiscourse({
    prompt: "what if instead of the window max we need a streaming `MedianFinder` supporting `add_num(x)` in O(log n) and `find_median()` in O(1)?",
    history: [
      { role: "user", text: "write sliding_window_maximum(nums, k)" },
      { role: "assistant", text: swm.answer },
    ],
  });
  assert.equal(mf?.route, "discourse:code_streaming_median_finder");
  execFileSync("python3", ["-I", "-c", mf.pythonCodeToVerify], { timeout: 1500 });

  // 4. Linux fork() CoW + Redis BGSAVE THP, CORS OPTIONS preflight, and Residual Jacobian
  const cow = tryMultiTurnDiscourse({
    prompt: "what happens inside Linux virtual memory on `fork()` — why doesn't forking a 32 GB Redis process immediately allocate 32 GB of RAM, and why can Redis `BGSAVE` still spike memory under heavy writes?",
    history: [],
  });
  assert.equal(cow?.route, "discourse:linux_fork_cow_redis_bgsave");

  const cors = tryMultiTurnDiscourse({
    prompt: "why do browsers send an HTTP OPTIONS preflight request before certain POST or PUT requests, and why doesn't a plain GET trigger one?",
    history: [],
  });
  assert.equal(cors?.route, "discourse:web_cors_options_preflight");

  const resJac = tryMultiTurnDiscourse({
    prompt: "why do deep neural networks suffer from vanishing gradients, and how do residual skip connections (x + F(x)) fix the Jacobian?",
    history: [],
  });
  assert.equal(resJac?.route, "discourse:ml_vanishing_gradients_residual_jacobian");

  // 5. Unit-economics break-even volume ($5.50 - $1.70 = $3.80/cup -> 1,800/mo -> 60/day!)
  const latte = trySolveWordProblem(
    "if a coffee shop sells lattes for $5.50 with $1.70 variable cost per cup and pays $6,840 per month in fixed rent and payroll, how many lattes per day in a 30-day month do they need to break even?",
  );
  assert.equal(latte?.route, "general:unit_economics_breakeven");
  assert.match(latte?.answer || "", /1,800[\s\S]*60\\text\{ lattes\/day\}/);
});
