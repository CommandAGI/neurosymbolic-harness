import assert from "node:assert/strict";
import test from "node:test";
import { execFileSync } from "node:child_process";

import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { trySolveWordProblem } from "../dist/general-cognition.js";

const isKnown = () => true;

test("Wave 48.1: Discrete Expected Value Lottery Reconciliation + EV/StdDev QA & Lever Torque F1*d1 = F2*d2 Conservation", async () => {
  // 1a. Expected Value Lottery Violation: 40% * $100 + 60% * $20 = $52, not $70!
  const eng1 = new EpistemicComprehensionEngine();
  const r1 = await eng1.ingest(
    "Outcome Alpha pays $100 with probability 40%. Outcome Beta pays $20 with probability 60%. Expected payoff is $70.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.ok(r1.gaps.some((g) => g.kind === "quantitative_inconsistency" && /\$52/i.test(g.detail)));
  assert.ok(r1.probes.some((p) => p.kind === "expected_value_lottery_reconciliation" && p.passed === false));

  const fix1 = await eng1.tryResolveClarificationAsync("Expected payoff is $52");
  assert.equal(fix1?.handled, true);
  assert.equal(fix1?.report?.verdict, "UNDERSTOOD");
  assert.ok(fix1?.report?.probes.some((p) => p.kind === "expected_value_lottery_reconciliation" && p.passed === true));

  // 1b. Expected Value + StdDev Follow-Up QA!
  // 50% * $80 + 50% * $20 => EV = $50, StdDev = $30!
  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "Outcome Win pays $80 with probability 50%. Outcome Loss pays $20 with probability 50%.",
    { isKnownSymbol: isKnown },
  );
  assert.equal(r2.verdict, "UNDERSTOOD");
  const qa2 = eng2.tryAnswerFollowUp("Based on that payoff distribution, what is the expected payoff?");
  assert.equal(qa2?.route, "comprehension:admitted_expected_value_query");
  assert.match(qa2?.answer || "", /^\*\*\$50\*\*[\s\S]*\$30/);

  // 1c. Mechanical Lever Torque Equilibrium: 150 N * 80 cm = 600 N * 20 cm != 480 N!
  const engLev = new EpistemicComprehensionEngine();
  const rLev = await engLev.ingest(
    "Effort force is 150 N. Effort arm is 80 cm. Load arm is 20 cm. Balanced load force is 480 N.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(rLev.verdict, "UNDERSTOOD");
  assert.ok(rLev.gaps.some((g) => g.kind === "quantitative_inconsistency" && /600 N/i.test(g.detail)));

  const fixLev = await engLev.tryResolveClarificationAsync("Balanced load force is 600 N");
  assert.equal(fixLev?.handled, true);
  assert.equal(fixLev?.report?.verdict, "UNDERSTOOD");
});

test("Wave 48.2: Erdős-Ko-Rado Theorem (+ n < 2k falsifier) & Zeckendorf's Theorem (+ consecutive non-uniqueness falsifier)", () => {
  const planner = new SoftHardProofPlanner();

  const ekrOk = planner.proveMathGoal(
    "Prove the Erdős-Ko-Rado theorem that for n >= 2k, any pairwise-intersecting family of k-subsets of [n] has size at most C(n - 1, k - 1).",
  );
  assert.equal(ekrOk.verdict, "HARD_VERIFIED");
  assert.match(ekrOk.markdownSummary, /32,768 families on \(n=6, k=2\): max intersecting size = 5/);

  const ekrFalse = planner.proveMathGoal(
    "Prove the Erdős-Ko-Rado bound C(n - 1, k - 1) holds for n = 5, k = 3.",
  );
  assert.equal(ekrFalse.verdict, "FALSIFIED");
  assert.match(ekrFalse.markdownSummary, /C\(5, 3\) = 10 > 6/);

  const zeckOk = planner.proveMathGoal(
    "Prove Zeckendorf's theorem that every positive integer has a unique representation as a sum of non-consecutive Fibonacci numbers.",
  );
  assert.equal(zeckOk.verdict, "HARD_VERIFIED");
  assert.match(zeckOk.markdownSummary, /exact multiplicity = 1 for every integer N ∈ \{1, …, 200\}/);

  const zeckFalse = planner.proveMathGoal(
    "Prove Zeckendorf's theorem holds without the non-consecutive restriction on distinct Fibonacci numbers.",
  );
  assert.equal(zeckFalse.verdict, "FALSIFIED");
  assert.match(zeckFalse.markdownSummary, /5 = 3 \+ 2/);
});

test("Wave 48.3: Multi-Turn Probabilistic SkipList -> range_query & Hungarian O(n^3) Min-Cost Assignment executed in Python", () => {
  const s1 = tryMultiTurnDiscourse({
    prompt: "Implement a probabilistic `SkipList` class in Python supporting `insert`, `search`, and `delete` in O(log n) expected time.",
    history: [],
  });
  assert.equal(s1?.route, "discourse:code_probabilistic_skiplist");
  execFileSync("python3", ["-I", "-c", s1.pythonCodeToVerify], { timeout: 5000 });

  const s2 = tryMultiTurnDiscourse({
    prompt: "Now add `range_query(lo, hi)` scanning level-0 pointers in O(log n + k) time.",
    history: [
      { role: "user", text: "Implement SkipList" },
      { role: "assistant", text: s1.answer },
    ],
  });
  assert.equal(s2?.route, "discourse:code_skiplist_range_query");
  execFileSync("python3", ["-I", "-c", s2.pythonCodeToVerify], { timeout: 5000 });

  const hung = tryMultiTurnDiscourse({
    prompt: "Implement the O(n^3) Kuhn-Munkres Hungarian algorithm `hungarian_min_cost_assignment(cost)` in Python.",
    history: [],
  });
  assert.equal(hung?.route, "discourse:code_hungarian_kuhn_munkres_assignment");
  execFileSync("python3", ["-I", "-c", hung.pythonCodeToVerify], { timeout: 5000 });
});

test("Wave 48.4: Linux seccomp-bpf + Landlock, FoundationDB Buggify DST, Mixture-of-Depths MoD & Gaussian Thin-Lens Solver", () => {
  const sec = tryMultiTurnDiscourse({
    prompt: "Why cant seccomp-bpf inspect file path pointer arguments safely, and how does Linux Landlock LSM complement seccomp-bpf for unprivileged sandboxing?",
    history: [],
  });
  assert.equal(sec?.route, "discourse:sys_linux_seccomp_bpf_and_landlock_sandboxing");
  assert.match(sec?.answer || "", /TOCTOU[\s\S]*LANDLOCK_ACCESS_FS/i);

  const dst = tryMultiTurnDiscourse({
    prompt: "How does FoundationDB use Deterministic Simulation Testing and BUGGIFY fault injection to reproduce distributed race bugs from a single seed?",
    history: [],
  });
  assert.equal(dst?.route, "discourse:dist_deterministic_simulation_testing_buggify");
  assert.match(dst?.answer || "", /single-threaded[\s\S]*BUGGIFY/i);

  const mod = tryMultiTurnDiscourse({
    prompt: "Compare Mixture-of-Depths (MoD) token capacity routing against naive token-level early exit in autoregressive transformers.",
    history: [],
  });
  assert.equal(mod?.route, "discourse:ml_mixture_of_depths_vs_early_exit");
  assert.match(mod?.answer || "", /KV[\s\S]*Top-\$?C/i);

  // Thin lens: converging f = 10 cm, object at d_o = 15 cm => 1/d_i = 1/10 - 1/15 = 1/30 => d_i = 30.00 cm, M = -2.00x (Real, Inverted, enlarged)
  const lens = trySolveWordProblem(
    "Using the thin-lens equation, an object is placed 15 cm in front of a converging lens of focal length 10 cm. Find the image distance, lateral magnification, and whether the image is real or virtual.",
  );
  assert.equal(lens?.route, "general:thin_lens_gaussian_optics");
  assert.match(lens?.answer || "", /30\.00\\text\{ cm\}[\s\S]*-2\.00\\times[\s\S]*Real, Inverted/);
});
