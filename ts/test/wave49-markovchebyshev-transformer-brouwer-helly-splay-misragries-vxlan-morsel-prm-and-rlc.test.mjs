import assert from "node:assert/strict";
import test from "node:test";
import { execFileSync } from "node:child_process";

import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { trySolveWordProblem } from "../dist/general-cognition.js";

const isKnown = () => true;

test("Wave 49.1: Markov & Chebyshev Tail-Probability Bounds + Tail QA & Transformer Turns-Ratio V2=V1*(N2/N1) Conservation", async () => {
  // 1a. Markov Tail-Bound Violation: Mean request latency is 20 ms => P(request latency >= 100 ms) <= 20/100 = 20%, NOT 35%!
  const eng1 = new EpistemicComprehensionEngine();
  const r1 = await eng1.ingest(
    "Mean request latency is 20 ms. The probability that request latency exceeds 100 ms is 35%.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.ok(r1.gaps.some((g) => g.kind === "quantitative_inconsistency" && /Markov[\s\S]*20%/i.test(g.detail)));
  assert.ok(r1.probes.some((p) => p.kind === "markov_chebyshev_tail_probability_bound" && p.passed === false));

  const fix1 = await eng1.tryResolveClarificationAsync(
    "Probability that request latency exceeds 100 ms is 15%",
  );
  assert.equal(fix1?.handled, true);
  assert.equal(fix1?.report?.verdict, "UNDERSTOOD");
  assert.ok(fix1?.report?.probes.some((p) => p.kind === "markov_chebyshev_tail_probability_bound" && p.passed === true));

  // 1b. Chebyshev Two-Sided Tail-Bound QA: sigma = 4 ms, delta = 10 ms => P(|X - mu| >= 10 ms) <= 16/100 = 16%!
  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "Mean clock jitter is 12 ms. Standard deviation of clock jitter is 4 ms.",
    { isKnownSymbol: isKnown },
  );
  assert.equal(r2.verdict, "UNDERSTOOD");
  const qa2 = eng2.tryAnswerFollowUp(
    "Based on that telemetry, what is the maximum probability that clock jitter deviates by at least 10 ms?",
  );
  assert.equal(qa2?.route, "comprehension:admitted_chebyshev_tail_bound_query");
  assert.match(qa2?.answer || "", /^\*\*16%\*\*[\s\S]*Chebyshev/);

  // 1c. Ideal Transformer Turns-Ratio Voltage Conservation: V2 = 240 V * (100 / 500) = 48 V != 80 V!
  const engXf = new EpistemicComprehensionEngine();
  const rXf = await engXf.ingest(
    "Primary winding is 500 turns. Secondary winding is 100 turns. Primary voltage is 240 V. Secondary voltage is 80 V.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(rXf.verdict, "UNDERSTOOD");
  assert.ok(rXf.gaps.some((g) => g.kind === "quantitative_inconsistency" && /48 V/i.test(g.detail)));

  const fixXf = await engXf.tryResolveClarificationAsync("Secondary voltage is 48 V");
  assert.equal(fixXf?.handled, true);
  assert.equal(fixXf?.report?.verdict, "UNDERSTOOD");
});

test("Wave 49.2: Brouwer's 1D Fixed-Point Theorem (+ open (0, 1) falsifier) & Helly's 1D Interval Theorem (+ non-convex falsifier)", () => {
  const planner = new SoftHardProofPlanner();

  const bOk = planner.proveMathGoal(
    "Prove Brouwer's 1D fixed-point theorem that every continuous function f : [0, 1] -> [0, 1] has a fixed point f(x) = x.",
  );
  assert.equal(bOk.verdict, "HARD_VERIFIED");
  assert.match(bOk.markdownSummary, /52-step bisection converged/);

  const bFalse = planner.proveMathGoal(
    "Prove Brouwer's fixed-point theorem on the open interval (0, 1) -> (0, 1).",
  );
  assert.equal(bFalse.verdict, "FALSIFIED");
  assert.match(bFalse.markdownSummary, /f\(x\) = x \/ 2/);

  const hOk = planner.proveMathGoal(
    "Prove Helly's 1D interval theorem that if every pair of finitely many closed intervals in R intersects, then all of them share a common point.",
  );
  assert.equal(hOk.verdict, "HARD_VERIFIED");
  assert.match(hOk.markdownSummary, /\[2, 3\.5\]/);

  const hFalse = planner.proveMathGoal(
    "Prove Helly's 1D theorem holds for arbitrary non-convex subsets of R whose pairs all intersect.",
  );
  assert.equal(hFalse.verdict, "FALSIFIED");
  assert.match(hFalse.markdownSummary, /S_1 = \{0, 1\}/);
});

test("Wave 49.3: Multi-Turn Sleator-Tarjan SplayTree -> split & join + Misra-Gries Heavy Hitters executed in Python", () => {
  const s1 = tryMultiTurnDiscourse({
    prompt: "Implement a top-down Sleator-Tarjan `SplayTree` class in Python supporting `insert`, `search`, and `delete`.",
    history: [],
  });
  assert.equal(s1?.route, "discourse:code_sleator_tarjan_splay_tree");
  execFileSync("python3", ["-I", "-c", s1.pythonCodeToVerify], { timeout: 5000 });

  const s2 = tryMultiTurnDiscourse({
    prompt: "Now add `split(key)` and `SplayTree.join(left_tree, right_tree)` using splaying.",
    history: [
      { role: "user", text: "Implement SplayTree" },
      { role: "assistant", text: s1.answer },
    ],
  });
  assert.equal(s2?.route, "discourse:code_splay_tree_split_join");
  execFileSync("python3", ["-I", "-c", s2.pythonCodeToVerify], { timeout: 5000 });

  const mg = tryMultiTurnDiscourse({
    prompt: "Implement the deterministic `misra_gries_heavy_hitters(stream, k)` streaming summary in Python.",
    history: [],
  });
  assert.equal(mg?.route, "discourse:code_misra_gries_heavy_hitters");
  execFileSync("python3", ["-I", "-c", mg.pythonCodeToVerify], { timeout: 5000 });
});

test("Wave 49.4: VXLAN PMTUD Blackholes & MSS Clamping, Morsel-Driven vs Volcano Execution, PRM vs ORM & Series RLC Solver", () => {
  const vx = tryMultiTurnDiscourse({
    prompt: "Why do small SSH/TCP handshakes succeed over a VXLAN overlay while large TLS payloads hang silently due to PMTUD blackholes, and how does TCP MSS clamping fix it?",
    history: [],
  });
  assert.equal(vx?.route, "discourse:sys_vxlan_mtu_pmtud_blackhole_mss_clamping");
  assert.match(vx?.answer || "", /1450[\s\S]*ICMP Type 3 Code 4[\s\S]*TCPMSS/i);

  const mor = tryMultiTurnDiscourse({
    prompt: "Compare DuckDB and Umbra morsel-driven vectorized query execution against classic Volcano pull-based tuple iterators.",
    history: [],
  });
  assert.equal(mor?.route, "discourse:db_morsel_driven_vectorized_vs_volcano");
  assert.match(mor?.answer || "", /next\(\)[\s\S]*2\{?,\}?048[\s\S]*NUMA/i);

  const prm = tryMultiTurnDiscourse({
    prompt: "Compare Process Reward Models (PRMs) against Outcome Reward Models (ORMs) for test-time search and RL training.",
    history: [],
  });
  assert.equal(prm?.route, "discourse:ml_prm_vs_orm_test_time_search");
  assert.match(prm?.answer || "", /Best-of-\$?N[\s\S]*reward hacking/i);

  const rlc = trySolveWordProblem(
    "A series RLC circuit has inductance 10 mH, capacitance 10 uF, and resistance 5 ohms. Calculate its resonant frequency, quality factor Q, and -3 dB bandwidth.",
  );
  assert.equal(rlc?.route, "general:series_rlc_resonance_and_q");
  assert.match(rlc?.answer || "", /503\.29 Hz[\s\S]*6\.32[\s\S]*79\.58 Hz/);
});
