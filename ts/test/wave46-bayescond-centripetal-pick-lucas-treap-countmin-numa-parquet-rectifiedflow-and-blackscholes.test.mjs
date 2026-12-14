import assert from "node:assert/strict";
import test from "node:test";
import { execFileSync } from "node:child_process";

import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { trySolveWordProblem } from "../dist/general-cognition.js";

const isKnown = () => true;

test("Wave 46.1: Bayes' Theorem Base-Rate Fallacy Audit + Posterior QA & Centripetal Force F_c = m*v^2/r Conservation", async () => {
  // 1a. Base-Rate Neglect (Prosecutor's Fallacy): P(Disease)=1%, P(Alarm)=5%, P(Alarm | Disease)=95%, stated P(Disease | Alarm)=90% != (95% * 1%)/5% = 19%!
  const eng1 = new EpistemicComprehensionEngine();
  const r1 = await eng1.ingest(
    "The probability of hardware fault is 1%. The probability of alert trigger is 5%. The probability of alert trigger given hardware fault is 95%. The probability of hardware fault given alert trigger is 90%.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.ok(r1.gaps.some((g) => g.kind === "quantitative_inconsistency" && /19%/i.test(g.detail)));
  assert.ok(r1.probes.some((p) => p.kind === "bayes_conditional_probability_reconciliation" && p.passed === false));

  const fix1 = await eng1.tryResolveClarificationAsync(
    "Probability of hardware fault given alert trigger is 19%",
  );
  assert.equal(fix1?.handled, true);
  assert.equal(fix1?.report?.verdict, "UNDERSTOOD");
  assert.ok(fix1?.report?.probes.some((p) => p.kind === "bayes_conditional_probability_reconciliation" && p.passed === true));

  // 1b. Bayes Posterior Follow-Up QA!
  const engQa = new EpistemicComprehensionEngine();
  const rQa = await engQa.ingest(
    "The probability of intrusion is 2%. The probability of anomaly flag is 10%. The probability of anomaly flag given intrusion is 90%.",
    { isKnownSymbol: isKnown },
  );
  assert.equal(rQa.verdict, "UNDERSTOOD");
  const ansQa = engQa.tryAnswerFollowUp(
    "Based on that security audit, what is the probability of intrusion given anomaly flag?",
  );
  assert.equal(ansQa?.route, "comprehension:admitted_bayes_posterior_query");
  assert.match(ansQa?.answer || "", /^\*\*18%\*\*/);

  // 1c. Centripetal Force Conservation: F_c = 1000 kg * (20 m/s)^2 / 50 m = 8000 N = 8 kN != 12 kN!
  const engCent = new EpistemicComprehensionEngine();
  const rCent = await engCent.ingest(
    "Vehicle mass is 1000 kg. Tangential speed is 20 m/s. Turn radius is 50 m. Centripetal force is 12 kN.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(rCent.verdict, "UNDERSTOOD");
  assert.ok(rCent.gaps.some((g) => g.kind === "quantitative_inconsistency" && /8 kN/i.test(g.detail)));

  const fixCent = await engCent.tryResolveClarificationAsync("Centripetal force is 8 kN");
  assert.equal(fixCent?.handled, true);
  assert.equal(fixCent?.report?.verdict, "UNDERSTOOD");
});

test("Wave 46.2: Pick's Lattice Polygon Theorem (+ missing -1 falsifier) & Lucas's Binomial Congruence Theorem (+ composite modulus falsifier)", () => {
  const planner = new SoftHardProofPlanner();

  const pickOk = planner.proveMathGoal(
    "Prove Pick's theorem that the area of any simple integer lattice polygon is A = I + B / 2 - 1.",
  );
  assert.equal(pickOk.verdict, "HARD_VERIFIED");
  assert.match(pickOk.markdownSummary, /non-convex lattice pentagon: I = 2, B = 14, Area = 8/);

  const pickFalse = planner.proveMathGoal(
    "Prove Pick's theorem variant that for any simple lattice polygon, A = I + B / 2.",
  );
  assert.equal(pickFalse.verdict, "FALSIFIED");
  assert.match(pickFalse.markdownSummary, /unit square \[0, 1\]/i);

  const lucasOk = planner.proveMathGoal(
    "Prove Lucas's theorem that C(m, n) is congruent mod prime p to the product of C(m_k, n_k) of its base-p digits.",
  );
  assert.equal(lucasOk.verdict, "HARD_VERIFIED");
  assert.match(lucasOk.markdownSummary, /2,660\/2,660 exact modular binomial congruences/);

  const lucasFalse = planner.proveMathGoal(
    "Prove Lucas's theorem holds for composite modulus 4.",
  );
  assert.equal(lucasFalse.verdict, "FALSIFIED");
  assert.match(lucasFalse.markdownSummary, /C\(4, 2\) = 6/);
});

test("Wave 46.3: Multi-Turn Randomized Treap Split/Merge -> Order-Statistic kth & range_count + CountMinSketch executed in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "Implement a randomized `Treap` class in Python using `split` and `merge` supporting `insert`, `delete`, and `contains`.",
    history: [],
  });
  assert.equal(t1?.route, "discourse:code_randomized_treap_split_merge");
  execFileSync("python3", ["-I", "-c", t1.pythonCodeToVerify], { timeout: 5000 });

  const t2 = tryMultiTurnDiscourse({
    prompt: "Now augment the Treap nodes with subtree size to support 0-indexed `kth(k)` order statistics and `range_count(lo, hi)`.",
    history: [
      { role: "user", text: "Implement Treap" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_treap_order_statistics");
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { timeout: 5000 });

  const cms = tryMultiTurnDiscourse({
    prompt: "Implement a `CountMinSketch` class in Python with `from_error_bounds(eps, delta)`, `add(item, count)`, and `estimate(item)`.",
    history: [],
  });
  assert.equal(cms?.route, "discourse:code_count_min_sketch");
  execFileSync("python3", ["-I", "-c", cms.pythonCodeToVerify], { timeout: 5000 });
});

test("Wave 46.4: NUMA Swap Insanity & numactl, Parquet Columnar Encodings, Rectified Flow / OT-CFM & Black-Scholes Option Pricing", () => {
  const numa = tryMultiTurnDiscourse({
    prompt: "Explain Linux NUMA first-touch memory allocation, why large single-instance databases suffer NUMA swap insanity, and how `numactl --interleave=all` fixes it.",
    history: [],
  });
  assert.equal(numa?.route, "discourse:sys_numa_locality_interleave_swap_insanity");
  assert.match(numa?.answer || "", /first page-fault touch[\s\S]*numactl --interleave=all/i);

  const parquet = tryMultiTurnDiscourse({
    prompt: "Why is Apache Parquet columnar storage 10x-100x faster than row-oriented OLTP tables on analytical scans, and how do Dictionary+RLE encodings, Zone Maps, and Late Materialization work?",
    history: [],
  });
  assert.equal(parquet?.route, "discourse:db_parquet_columnar_encodings_and_late_materialization");
  assert.match(parquet?.answer || "", /Dictionary Encoding[\s\S]*min_value[\s\S]*Late Materialization/i);

  const rf = tryMultiTurnDiscourse({
    prompt: "Compare Rectified Flow and Optimal-Transport Flow Matching against DDPM diffusion schedules for few-step Euler generation.",
    history: [],
  });
  assert.equal(rf?.route, "discourse:ml_rectified_flow_matching_vs_ddpm");
  assert.match(rf?.answer || "", /x_1 - x_0[\s\S]*Reflow/i);

  const bs = trySolveWordProblem(
    "Using the Black-Scholes model, price a 1-year European call and put option on a non-dividend stock trading at $100 with strike $100, risk-free rate 5%, and annual volatility 20%.",
  );
  assert.equal(bs?.route, "general:black_scholes_option_pricing");
  assert.match(bs?.answer || "", /0\.3500[\s\S]*\$10\.45[\s\S]*\$5\.57/);
});
