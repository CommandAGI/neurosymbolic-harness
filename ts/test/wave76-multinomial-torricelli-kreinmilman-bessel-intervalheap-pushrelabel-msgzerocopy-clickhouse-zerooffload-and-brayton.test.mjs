import assert from "node:assert/strict";
import test from "node:test";
import { execFileSync } from "node:child_process";

import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { trySolveWordProblem } from "../dist/general-cognition.js";

const isKnown = () => true;

test("Wave 76.1: Epistemic Multinomial Negative Covariance + Pooled Variance QA & Torricelli Efflux Speed Conservation", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest(
    "A multinomial experiment of 100 trials has category probabilities 30% and 20%. Category covariance is 6.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.ok(r1.gaps.some((g) => g.kind === "quantitative_inconsistency" && /-6\b/.test(g.detail)));

  const rep1 = await eng.tryResolveClarificationAsync("Category covariance is -6");
  assert.equal(rep1?.handled, true);
  assert.equal(rep1?.report?.verdict, "UNDERSTOOD");

  const qa1 = eng.tryAnswerFollowUp("Based on that multinomial experiment, what is the pooled category variance?");
  assert.equal(qa1?.route, "comprehension:admitted_multinomial_pooled_variance_query");
  assert.match(qa1?.answer || "", /= 25\b/);

  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "Water head depth is 5 m. Orifice efflux speed is 15 m/s.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  assert.ok(r2.gaps.some((g) => g.kind === "quantitative_inconsistency" && /9\.9029 m\/s/.test(g.detail)));

  const rep2 = await eng2.tryResolveClarificationAsync("Orifice efflux speed is 9.9029 m/s");
  assert.equal(rep2?.handled, true);
  assert.equal(rep2?.report?.verdict, "UNDERSTOOD");
});

test("Wave 76.2: ProofPlanner — Krein-Milman Extreme-Point Theorem & Bessel's Orthonormal Inequality (+ Falsifiers)", () => {
  const planner = new SoftHardProofPlanner();
  const p1 = planner.proveMathGoal(
    "prove the Krein-Milman extreme-point theorem for compact convex sets in locally convex Hausdorff spaces",
  );
  assert.equal(p1.verdict, "HARD_VERIFIED");
  assert.match(p1.markdownSummary, /Zorn's Lemma/);

  const f1 = planner.proveMathGoal(
    "prove the Krein-Milman theorem holds without compactness on the closed unit ball of L1([0, 1])",
  );
  assert.equal(f1.verdict, "FALSIFIED");
  assert.match(f1.markdownSummary, /Ext\(B\) = ∅/);

  const p2 = planner.proveMathGoal(
    "prove Bessel's orthonormal inequality in an inner-product space",
  );
  assert.equal(p2.verdict, "HARD_VERIFIED");
  assert.match(p2.markdownSummary, /8\.84[\s\S]*16\.16/);

  const f2 = planner.proveMathGoal(
    "prove Bessel's inequality always holds with equality for any incomplete orthonormal subset",
  );
  assert.equal(f2.verdict, "FALSIFIED");
  assert.match(f2.markdownSummary, /2 < 3/);
});

test("Wave 76.3: Multi-Turn IntervalHeap DEPQ -> interval_heap_trimmed_extremes & Push-Relabel Max-Flow in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "write a python `IntervalHeap` double-ended priority queue class supporting O(log n) `push`, `pop_min`, and `pop_max`",
    history: [],
  });
  assert.ok(t1 && t1.handled && t1.pythonCodeToVerify);
  assert.equal(t1.route, "discourse:code_interval_heap_double_ended_pq");
  execFileSync("python3", ["-I", "-c", t1.pythonCodeToVerify], { timeout: 4000 });

  const t2 = tryMultiTurnDiscourse({
    prompt: "now extend it with `interval_heap_trimmed_extremes(values, k)` popping the k smallest and k largest elements",
    history: [
      { role: "user", text: "write IntervalHeap" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2 && t2.handled && t2.pythonCodeToVerify);
  assert.equal(t2.route, "discourse:code_multiturn_interval_heap_trimmed_extremes");
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { timeout: 4000 });

  const t3 = tryMultiTurnDiscourse({
    prompt: "write a python function `push_relabel_max_flow(n, edges, source, sink)` implementing Goldberg-Tarjan push-relabel max-flow with gap heuristic",
    history: [],
  });
  assert.ok(t3 && t3.handled && t3.pythonCodeToVerify);
  assert.equal(t3.route, "discourse:code_goldberg_tarjan_push_relabel_max_flow");
  execFileSync("python3", ["-I", "-c", t3.pythonCodeToVerify], { timeout: 4000 });
});

test("Wave 76.4: Linux MSG_ZEROCOPY Page-Pinning, ClickHouse Sparse Primary Index, ZeRO-Offload/PagedAdamW & Brayton Cycle", () => {
  const s1 = tryMultiTurnDiscourse({
    prompt: "how does Linux MSG_ZEROCOPY pin user buffers and require SO_EE_ORIGIN_ZEROCOPY completion tracking?",
    history: [],
  });
  assert.ok(s1?.handled);
  assert.equal(s1.route, "discourse:systems_linux_msg_zerocopy_page_pinning");

  const s2 = tryMultiTurnDiscourse({
    prompt: "how does ClickHouse MergeTree index trillions of rows in RAM using an 8192-row sparse primary index instead of a dense B-tree?",
    history: [],
  });
  assert.ok(s2?.handled);
  assert.equal(s2.route, "discourse:db_clickhouse_sparse_primary_index_granules");

  const s3 = tryMultiTurnDiscourse({
    prompt: "how do ZeRO-Offload and PagedAdamW prevent optimizer-state CUDA OOM during LLM training?",
    history: [],
  });
  assert.ok(s3?.handled);
  assert.equal(s3.route, "discourse:ml_zero_offload_and_paged_adamw");

  const s4 = trySolveWordProblem(
    "For an ideal Brayton cycle with pressure ratio 16, specific-heat ratio 1.4, and inlet temperature 288 K, calculate thermal efficiency and compressor exit temperature",
  );
  assert.ok(s4?.handled);
  assert.equal(s4.route, "general:brayton_cycle_thermal_efficiency");
  assert.match(s4.answer, /54\.71\\%[\s\S]*635\.96/);
});
