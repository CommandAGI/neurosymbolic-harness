import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { trySymbolicMathAndPuzzles } from "../dist/systems-and-life.js";

test("Wave 292.1 (532 EPISTEMIC FAMILIES, 100,000+ SFT & 1,132 TS TESTS MILESTONE!!): Walk-Off (#531) & Petermann Splice (#532!)", async () => {
  const engWo = new EpistemicComprehensionEngine();
  const rWo = await engWo.ingest(
    "A bichromatic Walk-off nonlinear beta-barium-borate crystal has pulse duration 120 fs and group-velocity mismatch 30 fs/mm. Walk-off interaction length is 7.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rWo.verdict, "UNDERSTOOD");
  assert.match(rWo.markdownSummary, /\b4\b/);
  assert.equal((await engWo.tryResolveClarificationAsync("Walk-off interaction length is 4"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engWo.tryAnswerFollowUp("What is the Walk-off temporal delay per centimeter?")?.answer ?? "", /\*\*300 fs\*\*/);

  const engPt = new EpistemicComprehensionEngine();
  const rPt = await engPt.ingest(
    "A butt-coupled Petermann single-mode fiber splice has launch mode-field radius 3 um and receive mode-field radius 4 um. Petermann splice transmission is 0.72.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rPt.verdict, "UNDERSTOOD");
  assert.match(rPt.markdownSummary, /0\.9216/);
  assert.equal((await engPt.tryResolveClarificationAsync("Petermann splice transmission is 0.9216"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engPt.tryAnswerFollowUp("What is the Petermann splice insertion loss fraction?")?.answer ?? "", /\*\*0\.0784\*\*/);
});

test("Wave 292.2: Condorcet's Jury Theorem & Kleene's Omega-Continuous Fixed-Point Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(
    planner.proveMathGoal("prove Condorcet's jury theorem").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Condorcet's jury theorem holds when individual accuracy p < 1/2").verdict,
    "FALSIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Kleene's omega-continuous fixed-point theorem").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Kleene's fixed-point theorem shows omega iterations suffice for every monotone operator without Scott continuity").verdict,
    "FALSIFIED",
  );
});

test("Wave 292.3: Multi-Turn ArithmeticRangeCoder -> verify_range_coder_lossless_skewed_stream_compression in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `ArithmeticRangeCoder` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_arithmetic_range_interval_entropy_coder");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_range_coder_lossless_skewed_stream_compression()` to ArithmeticRangeCoder",
    history: [
      { role: "user", text: "implement ArithmeticRangeCoder" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_arithmetic_range_coder_sub_bit_entropy_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_range_coder_lossless_skewed_stream_compression() is True`], { timeout: 4000 });
});

test("Wave 292.4: tcp_tso_win_divisor, trace_recovery_messages, Snoo, Walk-Off/Petermann & Audit #47 TSP + Chromatic + PageRank", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does Linux `tcp_tso_win_divisor` cap single-TSO GSO wire microbursts?", history: [] })?.route,
    "discourse:systems_linux_tcp_tso_win_divisor_gso_burst_fraction",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `trace_recovery_messages` isolate Hot Standby conflict forensics?", history: [] })?.route,
    "discourse:db_postgres_trace_recovery_messages_standby_hot_conflict_forensics",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `Snoo optimizer` decouple orthogonalized direction from RMS step length?", history: [] })?.route,
    "discourse:ml_snoo_step_normalized_orthogonalized_optimizer_llm",
  );
  const wo = tryGeneralCognition(
    "Compute Walk-off interaction length for pulse duration 120 fs and velocity mismatch 30 fs/mm",
  );
  assert.equal(wo?.route, "general:walkoff_interaction_length");
  assert.match(wo?.answer ?? "", /\*\*4 mm\*\*/);
  const pt = tryGeneralCognition(
    "Compute Petermann splice transmission for launch mode-field radius 3 um and receive mode-field radius 4 um",
  );
  assert.equal(pt?.route, "general:petermann_splice_transmission");
  assert.match(pt?.answer ?? "", /\*\*0\.9216\*\*/);

  // Live Audit #47: Held-Karp Exact TSP, Exact Graph Chromatic Number, & Exact PageRank Vector
  const tsp = trySymbolicMathAndPuzzles(
    "find the exact minimum-cost Traveling Salesperson tour starting at city 0 for distance matrix [[0, 10, 15, 20], [10, 0, 35, 25], [15, 35, 0, 30], [20, 25, 30, 0]]",
  );
  assert.equal(tsp?.route, "math:tsp_held_karp");
  assert.match(tsp?.answer ?? "", /\*\*80\*\*/);

  const chr = trySymbolicMathAndPuzzles(
    "find the exact chromatic number and a proper minimum vertex coloring for undirected adjacency matrix [[0, 1, 1, 0, 0], [1, 0, 1, 1, 0], [1, 1, 0, 1, 1], [0, 1, 1, 0, 1], [0, 0, 1, 1, 0]]",
  );
  assert.equal(chr?.route, "math:graph_chromatic_number");
  assert.match(chr?.answer ?? "", /\*\*3\*\*/);

  const pr = trySymbolicMathAndPuzzles(
    "compute the exact PageRank vector with damping factor d = 0.85 for directed adjacency matrix [[0, 1, 1], [0, 0, 1], [1, 0, 0]]",
  );
  assert.equal(pr?.route, "math:pagerank_stationary");
  assert.match(pr?.answer ?? "", /0\.397400/);
});
