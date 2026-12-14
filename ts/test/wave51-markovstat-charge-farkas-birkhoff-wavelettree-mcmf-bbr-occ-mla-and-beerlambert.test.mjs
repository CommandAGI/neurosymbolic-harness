import assert from "node:assert/strict";
import test from "node:test";
import { execFileSync } from "node:child_process";

import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { trySolveWordProblem } from "../dist/general-cognition.js";

const isKnown = () => true;

test("Wave 51.1: 2-State Markov Stationary Detailed-Balance Audit + QA & Electric Charge Q=I*t Conservation", async () => {
  // 1a. Markov Detailed Balance Violation: p(up -> down)=10%, p(down -> up)=40% => pi(up) = 40/(10+40) = 80%, NOT 65%!
  const eng1 = new EpistemicComprehensionEngine();
  const r1 = await eng1.ingest(
    "The transition probability from healthy node to degraded node is 10%. The transition probability from degraded node to healthy node is 40%. The stationary probability of healthy node is 65%.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.ok(r1.gaps.some((g) => g.kind === "quantitative_inconsistency" && /80%/i.test(g.detail)));
  assert.ok(r1.probes.some((p) => p.kind === "markov_stationary_detailed_balance" && p.passed === false));

  const fix1 = await eng1.tryResolveClarificationAsync(
    "Stationary probability of healthy node is 80%",
  );
  assert.equal(fix1?.handled, true);
  assert.equal(fix1?.report?.verdict, "UNDERSTOOD");
  assert.ok(fix1?.report?.probes.some((p) => p.kind === "markov_stationary_detailed_balance" && p.passed === true));

  // 1b. Markov Stationary Probability Follow-Up QA: p(active -> idle)=15%, p(idle -> active)=45% => pi(active) = 45/60 = 75%!
  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "The transition rate from active state to idle state is 15%. The transition rate from idle state to active state is 45%.",
    { isKnownSymbol: isKnown },
  );
  assert.equal(r2.verdict, "UNDERSTOOD");
  const qa2 = eng2.tryAnswerFollowUp("Based on that Markov model, what is the stationary probability of active state?");
  assert.equal(qa2?.route, "comprehension:admitted_markov_stationary_query");
  assert.match(qa2?.answer || "", /^\*\*75%\*\*/);

  // 1c. Electric Charge Conservation (Q = I * t): 2.5 A * 40 s = 100 coulombs != 150 coulombs!
  const engQ = new EpistemicComprehensionEngine();
  const rQ = await engQ.ingest(
    "Charging current is 2.5 A. Charging duration is 40 s. Transferred electric charge is 150 coulombs.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(rQ.verdict, "UNDERSTOOD");
  assert.ok(rQ.gaps.some((g) => g.kind === "quantitative_inconsistency" && /100 coulombs/i.test(g.detail)));

  const fixQ = await engQ.tryResolveClarificationAsync("Transferred electric charge is 100 coulombs");
  assert.equal(fixQ?.handled, true);
  assert.equal(fixQ?.report?.verdict, "UNDERSTOOD");
});

test("Wave 51.2: Farkas' Lemma (+ unconstrained x falsifier) & Birkhoff-von Neumann Theorem (+ row-stochastic falsifier)", () => {
  const planner = new SoftHardProofPlanner();

  const fkOk = planner.proveMathGoal(
    "Prove Farkas' Lemma that either Ax = b has a non-negative solution x >= 0 or there exists y such that A^T y >= 0 and b^T y < 0.",
  );
  assert.equal(fkOk.verdict, "HARD_VERIFIED");
  assert.match(fkOk.markdownSummary, /polyhedral cone[\s\S]*b\^T y = -2 < 0/);

  const fkFalse = planner.proveMathGoal(
    "Prove Farkas' Lemma holds for unconstrained x in R^n with A^T y >= 0 and b^T y < 0.",
  );
  assert.equal(fkFalse.verdict, "FALSIFIED");
  assert.match(fkFalse.markdownSummary, /Fredholm alternative/);

  const bvnOk = planner.proveMathGoal(
    "Prove the Birkhoff-von Neumann theorem that every doubly stochastic matrix is a convex combination of permutation matrices.",
  );
  assert.equal(bvnOk.verdict, "HARD_VERIFIED");
  assert.match(bvnOk.markdownSummary, /0\.5 I \+ 0\.3 C_3 \+ 0\.2 C_3²/);

  const bvnFalse = planner.proveMathGoal(
    "Prove the Birkhoff-von Neumann theorem holds for every row-stochastic matrix.",
  );
  assert.equal(bvnFalse.verdict, "FALSIFIED");
  assert.match(bvnFalse.markdownSummary, /column-1 sum = 2/);
});

test("Wave 51.3: Multi-Turn WaveletTree (range_kth -> range_less_equal) & Min-Cost Max-Flow executed in Python", () => {
  const w1 = tryMultiTurnDiscourse({
    prompt: "Implement a `WaveletTree` class in Python supporting 1-indexed subarray order statistics `range_kth(l, r, k)` in O(log sigma) time.",
    history: [],
  });
  assert.equal(w1?.route, "discourse:code_wavelet_tree_range_kth");
  execFileSync("python3", ["-I", "-c", w1.pythonCodeToVerify], { timeout: 5000 });

  const w2 = tryMultiTurnDiscourse({
    prompt: "Now add `range_less_equal(l, r, upper)` counting elements <= upper in `arr[l..r]` in O(log sigma) time.",
    history: [
      { role: "user", text: "Implement WaveletTree" },
      { role: "assistant", text: w1.answer },
    ],
  });
  assert.equal(w2?.route, "discourse:code_wavelet_tree_range_less_equal");
  execFileSync("python3", ["-I", "-c", w2.pythonCodeToVerify], { timeout: 5000 });

  const mcmf = tryMultiTurnDiscourse({
    prompt: "Implement minimum-cost maximum-flow `min_cost_max_flow(n, edges, source, sink)` in Python using successive shortest augmenting paths.",
    history: [],
  });
  assert.equal(mcmf?.route, "discourse:code_min_cost_max_flow");
  execFileSync("python3", ["-I", "-c", mcmf.pythonCodeToVerify], { timeout: 5000 });
});

test("Wave 51.4: TCP BBR vs CUBIC Bufferbloat, Kung-Robinson OCC vs 2PL, DeepSeek MLA vs GQA & Beer-Lambert Solver", () => {
  const bbr = tryMultiTurnDiscourse({
    prompt: "Compare TCP BBR model-based pacing against loss-based CUBIC congestion control under deep router buffers (bufferbloat) and shallow wireless loss.",
    history: [],
  });
  assert.equal(bbr?.route, "discourse:sys_tcp_bbr_vs_cubic_bufferbloat");
  assert.match(bbr?.answer || "", /BtlBw[\s\S]*RTprop[\s\S]*ProbeBW/);

  const occ = tryMultiTurnDiscourse({
    prompt: "Compare Kung-Robinson Optimistic Concurrency Control (OCC) against pessimistic Two-Phase Locking (2PL) under read-mostly vs hot-row contention.",
    history: [],
  });
  assert.equal(occ?.route, "discourse:db_occ_vs_pessimistic_2pl");
  assert.match(occ?.answer || "", /Validation Phase[\s\S]*thrashing/i);

  const mla = tryMultiTurnDiscourse({
    prompt: "How does Multi-Head Latent Attention (MLA) in DeepSeek-V2 and DeepSeek-V3 compress the KV-cache beyond GQA while handling RoPE?",
    history: [],
  });
  assert.equal(mla?.route, "discourse:ml_mla_multi_head_latent_attention");
  assert.match(mla?.answer || "", /Matrix Absorption[\s\S]*Decoupled Rotary Key/i);

  // Beer-Lambert: epsilon = 25000 L/(mol*cm), pathlength = 1 cm, concentration = 40 uM (4e-5 mol/L) => A = 1.0000, T = 10.00%!
  const bl = trySolveWordProblem(
    "Using the Beer-Lambert law, calculate the optical absorbance and percent transmittance of a solution with molar absorptivity 25000 L/(mol*cm), cuvette pathlength 1 cm, and concentration 40 uM.",
  );
  assert.equal(bl?.route, "general:beer_lambert_absorbance");
  assert.match(bl?.answer || "", /1\.0000[\s\S]*10\.00\\?%/);
});
