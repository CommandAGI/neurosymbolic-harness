import assert from "node:assert/strict";
import test from "node:test";
import { execFileSync } from "node:child_process";

import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { trySolveWordProblem } from "../dist/general-cognition.js";

const isKnown = () => true;

test("Wave 66.1: Epistemic Erlang-B Blocking Probability + Carried Traffic QA & Ideal Solenoid Magnetic Field", async () => {
  const eng1 = new EpistemicComprehensionEngine();
  // c = 2, A = 2 erlangs => B(2, 2) = (4/2) / (1 + 2 + 2) = 2/5 = 40% != 60%!
  const r1 = await eng1.ingest(
    "A blocking loss trunk with 2 servers receives offered traffic load 2 erlangs. Blocking probability is 60%.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.ok(r1.gaps.some((g) => g.kind === "quantitative_inconsistency" && /40%/i.test(g.detail)));
  assert.ok(r1.probes.some((p) => p.kind === "erlang_b_blocking_loss_reconciliation" && p.passed === false));

  const fix1 = await eng1.tryResolveClarificationAsync("Blocking probability is 40%");
  assert.equal(fix1?.handled, true);
  assert.equal(fix1?.report?.verdict, "UNDERSTOOD");

  // Carried traffic = 2 * (1 - 0.4) = 1.2 erlangs!
  const qa1 = eng1.tryAnswerFollowUp("Based on that Erlang-B trunk spec, what is the carried traffic?");
  assert.equal(qa1?.route, "comprehension:admitted_erlang_b_carried_traffic_query");
  assert.match(qa1?.answer || "", /Carried Traffic = 1\.2 erlangs/);

  // Solenoid Magnetic Field: N = 1000 turns, L = 50 cm (0.5 m), I = 5 A => B = 4*pi*1e-7 * 2000 * 5 = 4*pi*1e-3 T = 12.5664 mT != 25 mT!
  const engSol = new EpistemicComprehensionEngine();
  const rSol = await engSol.ingest(
    "Solenoid winding is 1000 turns. Solenoid length is 50 cm. Winding current is 5 A. Interior magnetic field is 25 mT.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(rSol.verdict, "UNDERSTOOD");
  assert.ok(rSol.gaps.some((g) => g.kind === "quantitative_inconsistency" && /12\.5664 mT/i.test(g.detail)));

  const fixSol = await engSol.tryResolveClarificationAsync("Interior magnetic field is 12.5664 mT");
  assert.equal(fixSol?.handled, true);
  assert.equal(fixSol?.report?.verdict, "UNDERSTOOD");
});

test("Wave 66.2: ProofPlanner — Mirsky's Dual Poset Theorem & Fischer's Block-Matrix Determinant Inequality (+ Falsifiers)", () => {
  const planner = new SoftHardProofPlanner();

  const mirOk = planner.proveMathGoal("Prove Mirsky's poset theorem that minimum antichain partition count equals maximum chain length.");
  assert.equal(mirOk.verdict, "HARD_VERIFIED");
  assert.match(mirOk.markdownSummary, /A₁=\{1\}, A₂=\{2,3\}, A₃=\{4,6\}, A₄=\{12\}/);

  const mirBad = planner.proveMathGoal("Prove Mirsky's theorem holds on a non-antisymmetric directed cycle.");
  assert.equal(mirBad.verdict, "FALSIFIED");
  assert.match(mirBad.markdownSummary, /3-cycle/);

  const fischOk = planner.proveMathGoal("Prove Fischer's block-matrix determinant inequality det([[A, B], [B*, C]]) <= det(A) det(C) for Hermitian positive definite matrices.");
  assert.equal(fischOk.verdict, "HARD_VERIFIED");
  assert.match(fischOk.markdownSummary, /19 ≤ 11 · 2 = 22/);

  const fischBad = planner.proveMathGoal("Prove Fischer's determinant inequality holds for non-Hermitian matrices with skew-symmetric off-diagonal blocks.");
  assert.equal(fischBad.verdict, "FALSIFIED");
  assert.match(fischBad.markdownSummary, /det\(M\) = 1 − \(2\)\(−2\) = 5 > 1/);
});

test("Wave 66.3: Multi-Turn SlidingMedianL1 -> Sliding Window L1 Equalize Cost & Tonelli-Shanks Modular Sqrt in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "Write a Python class `SlidingMedianL1` using dual lazy-deletion heaps to maintain online median and L1 cost.",
    history: [],
  });
  assert.ok(t1 && t1.handled && t1.pythonCodeToVerify);
  assert.equal(t1.route, "discourse:code_sliding_median_l1_dual_heaps");
  execFileSync("python3", ["-I", "-c", t1.pythonCodeToVerify], { timeout: 4000 });

  const t2 = tryMultiTurnDiscourse({
    prompt: "Now extend `SlidingMedianL1` with `min_sliding_window_l1_cost(nums, k)` to equalize a contiguous k-window in O(n log k).",
    history: [
      { role: "user", text: "Write SlidingMedianL1" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2 && t2.handled && t2.pythonCodeToVerify);
  assert.equal(t2.route, "discourse:code_sliding_median_l1_window_cost_followup");
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { timeout: 4000 });

  const ts = tryMultiTurnDiscourse({
    prompt: "Write a Python function `tonelli_shanks_sqrt(n, p)` computing modular square roots modulo odd prime p via Tonelli-Shanks.",
    history: [],
  });
  assert.ok(ts && ts.handled && ts.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", ts.pythonCodeToVerify], { timeout: 4000 });
});

test("Wave 66.4: Linux SeqLock & vDSO, Gorilla/Prometheus TSDB Compression, Gated DeltaNet/Jamba Hybrids & Arrhenius Solver", () => {
  const seq = tryMultiTurnDiscourse({
    prompt: "How do Linux SeqLocks power zero-atomic-write vDSO clock_gettime reads without rwlock cache-line bouncing?",
    history: [],
  });
  assert.ok(seq && seq.handled);
  assert.match(seq.answer, /LOCK XADD[\s\S]*MESI `Shared`/);

  const gor = tryMultiTurnDiscourse({
    prompt: "How does Facebook Gorilla (used in Prometheus TSDB) achieve 1.37 bytes per time-series point via delta-of-delta timestamps and float XOR encoding?",
    history: [],
  });
  assert.ok(gor && gor.handled);
  assert.match(gor.answer, /1\.37\\text\{ bytes\/point\}[\s\S]*Delta-of-Delta/);

  const hyb = tryMultiTurnDiscourse({
    prompt: "Why do Gated DeltaNet, Jamba, and Qwen3-Next interleave sparse full-attention layers with linear-state SSMs for exact in-context retrieval?",
    history: [],
  });
  assert.ok(hyb && hyb.handled);
  assert.match(hyb.answer, /Delta Rule[\s\S]*75\\text\{–\}87\.5\\%/);

  const arr = trySolveWordProblem(
    "Using the Arrhenius equation for a reaction with activation energy 50 kJ/mol, by what factor does the rate constant increase when heated from 300 K to 310 K?",
  );
  assert.ok(arr && arr.handled);
  assert.match(arr.answer, /1\.909/);
});
