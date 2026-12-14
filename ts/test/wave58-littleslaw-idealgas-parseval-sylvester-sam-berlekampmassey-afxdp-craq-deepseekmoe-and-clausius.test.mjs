import assert from "node:assert/strict";
import test from "node:test";
import { execFileSync } from "node:child_process";

import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { trySolveWordProblem } from "../dist/general-cognition.js";

const isKnown = () => true;

test("Wave 58.1: Epistemic Little's Queueing Law L=lambda*W + QA & Ideal Gas Molar Law P*V=n*R*T", async () => {
  const eng1 = new EpistemicComprehensionEngine();
  const r1 = await eng1.ingest(
    "Arrival rate is 50 req/s. Mean sojourn latency is 200 ms. Mean in-flight concurrency is 25.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.ok(r1.gaps.some((g) => g.kind === "quantitative_inconsistency" && /= 10\b/i.test(g.detail)));
  assert.ok(r1.probes.some((p) => p.kind === "littles_queueing_law_reconciliation" && p.passed === false));

  const fix1 = await eng1.tryResolveClarificationAsync("Mean in-flight concurrency is 10");
  assert.equal(fix1?.handled, true);
  assert.equal(fix1?.report?.verdict, "UNDERSTOOD");

  const qa1 = eng1.tryAnswerFollowUp("Based on that queueing spec, what is the mean in-flight concurrency?");
  assert.equal(qa1?.route, "comprehension:admitted_littles_law_query");
  assert.match(qa1?.answer || "", /^\*\*10 concurrent requests\*\*/);

  // Ideal Gas Molar Law: n = 2 mol, T = 300 K, V = 25 L => P = 199.5471 kPa != 320 kPa!
  const engIg = new EpistemicComprehensionEngine();
  const rIg = await engIg.ingest(
    "Gas molar amount is 2 mol. Chamber temperature is 300 K. Chamber volume is 25 L. Chamber pressure is 320 kPa.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(rIg.verdict, "UNDERSTOOD");
  assert.ok(rIg.gaps.some((g) => g.kind === "quantitative_inconsistency" && /199\.5471 kPa/i.test(g.detail)));

  const fixIg = await engIg.tryResolveClarificationAsync("Chamber pressure is 199.5471 kPa");
  assert.equal(fixIg?.handled, true);
  assert.equal(fixIg?.report?.verdict, "UNDERSTOOD");
});

test("Wave 58.2: ProofPlanner — Parseval-Plancherel DFT Identity & Sylvester's Rank Inequality (+ Falsifiers)", () => {
  const planner = new SoftHardProofPlanner();

  const pOk = planner.proveMathGoal("Prove Parseval's DFT energy theorem for discrete signals in C^N.");
  assert.equal(pOk.verdict, "HARD_VERIFIED");
  assert.match(pOk.markdownSummary, /24 \/ 4/);

  const pBad = planner.proveMathGoal("Prove Parseval's DFT theorem holds without the 1/N factor for unnormalized DFT.");
  assert.equal(pBad.verdict, "FALSIFIED");
  assert.match(pBad.markdownSummary, /N · ∑ \|x_t\|²/);

  const sOk = planner.proveMathGoal("Prove Sylvester's rank inequality rank(A B) >= rank(A) + rank(B) - n.");
  assert.equal(sOk.verdict, "HARD_VERIFIED");
  assert.match(sOk.markdownSummary, /ker\(A\) ∩ im\(B\)/);

  const sBad = planner.proveMathGoal("Prove Sylvester's rank inequality implies rank(A B) = min(rank(A), rank(B)) for all matrices.");
  assert.equal(sBad.verdict, "FALSIFIED");
  assert.match(sBad.markdownSummary, /\[\[0, 1\], \[0, 0\]\]/);
});

test("Wave 58.3: Multi-Turn SuffixAutomaton -> Linear-Time LCS & Berlekamp-Massey LFSR executed in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "Write a Python class `SuffixAutomaton` counting all distinct substrings of s in O(n) time.",
    history: [],
  });
  assert.ok(t1 && t1.handled && t1.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", t1.pythonCodeToVerify], { timeout: 4000 });

  const t2 = tryMultiTurnDiscourse({
    prompt: "Now extend `SuffixAutomaton` with `longest_common_substring_sam(s1, s2)` running in O(|s1| + |s2|) time.",
    history: [
      { role: "user", text: "Write SuffixAutomaton" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2 && t2.handled && t2.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { timeout: 4000 });

  const bm = tryMultiTurnDiscourse({
    prompt: "Write a Python function `berlekamp_massey(seq, mod)` finding the shortest linear recurrence modulo a prime.",
    history: [],
  });
  assert.ok(bm && bm.handled && bm.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", bm.pythonCodeToVerify], { timeout: 4000 });
});

test("Wave 58.4: Linux AF_XDP UMEM vs DPDK, Chain Replication & CRAQ, DeepSeek-V3 Aux-Loss-Free MoE & Clausius-Clapeyron Solver", () => {
  const xsk = tryMultiTurnDiscourse({
    prompt: "How does Linux AF_XDP (XSK sockets and UMEM rings) achieve zero-copy packet processing while coexisting with the kernel TCP/SSH stack unlike DPDK?",
    history: [],
  });
  assert.ok(xsk && xsk.handled);
  assert.match(xsk.answer, /Fill Ring[\s\S]*XDP_REDIRECT[\s\S]*XDP_PASS/i);

  const craq = tryMultiTurnDiscourse({
    prompt: "How do Chain Replication and CRAQ eliminate single-leader Raft write fan-out and scale linearizable reads across all replicas?",
    history: [],
  });
  assert.ok(craq && craq.handled);
  assert.match(craq.answer, /Head[\s\S]*Tail[\s\S]*dirty/i);

  const moe = tryMultiTurnDiscourse({
    prompt: "How does DeepSeek-V3 auxiliary-loss-free dynamic bias MoE routing balance experts without degrading language-modeling perplexity?",
    history: [],
  });
  assert.ok(moe && moe.handled);
  assert.match(moe.answer, /s_\{i,t\} \+ b_i[\s\S]*unbiased/i);

  const cc = trySolveWordProblem(
    "Using the Clausius-Clapeyron equation, calculate the vapor pressure of water (enthalpy of vaporization 40.7 kJ/mol, vapor pressure 101.325 kPa at 373.15 K) when cooled to 353.15 K.",
  );
  assert.ok(cc && cc.handled);
  assert.match(cc.answer, /48\.202\s*\\text\{\s*kPa\}|48\.202/);
});
