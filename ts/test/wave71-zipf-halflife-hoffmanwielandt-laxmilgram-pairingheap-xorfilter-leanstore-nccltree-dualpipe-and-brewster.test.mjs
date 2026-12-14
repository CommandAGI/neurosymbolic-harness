import assert from "node:assert/strict";
import test from "node:test";
import { execFileSync } from "node:child_process";

import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { trySolveWordProblem } from "../dist/general-cognition.js";

const isKnown = () => true;

test("Wave 71.1: Epistemic Zipf Rank-Frequency + Rank QA & Radioactive Half-Life Activity Decay Conservation", async () => {
  const eng1 = new EpistemicComprehensionEngine();
  const r1 = await eng1.ingest(
    "A Zipf corpus has rank-1 frequency 12000 and exponent 1. Rank-4 frequency is 5000.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.ok(r1.gaps.some((g) => g.kind === "quantitative_inconsistency" && /3000\b/i.test(g.detail)));
  assert.ok(r1.probes.some((p) => p.kind === "zipf_rank_frequency_reconciliation" && p.passed === false));

  const fix1 = await eng1.tryResolveClarificationAsync("Rank-4 frequency is 3000");
  assert.equal(fix1?.handled, true);
  assert.equal(fix1?.report?.verdict, "UNDERSTOOD");

  const qa1 = eng1.tryAnswerFollowUp("Based on that Zipf corpus, what is the expected rank-10 frequency?");
  assert.equal(qa1?.route, "comprehension:admitted_zipf_rank_query");
  assert.match(qa1?.answer || "", /= 1200\b/);

  const engRad = new EpistemicComprehensionEngine();
  const rRad = await engRad.ingest(
    "Initial radioisotope activity is 800 MBq. Half-life is 3 hr. Elapsed decay time is 9 hr. Remaining activity is 250 MBq.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(rRad.verdict, "UNDERSTOOD");
  assert.ok(rRad.gaps.some((g) => g.kind === "quantitative_inconsistency" && /100 MBq/i.test(g.detail)));

  const fixRad = await engRad.tryResolveClarificationAsync("Remaining activity is 100 MBq");
  assert.equal(fixRad?.handled, true);
  assert.equal(fixRad?.report?.verdict, "UNDERSTOOD");
});

test("Wave 71.2: ProofPlanner — Hoffman-Wielandt Eigenvalue Perturbation & Lax-Milgram Theorem (+ Falsifiers)", () => {
  const planner = new SoftHardProofPlanner();

  const hwOk = planner.proveMathGoal("Prove the Hoffman-Wielandt eigenvalue perturbation inequality for normal matrices.");
  assert.equal(hwOk.verdict, "HARD_VERIFIED");
  assert.match(hwOk.markdownSummary, /1 ≤ 7/);

  const hwBad = planner.proveMathGoal("Prove the Hoffman-Wielandt inequality holds for non-normal defective Jordan matrices.");
  assert.equal(hwBad.verdict, "FALSIFIED");
  assert.match(hwBad.markdownSummary, /0\.02 > 0\.0001/);

  const lmOk = planner.proveMathGoal("Prove the Lax-Milgram theorem for bounded coercive bilinear forms on Hilbert spaces.");
  assert.equal(lmOk.verdict, "HARD_VERIFIED");
  assert.match(lmOk.markdownSummary, /0\.8660 < 1/);

  const lmBad = planner.proveMathGoal("Prove the Lax-Milgram theorem holds for non-coercive positive semidefinite bilinear forms.");
  assert.equal(lmBad.verdict, "FALSIFIED");
  assert.match(lmBad.markdownSummary, /ZERO solutions/);
});

test("Wave 71.3: Multi-Turn PairingHeap -> decrease_key_pairing & Static XorFilter8 Hypergraph Peeling in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "Write a Python two-pass `PairingHeap` class supporting `push`, `meld`, and `pop`.",
    history: [],
  });
  assert.ok(t1 && t1.handled && t1.pythonCodeToVerify);
  assert.equal(t1.route, "discourse:code_pairing_heap_two_pass");
  execFileSync("python3", ["-I", "-c", t1.pythonCodeToVerify], { timeout: 4000 });

  const t2 = tryMultiTurnDiscourse({
    prompt: "Now extend that `PairingHeap` with `decrease_key_pairing(heap, node, new_key)`.",
    history: [
      { role: "user", text: "Write PairingHeap" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2 && t2.handled && t2.pythonCodeToVerify);
  assert.equal(t2.route, "discourse:code_multiturn_pairing_heap_decrease_key");
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { timeout: 4000 });

  const xf = tryMultiTurnDiscourse({
    prompt: "Write a Python `XorFilter8` class implementing Graf and Lemire's 3-partite hypergraph-peeling static XOR filter.",
    history: [],
  });
  assert.ok(xf && xf.handled && xf.pythonCodeToVerify);
  assert.equal(xf.route, "discourse:code_xor_filter_hypergraph_peeling");
  execFileSync("python3", ["-I", "-c", xf.pythonCodeToVerify], { timeout: 4000 });
});

test("Wave 71.4: LeanStore Pointer Swizzling, NCCL Ring vs Double-Binary-Tree AllReduce, DeepSeek DualPipe & Brewster/Malus", () => {
  const lean = tryMultiTurnDiscourse({
    prompt: "How does LeanStore pointer swizzling eliminate the buffer-pool page-ID hash-table bottleneck on fast NVMe arrays?",
    history: [],
  });
  assert.ok(lean && lean.handled);
  assert.match(lean.answer, /MSB[\s\S]*Cooling/);

  const nccl = tryMultiTurnDiscourse({
    prompt: "Why does NCCL switch from Ring-AllReduce to Double-Binary-Tree AllReduce at large GPU counts?",
    history: [],
  });
  assert.ok(nccl && nccl.handled);
  assert.match(nccl.answer, /2\{,\}046[\s\S]*2 \\log_2 P/);

  const dp = tryMultiTurnDiscourse({
    prompt: "How does DeepSeek-V3 DualPipe overlap cross-node MoE All-to-All communication while halving pipeline bubbles?",
    history: [],
  });
  assert.ok(dp && dp.handled);
  assert.match(dp.answer, /P\/2 - 1[\s\S]*B_weight/);

  const bm = trySolveWordProblem(
    "Find Brewster's angle for n_1 = 1.0 and n_2 = 1.5, and find the Malus transmitted intensity for incident intensity 100 W/m^2 through analyzer angle 30 degrees",
  );
  assert.ok(bm && bm.handled);
  assert.equal(bm.route, "general:brewster_angle_and_malus_polarization");
  assert.match(bm.answer, /56\.3099\^\\circ[\s\S]*75\.0000\\text\{ W\/m\}\^2/);
});
