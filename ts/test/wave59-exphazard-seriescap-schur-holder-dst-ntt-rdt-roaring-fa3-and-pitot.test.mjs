import assert from "node:assert/strict";
import test from "node:test";
import { execFileSync } from "node:child_process";

import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { trySolveWordProblem } from "../dist/general-cognition.js";

const isKnown = () => true;

test("Wave 59.1: Epistemic Exponential Hazard MTTF (E[T]=1/lambda) + Survival QA & Series Capacitor Equivalence", async () => {
  const eng1 = new EpistemicComprehensionEngine();
  const r1 = await eng1.ingest(
    "Component lifetime follows an exponential distribution with failure rate 0.02 per hour. Mean time to failure is 80 hr.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.ok(r1.gaps.some((g) => g.kind === "quantitative_inconsistency" && /50 hr/i.test(g.detail)));
  assert.ok(r1.probes.some((p) => p.kind === "exponential_memoryless_hazard_reconciliation" && p.passed === false));

  const fix1 = await eng1.tryResolveClarificationAsync("Mean time to failure is 50 hr");
  assert.equal(fix1?.handled, true);
  assert.equal(fix1?.report?.verdict, "UNDERSTOOD");

  const qa1 = eng1.tryAnswerFollowUp("Based on that exponential lifetime spec, what is the survival probability beyond 50 hr?");
  assert.equal(qa1?.route, "comprehension:admitted_exponential_survival_query");
  assert.match(qa1?.answer || "", /36\.79% \(0\.3679\)/);

  // Series Capacitor Equivalence: C1 = 60 uF, C2 = 30 uF => C_eq = (60*30)/(60+30) = 20 uF != 90 uF!
  const engCap = new EpistemicComprehensionEngine();
  const rCap = await engCap.ingest(
    "Stage 1 capacitance is 60 uF. Stage 2 capacitance is 30 uF. Series equivalent capacitance is 90 uF.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(rCap.verdict, "UNDERSTOOD");
  assert.ok(rCap.gaps.some((g) => g.kind === "quantitative_inconsistency" && /20 uF/i.test(g.detail)));

  const fixCap = await engCap.tryResolveClarificationAsync("Series equivalent capacitance is 20 uF");
  assert.equal(fixCap?.handled, true);
  assert.equal(fixCap?.report?.verdict, "UNDERSTOOD");
});

test("Wave 59.2: ProofPlanner — Schur Unitary Triangularization & Holder's Inequality (+ Falsifiers)", () => {
  const planner = new SoftHardProofPlanner();

  const schurOk = planner.proveMathGoal("Prove Schur's unitary triangularization theorem for complex square matrices.");
  assert.equal(schurOk.verdict, "HARD_VERIFIED");
  assert.match(schurOk.markdownSummary, /\[\[3, 5\], \[0, 3\]\]/);

  const schurBad = planner.proveMathGoal(
    "Prove Schur's triangularization theorem guarantees every real matrix is orthogonally similar via a real orthogonal matrix to a real upper-triangular matrix.",
  );
  assert.equal(schurBad.verdict, "FALSIFIED");
  assert.match(schurBad.markdownSummary, /90° rotation|\[\[0, −1\], \[1, 0\]\]/);

  const holdOk = planner.proveMathGoal("Prove Holder's inequality for conjugate exponents 1/p + 1/q = 1 via Young's inequality.");
  assert.equal(holdOk.verdict, "HARD_VERIFIED");
  assert.match(holdOk.markdownSummary, /17\.1613/);

  const holdBad = planner.proveMathGoal("Prove Holder's inequality holds for non-conjugate exponents p = 3, q = 3 where 1/p + 1/q < 1.");
  assert.equal(holdBad.verdict, "FALSIFIED");
  assert.match(holdBad.markdownSummary, /2 · 2 = 4 < 8/);
});

test("Wave 59.3: Multi-Turn DisjointSparseTable -> Affine Composition & NTT Modulo 998244353 executed in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "Write a Python class `DisjointSparseTable` answering associative semigroup range queries in O(1) time.",
    history: [],
  });
  assert.ok(t1 && t1.handled && t1.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", t1.pythonCodeToVerify], { timeout: 4000 });

  const t2 = tryMultiTurnDiscourse({
    prompt: "Now extend `DisjointSparseTable` with `range_affine_composition_dst(affines, queries, mod)` composing affine maps in O(1) per query.",
    history: [
      { role: "user", text: "Write DisjointSparseTable" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2 && t2.handled && t2.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { timeout: 4000 });

  const ntt = tryMultiTurnDiscourse({
    prompt: "Write a Python function `ntt_poly_multiply(a, b)` using the Number-Theoretic Transform modulo 998244353.",
    history: [],
  });
  assert.ok(ntt && ntt.handled && ntt.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", ntt.pythonCodeToVerify], { timeout: 4000 });
});

test("Wave 59.4: Intel RDT (CAT/MBA), Roaring Bitmaps, FlashAttention-3 Hopper WGMMA/TMA & Pitot-Static Bernoulli Solver", () => {
  const rdt = tryMultiTurnDiscourse({
    prompt: "How does Intel RDT (Cache Allocation Technology CAT and Memory Bandwidth Allocation MBA via Linux resctrl) isolate L3 cache and DRAM bandwidth from noisy neighbors?",
    history: [],
  });
  assert.ok(rdt && rdt.handled);
  assert.match(rdt.answer, /CLOSID[\s\S]*way-bitmask[\s\S]*MBA/i);

  const roar = tryMultiTurnDiscourse({
    prompt: "How do Roaring Bitmaps combine 16-bit Array, Bitmap, and Run containers to outperform uncompressed bitsets and WAH?",
    history: [],
  });
  assert.ok(roar && roar.handled);
  assert.match(roar.answer, /ArrayContainer[\s\S]*4\{,\}096[\s\S]*BitmapContainer/i);

  const fa3 = tryMultiTurnDiscourse({
    prompt: "How does FlashAttention-3 on Hopper H100 use warp-specialized TMA, asynchronous WGMMA ping-pong overlapping, and incoherent block FP8?",
    history: [],
  });
  assert.ok(fa3 && fa3.handled);
  assert.match(fa3.answer, /TMA[\s\S]*WGMMA[\s\S]*Hadamard/i);

  const pitot = trySolveWordProblem(
    "A Pitot-static tube on an aircraft measures a differential pressure of 3000 Pa in air of air density 1.2 kg/m^3. Calculate the true airspeed in m/s and knots.",
  );
  assert.ok(pitot && pitot.handled);
  assert.match(pitot.answer, /70\.71[\s\S]*137\.45/);
});
