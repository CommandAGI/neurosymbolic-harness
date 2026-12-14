import assert from "node:assert/strict";
import test from "node:test";
import { execFileSync } from "node:child_process";

import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { trySolveWordProblem } from "../dist/general-cognition.js";

const isKnown = () => true;

test("Wave 72.1: Epistemic Student-t Variance + Excess Kurtosis QA & Optical Diopter Focal-Length Conservation", async () => {
  const eng1 = new EpistemicComprehensionEngine();
  const r1 = await eng1.ingest(
    "A Student-t variable has 6 degrees of freedom. Student-t variance is 3.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.ok(r1.gaps.some((g) => g.kind === "quantitative_inconsistency" && /1\.5\b/i.test(g.detail)));
  assert.ok(r1.probes.some((p) => p.kind === "student_t_variance_reconciliation" && p.passed === false));

  const fix1 = await eng1.tryResolveClarificationAsync("Student-t variance is 1.5");
  assert.equal(fix1?.handled, true);
  assert.equal(fix1?.report?.verdict, "UNDERSTOOD");

  const qa1 = eng1.tryAnswerFollowUp("Based on that Student-t distribution, what is the excess kurtosis?");
  assert.equal(qa1?.route, "comprehension:admitted_student_t_kurtosis_query");
  assert.match(qa1?.answer || "", /= 3\b/);

  const engOpt = new EpistemicComprehensionEngine();
  const rOpt = await engOpt.ingest(
    "Lens focal length is 25 cm. Optical lens power is 2.5 diopters.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(rOpt.verdict, "UNDERSTOOD");
  assert.ok(rOpt.gaps.some((g) => g.kind === "quantitative_inconsistency" && /4 diopters/i.test(g.detail)));

  const fixOpt = await engOpt.tryResolveClarificationAsync("Optical lens power is 4 diopters");
  assert.equal(fixOpt?.handled, true);
  assert.equal(fixOpt?.report?.verdict, "UNDERSTOOD");
});

test("Wave 72.2: ProofPlanner — Banach-Steinhaus Uniform Boundedness & Arzela-Ascoli Compactness (+ Falsifiers)", () => {
  const planner = new SoftHardProofPlanner();

  const bsOk = planner.proveMathGoal("Prove the Banach-Steinhaus uniform boundedness principle on complete Banach spaces.");
  assert.equal(bsOk.verdict, "HARD_VERIFIED");
  assert.match(bsOk.markdownSummary, /2 m_0 \/ r/);

  const bsBad = planner.proveMathGoal("Prove the Banach-Steinhaus uniform boundedness principle holds on the incomplete space c_00.");
  assert.equal(bsBad.verdict, "FALSIFIED");
  assert.match(bsBad.markdownSummary, /‖T_n‖ = n → \+∞/);

  const aaOk = planner.proveMathGoal("Prove the Arzela-Ascoli theorem characterizing relatively compact subsets of C(K).");
  assert.equal(aaOk.verdict, "HARD_VERIFIED");
  assert.match(aaOk.markdownSummary, /ε\/3 \+ ε\/3 \+ ε\/3 = ε/);

  const aaBad = planner.proveMathGoal("Prove the Arzela-Ascoli theorem holds without equicontinuity for f_n(x) = x^n on [0, 1].");
  assert.equal(aaBad.verdict, "FALSIFIED");
  assert.match(aaBad.markdownSummary, /1_\{\{1\}\}/);
});

test("Wave 72.3: Multi-Turn BinomialHeap -> k_smallest_binomial_heap & Duval Lyndon Factorization in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "Write a Python `BinomialHeap` class supporting binary-carry `push`, `meld`, and `pop`.",
    history: [],
  });
  assert.ok(t1 && t1.handled && t1.pythonCodeToVerify);
  assert.equal(t1.route, "discourse:code_binomial_heap_binary_carry");
  execFileSync("python3", ["-I", "-c", t1.pythonCodeToVerify], { timeout: 4000 });

  const t2 = tryMultiTurnDiscourse({
    prompt: "Now extend that `BinomialHeap` with `k_smallest_binomial_heap(items, k)`.",
    history: [
      { role: "user", text: "Write BinomialHeap" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2 && t2.handled && t2.pythonCodeToVerify);
  assert.equal(t2.route, "discourse:code_multiturn_binomial_heap_k_smallest");
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { timeout: 4000 });

  const duv = tryMultiTurnDiscourse({
    prompt: "Write a Python function `duval_lyndon_factorization(s)` computing the Chen-Fox-Lyndon factorization via Duval's algorithm.",
    history: [],
  });
  assert.ok(duv && duv.handled && duv.pythonCodeToVerify);
  assert.equal(duv.route, "discourse:code_duval_lyndon_factorization");
  execFileSync("python3", ["-I", "-c", duv.pythonCodeToVerify], { timeout: 4000 });
});

test("Wave 72.4: Linux Transparent Huge Pages, S3-FIFO Cache Eviction, Rectified Flow / Flow Matching & Raoult's Law VLE", () => {
  const thp = tryMultiTurnDiscourse({
    prompt: "Explain why Linux Transparent Huge Pages (THP) expand TLB reach 512x yet require THP=madvise for Redis fork() workloads.",
    history: [],
  });
  assert.ok(thp && thp.handled);
  assert.match(thp.answer, /512\\times[\s\S]*MADV_HUGEPAGE/);

  const s3 = tryMultiTurnDiscourse({
    prompt: "How does S3-FIFO outperform LRU and W-TinyLFU on Zipf caches using only static FIFO queues?",
    history: [],
  });
  assert.ok(s3 && s3.handled);
  assert.match(s3.answer, /one-hit wonders[\s\S]*Ghost FIFO/);

  const rf = tryMultiTurnDiscourse({
    prompt: "How do Flow Matching and Rectified Flow (used in SD3 and FLUX) achieve 1-4 step Euler generation compared to curved diffusion paths?",
    history: [],
  });
  assert.ok(rf && rf.handled);
  assert.match(rf.answer, /x_1 - x_0[\s\S]*Reflow/);

  const raoult = trySolveWordProblem(
    "Using Raoult's law for an ideal binary mixture with liquid mole fraction 0.4 and pure vapor pressures 100 kPa and 40 kPa, find the total vapor pressure and equilibrium vapor mole fraction",
  );
  assert.ok(raoult && raoult.handled);
  assert.equal(raoult.route, "general:raoults_law_binary_vle");
  assert.match(raoult.answer, /64\.0000\\text\{ kPa\}[\s\S]*0\.6250/);
});
