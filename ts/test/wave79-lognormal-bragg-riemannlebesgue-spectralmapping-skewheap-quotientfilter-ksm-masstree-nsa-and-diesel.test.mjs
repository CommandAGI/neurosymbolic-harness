import assert from "node:assert/strict";
import test from "node:test";
import { execFileSync } from "node:child_process";

import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { trySolveWordProblem } from "../dist/general-cognition.js";

const isKnown = () => true;

test("Wave 79.1: Epistemic Log-Normal Median + Mean QA & Bragg First-Order X-Ray Diffraction Conservation (106 Families!)", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest(
    "A log-normal variable has log-mean 2 and log-std 1. Log-normal median is 12.1825.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.ok(r1.gaps.some((g) => g.kind === "quantitative_inconsistency" && /7\.3891/.test(g.detail)));

  const rep1 = await eng.tryResolveClarificationAsync("Log-normal median is 7.3891");
  assert.equal(rep1?.handled, true);
  assert.equal(rep1?.report?.verdict, "UNDERSTOOD");

  const qa1 = eng.tryAnswerFollowUp("Based on that log-normal distribution, what is the log-normal mean?");
  assert.equal(qa1?.route, "comprehension:admitted_lognormal_mean_query");
  assert.match(qa1?.answer || "", /= 12\.1825\b/);

  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "Crystal lattice spacing is 0.5 nm. Grazing diffraction angle is 30 deg. First-order X-ray wavelength is 0.8 nm.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  assert.ok(r2.gaps.some((g) => g.kind === "quantitative_inconsistency" && /0\.5 nm/.test(g.detail)));

  const rep2 = await eng2.tryResolveClarificationAsync("First-order X-ray wavelength is 0.5 nm");
  assert.equal(rep2?.handled, true);
  assert.equal(rep2?.report?.verdict, "UNDERSTOOD");
});

test("Wave 79.2: ProofPlanner — Riemann-Lebesgue Lemma & Polynomial Spectral Mapping Theorem (+ Falsifiers)", () => {
  const planner = new SoftHardProofPlanner();
  const p1 = planner.proveMathGoal(
    "prove the Riemann-Lebesgue Lemma that the Fourier transform of any L^1(R) function decays to 0 at infinity",
  );
  assert.equal(p1.verdict, "HARD_VERIFIED");
  assert.match(p1.markdownSummary, /2 \/ \|ω\|/);

  const f1 = planner.proveMathGoal(
    "prove the Riemann-Lebesgue Lemma holds for all finite Borel measures including the Dirac delta measure",
  );
  assert.equal(f1.verdict, "FALSIFIED");
  assert.match(f1.markdownSummary, /δ_0/);

  const p2 = planner.proveMathGoal(
    "prove the Polynomial Spectral Mapping Theorem spec(p(A)) = p(spec(A)) for square complex matrices",
  );
  assert.equal(p2.verdict, "HARD_VERIFIED");
  assert.match(p2.markdownSummary, /\{3, 7\}/);

  const f2 = planner.proveMathGoal(
    "prove the Spectral Mapping Theorem implies spec(A + B) = spec(A) + spec(B) for non-commuting matrices",
  );
  assert.equal(f2.verdict, "FALSIFIED");
  assert.match(f2.markdownSummary, /\+1, −1/);
});

test("Wave 79.3: Multi-Turn SkewHeap -> skew_heap_k_way_merge & QuotientFilter in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "write a python Sleator-Tarjan `SkewHeap` mergeable min-heap class",
    history: [],
  });
  assert.ok(t1 && t1.handled && t1.pythonCodeToVerify);
  assert.equal(t1.route, "discourse:code_sleator_tarjan_skew_heap");
  execFileSync("python3", ["-I", "-c", t1.pythonCodeToVerify], { timeout: 4000 });

  const t2 = tryMultiTurnDiscourse({
    prompt: "now extend it with `skew_heap_k_way_merge(sorted_lists)` merging k sorted sequences",
    history: [
      { role: "user", text: "write SkewHeap" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2 && t2.handled && t2.pythonCodeToVerify);
  assert.equal(t2.route, "discourse:code_multiturn_skew_heap_k_way_merge");
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { timeout: 4000 });

  const t3 = tryMultiTurnDiscourse({
    prompt: "write a python `QuotientFilter` class storing r-bit remainders in canonical q-bit quotient buckets with deletion",
    history: [],
  });
  assert.ok(t3 && t3.handled && t3.pythonCodeToVerify);
  assert.equal(t3.route, "discourse:code_quotient_filter_compact_fingerprints");
  execFileSync("python3", ["-I", "-c", t3.pythonCodeToVerify], { timeout: 4000 });
});

test("Wave 79.4: Linux KSM CoW Side-Channel, Masstree Trie-of-B+Trees, DeepSeek NSA & Diesel Cycle", () => {
  const s1 = tryMultiTurnDiscourse({
    prompt: "how does Linux Kernel Samepage Merging (KSM) use unstable and stable trees and why does it create a CoW side-channel?",
    history: [],
  });
  assert.ok(s1?.handled);
  assert.equal(s1.route, "discourse:systems_linux_ksm_samepage_merging_and_cow_sidechannel");

  const s2 = tryMultiTurnDiscourse({
    prompt: "how does Masstree combine a trie of B+Trees over 8-byte key slices for variable-length keys?",
    history: [],
  });
  assert.ok(s2?.handled);
  assert.equal(s2.route, "discourse:db_masstree_trie_of_bplustrees");

  const s3 = tryMultiTurnDiscourse({
    prompt: "how does DeepSeek Native Sparse Attention (NSA) align dynamic sparse attention with Tensor Cores?",
    history: [],
  });
  assert.ok(s3?.handled);
  assert.equal(s3.route, "discourse:ml_deepseek_nsa_native_sparse_attention");

  const s4 = trySolveWordProblem(
    "For an ideal Diesel cycle with compression ratio 18, cutoff ratio 2, and specific-heat ratio 1.4, calculate thermal efficiency",
  );
  assert.ok(s4?.handled);
  assert.equal(s4.route, "general:diesel_cycle_thermal_efficiency");
  assert.match(s4.answer, /1\.1707[\s\S]*63\.16\\%/);
});
