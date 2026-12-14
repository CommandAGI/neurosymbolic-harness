import assert from "node:assert/strict";
import test from "node:test";
import { execFileSync } from "node:child_process";

import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { trySolveWordProblem } from "../dist/general-cognition.js";

const isKnown = () => true;

test("Wave 70.1: Epistemic Coupon Collector Expected Draws + Final-Wait QA & RC Low-Pass Cutoff Frequency Conservation", async () => {
  const eng1 = new EpistemicComprehensionEngine();
  const r1 = await eng1.ingest(
    "A coupon collector draws uniformly across 6 distinct types. Expected total draws is 22.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.ok(r1.gaps.some((g) => g.kind === "quantitative_inconsistency" && /14\.7\b/i.test(g.detail)));
  assert.ok(r1.probes.some((p) => p.kind === "coupon_collector_expected_draws_reconciliation" && p.passed === false));

  const fix1 = await eng1.tryResolveClarificationAsync("Expected total draws is 14.7");
  assert.equal(fix1?.handled, true);
  assert.equal(fix1?.report?.verdict, "UNDERSTOOD");

  const qa1 = eng1.tryAnswerFollowUp("How many expected draws does the final unseen type alone take?");
  assert.equal(qa1?.route, "comprehension:admitted_coupon_collector_final_wait_query");
  assert.match(qa1?.answer || "", /6 draws/);

  const engRc = new EpistemicComprehensionEngine();
  const rRc = await engRc.ingest(
    "Filter resistance is 1 kohm. Filter capacitance is 100 nF. Cutoff frequency is 5 kHz.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(rRc.verdict, "UNDERSTOOD");
  assert.ok(rRc.gaps.some((g) => g.kind === "quantitative_inconsistency" && /1\.5915 kHz/i.test(g.detail)));

  const fixRc = await engRc.tryResolveClarificationAsync("Cutoff frequency is 1.5915 kHz");
  assert.equal(fixRc?.handled, true);
  assert.equal(fixRc?.report?.verdict, "UNDERSTOOD");
});

test("Wave 70.2: ProofPlanner — Ky Fan's Maximum-Trace Principle & Fatou's Lemma (+ Falsifiers)", () => {
  const planner = new SoftHardProofPlanner();

  const kfOk = planner.proveMathGoal("Prove Ky Fan's maximum-trace variational principle for Hermitian matrices.");
  assert.equal(kfOk.verdict, "HARD_VERIFIED");
  assert.match(kfOk.markdownSummary, /max trace = 11/);

  const kfBad = planner.proveMathGoal("Prove Ky Fan's maximum-trace identity holds without orthonormality on unconstrained columns.");
  assert.equal(kfBad.verdict, "FALSIFIED");
  assert.match(kfBad.markdownSummary, /2 c² → \+∞/);

  const fatOk = planner.proveMathGoal("Prove Fatou's lemma for sequences of non-negative measurable functions.");
  assert.equal(fatOk.verdict, "HARD_VERIFIED");
  assert.match(fatOk.markdownSummary, /Monotone Convergence Theorem/);

  const fatBad = planner.proveMathGoal("Prove Fatou's lemma holds for arbitrary signed functions without non-negativity.");
  assert.equal(fatBad.verdict, "FALSIFIED");
  assert.match(fatBad.markdownSummary, /−1 < 0/);
});

test("Wave 70.3: Multi-Turn LeftistHeap -> merge_heaps_and_drain & Gale-Shapley Stable Matching in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "Write a Python `LeftistHeap` class supporting O(log n) `meld`, `push`, and `pop`.",
    history: [],
  });
  assert.ok(t1 && t1.handled && t1.pythonCodeToVerify);
  assert.equal(t1.route, "discourse:code_leftist_heap_mergeable_pq");
  execFileSync("python3", ["-I", "-c", t1.pythonCodeToVerify], { timeout: 4000 });

  const t2 = tryMultiTurnDiscourse({
    prompt: "Now extend that `LeftistHeap` with `merge_heaps_and_drain(lists)` merging k lists via `meld`.",
    history: [
      { role: "user", text: "Write LeftistHeap" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2 && t2.handled && t2.pythonCodeToVerify);
  assert.equal(t2.route, "discourse:code_multiturn_leftist_heap_meld_drain");
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { timeout: 4000 });

  const wf = tryMultiTurnDiscourse({
    prompt: "Write a Python `WelfordStats` class implementing Welford's numerically stable online variance with parallel `merge`.",
    history: [],
  });
  assert.ok(wf && wf.handled && wf.pythonCodeToVerify);
  assert.equal(wf.route, "discourse:code_welford_chan_parallel_variance");
  execFileSync("python3", ["-I", "-c", wf.pythonCodeToVerify], { timeout: 4000 });
});

test("Wave 70.4: TigerBeetle Protocol-Aware Recovery, FICLONE Reflink CoW Extents, ScaNN Anisotropic Quantization & Series RLC Resonance", () => {
  const par = tryMultiTurnDiscourse({
    prompt: "How does Protocol-Aware Recovery in TigerBeetle prevent corrupted SSD blocks from violating Raft/VSR quorum durability?",
    history: [],
  });
  assert.ok(par && par.handled);
  assert.match(par.answer, /Entry #99[\s\S]*Grid/);

  const fic = tryMultiTurnDiscourse({
    prompt: "How do FICLONE reflinks on XFS, Btrfs, and APFS provide O(1) copy-on-write cloning compared to cp and hard links?",
    history: [],
  });
  assert.ok(fic && fic.handled);
  assert.match(fic.answer, /refcount[\s\S]*4 KiB/);

  const scann = tryMultiTurnDiscourse({
    prompt: "Why does Google ScaNN use anisotropic vector quantization instead of isotropic Euclidean k-means for MIPS?",
    history: [],
  });
  assert.ok(scann && scann.handled);
  assert.match(scann.answer, /e_\{\\parallel\}[\s\S]*PSHUFB/);

  const comp = trySolveWordProblem(
    "In Compton scattering of an X-ray photon with incident wavelength 10 pm at scattering angle 90 degrees, find the scattered wavelength and recoil electron kinetic energy",
  );
  assert.ok(comp && comp.handled);
  assert.equal(comp.route, "general:compton_photon_scattering_shift");
  assert.match(comp.answer, /12\.4263\\text\{ pm\}[\s\S]*24\.2086\\text\{ keV\}/);
});
