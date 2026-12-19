import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 107.1: Xgamma Mean + Variance QA & Debye Electrostatic Screening Length Conservation", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest("An Xgamma distribution has rate 1. Xgamma mean is 3.5.", {
    isKnownSymbol: () => true,
  });
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /\b2\b/);

  const rep1 = await eng.tryResolveClarificationAsync("Xgamma mean is 2");
  assert.equal(rep1?.report?.verdict, "UNDERSTOOD");

  const qa1 = eng.tryAnswerFollowUp("Based on that Xgamma distribution, what is the Xgamma variance?");
  assert.equal(qa1?.handled, true);
  assert.equal(qa1?.route, "comprehension:admitted_xgamma_variance_query");
  assert.match(qa1?.answer ?? "", /\b3\b/);

  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "A thermal plasma has electron temperature 10000 K and electron density 1e16 m^-3. Debye length is 95 um.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  assert.match(r2.markdownSummary, /69\.01 um/);
  const rep2 = await eng2.tryResolveClarificationAsync("Debye length is 69.01 um");
  assert.equal(rep2?.report?.verdict, "UNDERSTOOD");
});

test("Wave 107.2: Frankl-Wilson Modular Intersection & Brooks Vertex-Coloring Proofs + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();

  const fwOk = planner.proveMathGoal("prove the Frankl-Wilson modular set-intersection theorem over prime p");
  assert.equal(fwOk.verdict, "HARD_VERIFIED");
  assert.match(fwOk.markdownSummary, /multilinear/i);

  const fwBad = planner.proveMathGoal("prove the Frankl-Wilson theorem holds modulo composite q = 6");
  assert.equal(fwBad.verdict, "FALSIFIED");
  assert.match(fwBad.markdownSummary, /Grolmusz/i);

  const brOk = planner.proveMathGoal("prove Brooks's theorem for connected graphs that are neither complete nor odd cycles");
  assert.equal(brOk.verdict, "HARD_VERIFIED");
  assert.match(brOk.markdownSummary, /BFS/i);

  const brBad = planner.proveMathGoal("prove Brooks's theorem gives chi(G) <= Delta(G) on an odd cycle C_5");
  assert.equal(brBad.verdict, "FALSIFIED");
  assert.match(brBad.markdownSummary, /C₅/);
});

test("Wave 107.3: Multi-Turn SkewBinaryRandomAccessList -> sbral_update & Orson Peters pdqsort", () => {
  const s1 = tryMultiTurnDiscourse({
    prompt: "implement Okasaki's `SkewBinaryRandomAccessList` in python with O(1) cons, head, tail, and O(log n) lookup",
    history: [],
  });
  assert.equal(s1?.handled, true);
  assert.equal(s1?.route, "discourse:code_okasaki_skew_binary_random_access_list");
  execFileSync("python3", ["-I", "-c", s1.pythonCodeToVerify], { timeout: 3000 });

  const s2 = tryMultiTurnDiscourse({
    prompt: "now extend SkewBinaryRandomAccessList with persistent `sbral_update(lst, idx, val)`",
    history: [
      { role: "user", text: "implement SkewBinaryRandomAccessList in python" },
      { role: "assistant", text: s1.answer },
    ],
  });
  assert.equal(s2?.handled, true);
  assert.equal(s2?.route, "discourse:code_multiturn_sbral_update");
  execFileSync("python3", ["-I", "-c", s2.pythonCodeToVerify], { timeout: 3000 });

  const pdq = tryMultiTurnDiscourse({
    prompt: "write Orson Peters's pattern-defeating quicksort `pdqsort` in python",
    history: [],
  });
  assert.equal(pdq?.handled, true);
  assert.equal(pdq?.route, "discourse:code_orson_peters_pdqsort");
  execFileSync("python3", ["-I", "-c", pdq.pythonCodeToVerify], { timeout: 3000 });
});

test("Wave 107.4: Linux process_madvise Proactive Reclaim, StarRocks Delete Bitmaps & MXFP4 vs NVFP4 Blackwell Microscaling", () => {
  const pm = tryMultiTurnDiscourse({
    prompt: "how does Linux process_madvise (MADV_PAGEOUT and MADV_COLD via pidfd) enable proactive userspace memory reclaim?",
    history: [],
  });
  assert.equal(pm?.route, "discourse:systems_linux_process_madvise_proactive_reclaim");

  const sr = tryMultiTurnDiscourse({
    prompt: "how does StarRocks combine vectorized pipeline execution with Roaring Delete-Bitmap Primary-Key upserts?",
    history: [],
  });
  assert.equal(sr?.route, "discourse:db_starrocks_vectorized_mpp_and_delete_bitmaps");

  const fp4 = tryMultiTurnDiscourse({
    prompt: "compare OCP MXFP4 (E8M0 32-element blocks) against NVIDIA Blackwell NVFP4 (FP8 E4M3 16-element micro-blocks)",
    history: [],
  });
  assert.equal(fp4?.route, "discourse:ml_mxfp4_vs_nvfp4_blackwell_microscaling");
});
