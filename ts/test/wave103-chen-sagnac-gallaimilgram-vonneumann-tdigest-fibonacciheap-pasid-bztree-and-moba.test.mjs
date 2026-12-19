import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import {
  EpistemicComprehensionEngine,
  SoftHardProofPlanner,
  tryMultiTurnDiscourse,
} from "../dist/index.js";

test("Wave 103.1: Chen Bathtub-Hazard Median + Unit Survival QA & Sagnac Ring Interferometer Fringe Shift Conservation", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest("A Chen distribution has scale 1 and shape 2. Chen median is 1.25.", {
    isKnownSymbol: () => true,
  });
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /0\.7257/);

  const rep1 = await eng.tryResolveClarificationAsync("Chen median is 0.7257");
  assert.equal(rep1?.report?.verdict, "UNDERSTOOD");

  const qa1 = eng.tryAnswerFollowUp("Based on that Chen distribution, what is the Chen unit survival?");
  assert.equal(qa1?.handled, true);
  assert.equal(qa1?.route, "comprehension:admitted_chen_unit_survival_query");
  assert.match(qa1?.answer ?? "", /0\.1794/);

  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "A Sagnac ring interferometer of loop area 3 m2 and wavelength 600 nm rotates at angular rate 15 rad/s. Sagnac fringe shift is 2.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  assert.match(r2.markdownSummary, /should \*\*sagnac fringe shift\*\* be \*\*1\*\*/i);
  const rep2 = await eng2.tryResolveClarificationAsync("Sagnac fringe shift is 1");
  assert.equal(rep2?.report?.verdict, "UNDERSTOOD");
});

test("Wave 103.2: Gallai-Milgram Directed Path Cover & Beck-Fiala Bounded-Degree Discrepancy Proofs + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();

  const gmOk = planner.proveMathGoal("prove the Gallai-Milgram directed path cover theorem for finite digraphs");
  assert.equal(gmOk.verdict, "HARD_VERIFIED");
  assert.match(gmOk.markdownSummary, /Dilworth/i);

  const gmBad = planner.proveMathGoal("prove the Gallai-Milgram theorem covers every digraph with alpha(D) - 1 paths");
  assert.equal(gmBad.verdict, "FALSIFIED");
  assert.match(gmBad.markdownSummary, /edgeless/i);

  const bfOk = planner.proveMathGoal("prove the Beck-Fiala discrepancy theorem for bounded-degree set systems");
  assert.equal(bfOk.verdict, "HARD_VERIFIED");
  assert.match(bfOk.markdownSummary, /2t − 1/);

  const bfBad = planner.proveMathGoal("prove the Beck-Fiala discrepancy theorem achieves discrepancy t - 1");
  assert.equal(bfBad.verdict, "FALSIFIED");
  assert.match(bfBad.markdownSummary, /triangle hypergraph/i);
});

test("Wave 103.3: Multi-Turn TDigest -> tdigest_trimmed_mean & Fredman-Tarjan FibonacciHeap", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "write Dunning's `TDigest` streaming quantile sketch class in python", history: [] });
  assert.equal(t1?.handled, true);
  assert.equal(t1?.route, "discourse:code_tdigest_arcsin_centroid_quantiles");
  execFileSync("python3", ["-I", "-c", t1.pythonCodeToVerify], { timeout: 3000 });

  const t2 = tryMultiTurnDiscourse({
    prompt: "now extend TDigest with `tdigest_trimmed_mean(td, low_q, high_q)` for outlier-resistant trimmed means",
    history: [
      { role: "user", text: "write TDigest in python" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.handled, true);
  assert.equal(t2?.route, "discourse:code_multiturn_tdigest_trimmed_mean");
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { timeout: 3000 });

  const fh = tryMultiTurnDiscourse({ prompt: "implement Fredman and Tarjan's `FibonacciHeap` in python with decrease_key", history: [] });
  assert.equal(fh?.handled, true);
  assert.equal(fh?.route, "discourse:code_fredman_tarjan_fibonacci_heap");
  execFileSync("python3", ["-I", "-c", fh.pythonCodeToVerify], { timeout: 3000 });
});

test("Wave 103.4: PCIe ATS/PRI + IOMMU SVA/PASID, BzTree PMwCAS & FAST+FAIR, and MoBA vs TTT-Linear", () => {
  const sva = tryMultiTurnDiscourse({
    prompt: "how do PCIe ATS, PRI, and PASID enable IOMMU Shared Virtual Addressing without pin_user_pages?",
    history: [],
  });
  assert.equal(sva?.route, "discourse:systems_pcie_ats_pri_iommu_sva_pasid");

  const bz = tryMultiTurnDiscourse({
    prompt: "compare BzTree PMwCAS latch-free B+-trees against FAST+FAIR persistent memory indexing",
    history: [],
  });
  assert.equal(bz?.route, "discourse:db_bztree_pmwcas_and_fast_fair_indexing");

  const moba = tryMultiTurnDiscourse({
    prompt: "compare MoBA Mixture of Block Attention against TTT-Linear Test-Time Training layers",
    history: [],
  });
  assert.equal(moba?.route, "discourse:ml_moba_block_attention_vs_ttt_linear");
});
