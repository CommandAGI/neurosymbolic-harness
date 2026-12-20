import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 124.1: XLindley Mean + Variance QA & Henderson-Hasselbalch Buffer pH Conservation", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest("An XLindley distribution has rate 1. XLindley mean is 2.4.", {
    isKnownSymbol: () => true,
  });
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /1\.5/);
  const rep1 = await eng.tryResolveClarificationAsync("XLindley mean is 1.5");
  assert.equal(rep1?.report?.verdict, "UNDERSTOOD");

  const qa1 = eng.tryAnswerFollowUp("Based on that XLindley distribution, what is the XLindley variance?");
  assert.equal(qa1?.handled, true);
  assert.equal(qa1?.route, "comprehension:admitted_xlindley_variance_query");
  assert.match(qa1?.answer ?? "", /\b2\b/);

  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "A chemical buffer has pKa 4.76 with conjugate base concentration 0.5 M and weak acid concentration 0.05 M. Buffer pH is 6.45.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  assert.match(r2.markdownSummary, /5\.76/);
  const rep2 = await eng2.tryResolveClarificationAsync("Buffer pH is 5.76");
  assert.equal(rep2?.report?.verdict, "UNDERSTOOD");
});

test("Wave 124.2: Varignon Midpoint Parallelogram & Feuerbach Nine-Point Tangency Proofs + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();

  assert.equal(planner.proveMathGoal("prove Varignon's midpoint parallelogram theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Varignon's theorem guarantees half the area for every 3D skew quadrilateral").verdict,
    "FALSIFIED",
  );

  assert.equal(
    planner.proveMathGoal("prove Feuerbach's nine-point theorem on tangency to the incircle and three excircles").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Feuerbach's theorem produces four distinct points where it never coincides with the incircle").verdict,
    "FALSIFIED",
  );
});

test("Wave 124.3: Multi-Turn RandomizedMeldableHeap -> rmh_merge_k_sorted & Henderson-Hasselbalch Solver", () => {
  const r1 = tryMultiTurnDiscourse({
    prompt: "implement Gambin and Malinowski's `RandomizedMeldableHeap` in python using coin-flip `meld`",
    history: [],
  });
  assert.equal(r1?.route, "discourse:code_gambin_malinowski_randomized_meldable_heap");
  execFileSync("python3", ["-I", "-c", r1.pythonCodeToVerify], { timeout: 3000 });

  const r2 = tryMultiTurnDiscourse({
    prompt: "now extend RandomizedMeldableHeap with `rmh_merge_k_sorted(lists)`",
    history: [
      { role: "user", text: "implement RandomizedMeldableHeap in python" },
      { role: "assistant", text: r1.answer },
    ],
  });
  assert.equal(r2?.route, "discourse:code_multiturn_rmh_merge_k_sorted");
  execFileSync("python3", ["-I", "-c", r2.pythonCodeToVerify], { timeout: 3000 });

  const hh = tryGeneralCognition(
    "Using Henderson-Hasselbalch, calculate buffer pH for pKa 4.76, conjugate base 0.5 M, and weak acid 0.05 M",
  );
  assert.equal(hh?.route, "general:henderson_hasselbalch_ph");
  assert.match(hh?.answer ?? "", /5\.76/);
});

test("Wave 124.4: Linux sched_numa_balancing PROT_NONE Faults, Quickwit S3 Hotcache & Sana Linear-Attention DiT", () => {
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "how does Linux kernel.numa_balancing use PROT_NONE hint faults and a two-fault filter to migrate pages?",
      history: [],
    })?.route,
    "discourse:systems_linux_sched_numa_balancing_prot_none_faults",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "how does Quickwit run stateless Tantivy search directly on S3 object storage using a split Hotcache footer?",
      history: [],
    })?.route,
    "discourse:db_quickwit_stateless_s3_inverted_index_hotcache",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "how does NVIDIA Sana combine 32x DC-AE compression with ReLU linear attention DiT for sub-second 4K diffusion?",
      history: [],
    })?.route,
    "discourse:ml_sana_dcae_32x_and_relu_linear_attention_dit",
  );
});
