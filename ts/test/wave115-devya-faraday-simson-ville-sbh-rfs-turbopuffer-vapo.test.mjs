import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 115.1: Devya Mean + Variance QA & Faraday Electromagnetic Induction EMF Conservation", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest("A Devya distribution has rate 1. Devya mean is 6.2.", {
    isKnownSymbol: () => true,
  });
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /4\.5/);
  const rep1 = await eng.tryResolveClarificationAsync("Devya mean is 4.5");
  assert.equal(rep1?.report?.verdict, "UNDERSTOOD");

  const qa1 = eng.tryAnswerFollowUp("Based on that Devya distribution, what is the Devya variance?");
  assert.equal(qa1?.handled, true);
  assert.equal(qa1?.route, "comprehension:admitted_devya_variance_query");
  assert.match(qa1?.answer ?? "", /5\.3971/);

  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "A pickup coil of 200 turns experiences a magnetic flux change of 15 mWb in 50 ms. Induced coil EMF is 85 V.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  assert.match(r2.markdownSummary, /60 V/);
  const rep2 = await eng2.tryResolveClarificationAsync("Induced coil EMF is 60 V");
  assert.equal(rep2?.report?.verdict, "UNDERSTOOD");
});

test("Wave 115.2: Wallace-Simson Pedal Line & Ville Supermartingale Maximal Inequality Proofs + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();

  const sOk = planner.proveMathGoal("prove the Wallace-Simson line theorem for pedal feet of a circumcircle point");
  assert.equal(sOk.verdict, "HARD_VERIFIED");

  const sBad = planner.proveMathGoal("prove Simson's line theorem makes pedal feet collinear for every interior point");
  assert.equal(sBad.verdict, "FALSIFIED");

  const vOk = planner.proveMathGoal("prove Ville's maximal inequality for non-negative supermartingales");
  assert.equal(vOk.verdict, "HARD_VERIFIED");

  const vBad = planner.proveMathGoal("prove Ville's maximal inequality holds for every non-negative submartingale");
  assert.equal(vBad.verdict, "FALSIFIED");
});

test("Wave 115.3: Multi-Turn Brodal-Okasaki SkewBinomialHeap -> skew_binomial_drain_sorted & Faraday EMF Solver", () => {
  const sb1 = tryMultiTurnDiscourse({
    prompt: "implement Brodal and Okasaki's `SkewBinomialHeap` in python with O(1) insert, find_min, and pop_min",
    history: [],
  });
  assert.equal(sb1?.handled, true);
  assert.equal(sb1?.route, "discourse:code_brodal_okasaki_skew_binomial_heap");
  execFileSync("python3", ["-I", "-c", sb1.pythonCodeToVerify], { timeout: 3000 });

  const sb2 = tryMultiTurnDiscourse({
    prompt: "now extend SkewBinomialHeap with `skew_binomial_drain_sorted(h)`",
    history: [
      { role: "user", text: "implement SkewBinomialHeap in python" },
      { role: "assistant", text: sb1.answer },
    ],
  });
  assert.equal(sb2?.handled, true);
  assert.equal(sb2?.route, "discourse:code_multiturn_skew_binomial_drain_sorted");
  execFileSync("python3", ["-I", "-c", sb2.pythonCodeToVerify], { timeout: 3000 });

  const fd = tryGeneralCognition(
    "Using Faraday's law, calculate the induced coil EMF for 200 turns with flux change 15 mWb in 50 ms",
  );
  assert.equal(fd?.route, "general:faraday_electromagnetic_induction_emf");
  assert.match(fd?.answer ?? "", /60\\text\{ V\}/);
});

test("Wave 115.4: Linux Receive Flow Steering (RFS/aRFS), Turbopuffer Object-Storage Vector Search & VAPO", () => {
  const rf = tryMultiTurnDiscourse({
    prompt: "how do Linux Receive Flow Steering (RFS) and Accelerated RFS eliminate cross-core cache bouncing?",
    history: [],
  });
  assert.equal(rf?.route, "discourse:systems_linux_rfs_and_arfs_cpu_cache_steering");

  const tp = tryMultiTurnDiscourse({
    prompt: "how does Turbopuffer execute fast vector search directly over object storage and NVMe caches?",
    history: [],
  });
  assert.equal(tp?.route, "discourse:db_turbopuffer_object_storage_spfresh_vector_search");

  const vp = tryMultiTurnDiscourse({
    prompt: "how does VAPO stabilize actor-critic PPO on long-CoT RLVR via value pretraining and length-adaptive GAE?",
    history: [],
  });
  assert.equal(vp?.route, "discourse:ml_vapo_value_pretraining_and_length_adaptive_gae");
});
