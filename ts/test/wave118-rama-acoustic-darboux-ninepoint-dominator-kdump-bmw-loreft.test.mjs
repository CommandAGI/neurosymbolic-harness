import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 118.1: Rama Mean + Variance QA & Acoustic Impedance Normal-Incidence Reflection Conservation", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest("A Rama distribution has rate 1. Rama mean is 5.2.", {
    isKnownSymbol: () => true,
  });
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /3\.5714/);
  const rep1 = await eng.tryResolveClarificationAsync("Rama mean is 3.5714");
  assert.equal(rep1?.report?.verdict, "UNDERSTOOD");

  const qa1 = eng.tryAnswerFollowUp("Based on that Rama distribution, what is the Rama variance?");
  assert.equal(qa1?.handled, true);
  assert.equal(qa1?.route, "comprehension:admitted_rama_variance_query");
  assert.match(qa1?.answer ?? "", /4\.6735/);

  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "An ultrasound wave crosses from tissue impedance 1.5 MRayl into bone impedance 6.0 MRayl. Acoustic intensity reflectance is 52%.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  assert.match(r2.markdownSummary, /36%/);
  const rep2 = await eng2.tryResolveClarificationAsync("Acoustic intensity reflectance is 36%");
  assert.equal(rep2?.report?.verdict, "UNDERSTOOD");
});

test("Wave 118.2: Darboux Derivative Intermediate Value & Euler-Poncelet Nine-Point Circle Proofs + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();

  const dOk = planner.proveMathGoal("prove Darboux's theorem that every derivative satisfies the intermediate value property");
  assert.equal(dOk.verdict, "HARD_VERIFIED");

  const dBad = planner.proveMathGoal("prove Darboux's theorem implies every derivative is continuous");
  assert.equal(dBad.verdict, "FALSIFIED");

  const nOk = planner.proveMathGoal("prove the Nine-Point Circle theorem for side midpoints, altitude feet, and Euler midpoints");
  assert.equal(nOk.verdict, "HARD_VERIFIED");

  const nBad = planner.proveMathGoal("prove the Nine-Point Circle has radius equal to R of the circumcircle");
  assert.equal(nBad.verdict, "FALSIFIED");
});

test("Wave 118.3: Multi-Turn Hood-Melville RealTimeQueue -> rtq_drain_all & Acoustic Impedance Reflection Solver", () => {
  const rq1 = tryMultiTurnDiscourse({
    prompt: "implement Hood and Melville's O(1) worst-case persistent `RealTimeQueue` in python with `snoc`, `head`, and `tail`",
    history: [],
  });
  assert.equal(rq1?.handled, true);
  assert.equal(rq1?.route, "discourse:code_hood_melville_realtime_queue");
  execFileSync("python3", ["-I", "-c", rq1.pythonCodeToVerify], { timeout: 3000 });

  const rq2 = tryMultiTurnDiscourse({
    prompt: "now extend RealTimeQueue with `rtq_drain_all(q)` returning all elements in FIFO order",
    history: [
      { role: "user", text: "implement RealTimeQueue in python" },
      { role: "assistant", text: rq1.answer },
    ],
  });
  assert.equal(rq2?.handled, true);
  assert.equal(rq2?.route, "discourse:code_multiturn_rtq_drain_all");
  execFileSync("python3", ["-I", "-c", rq2.pythonCodeToVerify], { timeout: 3000 });

  const ac = tryGeneralCognition(
    "Calculate the acoustic intensity reflection coefficient between tissue (1.5 MRayl) and bone (6.0 MRayl)",
  );
  assert.equal(ac?.route, "general:acoustic_impedance_reflection");
  assert.match(ac?.answer ?? "", /36\\%/);
});

test("Wave 118.4: Linux kdump/crashkernel vmcore Capture, Block-Max WAND BM25 Pruning & LoReFT Subspace Fine-Tuning", () => {
  const kd = tryMultiTurnDiscourse({
    prompt: "how does Linux kdump use crashkernel reserved RAM and kexec to capture /proc/vmcore safely after a panic?",
    history: [],
  });
  assert.equal(kd?.route, "discourse:systems_linux_kdump_kexec_crashkernel_vmcore");

  const bw = tryMultiTurnDiscourse({
    prompt: "how does Block-Max WAND accelerate exact top-k BM25 inverted-index search over classic WAND?",
    history: [],
  });
  assert.equal(bw?.route, "discourse:db_block_max_wand_dynamic_bm25_pruning");

  const lr = tryMultiTurnDiscourse({
    prompt: "how does LoReFT (Low-Rank Linear Subspace Representation Fine-Tuning) beat LoRA with 10-50x fewer parameters?",
    history: [],
  });
  assert.equal(lr?.route, "discourse:ml_loreft_low_rank_subspace_representation_finetuning");
});
