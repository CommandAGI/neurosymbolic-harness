import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 126.1: HISTORIC 200th EPISTEMIC FAMILY — Suja Mean + Variance QA & Hall Effect Transverse Voltage", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest("A Suja distribution has rate 2. Suja mean is 2.4.", {
    isKnownSymbol: () => true,
  });
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /1\.7/);
  const rep1 = await eng.tryResolveClarificationAsync("Suja mean is 1.7");
  assert.equal(rep1?.report?.verdict, "UNDERSTOOD");

  const qa1 = eng.tryAnswerFollowUp("Based on that Suja distribution, what is the Suja variance?");
  assert.equal(qa1?.handled, true);
  assert.equal(qa1?.route, "comprehension:admitted_suja_variance_query");
  assert.match(qa1?.answer ?? "", /1\.81/);

  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "A semiconductor Hall sensor with Hall coefficient 400 cm^3/C and thickness 0.2 mm carries current 25 mA in magnetic field 0.8 T. Hall transverse voltage is 65 mV.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  assert.match(r2.markdownSummary, /40 mV/);
  const rep2 = await eng2.tryResolveClarificationAsync("Hall transverse voltage is 40 mV");
  assert.equal(rep2?.report?.verdict, "UNDERSTOOD");
});

test("Wave 126.2: Casey Generalized Ptolemy Bitangent & Carnot Signed Perpendicular-Sum Proofs + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();

  assert.equal(planner.proveMathGoal("prove Casey's generalized Ptolemy bitangent theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Casey's theorem holds for mixed internal and external tangency using only direct common tangents").verdict,
    "FALSIFIED",
  );

  assert.equal(
    planner.proveMathGoal("prove Carnot's signed-distance theorem d_a + d_b + d_c = R + r from the circumcenter").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Carnot's circumcenter theorem holds with all positive distances for every obtuse triangle").verdict,
    "FALSIFIED",
  );
});

test("Wave 126.3: Multi-Turn BrodalOkasakiQueue -> boq_drain_top_k & Hall Effect Voltage Solver", () => {
  const b1 = tryMultiTurnDiscourse({
    prompt: "implement Brodal and Okasaki's persistent `BrodalOkasakiQueue` in python with O(1) `insert` and skew linking",
    history: [],
  });
  assert.equal(b1?.route, "discourse:code_brodal_okasaki_optimal_persistent_queue");
  execFileSync("python3", ["-I", "-c", b1.pythonCodeToVerify], { timeout: 3000 });

  const b2 = tryMultiTurnDiscourse({
    prompt: "now extend BrodalOkasakiQueue with `boq_drain_top_k(q, k)`",
    history: [
      { role: "user", text: "implement BrodalOkasakiQueue in python" },
      { role: "assistant", text: b1.answer },
    ],
  });
  assert.equal(b2?.route, "discourse:code_multiturn_boq_drain_top_k");
  execFileSync("python3", ["-I", "-c", b2.pythonCodeToVerify], { timeout: 3000 });

  const hv = tryGeneralCognition(
    "Calculate the Hall transverse voltage for Hall coefficient 400 cm^3/C, thickness 0.2 mm, current 25 mA, and magnetic field 0.8 T",
  );
  assert.equal(hv?.route, "general:hall_effect_voltage");
  assert.match(hv?.answer ?? "", /40\\text\{ mV\}/);
});

test("Wave 126.4: Linux Bcachefs CoW B-Tree Tiering/EC, Weaviate RoaringBitmap HNSW Sweeping & JetMoE SMoA+SMoE", () => {
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "how does Linux bcachefs combine Copy-on-Write B-tree write buffers with foreground/background bucket tiers and erasure coding?",
      history: [],
    })?.route,
    "discourse:systems_linux_bcachefs_cow_btree_tiering_and_erasure_coding",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "how does Weaviate use RoaringBitmap pre-filtering and HNSW sweeping to prevent filtered vector recall collapse?",
      history: [],
    })?.route,
    "discourse:db_weaviate_roaring_bitmap_prefiltered_hnsw_sweeping",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "how does JetMoE sparsify both attention heads (SMoA) and FFN blocks (SMoE) with dropless routing?",
      history: [],
    })?.route,
    "discourse:ml_jetmoe_joint_sparse_attention_and_ffn_experts",
  );
});
