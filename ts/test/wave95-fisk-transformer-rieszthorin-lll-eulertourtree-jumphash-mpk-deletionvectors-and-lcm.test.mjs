import test from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";

test("Wave 95.1: Epistemic Fisk Mean + Median QA & Ideal Transformer Turns-Ratio Voltage Conservation", async () => {
  const eng1 = new EpistemicComprehensionEngine();
  const r1 = await eng1.ingest(
    "A Fisk distribution has scale 10 and shape 2. Fisk mean is 20.",
    { isKnownSymbol: () => false },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  const fix1 = await eng1.tryResolveClarificationAsync("Fisk mean is 15.708");
  assert.equal(fix1?.report?.verdict, "UNDERSTOOD");
  const qa1 = eng1.tryAnswerFollowUp("Based on that Fisk distribution, what is the Fisk median?");
  assert.equal(qa1?.route, "comprehension:admitted_fisk_median_query");
  assert.match(qa1?.answer ?? "", /\b10\b/);

  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "An ideal transformer has 500 primary turns and 125 secondary turns. Primary voltage is 240 V. Secondary voltage is 90 V.",
    { isKnownSymbol: () => false },
  );
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  const fix2 = await eng2.tryResolveClarificationAsync("Secondary voltage is 60 V");
  assert.equal(fix2?.report?.verdict, "UNDERSTOOD");
});

test("Wave 95.2: Riesz-Thorin Complex Interpolation & Symmetric Lovász Local Lemma (+ Falsifiers)", () => {
  const planner = new SoftHardProofPlanner();
  const rtOk = planner.proveMathGoal("prove the Riesz-Thorin complex interpolation theorem");
  assert.equal(rtOk.verdict, "HARD_VERIFIED");
  const rtBad = planner.proveMathGoal("prove the Riesz-Thorin theorem holds for nonlinear operators without linearity");
  assert.equal(rtBad.verdict, "FALSIFIED");

  const lllOk = planner.proveMathGoal("prove the symmetric Lovasz Local Lemma when e * p * (d + 1) <= 1");
  assert.equal(lllOk.verdict, "HARD_VERIFIED");
  const lllBad = planner.proveMathGoal("prove the Lovasz Local Lemma holds when p * (d + 1) <= 1 guarantees avoidance for p = 1/2 and d = 1");
  assert.equal(lllBad.verdict, "FALSIFIED");
});

test("Wave 95.3: Multi-Turn EulerTourTree -> ett_component_size & Google jump_consistent_hash in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "write Henzinger and King's `EulerTourTree` class in python with `link`, `cut`, and `connected`",
    history: [],
  });
  assert.equal(t1?.route, "discourse:code_henzinger_king_euler_tour_tree");
  execFileSync("python3", ["-I", "-c", t1.pythonCodeToVerify], { timeout: 4000 });

  const t2 = tryMultiTurnDiscourse({
    prompt: "now extend the EulerTourTree with `ett_component_size(ett, v)`",
    history: [
      { role: "user", text: "write EulerTourTree" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_ett_component_size");
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { timeout: 4000 });

  const jch = tryMultiTurnDiscourse({
    prompt: "write Google's Lamping and Veach `jump_consistent_hash(key, num_buckets)` function in python",
    history: [],
  });
  assert.equal(jch?.route, "discourse:code_lamping_veach_jump_consistent_hash");
  execFileSync("python3", ["-I", "-c", jch.pythonCodeToVerify], { timeout: 4000 });
});

test("Wave 95.4: x86 MPK/PKU WRPKRU, RoaringBitmap Deletion Vectors, Large Concept Models & Ideal Transformer Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "how do x86 Memory Protection Keys (MPK / PKU, pkey_alloc, WRPKRU) work in Wasmtime?",
      history: [],
    })?.route,
    "discourse:systems_x86_mpk_pku_wrpkru_in_process_sandboxing",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "how do Deletion Vectors in Delta Lake, Iceberg v3, and Paimon improve Merge-on-Read updates?",
      history: [],
    })?.route,
    "discourse:db_lakehouse_deletion_vectors_roaring_bitmap_mor_vs_cow",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "how do Meta's Large Concept Models (LCM) predict SONAR sentence embeddings?",
      history: [],
    })?.route,
    "discourse:ml_meta_large_concept_models_sonar_diffusion",
  );
  const xf = tryGeneralCognition(
    "An ideal transformer with 500 primary turns and 125 secondary turns is driven by primary voltage 240 V into a 10 ohm load; calculate the secondary voltage and reflected impedance",
  );
  assert.equal(xf?.route, "general:ideal_transformer_turns_ratio_and_impedance");
  assert.match(xf?.answer ?? "", /60\.0000[\s\S]*160\.0000/);
});
