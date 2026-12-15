import test from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { analyzeWorkspaceOrUploadedFiles } from "../dist/uploaded-file-intelligence.js";

test("Wave 98.1: Epistemic Dagum Type-I Median + Q75 QA, Helmholtz Twin-Coil Midpoint Field, & Audit 7 Single-Sentence Transformer Trap", async () => {
  const eng1 = new EpistemicComprehensionEngine();
  const r1 = await eng1.ingest(
    "A Dagum distribution has shape p 1, tail a 2, and scale b 10. Dagum median is 16.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  const fix1 = await eng1.tryResolveClarificationAsync("Dagum median is 10");
  assert.equal(fix1?.report?.verdict, "UNDERSTOOD");
  const qa1 = eng1.tryAnswerFollowUp("Based on that Dagum distribution, what is the Dagum 75th percentile?");
  assert.equal(qa1?.route, "comprehension:admitted_dagum_q75_query");
  assert.match(qa1?.answer ?? "", /17\.3205/);

  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "A Helmholtz coil pair has 100 turns, radius 10 cm, and current 2 A. Helmholtz midpoint field is 3.5 mT.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  const fix2 = await eng2.tryResolveClarificationAsync("Helmholtz midpoint field is 1.7984 mT");
  assert.equal(fix2?.report?.verdict, "UNDERSTOOD");

  // Audit #7 regression: single-sentence compound Ideal Transformer violation + JSON missing-key abstention
  const eng3 = new EpistemicComprehensionEngine();
  const r3 = await eng3.ingest(
    "An ideal transformer has 400 primary turns, 50 secondary turns, and primary voltage 120 V, so the secondary voltage is 25 V.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r3.verdict, "UNDERSTOOD");

  const jsonMissing = analyzeWorkspaceOrUploadedFiles({
    prompt: "what is the magnetometer_calibration_offset in flight_controller.json?",
    newlyUploadedFiles: [],
    workspaceTextFiles: [
      { path: "flight_controller.json", content: JSON.stringify({ imu_hz: 400, failsafe_rtl_alt_m: 45 }) },
    ],
  });
  assert.equal(jsonMissing?.route, "file_intel:json_key_missing");
  assert.match(jsonMissing?.answer ?? "", /not present/i);
});

test("Wave 98.2: Sauer–Shelah–VC Lemma & Jung's Enclosing Ball Diameter Theorem (+ Falsifiers)", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(
    planner.proveMathGoal("prove the Sauer-Shelah lemma that any set family of VC-dimension <= d has size at most sum_{i=0}^d C(n, i)").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Sauer-Shelah lemma allows 12 subsets of [4] with VC-dimension <= 2").verdict,
    "FALSIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Jung's enclosing ball theorem in R^d").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Jung's theorem holds with radius R <= D / 2 in R^2").verdict,
    "FALSIFIED",
  );
});

test("Wave 98.3: Multi-Turn Suurballe Edge-Disjoint Pair -> suurballe_reconstruct_two_paths & BentleySaxeIndex in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "write Suurballe's `suurballe_disjoint_pair_cost(n, edges, s, t)` algorithm in python for minimum-cost edge-disjoint shortest paths",
    history: [],
  });
  assert.equal(t1?.route, "discourse:code_suurballe_disjoint_shortest_pair");
  execFileSync("python3", ["-I", "-c", t1.pythonCodeToVerify], { timeout: 4000 });

  const t2 = tryMultiTurnDiscourse({
    prompt: "now extend Suurballe with `suurballe_reconstruct_two_paths(n, edges, s, t)` to reconstruct the two paths",
    history: [
      { role: "user", text: "write suurballe_disjoint_pair_cost" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_suurballe_reconstruct_two_paths");
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { timeout: 4000 });

  const bs = tryMultiTurnDiscourse({
    prompt: "write Bentley and Saxe's static-to-dynamic logarithmic `BentleySaxeIndex` class in python",
    history: [],
  });
  assert.equal(bs?.route, "discourse:code_bentley_saxe_static_to_dynamic_index");
  execFileSync("python3", ["-I", "-c", bs.pythonCodeToVerify], { timeout: 4000 });
});

test("Wave 98.4: Linux zswap vs zram, CockroachDB Pebble RangeKeys, Google Infini-attention & Helmholtz Coil Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "compare Linux zswap vs zram compressed swap using zsmalloc and cold-page writeback", history: [] })?.route,
    "discourse:systems_linux_zswap_vs_zram_zsmalloc_writeback",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does CockroachDB Pebble handle range-delete tombstone fragmentation and RangeKey separation?", history: [] })?.route,
    "discourse:db_cockroachdb_pebble_range_delete_and_rangekeys",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does Google Infini-attention combine compressive delta-rule matrix memory with local causal softmax?", history: [] })?.route,
    "discourse:ml_google_infini_attention_compressive_delta_memory",
  );
  const hc = tryGeneralCognition("Calculate the midpoint magnetic field of Helmholtz coils with 100 turns, radius 10 cm, and current 2 A");
  assert.equal(hc?.route, "general:helmholtz_coil_midpoint_field");
  assert.match(hc?.answer ?? "", /1\.7984\\text\{ mT\}/);
});
