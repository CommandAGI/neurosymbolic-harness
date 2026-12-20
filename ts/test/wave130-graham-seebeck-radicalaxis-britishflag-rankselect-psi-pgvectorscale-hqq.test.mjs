import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 130.1: 208th Epistemic Family — Graham Effusion Rate + Time Ratio QA & Seebeck Thermoelectric EMF", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest(
    "Gas A of molar mass 4 g/mol and Gas B of molar mass 64 g/mol effuse through a pinhole at identical temperature. Effusion rate ratio is 8.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /\b4\b/);
  const rep1 = await eng.tryResolveClarificationAsync("Effusion rate ratio is 4");
  assert.equal(rep1?.report?.verdict, "UNDERSTOOD");

  const qa1 = eng.tryAnswerFollowUp("Based on those gases, what is the effusion time ratio?");
  assert.equal(qa1?.handled, true);
  assert.equal(qa1?.route, "comprehension:admitted_graham_time_ratio_query");
  assert.match(qa1?.answer ?? "", /0\.25/);

  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "A thermoelectric couple with Seebeck coefficient 40 uV/K spans hot junction 550 K and cold junction 300 K. Thermoelectric open-circuit voltage is 18 mV.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  assert.match(r2.markdownSummary, /10 mV/);
  const rep2 = await eng2.tryResolveClarificationAsync("Thermoelectric open-circuit voltage is 10 mV");
  assert.equal(rep2?.report?.verdict, "UNDERSTOOD");
});

test("Wave 130.2: Monge-d'Alembert Radical Center & British Flag 3D Rectangle Proofs + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();

  assert.equal(planner.proveMathGoal("prove the radical axis concurrency theorem for three circles").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove every three non-concentric circles have a finite radical center").verdict,
    "FALSIFIED",
  );

  assert.equal(
    planner.proveMathGoal("prove the British Flag theorem PA^2 + PC^2 = PB^2 + PD^2 for any rectangle").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the British Flag theorem holds for every non-rectangular rhombus").verdict,
    "FALSIFIED",
  );
});

test("Wave 130.3: Multi-Turn RankSelectBitVector -> rsbv_ones_in_range & Seebeck EMF Solver", () => {
  const r1 = tryMultiTurnDiscourse({
    prompt: "implement Jacobson's `RankSelectBitVector` in python with `rank1`, `select1`, and popcount prefix blocks",
    history: [],
  });
  assert.equal(r1?.route, "discourse:code_jacobson_rank_select_bit_vector");
  execFileSync("python3", ["-I", "-c", r1.pythonCodeToVerify], { timeout: 3000 });

  const r2 = tryMultiTurnDiscourse({
    prompt: "now extend RankSelectBitVector with `rsbv_ones_in_range(bv, l, r)`",
    history: [
      { role: "user", text: "implement RankSelectBitVector in python" },
      { role: "assistant", text: r1.answer },
    ],
  });
  assert.equal(r2?.route, "discourse:code_multiturn_rsbv_ones_in_range");
  execFileSync("python3", ["-I", "-c", r2.pythonCodeToVerify], { timeout: 3000 });

  const sb = tryGeneralCognition(
    "Calculate Seebeck thermoelectric voltage for Seebeck coefficient 40 uV/K between hot junction 550 K and cold junction 300 K",
  );
  assert.equal(sb?.route, "general:seebeck_thermoelectric_emf");
  assert.match(sb?.answer ?? "", /10\\text\{ mV\}/);
});

test("Wave 130.4: Linux CONFIG_RANDOM_KMALLOC_CACHES SLUB Hardening, pgvectorscale StreamingDiskANN/SBQ & HQQ", () => {
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "how does Linux CONFIG_RANDOM_KMALLOC_CACHES defeat kernel heap feng-shui UAF spraying across SLUB caches?",
      history: [],
    })?.route,
    "discourse:systems_linux_random_kmalloc_caches_slub_hardening",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "how does pgvectorscale combine StreamingDiskANN with Statistical Binary Quantization (SBQ) on Postgres?",
      history: [],
    })?.route,
    "discourse:db_pgvectorscale_streamingdiskann_and_sbq_on_postgres",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "how does HQQ Half-Quadratic Quantization optimize LLM zero-points in seconds with calibration-free Lp proximal splitting?",
      history: [],
    })?.route,
    "discourse:ml_hqq_calibration_free_half_quadratic_proximal_quantization",
  );
});
