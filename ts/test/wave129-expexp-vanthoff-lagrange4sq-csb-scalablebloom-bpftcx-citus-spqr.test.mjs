import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 129.1: Exponentiated-Exponential Mean + Variance QA & van 't Hoff Osmotic Pressure Conservation", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest(
    "An exponentiated-exponential distribution with shape 2 has rate 1. Exponentiated-exponential mean is 2.3.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /1\.5/);
  const rep1 = await eng.tryResolveClarificationAsync("Exponentiated-exponential mean is 1.5");
  assert.equal(rep1?.report?.verdict, "UNDERSTOOD");

  const qa1 = eng.tryAnswerFollowUp(
    "Based on that distribution, what is the exponentiated-exponential variance?",
  );
  assert.equal(qa1?.handled, true);
  assert.equal(qa1?.route, "comprehension:admitted_exp_exp_variance_query");
  assert.match(qa1?.answer ?? "", /1\.25/);

  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "An electrolyte solution with van t Hoff factor 2 and concentration 0.15 mol/L is held at 300 K. Osmotic pressure is 520 kPa.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  assert.match(r2.markdownSummary, /748\.305 kPa/);
  const rep2 = await eng2.tryResolveClarificationAsync("Osmotic pressure is 748.305 kPa");
  assert.equal(rep2?.report?.verdict, "UNDERSTOOD");
});

test("Wave 129.2: Lagrange Four-Square & Cantor-Schroeder-Bernstein Proofs + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();

  assert.equal(planner.proveMathGoal("prove Lagrange's four-square theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove every positive integer is a sum of three integer squares").verdict,
    "FALSIFIED",
  );

  assert.equal(
    planner.proveMathGoal("prove the Cantor-Schroeder-Bernstein theorem for injections A -> B and B -> A").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Cantor-Schroeder-Bernstein theorem holds for arbitrary functions without injectivity").verdict,
    "FALSIFIED",
  );
});

test("Wave 129.3: Multi-Turn ScalableBloomFilter -> sbf_estimated_union_cardinality & van 't Hoff Solver", () => {
  const s1 = tryMultiTurnDiscourse({
    prompt: "implement Almeida's `ScalableBloomFilter` in python with tightened slice false-positive probabilities",
    history: [],
  });
  assert.equal(s1?.route, "discourse:code_almeida_scalable_bloom_filter");
  execFileSync("python3", ["-I", "-c", s1.pythonCodeToVerify], { timeout: 3000 });

  const s2 = tryMultiTurnDiscourse({
    prompt: "now extend ScalableBloomFilter with `sbf_estimated_union_cardinality(sbf)`",
    history: [
      { role: "user", text: "implement ScalableBloomFilter in python" },
      { role: "assistant", text: s1.answer },
    ],
  });
  assert.equal(s2?.route, "discourse:code_multiturn_sbf_estimated_union_cardinality");
  execFileSync("python3", ["-I", "-c", s2.pythonCodeToVerify], { timeout: 3000 });

  const vh = tryGeneralCognition(
    "Using van 't Hoff osmotic pressure law, calculate osmotic pressure for factor 2, concentration 0.15 mol/L, at 300 K",
  );
  assert.equal(vh?.route, "general:vant_hoff_osmotic_pressure");
  assert.match(vh?.answer ?? "", /748\.305\\text\{ kPa\}/);
});

test("Wave 129.4: Linux BPF tcx Lockless Link Chain, Citus Co-Located Shards & SpQR Outlier Quantization", () => {
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "how does Linux BPF_TCX replace legacy tc clsact qdisc filters with lockless bpf_mprog chains?",
      history: [],
    })?.route,
    "discourse:systems_linux_bpf_tcx_deterministic_link_chain",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "how does Citus execute single-round-trip distributed PostgreSQL joins across co-located hash shards?",
      history: [],
    })?.route,
    "discourse:db_citus_colocated_hash_shards_and_distributed_postgres",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "how does SpQR isolate unstructured sparse weight outliers alongside bi-level 3-bit quantization?",
      history: [],
    })?.route,
    "discourse:ml_spqr_sparse_outlier_isolation_and_bilevel_quantization",
  );
});
