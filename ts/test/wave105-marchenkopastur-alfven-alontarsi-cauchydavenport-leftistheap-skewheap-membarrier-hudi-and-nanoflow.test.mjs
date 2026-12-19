import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 105.1: Marchenko-Pastur Spectral Upper Edge + Lower-Edge QA & Alfven MHD Wave Speed Conservation", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest(
    "A Marchenko-Pastur distribution has variance 1 and aspect ratio 0.25. Marchenko-Pastur upper edge is 3.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /2\.25/);

  const rep1 = await eng.tryResolveClarificationAsync("Marchenko-Pastur upper edge is 2.25");
  assert.equal(rep1?.report?.verdict, "UNDERSTOOD");

  const qa1 = eng.tryAnswerFollowUp("Based on that Marchenko-Pastur distribution, what is the Marchenko-Pastur lower edge?");
  assert.equal(qa1?.handled, true);
  assert.equal(qa1?.route, "comprehension:admitted_marchenko_pastur_lower_edge_query");
  assert.match(qa1?.answer ?? "", /0\.25/);

  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "A magnetized plasma has magnetic field 0.02 T and mass density 0.001 kg/m3. Alfven speed is 900 m/s.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  assert.match(r2.markdownSummary, /564\.19 m\/s/);
  const rep2 = await eng2.tryResolveClarificationAsync("Alfven speed is 564.19 m/s");
  assert.equal(rep2?.report?.verdict, "UNDERSTOOD");
});

test("Wave 105.2: Alon-Tarsi List-Coloring & Cauchy-Davenport Modular Sumset Proofs + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();

  const atOk = planner.proveMathGoal("prove the Alon-Tarsi list-coloring theorem using Eulerian orientations");
  assert.equal(atOk.verdict, "HARD_VERIFIED");
  assert.match(atOk.markdownSummary, /Combinatorial Nullstellensatz/i);

  const atBad = planner.proveMathGoal("prove the Alon-Tarsi theorem holds when |L(v)| = d^+(v) without + 1");
  assert.equal(atBad.verdict, "FALSIFIED");
  assert.match(atBad.markdownSummary, /sink/i);

  const cdOk = planner.proveMathGoal("prove the Cauchy-Davenport sumset theorem in Z/pZ for prime p");
  assert.equal(cdOk.verdict, "HARD_VERIFIED");
  assert.match(cdOk.markdownSummary, /Dyson/i);

  const cdBad = planner.proveMathGoal("prove the Cauchy-Davenport theorem holds over composite Z/6Z");
  assert.equal(cdBad.verdict, "FALSIFIED");
  assert.match(cdBad.markdownSummary, /2ℤ\/6ℤ/);
});

test("Wave 105.3: Multi-Turn MinMaxHeap -> minmax_drain_bounded & Dutton WeakHeap", () => {
  const l1 = tryMultiTurnDiscourse({
    prompt: "implement Atkinson's implicit-array `MinMaxHeap` in python with pop_min and pop_max",
    history: [],
  });
  assert.equal(l1?.handled, true);
  assert.equal(l1?.route, "discourse:code_atkinson_minmax_heap");
  execFileSync("python3", ["-I", "-c", l1.pythonCodeToVerify], { timeout: 3000 });

  const l2 = tryMultiTurnDiscourse({
    prompt: "now extend MinMaxHeap with `minmax_drain_bounded(h, lo, hi)` pruning values outside [lo, hi]",
    history: [
      { role: "user", text: "implement MinMaxHeap in python" },
      { role: "assistant", text: l1.answer },
    ],
  });
  assert.equal(l2?.handled, true);
  assert.equal(l2?.route, "discourse:code_multiturn_minmax_drain_bounded");
  execFileSync("python3", ["-I", "-c", l2.pythonCodeToVerify], { timeout: 3000 });

  const sk = tryMultiTurnDiscourse({
    prompt: "write Dutton's `WeakHeap` in python with 1-bit reverse-child tournament `extract_min`",
    history: [],
  });
  assert.equal(sk?.handled, true);
  assert.equal(sk?.route, "discourse:code_dutton_weak_heap");
  execFileSync("python3", ["-I", "-c", sk.pythonCodeToVerify], { timeout: 3000 });
});

test("Wave 105.4: Linux sys_membarrier Asymmetric Fences, Apache Hudi MOR vs COW, & NanoFlow Pipeline Overlapping", () => {
  const mb = tryMultiTurnDiscourse({
    prompt: "how does Linux sys_membarrier (MEMBARRIER_CMD_PRIVATE_EXPEDITED) eliminate mfence on userspace RCU read paths?",
    history: [],
  });
  assert.equal(mb?.route, "discourse:systems_linux_membarrier_asymmetric_fences");

  const hudi = tryMultiTurnDiscourse({
    prompt: "compare Apache Hudi Merge-On-Read (MOR) Avro delta logs against Copy-On-Write (COW) Parquet upserts",
    history: [],
  });
  assert.equal(hudi?.route, "discourse:db_apache_hudi_mor_vs_cow_and_record_index");

  const nf = tryMultiTurnDiscourse({
    prompt: "how does NanoFlow overlap compute-bound GEMMs, HBM-bound decode attention, and NVLink AllReduce on one GPU?",
    history: [],
  });
  assert.equal(nf?.route, "discourse:ml_nanoflow_intra_device_pipeline_overlapping");
});
