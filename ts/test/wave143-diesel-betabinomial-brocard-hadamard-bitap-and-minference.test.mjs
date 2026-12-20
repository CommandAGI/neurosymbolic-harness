import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 143.1: Ideal Diesel Cycle + Peak-Temp-Ratio QA & Beta-Binomial Mean + Variance QA", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest(
    "An ideal Diesel cycle engine has compression ratio 16, cutoff ratio 2, and adiabatic index 1.4. Diesel thermal efficiency is 75%.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /61\.3805%/);
  const rep1 = await eng.tryResolveClarificationAsync("Diesel thermal efficiency is 61.3805%");
  assert.equal(rep1?.report?.verdict, "UNDERSTOOD");
  const qaD = eng.tryAnswerFollowUp("What is the Diesel peak combustion temperature ratio?");
  assert.equal(qaD?.route, "comprehension:admitted_diesel_peak_temp_ratio_query");
  assert.match(qaD?.answer ?? "", /6\.0629/);

  const engBb = new EpistemicComprehensionEngine();
  const rBb = await engBb.ingest(
    "A beta-binomial distribution has 10 trials, first shape 2, and second shape 3. Beta-binomial mean is 6.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rBb.verdict, "UNDERSTOOD");
  assert.match(rBb.markdownSummary, /\b4\b/);
  const repBb = await engBb.tryResolveClarificationAsync("Beta-binomial mean is 4");
  assert.equal(repBb?.report?.verdict, "UNDERSTOOD");
  const qaBb = engBb.tryAnswerFollowUp("What is the beta-binomial variance?");
  assert.equal(qaBb?.route, "comprehension:admitted_beta_binomial_variance_query");
  assert.match(qaBb?.answer ?? "", /\b6\b/);
});

test("Wave 143.2: Brocard's Angle Identity & Hadamard's Three-Circles Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Brocard's angle identity").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Brocard's angle exceeds 30 degrees for obtuse triangles").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Hadamard's three-circles theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Hadamard's three-circles theorem for meromorphic functions with poles inside the annulus")
      .verdict,
    "FALSIFIED",
  );
});

test("Wave 143.3: Multi-Turn ShiftOrBitap -> bitap_fuzzy_search in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "implement Baeza-Yates and Gonnet's `ShiftOrBitap` bitwise string search in Python",
    history: [],
  });
  assert.equal(t1?.route, "discourse:code_baeza_yates_shift_or_bitap");
  const t2 = tryMultiTurnDiscourse({
    prompt: "extend it with `bitap_fuzzy_search(text, pattern, max_k=1)`",
    history: [
      { role: "user", text: "implement ShiftOrBitap" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_bitap_fuzzy_search");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    ["-I", "-c", `${code}\nassert ShiftOrBitap('abra').find_all('abracadabra') == [0, 7]\nassert len(bitap_fuzzy_search('xx_abrx_yy', 'abra', 1)) >= 1`],
    { timeout: 4000 },
  );
});

test("Wave 143.4: Linux EPOLLONESHOT, AutoMQ S3 Kafka, Microsoft MInference & Diesel Direct Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `EPOLLONESHOT` multithreaded socket safety", history: [] })?.route,
    "discourse:systems_linux_epolloneshot_multithreaded_fd_ownership",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `AutoMQ` run stateless Kafka on S3 and EBS WAL?", history: [] })?.route,
    "discourse:db_automq_shared_storage_s3_wal_stateless_kafka",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Microsoft `MInference` dynamic sparse prefill", history: [] })?.route,
    "discourse:ml_minference_dynamic_sparse_prefill_vertical_slash_kernels",
  );
  const cg = tryGeneralCognition(
    "For a Diesel cycle with compression ratio 16, cutoff ratio 2, and adiabatic index 1.4, compute thermal efficiency",
  );
  assert.equal(cg?.route, "general:diesel_cycle_thermal_efficiency");
  assert.match(cg?.answer ?? "", /61\.38/);
});
