import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 109.1: Ishita Mean + Variance QA & Poynting Electromagnetic Radiation Pressure Conservation", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest("An Ishita distribution has rate 2. Ishita mean is 1.35.", {
    isKnownSymbol: () => true,
  });
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /0\.7/);

  const rep1 = await eng.tryResolveClarificationAsync("Ishita mean is 0.7");
  assert.equal(rep1?.report?.verdict, "UNDERSTOOD");

  const qa1 = eng.tryAnswerFollowUp("Based on that Ishita distribution, what is the Ishita variance?");
  assert.equal(qa1?.handled, true);
  assert.equal(qa1?.route, "comprehension:admitted_ishita_variance_query");
  assert.match(qa1?.answer ?? "", /0\.51/);

  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "A laser beam with irradiance 300 MW/m^2 strikes a mirror with reflectance 0.8. Poynting radiation pressure is 3.4 Pa.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  assert.match(r2.markdownSummary, /1\.8 Pa/);
  const rep2 = await eng2.tryResolveClarificationAsync("Poynting radiation pressure is 1.8 Pa");
  assert.equal(rep2?.report?.verdict, "UNDERSTOOD");
});

test("Wave 109.2: Menger Vertex-Connectivity & Kuratowski Planar Forbidden-Subdivision Proofs + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();

  const mgOk = planner.proveMathGoal(
    "prove Menger's theorem that min s-t vertex separator equals max internally vertex-disjoint s-t paths for non-adjacent vertices",
  );
  assert.equal(mgOk.verdict, "HARD_VERIFIED");
  assert.match(mgOk.markdownSummary, /Q₃[\s\S]*min vertex cut = 3/i);

  const mgBad = planner.proveMathGoal(
    "prove Menger's vertex-separator theorem holds for adjacent vertices connected by an edge",
  );
  assert.equal(mgBad.verdict, "FALSIFIED");
  assert.match(mgBad.markdownSummary, /directly adjacent/i);

  const krOk = planner.proveMathGoal(
    "prove Kuratowski's theorem characterizing planar graphs via forbidden K_5 and K_{3,3} subdivisions",
  );
  assert.equal(krOk.verdict, "HARD_VERIFIED");
  assert.match(krOk.markdownSummary, /Thomassen/i);

  const krBad = planner.proveMathGoal(
    "prove by Kuratowski's theorem that every non-planar graph contains a K_5 subdivision",
  );
  assert.equal(krBad.verdict, "FALSIFIED");
  assert.match(krBad.markdownSummary, /Petersen graph[\s\S]*Δ = 3 < 4/i);
});

test("Wave 109.3: Multi-Turn BinomialQueue -> binomial_drain_k & Poynting Radiation Pressure Solver", () => {
  const bq1 = tryMultiTurnDiscourse({
    prompt: "implement Jean Vuillemin's `BinomialQueue` in python with insert, merge, find_min, and extract_min",
    history: [],
  });
  assert.equal(bq1?.handled, true);
  assert.equal(bq1?.route, "discourse:code_vuillemin_binomial_queue");
  execFileSync("python3", ["-I", "-c", bq1.pythonCodeToVerify], { timeout: 3000 });

  const bq2 = tryMultiTurnDiscourse({
    prompt: "now extend BinomialQueue with `binomial_drain_k(bq, k)` returning the k smallest elements and remaining queue",
    history: [
      { role: "user", text: "implement BinomialQueue in python" },
      { role: "assistant", text: bq1.answer },
    ],
  });
  assert.equal(bq2?.handled, true);
  assert.equal(bq2?.route, "discourse:code_multiturn_binomial_drain_k");
  execFileSync("python3", ["-I", "-c", bq2.pythonCodeToVerify], { timeout: 3000 });

  const py = tryGeneralCognition(
    "Calculate the Poynting radiation pressure of a 300 MW/m^2 laser beam hitting a mirror with reflectance 80%",
  );
  assert.equal(py?.route, "general:poynting_radiation_pressure");
  assert.match(py?.answer ?? "", /1\.80 Pa/);
});

test("Wave 109.4 (Milestone 400th Unit Test): Linux map_shadow_stack Hardware CET, cachegrand io_uring Fibers & s1 Budget Forcing", () => {
  const sh = tryMultiTurnDiscourse({
    prompt: "how does Linux map_shadow_stack protect hardware CET SHSTK return addresses from ROP using Dirty=1 Write=0 PTEs?",
    history: [],
  });
  assert.equal(sh?.route, "discourse:systems_linux_map_shadow_stack_hardware_cet");

  const cg = tryMultiTurnDiscourse({
    prompt: "how does cachegrand combine per-core io_uring fibers with lock-free optimistic hashtable reads?",
    history: [],
  });
  assert.equal(cg?.route, "discourse:db_cachegrand_io_uring_fibers_and_lockless_hashtable");

  const s1 = tryMultiTurnDiscourse({
    prompt: "explain how s1 budget forcing controls sequential test-time compute scaling using Wait token injection",
    history: [],
  });
  assert.equal(s1?.route, "discourse:ml_s1_budget_forcing_test_time_scaling");
});
