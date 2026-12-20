import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { analyzeWorkspaceOrUploadedFiles } from "../dist/uploaded-file-intelligence.js";

test("Wave 114.1: Amarendra Mean + Variance QA, Lorentz Force Conservation & Cross-Scale Cryostat K-vs-C Bound Audit", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest("An Amarendra distribution has rate 1. Amarendra mean is 4.9.", {
    isKnownSymbol: () => true,
  });
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /3\.3/);
  const rep1 = await eng.tryResolveClarificationAsync("Amarendra mean is 3.3");
  assert.equal(rep1?.report?.verdict, "UNDERSTOOD");

  const qa1 = eng.tryAnswerFollowUp("Based on that Amarendra distribution, what is the Amarendra variance?");
  assert.equal(qa1?.handled, true);
  assert.equal(qa1?.route, "comprehension:admitted_amarendra_variance_query");
  assert.match(qa1?.answer ?? "", /4\.31/);

  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "A particle of charge 2 uC moves at 500 m/s through a magnetic field of 0.4 T at angle 30 deg. Lorentz magnetic force is 0.9 mN.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  assert.match(r2.markdownSummary, /0\.2 mN/);
  const rep2 = await eng2.tryResolveClarificationAsync("Lorentz magnetic force is 0.2 mN");
  assert.equal(rep2?.report?.verdict, "UNDERSTOOD");

  // Live Audit #15 regression: Kelvin vs Celsius empty interval + Socratic repair + CSV group-by
  const engCryo = new EpistemicComprehensionEngine();
  const rc = await engCryo.ingest("Minimum cold-plate temperature is 20 K. Maximum cold-plate temperature is -260 C.", {
    isKnownSymbol: () => true,
  });
  assert.notEqual(rc.verdict, "UNDERSTOOD");
  const rcRep = await engCryo.tryResolveClarificationAsync("Maximum cold-plate temperature is 80 K.");
  assert.equal(rcRep?.report?.verdict, "UNDERSTOOD");

  const csvGrp = analyzeWorkspaceOrUploadedFiles({
    prompt: "What is the mean latency_ms by region in this CSV?",
    newlyUploadedFiles: [
      {
        path: "edge_metrics.csv",
        content: "region,host,latency_ms\nus-west,n1,12\nus-west,n2,18\neu-central,n3,28\neu-central,n4,36\n",
      },
    ],
  });
  assert.equal(csvGrp?.route, "file_intel:csv_analytics");
  assert.match(csvGrp?.answer ?? "", /us-west[\s\S]*15[\s\S]*eu-central[\s\S]*32/);
});

test("Wave 114.2: Menelaus Collinearity, Pappus Hexagon (+ HP^2 Falsifier) & Heine-Cantor Open-Interval Falsifier", () => {
  const planner = new SoftHardProofPlanner();

  const mOk = planner.proveMathGoal("prove Menelaus's theorem for collinear transversal points on a triangle");
  assert.equal(mOk.verdict, "HARD_VERIFIED");
  assert.match(mOk.markdownSummary, /-1\.000000/);

  const mBad = planner.proveMathGoal("prove Menelaus's theorem gives signed product +1 for collinear points");
  assert.equal(mBad.verdict, "FALSIFIED");

  const pOk = planner.proveMathGoal("prove Pappus's hexagon theorem in a projective plane over a commutative field");
  assert.equal(pOk.verdict, "HARD_VERIFIED");

  const pBad = planner.proveMathGoal("prove Pappus's hexagon theorem holds over every non-commutative division ring");
  assert.equal(pBad.verdict, "FALSIFIED");
  assert.match(pBad.markdownSummary, /quaternion|commutator/i);

  const hcBad = planner.proveMathGoal(
    "Prove or disprove: every continuous function f: (0, 1) -> R is uniformly continuous.",
  );
  assert.equal(hcBad.verdict, "FALSIFIED");
  assert.match(hcBad.markdownSummary, /1\/x/);
});

test("Wave 114.3: Multi-Turn FractionalCascadingCatalog -> fc_range_counts & Lorentz Magnetic Force Solver", () => {
  const fc1 = tryMultiTurnDiscourse({
    prompt: "implement Chazelle and Guibas's `FractionalCascadingCatalog` in python with `lower_bounds(x)`",
    history: [],
  });
  assert.equal(fc1?.handled, true);
  assert.equal(fc1?.route, "discourse:code_chazelle_fractional_cascading");
  execFileSync("python3", ["-I", "-c", fc1.pythonCodeToVerify], { timeout: 3000 });

  const fc2 = tryMultiTurnDiscourse({
    prompt: "now extend FractionalCascadingCatalog with `fc_range_counts(cat, lo_val, hi_val)`",
    history: [
      { role: "user", text: "implement FractionalCascadingCatalog in python" },
      { role: "assistant", text: fc1.answer },
    ],
  });
  assert.equal(fc2?.handled, true);
  assert.equal(fc2?.route, "discourse:code_multiturn_fc_range_counts");
  execFileSync("python3", ["-I", "-c", fc2.pythonCodeToVerify], { timeout: 3000 });

  const lz = tryGeneralCognition(
    "Calculate the Lorentz magnetic force on a charge of 2 uC moving at 500 m/s in a 0.4 T field at 30 deg",
  );
  assert.equal(lz?.route, "general:lorentz_magnetic_force");
  assert.match(lz?.answer ?? "", /0\.2\\text\{ mN\}/);
});

test("Wave 114.4: Linux statmount/listmount, LanceDB Random-Access IVF-PQ & Thinker-Talker TMRoPE Omni Streaming", () => {
  const sm = tryMultiTurnDiscourse({
    prompt: "how do Linux 6.8 statmount and listmount eliminate /proc/self/mountinfo parsing bottlenecks?",
    history: [],
  });
  assert.equal(sm?.route, "discourse:systems_linux_statmount_and_listmount_syscalls");

  const ld = tryMultiTurnDiscourse({
    prompt: "why does LanceDB achieve fast random-access row takes and disk IVF-PQ compared to Parquet?",
    history: [],
  });
  assert.equal(ld?.route, "discourse:db_lancedb_lance_random_access_and_disk_ivf_pq");

  const tt = tryMultiTurnDiscourse({
    prompt: "how do Qwen2.5-Omni Thinker-Talker and TMRoPE synchronize streaming video, audio, and text without logit interference?",
    history: [],
  });
  assert.equal(tt?.route, "discourse:ml_qwen_omni_thinker_talker_and_tmrope");
});
