import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 136.1: Wiedemann-Franz Thermal Conductivity & Logarithmic Series Mean + Variance QA (220th Family!)", async () => {
  // sigma = 50 MS/m, T = 300 K -> kappa_e = 0.0244 * 50 * 300 = 366 W/(m*K)
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest(
    "A metallic conductor with electrical conductivity 50 MS/m operates at temperature 300 K. Electronic thermal conductivity is 240 W/(m*K).",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /366 W\/\(m\*K\)/);
  const rep1 = await eng.tryResolveClarificationAsync("Electronic thermal conductivity is 366 W/(m*K)");
  assert.equal(rep1?.report?.verdict, "UNDERSTOOD");

  // LogSeries(p=0.5): E[K] = -0.5 / (0.5 * ln(0.5)) = 1 / ln(2) = 1.4427, Var(K) = -0.5*(0.5 - ln 2) / (0.25 * (ln 2)^2) = 0.804
  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "A logarithmic series distribution has parameter 0.5. Logarithmic series mean is 2.2.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  assert.match(r2.markdownSummary, /1\.4427/);
  const rep2 = await eng2.tryResolveClarificationAsync("Logarithmic series mean is 1.4427");
  assert.equal(rep2?.report?.verdict, "UNDERSTOOD");
  const qa2 = eng2.tryAnswerFollowUp("What is the logarithmic series variance?");
  assert.equal(qa2?.route, "comprehension:admitted_log_series_variance_query");
  assert.match(qa2?.answer ?? "", /0\.804/);
});

test("Wave 136.2: Bezout's Linear Diophantine Identity & Urquhart's Equal-Sum Proofs + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Bezout's identity for integer linear combinations").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Bezout's identity gives an integer solution to 6x + 9y = 5").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Urquhart's complete-quadrilateral theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Urquhart's theorem holds without hypothesis for every complete quadrilateral").verdict,
    "FALSIFIED",
  );
});

test("Wave 136.3: Multi-Turn GapBuffer -> gb_line_and_column & Wiedemann-Franz Direct Solver", () => {
  const g1 = tryMultiTurnDiscourse({
    prompt: "implement an Emacs-style cursor `GapBuffer` in python",
    history: [],
  });
  assert.equal(g1?.route, "discourse:code_emacs_gap_buffer");
  execFileSync("python3", ["-I", "-c", g1.pythonCodeToVerify], { timeout: 3000 });

  const g2 = tryMultiTurnDiscourse({
    prompt: "now extend GapBuffer with `gb_line_and_column(gb)`",
    history: [
      { role: "user", text: "implement GapBuffer in python" },
      { role: "assistant", text: g1.answer },
    ],
  });
  assert.equal(g2?.route, "discourse:code_multiturn_gb_line_and_column");
  execFileSync("python3", ["-I", "-c", g2.pythonCodeToVerify], { timeout: 3000 });

  const wf = tryGeneralCognition(
    "Using the Wiedemann-Franz law for electrical conductivity 50 MS/m at 300 K, calculate electronic thermal conductivity",
  );
  assert.equal(wf?.route, "general:wiedemann_franz_conductivity");
  assert.match(wf?.answer ?? "", /366/);
});

test("Wave 136.4: Linux PR_SET_MEMORY_MERGE (KSM), ElectricSQL Shape Sync & Griffin/Hawk RG-LRU", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how do Linux `PR_SET_MEMORY_MERGE` and KSM smart-scan deduplicate memory?", history: [] })?.route,
    "discourse:systems_linux_pr_set_memory_merge_and_ksm_smart_scan",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `ElectricSQL` stream Postgres logical replication shapes?", history: [] })?.route,
    "discourse:db_electricsql_postgres_logical_replication_shape_sync",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `Griffin` and `Hawk` `RG-LRU` real-gated linear recurrence with local attention", history: [] })?.route,
    "discourse:ml_griffin_hawk_rg_lru_real_gated_linear_recurrence",
  );
});
