import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 133.1: Clausius-Clapeyron Vapor Pressure & Beta-Prime Mean + Variance QA", async () => {
  // dH = 24.9435 kJ/mol -> 1000*24.9435/8.3145 = 3000 K; (1/300 - 1/375) = 1/1500 -> exp(2) = 7.389056 -> 20 * e^2 = 147.7811 kPa
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest(
    "A volatile liquid with vaporization enthalpy 24.9435 kJ/mol and vapor pressure 20 kPa at 300 K is heated to 375 K. Equilibrium vapor pressure is 95 kPa.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /147\.7811/);
  const rep1 = await eng.tryResolveClarificationAsync("Equilibrium vapor pressure is 147.7811 kPa");
  assert.equal(rep1?.report?.verdict, "UNDERSTOOD");

  // Beta-Prime(alpha=6, beta=4): E[X] = 6/3 = 2, Var(X) = 6*(9) / (2 * 9) = 3
  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "A beta-prime distribution with first shape 6 has second shape 4. Beta-prime mean is 3.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  assert.match(r2.markdownSummary, /\b2\b/);
  const rep2 = await eng2.tryResolveClarificationAsync("Beta-prime mean is 2");
  assert.equal(rep2?.report?.verdict, "UNDERSTOOD");
  const qa2 = eng2.tryAnswerFollowUp("What is the beta-prime variance?");
  assert.equal(qa2?.route, "comprehension:admitted_beta_prime_variance_query");
  assert.match(qa2?.answer ?? "", /= 3\b/);
});

test("Wave 133.2: Erdos-Gallai & Havel-Hakimi Graphical Degree-Sequence Proofs + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove the Erdos-Gallai graphical degree sequence theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Erdos-Gallai admits degree sequence (3, 3, 3, 1)").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove the Havel-Hakimi theorem for graphical sequences").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Havel-Hakimi realizes (3, 2, 1, 0) as a simple graph").verdict,
    "FALSIFIED",
  );
});

test("Wave 133.3: Multi-Turn LoserTree -> lt_merge_k_streams & Clausius-Clapeyron Direct Solver", () => {
  const k1 = tryMultiTurnDiscourse({
    prompt: "implement Knuth's tournament `LoserTree` in python",
    history: [],
  });
  assert.equal(k1?.route, "discourse:code_knuth_tournament_loser_tree");
  execFileSync("python3", ["-I", "-c", k1.pythonCodeToVerify], { timeout: 3000 });

  const k2 = tryMultiTurnDiscourse({
    prompt: "now extend LoserTree with `lt_merge_k_streams(streams)`",
    history: [
      { role: "user", text: "implement LoserTree in python" },
      { role: "assistant", text: k1.answer },
    ],
  });
  assert.equal(k2?.route, "discourse:code_multiturn_lt_merge_k_streams");
  execFileSync("python3", ["-I", "-c", k2.pythonCodeToVerify], { timeout: 3000 });

  const cc = tryGeneralCognition(
    "Using Clausius-Clapeyron equation with vaporization enthalpy 24.9435 kJ/mol and 20 kPa at 300 K, find vapor pressure at 375 K",
  );
  assert.equal(cc?.route, "general:clausius_clapeyron_vapor_pressure");
  assert.match(cc?.answer ?? "", /147\.7811/);
});

test("Wave 133.4: Linux MADV_COLLAPSE, Turso/libSQL Embedded Replicas & AdaLoRA", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does Linux `MADV_COLLAPSE` promote Transparent Huge Pages synchronously?", history: [] })?.route,
    "discourse:systems_linux_madv_collapse_synchronous_thp",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `Turso` and `libSQL` virtual WAL embedded replicas", history: [] })?.route,
    "discourse:db_turso_libsql_embedded_replicas_and_virtual_wal",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `AdaLoRA` allocate adaptive rank budgets via SVD triplets?", history: [] })?.route,
    "discourse:ml_adalora_svd_adaptive_rank_budget_allocation",
  );
});
