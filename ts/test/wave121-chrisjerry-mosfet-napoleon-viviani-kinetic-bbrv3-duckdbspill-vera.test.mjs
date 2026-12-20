import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 121.1: Milestone 190th Epistemic Family — Chris-Jerry Mean + Variance QA & MOSFET Saturation Current", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest("A Chris-Jerry distribution has rate 2. Chris-Jerry mean is 1.8.", {
    isKnownSymbol: () => true,
  });
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /\b1\b/);
  const rep1 = await eng.tryResolveClarificationAsync("Chris-Jerry mean is 1");
  assert.equal(rep1?.report?.verdict, "UNDERSTOOD");

  const qa1 = eng.tryAnswerFollowUp("Based on that Chris-Jerry distribution, what is the Chris-Jerry variance?");
  assert.equal(qa1?.handled, true);
  assert.equal(qa1?.route, "comprehension:admitted_chris_jerry_variance_query");
  assert.match(qa1?.answer ?? "", /0\.75/);

  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "An NMOS transistor with transconductance parameter 4 mA/V^2 and threshold voltage 1 V is biased at gate-source voltage 3 V. Drain saturation current is 14 mA.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  assert.match(r2.markdownSummary, /8 mA/);
  const rep2 = await eng2.tryResolveClarificationAsync("Drain saturation current is 8 mA");
  assert.equal(rep2?.report?.verdict, "UNDERSTOOD");
});

test("Wave 121.2: Napoleon Equilateral Centroids & Viviani Constant Altitude-Sum Proofs + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();

  const npOk = planner.proveMathGoal("prove Napoleon's theorem for outer equilateral triangle centroids");
  assert.equal(npOk.verdict, "HARD_VERIFIED");

  const npBad = planner.proveMathGoal("prove Napoleon's theorem holds for two outward and one inward equilateral triangle");
  assert.equal(npBad.verdict, "FALSIFIED");

  const vvOk = planner.proveMathGoal("prove Viviani's theorem on the sum of perpendicular distances inside an equilateral triangle");
  assert.equal(vvOk.verdict, "HARD_VERIFIED");

  const vvBad = planner.proveMathGoal("prove Viviani's theorem gives a constant sum of perpendicular distances in every right triangle");
  assert.equal(vvBad.verdict, "FALSIFIED");
});

test("Wave 121.3: Multi-Turn KineticTournament -> kinetic_winner_transitions & MOSFET Saturation Current Solver", () => {
  const kt1 = tryMultiTurnDiscourse({
    prompt: "implement Basch, Guibas and Hershberger's `KineticTournament` in python with `winner_at` and `next_certificate_failure`",
    history: [],
  });
  assert.equal(kt1?.handled, true);
  assert.equal(kt1?.route, "discourse:code_basch_guibas_kinetic_tournament");
  execFileSync("python3", ["-I", "-c", kt1.pythonCodeToVerify], { timeout: 3000 });

  const kt2 = tryMultiTurnDiscourse({
    prompt: "now extend KineticTournament with `kinetic_winner_transitions(kt, t_start, t_end)`",
    history: [
      { role: "user", text: "implement KineticTournament in python" },
      { role: "assistant", text: kt1.answer },
    ],
  });
  assert.equal(kt2?.handled, true);
  assert.equal(kt2?.route, "discourse:code_multiturn_kinetic_winner_transitions");
  execFileSync("python3", ["-I", "-c", kt2.pythonCodeToVerify], { timeout: 3000 });

  const mf = tryGeneralCognition(
    "Calculate the NMOS drain saturation current for transconductance 4 mA/V^2, threshold voltage 1 V, and gate-source voltage 3 V",
  );
  assert.equal(mf?.route, "general:mosfet_saturation_drain_current");
  assert.match(mf?.answer ?? "", /8\\text\{ mA\}/);
});

test("Wave 121.4: Linux TCP BBRv3 Shallow-Buffer Fairness, DuckDB TemporaryMemoryManager Radix Spill & VeRA", () => {
  const bb = tryMultiTurnDiscourse({
    prompt: "how does Linux TCP BBRv3 prevent shallow-buffer packet-loss cliffs and CUBIC starvation compared to BBRv1?",
    history: [],
  });
  assert.equal(bb?.route, "discourse:systems_linux_tcp_bbrv3_bdp_and_shallow_buffer_fairness");

  const dk = tryMultiTurnDiscourse({
    prompt: "how do DuckDB's TemporaryMemoryManager and radix-partitioned spill-to-disk execute 100 GiB joins in 4 GiB RAM?",
    history: [],
  });
  assert.equal(dk?.route, "discourse:db_duckdb_out_of_core_radix_spill_and_buffer_manager");

  const vr = tryMultiTurnDiscourse({
    prompt: "how does VeRA shrink LoRA checkpoints by 10x using frozen shared random matrices and trainable scaling vectors?",
    history: [],
  });
  assert.equal(vr?.route, "discourse:ml_vera_vector_based_random_matrix_adaptation");
});
