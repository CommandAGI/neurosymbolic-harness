import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { trySymbolicMathAndPuzzles } from "../dist/systems-and-life.js";

test("Wave 214.1 (376th Family & 820th TS Test!): Bulygin Number + Sensible QA & Predvoditelev Number + Diffusion Time QA", async () => {
  const engBu = new EpistemicComprehensionEngine();
  const rBu = await engBu.ingest(
    "A high-temperature Bulygin autoclave body has vaporization enthalpy 2000 kJ/kg, vapor capacity 0.0002 1/kPa, pore pressure drop 50 kPa, specific heat 2.5 kJ/(kg*K), and temperature rise 16 K. Bulygin number is 1.4.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rBu.verdict, "UNDERSTOOD");
  assert.match(rBu.markdownSummary, /\b0\.5\b/);
  assert.equal((await engBu.tryResolveClarificationAsync("Bulygin number is 0.5"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engBu.tryAnswerFollowUp("What is the Bulygin sensible heat denominator?")?.answer ?? "", /\*\*40 kJ\/kg\*\*/);

  const engPd = new EpistemicComprehensionEngine();
  const rPd = await engPd.ingest(
    "A quenched Predvoditelev alloy plate has ambient cooling rate 0.02 1/s, half-thickness 0.03 m, and thermal diffusivity 0.000006 m2/s. Predvoditelev number is 1.1.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rPd.verdict, "UNDERSTOOD");
  assert.match(rPd.markdownSummary, /\b3\b/);
  assert.equal((await engPd.tryResolveClarificationAsync("Predvoditelev number is 3"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engPd.tryAnswerFollowUp("What is the Predvoditelev Fourier diffusion time?")?.answer ?? "", /\*\*150 s\*\*/);
});

test("Wave 214.2: Seifert-van Kampen Fundamental Group Theorem & Lefschetz Trace Fixed-Point Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove the Seifert-van Kampen theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove the Seifert-van Kampen theorem holds for a disconnected intersection").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Lefschetz's fixed-point theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Lefschetz's fixed-point theorem holds on non-compact spaces like translation on R").verdict,
    "FALSIFIED",
  );
});

test("Wave 214.3: Multi-Turn FordJohnsonMergeInsertionSort -> ford_johnson_five_element_optimal_max in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `FordJohnsonMergeInsertionSort` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_ford_johnson_1959_jacobsthal_merge_insertion_sort");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `ford_johnson_five_element_optimal_max()` to FordJohnsonMergeInsertionSort",
    history: [
      { role: "user", text: "implement FordJohnsonMergeInsertionSort" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_ford_johnson_5_element_7_comparison_optimality");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    ["-I", "-c", `${code}\nassert ford_johnson_five_element_optimal_max() == 7`],
    { timeout: 4000 },
  );
});

test("Wave 214.4: SO_INCOMING_NAPI_ID, file_fdw, DeepHermes-3, Predvoditelev Solver & Audit #34 Wronskian / Z-Transform / Least-Squares", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux socket option `SO_INCOMING_NAPI_ID` RX queue locality", history: [] })?.route,
    "discourse:systems_linux_so_incoming_napi_id_epoll_rx_queue_locality",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `file_fdw` stream compressed CSV logs via COPY?", history: [] })?.route,
    "discourse:db_postgres_file_fdw_program_pipe_zero_etl_copy_foreign_table",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Nous `DeepHermes-3` toggleable System-2 reasoning mode", history: [] })?.route,
    "discourse:ml_nous_deephermes_3_unified_toggleable_system2_cot_and_fast_chat",
  );
  const cg = tryGeneralCognition(
    "Compute the Predvoditelev number for cooling rate 0.02 1/s, thickness 0.03 m, and diffusivity 0.000006 m2/s",
  );
  assert.equal(cg?.route, "general:predvoditelev_cooling_number");
  assert.match(cg?.answer ?? "", /\*\*3\*\*/);

  // Live Audit #34: Wronskian, Unilateral Z-transform with decimal bases, and Overdetermined Linear Least-Squares
  const wr = trySymbolicMathAndPuzzles("compute the Wronskian of [exp(2*x), exp(5*x)] at x = 0");
  assert.equal(wr?.route, "math:wronskian_determinant");
  assert.match(wr?.answer ?? "", /\*\*3\*\*/);
  assert.match(wr?.answer ?? "", /Linearly independent/i);

  const zt = trySymbolicMathAndPuzzles("compute the unilateral Z-transform of 4 * (0.5)^n + 3 * (0.25)^n");
  assert.equal(zt?.route, "math:z_transform");
  assert.match(zt?.answer ?? "", /4\*z\/\(z - 0\.5\) \+ 3\*z\/\(z - 0\.25\)/);

  const ls = trySymbolicMathAndPuzzles("find the least-squares solution to [[1, 0], [1, 1], [1, 2]] * x = [1, 3, 4]");
  assert.equal(ls?.route, "math:least_squares_regression");
  assert.match(ls?.answer ?? "", /\[7\/6, 3\/2\]/);
});
