import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { trySymbolicMathAndPuzzles } from "../dist/systems-and-life.js";

test("Wave 232.1 (412 UNIQUE EPISTEMIC FAMILIES & 892ND TS TEST!): Hantush Leaky Aquifer (#411) & Casagrande A-Line (#412)", async () => {
  const engHt = new EpistemicComprehensionEngine();
  const rHt = await engHt.ingest(
    "A semi-confined Hantush leaky aquifer has aquifer transmissivity 900 m2/d and aquitard hydraulic resistance 400 d. Hantush leakage factor is 250.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rHt.verdict, "UNDERSTOOD");
  assert.match(rHt.markdownSummary, /\b600\b/);
  assert.equal((await engHt.tryResolveClarificationAsync("Hantush leakage factor is 600"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engHt.tryAnswerFollowUp("What is the Hantush leakance conductance?")?.answer ?? "", /\*\*0\.0025 1\/d\*\*/);

  const engCg = new EpistemicComprehensionEngine();
  const rCg = await engCg.ingest(
    "An inorganic Casagrande plasticity sample has liquid limit 60. Casagrande A-line plasticity index is 14.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rCg.verdict, "UNDERSTOOD");
  assert.match(rCg.markdownSummary, /29\.2/);
  assert.equal(
    (await engCg.tryResolveClarificationAsync("Casagrande A-line plasticity index is 29.2"))?.report?.verdict,
    "UNDERSTOOD",
  );
  assert.match(engCg.tryAnswerFollowUp("What is the Casagrande liquid limit excess?")?.answer ?? "", /\*\*40\*\*/);
});

test("Wave 232.2: Koebe-Poincare Uniformization Theorem & Bezout Plane Curve Intersection Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove the Uniformization theorem for simply connected Riemann surfaces").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove the Uniformization theorem in higher complex dimension 2 for Poincare ball and bidisk").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Bezout's plane curve intersection theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Bezout's plane curve intersection theorem in the affine plane").verdict,
    "FALSIFIED",
  );
});

test("Wave 232.3: Multi-Turn SuzukiKasamiTokenBroadcastMutex -> verify_suzuki_kasami_starvation_free_mutex in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `SuzukiKasamiTokenBroadcastMutex` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_suzuki_kasami_1985_broadcast_token_distributed_mutex");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_suzuki_kasami_starvation_free_mutex()` to SuzukiKasamiTokenBroadcastMutex",
    history: [
      { role: "user", text: "implement SuzukiKasamiTokenBroadcastMutex" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_suzuki_kasami_zero_msg_and_fifo_queue_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_suzuki_kasami_starvation_free_mutex() is True`], { timeout: 4000 });
});

test("Wave 232.4: MADV_DONTDUMP, tsm_system_time, ReasonFlux, Hantush/Casagrande & Audit #37 3D-Stokes / Matrix-Exp / Cholesky", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `MADV_DONTDUMP` and `MADV_DODUMP` excluding secrets from core dumps", history: [] })
      ?.route,
    "discourse:systems_linux_madv_dontdump_madv_dodump_elf_coredump_exclusion",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `tsm_system_time` `TABLESAMPLE SYSTEM_TIME(ms)` bound query latency?", history: [] })
      ?.route,
    "discourse:db_postgres_tsm_system_time_deadline_bounded_block_sampler",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `ReasonFlux` hierarchical thought-template library and trajectory RL", history: [] })?.route,
    "discourse:ml_reasonflux_hierarchical_thought_template_library_trajectory_rl",
  );
  const ht = tryGeneralCognition("Compute Hantush leakage factor for transmissivity 900 m2/d and hydraulic resistance 400 d");
  assert.equal(ht?.route, "general:hantush_leakage_factor");
  assert.match(ht?.answer ?? "", /\*\*600 m\*\*/);
  const cg = tryGeneralCognition("Compute Casagrande A-line plasticity index for liquid limit 60");
  assert.equal(cg?.route, "general:casagrande_a_line_pi");
  assert.match(cg?.answer ?? "", /\*\*29\.2\*\*/);

  // Live Audit #37: 3D Kelvin-Stokes surface-curl circulation, Higham scaling-and-squaring matrix exponential, & Cholesky SPD factorization
  const stokes = trySymbolicMathAndPuzzles(
    "use Stokes's theorem to compute the counterclockwise circulation of F(x, y, z) = [-y + z, x - z, x + y] around the boundary of the paraboloid z = 4 - x^2 - y^2 above z = 0",
  );
  assert.equal(stokes?.route, "math:stokes_theorem_circulation");
  assert.match(stokes?.answer ?? "", /8\*pi/);

  const mexp = trySymbolicMathAndPuzzles("compute the matrix exponential exp(A) for [[1, 2], [0, 1]]");
  assert.equal(mexp?.route, "math:matrix_exponential");
  assert.match(mexp?.answer ?? "", /2\.71828/);
  assert.match(mexp?.answer ?? "", /5\.43656/);

  const chol = trySymbolicMathAndPuzzles("compute the Cholesky decomposition of [[4, 12, -16], [12, 37, -43], [-16, -43, 98]]");
  assert.equal(chol?.route, "math:cholesky_decomposition");
  assert.match(chol?.answer ?? "", /\[6,\s*1,\s*0\]/);
  assert.match(chol?.answer ?? "", /\[-8,\s*5,\s*3\]/);
});
