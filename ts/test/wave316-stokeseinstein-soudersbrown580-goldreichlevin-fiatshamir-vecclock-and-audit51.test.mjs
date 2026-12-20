import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { runWorkspaceAgentTurn } from "../dist/agent-loop.js";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { parseConstraintsToCnf, solveDpllSat } from "../dist/structural/logic-bayes-robotics-packs.js";
import { trySymbolicMathAndPuzzles } from "../dist/systems-and-life.js";
import { ChatWorkspaceManager } from "../dist/workspace.js";

test("Wave 316.1 (580 EPISTEMIC FAMILIES & 1,228 TS TESTS MILESTONE!!): Stokes-Einstein (#579) & Souders-Brown (#580!)", async () => {
  const engSe = new EpistemicComprehensionEngine();
  const rSe = await engSe.ingest(
    "A Brownian Stokes-Einstein colloidal nanoparticle suspension has thermal energy numerator 24 and six-pi-viscosity-radius denominator 8. Stokes-Einstein particle diffusivity is 6.8.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rSe.verdict, "UNDERSTOOD");
  assert.match(rSe.markdownSummary, /\b3\b/);
  assert.equal((await engSe.tryResolveClarificationAsync("Stokes-Einstein particle diffusivity is 3"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engSe.tryAnswerFollowUp("What is the Stokes-Einstein hydrodynamic mobility?")?.answer ?? "", /\*\*0\.125\*\*/);

  const engSb = new EpistemicComprehensionEngine();
  const rSb = await engSb.ingest(
    "A vertical Souders-Brown vapor-liquid separator drum has Souders-Brown K factor 0.12 m/s and root liquid-vapor density ratio 25. Souders-Brown allowable vapor speed is 4.8.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rSb.verdict, "UNDERSTOOD");
  assert.match(rSb.markdownSummary, /\b3\b/);
  assert.equal((await engSb.tryResolveClarificationAsync("Souders-Brown allowable vapor speed is 3"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engSb.tryAnswerFollowUp("What is the Souders-Brown squared density ratio?")?.answer ?? "", /\*\*625\*\*/);
});

test("Wave 316.2: Goldreich-Levin Hard-Core Predicate & Fiat-Shamir Random-Oracle Soundness + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("Prove Goldreich-Levin's universal hard-core predicate theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("Prove Goldreich-Levin shows the fixed first bit x_1 is a universal hard-core bit").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("Prove Fiat-Shamir non-interactive soundness in the random oracle model").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("Prove Fiat-Shamir on a 1-bit challenge non-interactive protocol is negligibly sound").verdict,
    "FALSIFIED",
  );
});

test("Wave 316.3: Multi-Turn LamportMatternVectorClockDag -> verify_vector_clock_exact_poset_isomorphism in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "Implement `LamportMatternVectorClockDag` in Python", history: [] });
  assert.ok(t1?.handled && t1.pythonCodeToVerify);
  const t2 = tryMultiTurnDiscourse({
    prompt: "Add `verify_vector_clock_exact_poset_isomorphism()` to LamportMatternVectorClockDag",
    history: [
      { role: "user", text: "Implement `LamportMatternVectorClockDag` in Python" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2?.handled && t2.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { stdio: "pipe" });
});

test("Wave 316.4: Guides, Calculators & Live Audit #51 Exact DP Solvers + Workspace YAML/XOR Syndrome Fidelity", async () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does Linux `zswap_same_filled_pages_enabled` avoid pool allocations?", history: [] })?.route,
    "discourse:systems_linux_zswap_same_filled_pages_enabled_zero_byte_pool_dedup",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does PostgreSQL `parallel_leader_participation` affect Gather Merge shm_mq draining?", history: [] })?.route,
    "discourse:db_postgres_parallel_leader_participation_gather_merge_dequeue",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does `SliceGPT` slice RMSNorm Transformer weights orthogonally?", history: [] })?.route,
    "discourse:ml_slicegpt_rmsnorm_orthogonal_computational_invariance_row_col_slicing",
  );
  assert.match(
    tryGeneralCognition("Compute Stokes-Einstein particle diffusivity for thermal energy numerator 24 and six-pi-viscosity-radius denominator 8")?.answer ?? "",
    /\*\*3\*\*/,
  );
  assert.match(
    tryGeneralCognition("Compute Souders-Brown allowable vapor speed for Souders-Brown K factor 0.12 m/s and root liquid-vapor density ratio 25")?.answer ?? "",
    /\*\*3 m\/s\*\*/,
  );

  // Live Audit #51 Exact DP Solvers: Coin Change, LCS + SCS, Matrix Chain Multiplication, & Clean DPLL CNF Preamble!
  const coin = trySymbolicMathAndPuzzles(
    "find the exact minimum number of coins and coin multiset from denominations [1, 3, 4] needed to make target amount 6",
  );
  assert.equal(coin?.route, "math:minimum_coin_change_dp");
  assert.match(coin?.answer ?? "", /\*\*2\*\*/);

  const lcs = trySymbolicMathAndPuzzles(
    'find the exact longest common subsequence and shortest common supersequence of strings "AGGTAB" and "GXTXAYB"',
  );
  assert.equal(lcs?.route, "math:longest_common_subsequence");
  assert.match(lcs?.answer ?? "", /GTAB/);

  const mcm = trySymbolicMathAndPuzzles(
    "find the exact minimum scalar multiplications and optimal parenthesization for matrix chain dimensions [10, 30, 5, 60]",
  );
  assert.equal(mcm?.route, "math:matrix_chain_multiplication");
  assert.match(mcm?.answer ?? "", /\*\*4500\*\*/);

  const clauses = parseConstraintsToCnf(
    "solve the 2-SAT CNF formula (x1 OR x2) AND (NOT x1 OR x3) AND (NOT x2 OR NOT x3) AND (x1 OR x3)",
  );
  const dpllRes = solveDpllSat(clauses);
  assert.equal(dpllRes.satisfiable, true);
  assert.deepEqual(Object.keys(dpllRes.assignment).sort(), ["x1", "x2", "x3"]);

  // Workspace YAML descriptive-phrase extraction & 3-bit XOR parity syndrome Python fidelity!
  const tmpWs = fs.mkdtempSync(path.join(os.tmpdir(), "dick-w316-ws-"));
  try {
    const ws = new ChatWorkspaceManager(tmpWs);
    const yamlTurn = await runWorkspaceAgentTurn({
      chatId: "w316",
      prompt: "create a yaml config optical_mesh_qos.yaml with 3 traffic classes, ECN thresholds, and PFC watchdog timers",
      workspaces: ws,
    });
    assert.equal(yamlTurn.handled, true);
    const yamlBody = ws.readFile("w316", "optical_mesh_qos.yaml").content;
    assert.match(yamlBody, /traffic_classes:\s*3/);
    assert.match(yamlBody, /ecn_thresholds:\s*80/);
    assert.match(yamlBody, /pfc_watchdog_timers:\s*100/);

    const pyTurn = await runWorkspaceAgentTurn({
      chatId: "w316",
      prompt: "create a python file syndrome_table.py that computes a 3-bit XOR parity syndrome and prints self-test ok",
      workspaces: ws,
    });
    assert.equal(pyTurn.handled, true);
    const pyBody = ws.readFile("w316", "syndrome_table.py").content;
    assert.match(pyBody, /def compute_syndrome/);
    assert.doesNotMatch(pyBody, /train_xor/);
  } finally {
    fs.rmSync(tmpWs, { recursive: true, force: true });
  }
});
