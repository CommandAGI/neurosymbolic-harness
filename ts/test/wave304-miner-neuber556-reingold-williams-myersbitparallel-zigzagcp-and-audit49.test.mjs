import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { trySymbolicMathAndPuzzles } from "../dist/systems-and-life.js";

test("Wave 304.1 (556 EPISTEMIC FAMILIES, 105k SFT & 1,180 TS TESTS MILESTONE!!): Miner Damage (#555) & Neuber Notch (#556!)", async () => {
  const engMn = new EpistemicComprehensionEngine();
  const rMn = await engMn.ingest(
    "A multi-block Miner aircraft wing spar spectrum has block-1 cycle ratio 0.35, block-2 cycle ratio 0.25, and block-3 cycle ratio 0.2. Miner cumulative damage index is 0.95.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rMn.verdict, "UNDERSTOOD");
  assert.match(rMn.markdownSummary, /0\.8/);
  assert.equal((await engMn.tryResolveClarificationAsync("Miner cumulative damage index is 0.8"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engMn.tryAnswerFollowUp("What is the Miner remaining fatigue life fraction?")?.answer ?? "", /\*\*0\.2\*\*/);

  const engNb = new EpistemicComprehensionEngine();
  const rNb = await engNb.ingest(
    "A notched Neuber structural aluminum lug has theoretical stress concentration factor 3 and nominal elastic stress 120 MPa. Neuber notch hyperbola product is 165000.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rNb.verdict, "UNDERSTOOD");
  assert.match(rNb.markdownSummary, /129600/);
  assert.equal((await engNb.tryResolveClarificationAsync("Neuber notch hyperbola product is 129600"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engNb.tryAnswerFollowUp("What is the Neuber elastic peak notch stress?")?.answer ?? "", /\*\*360 MPa\*\*/);
});

test("Wave 304.2: Reingold's SL = L Undirected Connectivity & Williams's NEXP Not-in-ACC^0 Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("Prove Reingold's undirected connectivity logspace SL = L theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("Prove Reingold's theorem proves directed st-connectivity is in L").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("Prove Williams's NEXP ACC0 algorithmic-method theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("Prove Williams's NEXP theorem proves NEXP not in TC0").verdict,
    "FALSIFIED",
  );
});

test("Wave 304.3: Multi-Turn MyersBitParallelEditDistance -> verify_myers_64bit_word_matches_dp in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "Implement `MyersBitParallelEditDistance` in Python", history: [] });
  assert.ok(t1?.handled && t1.pythonCodeToVerify);
  const t2 = tryMultiTurnDiscourse({
    prompt: "Add `verify_myers_64bit_word_matches_dp()` to MyersBitParallelEditDistance",
    history: [
      { role: "user", text: "Implement `MyersBitParallelEditDistance` in Python" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2?.handled && t2.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { stdio: "pipe" });
});

test("Wave 304.4: tcp_retries1, event_triggers, Zig-Zag Ring Attention, Direct Calculators & Audit #49 Stoer-Wagner + Steiner + LIS-Dilworth", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does Linux `tcp_retries1` trigger sk_dst_negative_advice() around dead ToR uplinks?", history: [] })?.route,
    "discourse:systems_linux_tcp_retries1_dst_negative_advice_pmtu_gateway_reprobe",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does PostgreSQL `event_triggers` hook DDL mutations and PG 17 logins?", history: [] })?.route,
    "discourse:db_postgres_event_triggers_ddl_command_end_login_audit",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does `usp_sequence_parallel` Unified Sequence Parallelism combine Ulysses NVLink with Ring IB?", history: [] })?.route,
    "discourse:ml_usp_2d_ulysses_nvlink_plus_ring_ib_sequence_parallelism",
  );
  assert.match(
    tryGeneralCognition("Compute Miner cumulative damage index for block-1 cycle ratio 0.35, block-2 cycle ratio 0.25, and block-3 cycle ratio 0.2")?.answer ?? "",
    /\*\*0\.8\*\*/,
  );
  assert.match(
    tryGeneralCognition("Compute Neuber notch hyperbola product for theoretical stress concentration factor 3 and nominal elastic stress 120 MPa")?.answer ?? "",
    /\*\*129600 MPa\^2\*\*/,
  );

  // Live Audit #49 exact solvers: Stoer-Wagner Global Min-Cut, Dreyfus-Wagner Exact Steiner Tree, & LIS + Dilworth Dual Certificate!
  const sw = trySymbolicMathAndPuzzles(
    "find the exact global minimum cut weight and vertex partition of weighted undirected adjacency matrix [[0, 10, 0, 10], [10, 0, 3, 10], [0, 3, 0, 1], [10, 10, 1, 0]]",
  );
  assert.equal(sw?.route, "math:global_min_cut_stoer_wagner");
  assert.match(sw?.answer ?? "", /\*\*4\*\*/);

  const st = trySymbolicMathAndPuzzles(
    "find the exact minimum-weight Steiner tree connecting terminals [0, 2, 3] in weighted undirected adjacency matrix [[0, 10, 0, 0], [10, 0, 10, 10], [0, 10, 0, 25], [0, 10, 25, 0]]",
  );
  assert.equal(st?.route, "math:steiner_tree_exact");
  assert.match(st?.answer ?? "", /\*\*30\*\*/);

  const lis = trySymbolicMathAndPuzzles(
    "find the exact longest strictly increasing subsequence and Dilworth dual chain decomposition of sequence [10, 9, 2, 5, 3, 7, 101, 18]",
  );
  assert.equal(lis?.route, "math:longest_increasing_subsequence_dilworth");
  assert.match(lis?.answer ?? "", /\*\*4\*\*/);
});
