import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { trySymbolicMathAndPuzzles } from "../dist/systems-and-life.js";

test("Wave 286.1 (520 EPISTEMIC FAMILIES & 1,108 TS TESTS MILESTONE!!): Lawson Ignition (#519) & Troyon Beta Limit (#520!)", async () => {
  const engLw = new EpistemicComprehensionEngine();
  const rLw = await engLw.ingest(
    "A burning Lawson deuterium-tritium tokamak core has ion density 2, ion temperature 15 keV, energy confinement time 1.2 s, and ignition threshold 30. Lawson ignition ratio is 1.85.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rLw.verdict, "UNDERSTOOD");
  assert.match(rLw.markdownSummary, /1\.2/);
  assert.equal((await engLw.tryResolveClarificationAsync("Lawson ignition ratio is 1.2"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engLw.tryAnswerFollowUp("What is the Lawson fusion triple product?")?.answer ?? "", /\*\*36\*\*/);

  const engTr = new EpistemicComprehensionEngine();
  const rTr = await engTr.ingest(
    "A high-field Troyon spherical tokamak equilibrium has Troyon coefficient 2.8, plasma current 15 MA, minor plasma radius 2 m, and toroidal magnetic field 7.5 T. Troyon beta limit is 4.2.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rTr.verdict, "UNDERSTOOD");
  assert.match(rTr.markdownSummary, /2\.8/);
  assert.equal((await engTr.tryResolveClarificationAsync("Troyon beta limit is 2.8"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engTr.tryAnswerFollowUp("What is the Troyon normalized current parameter?")?.answer ?? "", /\*\*1\*\*/);
});

test("Wave 286.2: Topkis's Supermodular Theorem & Milgrom-Shannon Ordinal Monotone Comparative Statics + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(
    planner.proveMathGoal("prove Topkis's monotone supermodular comparative statics theorem").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Topkis's theorem holds for submodular objectives with negative cross-partials").verdict,
    "FALSIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Milgrom-Shannon monotone comparative statics theorem").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Milgrom-Shannon theorem shows cardinal supermodularity is preserved under all strictly increasing transformations").verdict,
    "FALSIFIED",
  );
});

test("Wave 286.3: Multi-Turn DynamicTimeWarpingDtw -> verify_dtw_sakoe_chiba_metric_and_path in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `DynamicTimeWarpingDtw` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_dynamic_time_warping_sakoe_chiba_band");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_dtw_sakoe_chiba_metric_and_path()` to DynamicTimeWarpingDtw",
    history: [
      { role: "user", text: "implement DynamicTimeWarpingDtw" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_dtw_sakoe_chiba_time_stretch_invariance_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_dtw_sakoe_chiba_metric_and_path() is True`], { timeout: 4000 });
});

test("Wave 286.4: tcp_rto_min_us, enable_async_append, Kron PSGD, Lawson/Troyon & Audit #46 QP + Knapsack + Kirchhoff", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does Linux `tcp_rto_min_us` eliminate 200ms RTO floors inside datacenter networks?", history: [] })?.route,
    "discourse:systems_linux_tcp_rto_min_us_datacenter_submillisecond_rto",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `scram_iterations` balance PBKDF2 hash hardening against connection-storm CPU burn?", history: [] })?.route,
    "discourse:db_postgres_scram_iterations_pbkdf2_connection_storm_cpu_tradeoff",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `Kron PSGD` learn Kronecker Lie-group preconditioners without eigendecompositions?", history: [] })?.route,
    "discourse:ml_psgd_kron_lie_group_triangular_kronecker_preconditioner",
  );
  const lw = tryGeneralCognition(
    "Compute Lawson ignition ratio for ion density 2, ion temperature 15 keV, confinement time 1.2 s, and ignition threshold 30",
  );
  assert.equal(lw?.route, "general:lawson_ignition_ratio");
  assert.match(lw?.answer ?? "", /\*\*1\.2\*\*/);
  const tr = tryGeneralCognition(
    "Compute Troyon beta limit for Troyon coefficient 2.8, plasma current 15 MA, minor plasma radius 2 m, and toroidal magnetic field 7.5 T",
  );
  assert.equal(tr?.route, "general:troyon_beta_limit");
  assert.match(tr?.answer ?? "", /\*\*2\.8 %\*\*/);

  // Live Audit #46: KKT Quadratic Program, 0-1 Knapsack Exact DP, & Kirchhoff Matrix-Tree Spanning-Tree Count
  const qp = trySymbolicMathAndPuzzles(
    "solve the quadratic program minimize (1/2) x^T Q x + c^T x subject to A x = b for Q = [[2, 0], [0, 4]], c = [-4, -8], A = [[1, 1]], b = [3]",
  );
  assert.equal(qp?.route, "math:quadratic_program");
  assert.match(qp?.answer ?? "", /\[4\/3, 5\/3\]/);
  assert.match(qp?.answer ?? "", /-34\/3/);

  const knap = trySymbolicMathAndPuzzles(
    "solve the 0-1 knapsack problem for capacity W = 10 with weights [2, 3, 4, 5] and values [3, 4, 5, 8]",
  );
  assert.equal(knap?.route, "math:knapsack_01_dp");
  assert.match(knap?.answer ?? "", /\*\*15\*\*/);

  const kirch = trySymbolicMathAndPuzzles(
    "count the number of spanning trees using Kirchhoff's matrix-tree theorem for undirected adjacency matrix [[0, 1, 1, 0], [1, 0, 1, 1], [1, 1, 0, 1], [0, 1, 1, 0]]",
  );
  assert.equal(kirch?.route, "math:kirchhoff_spanning_tree_count");
  assert.match(kirch?.answer ?? "", /\*\*8\*\*/);
});
