import test from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";

test("Wave 85.1: Epistemic Symmetric Dirichlet Marginal Variance + Mean QA & Balanced Wheatstone Bridge Conservation (118 Families!)", async () => {
  const eng1 = new EpistemicComprehensionEngine();
  const r1 = await eng1.ingest(
    "A symmetric Dirichlet distribution has concentration 2 across 4 categories. Dirichlet marginal variance is 0.15.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.equal(r1.quarantinedClaims.length, 1);
  assert.match(r1.gaps[0].detail, /0\.0208/);

  const fix1 = await eng1.tryResolveClarificationAsync("Dirichlet marginal variance is 0.0208");
  assert.ok(fix1 && fix1.handled);
  assert.equal(fix1.report.verdict, "UNDERSTOOD");

  const qa1 = eng1.tryAnswerFollowUp("Based on that symmetric Dirichlet distribution, what is the Dirichlet marginal mean?");
  assert.ok(qa1 && qa1.handled);
  assert.equal(qa1.route, "comprehension:admitted_dirichlet_marginal_mean_query");
  assert.match(qa1.answer, /0\.25/);

  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "Bridge resistor R1 is 100 ohms. Bridge resistor R2 is 250 ohms. Bridge resistor R3 is 120 ohms. Unknown resistor Rx is 200 ohms.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  assert.equal(r2.quarantinedClaims.length, 1);
  assert.match(r2.gaps[0].detail, /300 ohms/);

  const fix2 = await eng2.tryResolveClarificationAsync("Unknown resistor Rx is 300 ohms");
  assert.ok(fix2 && fix2.handled);
  assert.equal(fix2.report.verdict, "UNDERSTOOD");
});

test("Wave 85.2: ProofPlanner — Schauder Infinite-Dimensional Fixed-Point & Radon-Nikodym Derivative (+ Falsifiers)", () => {
  const planner = new SoftHardProofPlanner();
  const p1 = planner.proveMathGoal(
    "prove Schauder's fixed-point theorem for continuous self-maps of compact convex subsets of normed spaces",
  );
  assert.equal(p1.verdict, "HARD_VERIFIED");
  assert.match(p1.markdownSummary, /Brouwer/);

  const f1 = planner.proveMathGoal(
    "prove Schauder's fixed-point theorem holds without compactness on the closed unit ball of l^2",
  );
  assert.equal(f1.verdict, "FALSIFIED");

  const p2 = planner.proveMathGoal(
    "prove the Radon-Nikodym theorem via von Neumann's L^2(mu + nu) Hilbert space Riesz representation trick",
  );
  assert.equal(p2.verdict, "HARD_VERIFIED");
  assert.match(p2.markdownSummary, /Riesz/);

  const f2 = planner.proveMathGoal(
    "prove the Radon-Nikodym theorem holds without absolute continuity for the Dirac delta measure against Lebesgue measure",
  );
  assert.equal(f2.verdict, "FALSIFIED");
});

test("Wave 85.3: Multi-Turn Knuth DancingLinks (DLX) -> dlx_count_exact_covers & Chaitin-Briggs Register Allocator in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "write Donald Knuth's `DancingLinks` (DLX Algorithm X) class in python with `solve_all()` for exact cover",
    history: [],
  });
  assert.ok(t1 && t1.handled && t1.pythonCodeToVerify);
  assert.equal(t1.route, "discourse:code_knuth_dancing_links_dlx");
  execFileSync("python3", ["-I", "-c", t1.pythonCodeToVerify], { timeout: 4000 });

  const t2 = tryMultiTurnDiscourse({
    prompt: "now extend it with `dlx_count_exact_covers(num_cols, rows)` returning the number of exact-cover solutions",
    history: [
      { role: "user", text: "write DancingLinks" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2 && t2.handled && t2.pythonCodeToVerify);
  assert.equal(t2.route, "discourse:code_multiturn_dlx_count_exact_covers");
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { timeout: 4000 });

  const t3 = tryMultiTurnDiscourse({
    prompt: "write a Chaitin-Briggs graph-coloring register allocator `chaitin_briggs_allocate(k, vars_list, interference_edges)` in python with optimistic spilling",
    history: [],
  });
  assert.ok(t3 && t3.handled && t3.pythonCodeToVerify);
  assert.equal(t3.route, "discourse:code_chaitin_briggs_register_allocator");
  execFileSync("python3", ["-I", "-c", t3.pythonCodeToVerify], { timeout: 4000 });
});

test("Wave 85.4: Linux pidfd Process Handles, ScyllaDB Seastar Shard-Per-Core, Diff Transformer & Sabine RT60", () => {
  const sys = tryMultiTurnDiscourse({
    prompt: "how do Linux pidfd (`CLONE_PIDFD`, `pidfd_open`, `pidfd_send_signal`) process handles eliminate PID recycling signal races?",
    history: [],
  });
  assert.ok(sys && sys.handled);
  assert.equal(sys.route, "discourse:systems_linux_pidfd_race_free_process_handles");

  const db = tryMultiTurnDiscourse({
    prompt: "how does ScyllaDB's Seastar shard-per-core shared-nothing reactor architecture eliminate cross-core lock contention?",
    history: [],
  });
  assert.ok(db && db.handled);
  assert.equal(db.route, "discourse:db_scylladb_seastar_shard_per_core_shared_nothing");

  const ml = tryMultiTurnDiscourse({
    prompt: "how does Microsoft's Diff Transformer (Differential Attention) cancel common-mode attention noise via dual-softmax subtraction?",
    history: [],
  });
  assert.ok(ml && ml.handled);
  assert.equal(ml.route, "discourse:ml_diff_transformer_differential_attention");

  const sab = tryGeneralCognition(
    "Using Sabine's reverberation formula for room volume 500 m^3 and absorption 100 sabins, calculate RT60",
  );
  assert.ok(sab && sab.handled);
  assert.equal(sab.route, "general:sabine_reverberation_time_rt60");
  assert.match(sab.answer, /0\.8050/);
});
