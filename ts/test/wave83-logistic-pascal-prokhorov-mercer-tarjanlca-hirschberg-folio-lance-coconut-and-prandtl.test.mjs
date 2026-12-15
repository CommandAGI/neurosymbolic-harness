import test from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";

test("Wave 83.1: Epistemic Logistic Variance + Median QA & Pascal Hydraulic Press Force Multiplication (114 Families!)", async () => {
  const eng1 = new EpistemicComprehensionEngine();
  const r1 = await eng1.ingest(
    "A logistic distribution has location 5 and scale 3. Logistic variance is 9.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.equal(r1.quarantinedClaims.length, 1);
  assert.match(r1.gaps[0].detail, /29\.6088/);

  const fix1 = await eng1.tryResolveClarificationAsync("Logistic variance is 29.6088");
  assert.ok(fix1 && fix1.handled);
  assert.equal(fix1.report.verdict, "UNDERSTOOD");

  const qa1 = eng1.tryAnswerFollowUp("Based on that logistic distribution, what is the logistic median?");
  assert.ok(qa1 && qa1.handled);
  assert.equal(qa1.route, "comprehension:admitted_logistic_median_query");
  assert.match(qa1.answer, /\b5\b/);

  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "Input piston area is 5 cm^2. Input piston force is 100 N. Output ram area is 50 cm^2. Output ram force is 600 N.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  assert.equal(r2.quarantinedClaims.length, 1);
  assert.match(r2.gaps[0].detail, /1000 N/);

  const fix2 = await eng2.tryResolveClarificationAsync("Output ram force is 1000 N");
  assert.ok(fix2 && fix2.handled);
  assert.equal(fix2.report.verdict, "UNDERSTOOD");
});

test("Wave 83.2: ProofPlanner — Prokhorov Weak-Compactness & Mercer Positive-Definite Kernel Expansion (+ Falsifiers)", () => {
  const planner = new SoftHardProofPlanner();
  const p1 = planner.proveMathGoal(
    "prove Prokhorov's theorem that tightness characterizes relative weak compactness of probability measures on a Polish space",
  );
  assert.equal(p1.verdict, "HARD_VERIFIED");
  assert.match(p1.markdownSummary, /Portmanteau/);

  const f1 = planner.proveMathGoal(
    "prove Prokhorov's weak compactness theorem holds without tightness on R",
  );
  assert.equal(f1.verdict, "FALSIFIED");

  const p2 = planner.proveMathGoal(
    "prove Mercer's theorem for uniform eigenfunction expansion of continuous symmetric positive-definite kernels",
  );
  assert.equal(p2.verdict, "HARD_VERIFIED");
  assert.match(p2.markdownSummary, /Dini's Theorem/);

  const f2 = planner.proveMathGoal(
    "prove Mercer's kernel theorem holds without positive semidefinite assumption for indefinite kernels",
  );
  assert.equal(f2.verdict, "FALSIFIED");
});

test("Wave 83.3: Multi-Turn Tarjan Offline LCA -> tree_distance_queries & Hirschberg Linear-Space LCS in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "write Tarjan's offline LCA function `tarjan_offline_lca(n, edges, queries, root=0)` in python using DFS postorder and Union-Find",
    history: [],
  });
  assert.ok(t1 && t1.handled && t1.pythonCodeToVerify);
  assert.equal(t1.route, "discourse:code_tarjan_offline_lca_dsu");
  execFileSync("python3", ["-I", "-c", t1.pythonCodeToVerify], { timeout: 4000 });

  const t2 = tryMultiTurnDiscourse({
    prompt: "now extend it with `tree_distance_queries(n, edges, pairs, root=0)` computing exact tree path lengths via LCA",
    history: [
      { role: "user", text: "write tarjan_offline_lca" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2 && t2.handled && t2.pythonCodeToVerify);
  assert.equal(t2.route, "discourse:code_multiturn_tarjan_lca_tree_distances");
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { timeout: 4000 });

  const t3 = tryMultiTurnDiscourse({
    prompt: "write Hirschberg's linear-space divide-and-conquer `hirschberg_lcs(a, b)` function in python",
    history: [],
  });
  assert.ok(t3 && t3.handled && t3.pythonCodeToVerify);
  assert.equal(t3.route, "discourse:code_hirschberg_linear_space_lcs");
  execFileSync("python3", ["-I", "-c", t3.pythonCodeToVerify], { timeout: 4000 });
});

test("Wave 83.4: Linux struct folio/mTHP, Monkey LSM Per-Level Bloom Allocation, Meta Coconut & Prandtl-Glauert Compressibility", () => {
  const sys = tryMultiTurnDiscourse({
    prompt: "how do Linux struct folio and mTHP eliminate compound_head() tail-page indirection and 4KB LRU overhead?",
    history: [],
  });
  assert.ok(sys && sys.handled);
  assert.equal(sys.route, "discourse:systems_linux_struct_folio_and_mthp");

  const db = tryMultiTurnDiscourse({
    prompt: "how does Monkey optimize LSM-tree Bloom filter bits-per-entry allocation across levels to eliminate the O(L) false-positive lookup penalty?",
    history: [],
  });
  assert.ok(db && db.handled);
  assert.equal(db.route, "discourse:db_monkey_lsm_per_level_bloom_allocation");

  const ml = tryMultiTurnDiscourse({
    prompt: "how does Meta's Coconut (Chain of Continuous Thought) perform implicit breadth-first search in continuous latent space compared to discrete CoT?",
    history: [],
  });
  assert.ok(ml && ml.handled);
  assert.equal(ml.route, "discourse:ml_coconut_chain_of_continuous_thought");

  const pg = tryGeneralCognition(
    "Using the Prandtl-Glauert compressibility rule at Mach 0.6 for incompressible lift coefficient 0.5, calculate the compressible coefficient",
  );
  assert.ok(pg && pg.handled);
  assert.equal(pg.route, "general:prandtl_glauert_subsonic_compressibility");
  assert.match(pg.answer, /0\.8000/);
  assert.match(pg.answer, /0\.6250/);
});
