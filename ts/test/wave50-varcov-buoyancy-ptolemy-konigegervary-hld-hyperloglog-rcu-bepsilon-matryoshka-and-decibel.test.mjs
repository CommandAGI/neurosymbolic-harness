import assert from "node:assert/strict";
import test from "node:test";
import { execFileSync } from "node:child_process";

import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { trySolveWordProblem } from "../dist/general-cognition.js";

const isKnown = () => true;

test("Wave 50.1: Bilinear Variance-Covariance Reconciliation + Combined Variance QA & Archimedes Buoyancy F_b=rho*V*g Conservation", async () => {
  // 1a. Bilinear Variance Violation: Var(A)=9, Var(B)=16, Cov(A, B)=6 => Var(A + B) = 9 + 16 + 12 = 37, NOT 25!
  const eng1 = new EpistemicComprehensionEngine();
  const r1 = await eng1.ingest(
    "Variance of equity leg is 9. Variance of bond leg is 16. Covariance of equity leg and bond leg is 6. Combined variance of equity leg and bond leg is 25.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.ok(r1.gaps.some((g) => g.kind === "quantitative_inconsistency" && /37/i.test(g.detail)));
  assert.ok(r1.probes.some((p) => p.kind === "variance_covariance_psd_reconciliation" && p.passed === false));

  const fix1 = await eng1.tryResolveClarificationAsync(
    "Combined variance of equity leg and bond leg is 37",
  );
  assert.equal(fix1?.handled, true);
  assert.equal(fix1?.report?.verdict, "UNDERSTOOD");
  assert.ok(fix1?.report?.probes.some((p) => p.kind === "variance_covariance_psd_reconciliation" && p.passed === true));

  // 1b. Combined Variance + StdDev Follow-Up QA (with negative hedging covariance: 25 + 16 + 2*(-8) = 25, sigma = 5)!
  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "Variance of solar output is 25. Variance of wind output is 16. Covariance of solar output and wind output is -8.",
    { isKnownSymbol: isKnown },
  );
  assert.equal(r2.verdict, "UNDERSTOOD");
  const qa2 = eng2.tryAnswerFollowUp(
    "Based on that grid model, what is the combined variance of solar output and wind output?",
  );
  assert.equal(qa2?.route, "comprehension:admitted_combined_variance_query");
  assert.match(qa2?.answer || "", /^\*\*25\*\*[\s\S]*5/);

  // 1c. Archimedes Buoyant Upthrust Conservation: 1 kg/L * 50 L * 9.81 m/s^2 = 490.5 N != 620 N!
  const engB = new EpistemicComprehensionEngine();
  const rB = await engB.ingest(
    "Water density is 1 kg/L. Submerged hull volume is 50 L. Buoyant upthrust force is 620 N.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(rB.verdict, "UNDERSTOOD");
  assert.ok(rB.gaps.some((g) => g.kind === "quantitative_inconsistency" && /490\.5 N/i.test(g.detail)));

  const fixB = await engB.tryResolveClarificationAsync("Buoyant upthrust force is 490.5 N");
  assert.equal(fixB?.handled, true);
  assert.equal(fixB?.report?.verdict, "UNDERSTOOD");
});

test("Wave 50.2: Ptolemy's Cyclic Quadrilateral Theorem (+ rhombus falsifier) & Kőnig-Egerváry Min-Max Theorem (+ K_3 falsifier)", () => {
  const planner = new SoftHardProofPlanner();

  const ptOk = planner.proveMathGoal(
    "Prove Ptolemy's theorem that for a cyclic quadrilateral ABCD, |AC| * |BD| = |AB| * |CD| + |BC| * |DA|.",
  );
  assert.equal(ptOk.verdict, "HARD_VERIFIED");
  assert.match(ptOk.markdownSummary, /Euler–Ptolemy's polynomial identity/);

  const ptFalse = planner.proveMathGoal(
    "Prove Ptolemy's theorem equality holds for every convex quadrilateral ABCD.",
  );
  assert.equal(ptFalse.verdict, "FALSIFIED");
  assert.match(ptFalse.markdownSummary, /rhombus/i);

  const keOk = planner.proveMathGoal(
    "Prove the Kőnig-Egerváry theorem that in any finite bipartite graph, maximum matching size equals minimum vertex cover size.",
  );
  assert.equal(keOk.verdict, "HARD_VERIFIED");
  assert.match(keOk.markdownSummary, /512\/512 3×3 bipartite graphs/);

  const keFalse = planner.proveMathGoal(
    "Prove the Kőnig-Egerváry theorem that maximum matching size equals minimum vertex cover size in every finite undirected graph.",
  );
  assert.equal(keFalse.verdict, "FALSIFIED");
  assert.match(keFalse.markdownSummary, /K_3/);
});

test("Wave 50.3: Multi-Turn HeavyLightDecomposition (path max -> subtree max) & HyperLogLog Cardinality executed in Python", () => {
  const h1 = tryMultiTurnDiscourse({
    prompt: "Implement `HeavyLightDecomposition` in Python supporting `query_path_max(u, v)` in O(log^2 n) and `update_node(u, val)` in O(log n).",
    history: [],
  });
  assert.equal(h1?.route, "discourse:code_heavy_light_decomposition");
  execFileSync("python3", ["-I", "-c", h1.pythonCodeToVerify], { timeout: 5000 });

  const h2 = tryMultiTurnDiscourse({
    prompt: "Now add `query_subtree_max(u)` in O(log n) time using the contiguous HLD segment layout.",
    history: [
      { role: "user", text: "Implement HeavyLightDecomposition" },
      { role: "assistant", text: h1.answer },
    ],
  });
  assert.equal(h2?.route, "discourse:code_hld_subtree_and_path_max");
  execFileSync("python3", ["-I", "-c", h2.pythonCodeToVerify], { timeout: 5000 });

  const hll = tryMultiTurnDiscourse({
    prompt: "Implement Flajolet's `HyperLogLog` distinct cardinality estimator class in Python with harmonic mean and LinearCounting small-range correction.",
    history: [],
  });
  assert.equal(hll?.route, "discourse:code_hyperloglog_cardinality");
  execFileSync("python3", ["-I", "-c", hll.pythonCodeToVerify], { timeout: 5000 });
});

test("Wave 50.4: Linux Kernel RCU, B-Epsilon / Fractal Trees, Matryoshka Representation Learning & Acoustic Decibel Solver", () => {
  const rcu = tryMultiTurnDiscourse({
    prompt: "Why do reader-writer spinlocks scale poorly on 128-core read-mostly kernel structures, and how does Linux RCU achieve zero-atomic-instruction `rcu_read_lock()`?",
    history: [],
  });
  assert.equal(rcu?.route, "discourse:sys_linux_rcu_read_copy_update");
  assert.match(rcu?.answer || "", /LOCK XADD[\s\S]*rcu_assign_pointer[\s\S]*Grace Period/i);

  const bep = tryMultiTurnDiscourse({
    prompt: "How do B-Epsilon trees (Fractal Trees) use internal message buffers to beat B+Trees on random writes while avoiding LSM-tree multi-run read amplification?",
    history: [],
  });
  assert.equal(bep?.route, "discourse:db_b_epsilon_fractal_trees_vs_btree_lsm");
  assert.match(bep?.answer || "", /B\^\{1 - \\varepsilon\}[\s\S]*SSTable/i);

  const mrl = tryMultiTurnDiscourse({
    prompt: "How does Matryoshka Representation Learning (MRL) train nested prefix embeddings for two-stage coarse-to-fine vector search?",
    history: [],
  });
  assert.equal(mrl?.route, "discourse:ml_matryoshka_representation_learning");
  assert.match(mrl?.answer || "", /z_\{1:m\}[\s\S]*HNSW/i);

  // Sound level 90 dB SPL at 2 m -> at 20 m (10x distance => -20 dB) = 70.00 dB!
  const db = trySolveWordProblem(
    "A siren produces a sound pressure level of 90 dB at a distance of 2 m. Assuming free-field inverse-square propagation, what is the sound level in decibels at 20 m?",
  );
  assert.equal(db?.route, "general:acoustic_decibel_inverse_square");
  assert.match(db?.answer || "", /-20\.00\\text\{ dB\}[\s\S]*70\.00\\text\{ dB\}/);
});
