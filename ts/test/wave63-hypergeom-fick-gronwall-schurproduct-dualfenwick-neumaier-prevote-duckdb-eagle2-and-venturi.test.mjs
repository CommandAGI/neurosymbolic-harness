import assert from "node:assert/strict";
import test from "node:test";
import { execFileSync } from "node:child_process";

import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { trySolveWordProblem } from "../dist/general-cognition.js";

const isKnown = () => true;

test("Wave 63.1: Epistemic Hypergeometric FPC Variance + FPC QA & Fick's First Law Molar Diffusion", async () => {
  const eng1 = new EpistemicComprehensionEngine();
  // N = 25, M = 5 (p = 0.2), n = 10 => FPC = (25 - 10) / 24 = 0.625 => Var = 10 * 0.2 * 0.8 * 0.625 = 1 != 1.6 (binomial w/o FPC)!
  const r1 = await eng1.ingest(
    "A sample of 10 wafers is drawn without replacement from a lot of 25 containing 5 defective. Variance of defective wafers is 1.6.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.ok(r1.gaps.some((g) => g.kind === "quantitative_inconsistency" && /expected 1\b/i.test(g.detail)));
  assert.ok(r1.probes.some((p) => p.kind === "hypergeometric_fpc_moment_reconciliation" && p.passed === false));

  const fix1 = await eng1.tryResolveClarificationAsync("Variance of defective wafers is 1");
  assert.equal(fix1?.handled, true);
  assert.equal(fix1?.report?.verdict, "UNDERSTOOD");

  const qa1 = eng1.tryAnswerFollowUp("Based on that hypergeometric audit spec, what is the finite-population correction factor?");
  assert.equal(qa1?.route, "comprehension:admitted_hypergeometric_fpc_query");
  assert.match(qa1?.answer || "", /FPC = 0\.625\b/);

  // Fick's First Law: D = 2 cm^2/s (2e-4 m^2/s), A = 50 cm^2 (5e-3 m^2), dC = 0.4 mol/L (400 mol/m^3), L = 2 mm (2e-3 m)
  // => n_dot = (2e-4 * 5e-3 * 400) / 2e-3 = 0.2 mol/s = 200 mmol/s? Wait: 2e-4 * 5e-3 = 1e-6; * 400 = 4e-4; / 2e-3 = 0.2 mol/s = 200 mmol/s!
  const engFick = new EpistemicComprehensionEngine();
  const rFick = await engFick.ingest(
    "Membrane diffusivity is 2 cm^2/s. Membrane area is 50 cm^2. Concentration gradient drop is 0.4 mol/L. Membrane thickness is 2 mm. Molar diffusion rate is 500 mmol/s.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(rFick.verdict, "UNDERSTOOD");
  assert.ok(rFick.gaps.some((g) => g.kind === "quantitative_inconsistency" && /200 mmol\/s/i.test(g.detail)));

  const fixFick = await engFick.tryResolveClarificationAsync("Molar diffusion rate is 200 mmol/s");
  assert.equal(fixFick?.handled, true);
  assert.equal(fixFick?.report?.verdict, "UNDERSTOOD");
});

test("Wave 63.2: ProofPlanner — Discrete Gronwall Inequality & Schur's Product Theorem (+ Falsifiers)", () => {
  const planner = new SoftHardProofPlanner();

  const gronOk = planner.proveMathGoal("Prove Discrete Gronwall's inequality u_n <= alpha * prod (1 + beta_k) <= alpha * exp(sum beta_k).");
  assert.equal(gronOk.verdict, "HARD_VERIFIED");
  assert.match(gronOk.markdownSummary, /4\.68[\s\S]*5\.4366/);

  const gronBad = planner.proveMathGoal("Prove Gronwall's inequality bounds superlinear ODEs u' = u^2 globally on [0, infinity).");
  assert.equal(gronBad.verdict, "FALSIFIED");
  assert.match(gronBad.markdownSummary, /1 \/ \(1 − t\)/);

  const schurPOk = planner.proveMathGoal("Prove Schur's product theorem that the Hadamard product of two positive semidefinite matrices is positive semidefinite.");
  assert.equal(schurPOk.verdict, "HARD_VERIFIED");
  assert.match(schurPOk.markdownSummary, /det = 32 > 0/);

  const schurPBad = planner.proveMathGoal("Prove Schur's product theorem implies the standard matrix product A B of any two positive semidefinite matrices is also positive semidefinite.");
  assert.equal(schurPBad.verdict, "FALSIFIED");
  assert.match(schurPBad.markdownSummary, /\[\[2, 4\], \[1, 4\]\]/);
});

test("Wave 63.3: Multi-Turn DualFenwickRangeSum -> O(log n) Binary Lifting & Neumaier Compensated Sum in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "Write a Python class `DualFenwickRangeSum` supporting O(log n) `range_add` and `range_sum` using a dual Fenwick tree.",
    history: [],
  });
  assert.ok(t1 && t1.handled && t1.pythonCodeToVerify);
  assert.equal(t1.route, "discourse:code_dual_fenwick_range_add_range_sum");
  execFileSync("python3", ["-I", "-c", t1.pythonCodeToVerify], { timeout: 4000 });

  const t2 = tryMultiTurnDiscourse({
    prompt: "Now extend `DualFenwickRangeSum` with `lower_bound_prefix_dual_fenwick(dfw, target)` using single-pass binary lifting.",
    history: [
      { role: "user", text: "Write DualFenwickRangeSum" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2 && t2.handled && t2.pythonCodeToVerify);
  assert.equal(t2.route, "discourse:code_dual_fenwick_binary_lifting_followup");
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { timeout: 4000 });

  const neu = tryMultiTurnDiscourse({
    prompt: "Write a Python function `neumaier_compensated_sum(values)` implementing Neumaier's improvement over Kahan floating-point summation.",
    history: [],
  });
  assert.ok(neu && neu.handled && neu.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", neu.pythonCodeToVerify], { timeout: 4000 });
});

test("Wave 63.4: Raft Pre-Vote & CheckQuorum, DuckDB Vectorized Morsels, EAGLE-2/Medusa Draft Trees & Venturi Meter Solver", () => {
  const pv = tryMultiTurnDiscourse({
    prompt: "How do Raft Pre-Vote and CheckQuorum prevent a partitioned stale follower from disrupting a healthy leader via term inflation?",
    history: [],
  });
  assert.ok(pv && pv.handled);
  assert.match(pv.answer, /Pre-Vote[\s\S]*CheckQuorum/i);

  const duck = tryMultiTurnDiscourse({
    prompt: "How does DuckDB combine 2,048-tuple vectorized DataChunks, morsel-driven parallelism, out-of-core spilling, and zone maps to outperform SQLite and Pandas?",
    history: [],
  });
  assert.ok(duck && duck.handled);
  assert.match(duck.answer, /2,048[\s\S]*Morsel[\s\S]*Zone Maps/i);

  const eagle = tryMultiTurnDiscourse({
    prompt: "Compare EAGLE-2 dynamic draft trees and Medusa parallel heads for feature-level speculative decoding.",
    history: [],
  });
  assert.ok(eagle && eagle.handled);
  assert.match(eagle.answer, /Medusa[\s\S]*EAGLE-2/i);

  const vent = trySolveWordProblem(
    "A Venturi meter with inlet area 100 cm^2, throat area 25 cm^2, and discharge coefficient 0.98 measures a pressure drop of 30 kPa in water of fluid density 1000 kg/m^3. Calculate the volumetric flow rate.",
  );
  assert.ok(vent && vent.handled);
  assert.match(vent.answer, /19\.600/);
});
