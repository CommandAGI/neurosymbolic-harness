import assert from "node:assert/strict";
import test from "node:test";
import { execFileSync } from "node:child_process";

import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { trySolveWordProblem } from "../dist/general-cognition.js";

const isKnown = () => true;

test("Wave 53.1: Epistemic Binomial Trial Expectation/Variance Reconciliation + QA & Rotational Kinetic Energy E=0.5*I*w^2", async () => {
  const eng1 = new EpistemicComprehensionEngine();
  const r1 = await eng1.ingest(
    "The telemetry probe runs 200 independent Bernoulli trials with success probability 25%. Expected success count is 65.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.ok(r1.gaps.some((g) => g.kind === "quantitative_inconsistency" && /\b50\b/.test(g.detail)));
  assert.ok(r1.probes.some((p) => p.kind === "binomial_trial_moment_reconciliation" && p.passed === false));

  const fix1 = await eng1.tryResolveClarificationAsync("Expected success count is 50");
  assert.equal(fix1?.handled, true);
  assert.equal(fix1?.report?.verdict, "UNDERSTOOD");

  const qa1 = eng1.tryAnswerFollowUp("Based on that Bernoulli trial model, what are the expected success count and variance?");
  assert.equal(qa1?.route, "comprehension:admitted_binomial_moments_query");
  assert.match(qa1?.answer || "", /Expected count = 50, Variance = 37\.5/);

  // Rotational Kinetic Energy: I = 4 kg*m^2, omega = 50 rad/s => E = 0.5 * 4 * 2500 = 5000 J = 5 kJ != 8 kJ!
  const engRot = new EpistemicComprehensionEngine();
  const rRot = await engRot.ingest(
    "Flywheel moment of inertia is 4 kg*m^2. Rotor angular velocity is 50 rad/s. Rotational kinetic energy is 8 kJ.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(rRot.verdict, "UNDERSTOOD");
  assert.ok(rRot.gaps.some((g) => g.kind === "quantitative_inconsistency" && /5 kJ/i.test(g.detail)));

  const fixRot = await engRot.tryResolveClarificationAsync("Rotational kinetic energy is 5 kJ");
  assert.equal(fixRot?.handled, true);
  assert.equal(fixRot?.report?.verdict, "UNDERSTOOD");
});

test("Wave 53.2: ProofPlanner — Von Neumann's Minimax Theorem & Perron-Frobenius Theorem (+ Falsifiers)", () => {
  const planner = new SoftHardProofPlanner();

  const mmOk = planner.proveMathGoal("Prove Von Neumann's minimax theorem for two-player zero-sum matrix games over mixed strategies.");
  assert.equal(mmOk.verdict, "HARD_VERIFIED");
  assert.match(mmOk.markdownSummary, /Strong LP Duality[\s\S]*Matching Pennies/i);

  const mmBad = planner.proveMathGoal("Prove Von Neumann's minimax theorem holds over deterministic pure strategies for every matrix game.");
  assert.equal(mmBad.verdict, "FALSIFIED");
  assert.match(mmBad.markdownSummary, /duality gap = 2/);

  const pfOk = planner.proveMathGoal("Prove the Perron-Frobenius theorem for strictly positive square matrices.");
  assert.equal(pfOk.verdict, "HARD_VERIFIED");
  assert.match(pfOk.markdownSummary, /Collatz–Wielandt[\s\S]*ρ\(A\) = 3/);

  const pfBad = planner.proveMathGoal(
    "Prove the Perron-Frobenius theorem implies every non-negative matrix has a strictly unique eigenvalue of modulus equal to its spectral radius.",
  );
  assert.equal(pfBad.verdict, "FALSIFIED");
  assert.match(pfBad.markdownSummary, /P = \[\[0, 1\], \[1, 0\]\]/);
});

test("Wave 53.3: Multi-Turn CentroidDecomposition -> Dynamic Nearest Marked Node & Stoer-Wagner Global Min-Cut executed in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "Write a Python class `CentroidDecomposition` constructing the centroid tree of an n-node tree in O(n log n) time.",
    history: [],
  });
  assert.ok(t1 && t1.handled && t1.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", t1.pythonCodeToVerify], { timeout: 4000 });

  const t2 = tryMultiTurnDiscourse({
    prompt: "Now extend `CentroidDecomposition` with `mark_node(u)` and `query_nearest_marked(u)` returning the shortest tree distance to any marked vertex.",
    history: [
      { role: "user", text: "Write CentroidDecomposition" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2 && t2.handled && t2.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { timeout: 4000 });

  const sw = tryMultiTurnDiscourse({
    prompt: "Write a Python function `stoer_wagner_min_cut(n, edges)` computing the global minimum cut of an undirected weighted graph.",
    history: [],
  });
  assert.ok(sw && sw.handled && sw.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", sw.pythonCodeToVerify], { timeout: 4000 });
});

test("Wave 53.4: NVMe Multi-Queue vs AHCI, HNSW vs IVF-PQ, SimPO/ORPO vs DPO & Pipe-Flow Reynolds Number Solver", () => {
  const nvme = tryMultiTurnDiscourse({
    prompt: "Compare PCIe NVMe 64K multi-queue submission/completion rings and Linux blk-mq against legacy AHCI SATA 32-slot NCQ.",
    history: [],
  });
  assert.ok(nvme && nvme.handled);
  assert.match(nvme.answer, /64K queue pairs[\s\S]*doorbell/i);

  const hnsw = tryMultiTurnDiscourse({
    prompt: "Compare HNSW proximity-graph vector indexing against IVF-PQ product quantization in RAM footprint, Recall@10, and build cost.",
    history: [],
  });
  assert.ok(hnsw && hnsw.handled);
  assert.match(hnsw.answer, /efSearch[\s\S]*Voronoi[\s\S]*Asymmetric Distance/i);

  const simpo = tryMultiTurnDiscourse({
    prompt: "How do reference-free SimPO and ORPO improve on DPO in GPU memory footprint and length normalization?",
    history: [],
  });
  assert.ok(simpo && simpo.handled);
  assert.match(simpo.answer, /average per-token log-probability[\s\S]*ORPO/i);

  const rey = trySolveWordProblem(
    "Calculate the Reynolds number, flow regime, and Darcy friction factor for water with density 1000 kg/m^3 flowing at velocity 2 m/s through a pipe of inner diameter 50 mm with dynamic viscosity 1 mPa*s.",
  );
  assert.ok(rey && rey.handled);
  assert.match(rey.answer, /100,000[\s\S]*Turbulent Flow[\s\S]*0\.01779/i);
});
