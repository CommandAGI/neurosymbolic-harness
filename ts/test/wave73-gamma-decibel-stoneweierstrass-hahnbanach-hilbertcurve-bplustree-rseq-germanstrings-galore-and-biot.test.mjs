import assert from "node:assert/strict";
import test from "node:test";
import { execFileSync } from "node:child_process";

import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { trySolveWordProblem } from "../dist/general-cognition.js";

const isKnown = () => true;

test("Wave 73.1: Epistemic Gamma Mean + Variance QA & Decibel Power-Gain Logarithmic Conservation", async () => {
  const eng1 = new EpistemicComprehensionEngine();
  const r1 = await eng1.ingest(
    "A Gamma waiting time has shape 6 and rate 2. Gamma mean is 5.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.ok(r1.gaps.some((g) => g.kind === "quantitative_inconsistency" && /= 3\b/i.test(g.detail)));
  assert.ok(r1.probes.some((p) => p.kind === "gamma_shape_rate_mean_reconciliation" && p.passed === false));

  const fix1 = await eng1.tryResolveClarificationAsync("Gamma mean is 3");
  assert.equal(fix1?.handled, true);
  assert.equal(fix1?.report?.verdict, "UNDERSTOOD");

  const qa1 = eng1.tryAnswerFollowUp("Based on that Gamma distribution, what is the Gamma variance?");
  assert.equal(qa1?.route, "comprehension:admitted_gamma_variance_query");
  assert.match(qa1?.answer || "", /= 1\.5\b/);

  const engDb = new EpistemicComprehensionEngine();
  const rDb = await engDb.ingest(
    "Input signal power is 2 mW. Output amplifier power is 200 mW. Power gain is 30 dB.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(rDb.verdict, "UNDERSTOOD");
  assert.ok(rDb.gaps.some((g) => g.kind === "quantitative_inconsistency" && /20 dB/i.test(g.detail)));

  const fixDb = await engDb.tryResolveClarificationAsync("Power gain is 20 dB");
  assert.equal(fixDb?.handled, true);
  assert.equal(fixDb?.report?.verdict, "UNDERSTOOD");
});

test("Wave 73.2: ProofPlanner — Stone-Weierstrass Theorem & Hahn-Banach Extension Theorem (+ Falsifiers)", () => {
  const planner = new SoftHardProofPlanner();

  const swOk = planner.proveMathGoal("Prove the Stone-Weierstrass uniform approximation theorem for point-separating unital subalgebras.");
  assert.equal(swOk.verdict, "HARD_VERIFIED");
  assert.match(swOk.markdownSummary, /2\/\(n \+ 2\) → 0/);

  const swBad = planner.proveMathGoal("Prove the Stone-Weierstrass theorem holds without point separation for even polynomials p(x^2) on [-1, 1].");
  assert.equal(swBad.verdict, "FALSIFIED");
  assert.match(swBad.markdownSummary, /= 1 > 0/);

  const hbOk = planner.proveMathGoal("Prove the Hahn-Banach norm-preserving linear functional extension theorem.");
  assert.equal(hbOk.verdict, "HARD_VERIFIED");
  assert.match(hbOk.markdownSummary, /Zorn's Lemma/);

  const hbBad = planner.proveMathGoal("Prove the Hahn-Banach extension theorem holds on the non-locally-convex quasi-normed space L^{1/2}([0, 1]).");
  assert.equal(hbBad.verdict, "FALSIFIED");
  assert.match(hbBad.markdownSummary, /\(L\^\{1\/2\}\)\* = \{0\}/);
});

test("Wave 73.3: Multi-Turn HilbertCurve2D -> hilbert_spatial_sort & Leaf-Linked BPlusTree in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "Write Python 2D Hilbert curve functions `hilbert_xy_to_d(n, x, y)` and `hilbert_d_to_xy(n, d)`.",
    history: [],
  });
  assert.ok(t1 && t1.handled && t1.pythonCodeToVerify);
  assert.equal(t1.route, "discourse:code_hilbert_curve_2d_bijection");
  execFileSync("python3", ["-I", "-c", t1.pythonCodeToVerify], { timeout: 4000 });

  const t2 = tryMultiTurnDiscourse({
    prompt: "Now extend it with `hilbert_spatial_sort(n, points)` sorting 2D points along the Hilbert curve.",
    history: [
      { role: "user", text: "Write hilbert_xy_to_d" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2 && t2.handled && t2.pythonCodeToVerify);
  assert.equal(t2.route, "discourse:code_multiturn_hilbert_spatial_sort");
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { timeout: 4000 });

  const bp = tryMultiTurnDiscourse({
    prompt: "Write a Python `BPlusTree` class supporting `insert`, `search`, and leaf-linked `range_scan(lo, hi)`.",
    history: [],
  });
  assert.ok(bp && bp.handled && bp.pythonCodeToVerify);
  assert.equal(bp.route, "discourse:code_bplus_tree_range_scan");
  execFileSync("python3", ["-I", "-c", bp.pythonCodeToVerify], { timeout: 4000 });
});

test("Wave 73.4: Linux rseq Restartable Sequences, Umbra/DuckDB German Strings, GaLore & Biot Lumped Capacitance", () => {
  const rseq = tryMultiTurnDiscourse({
    prompt: "How do Linux restartable sequences (rseq) implement per-CPU lockless tcmalloc freelists without LOCK atomic instructions?",
    history: [],
  });
  assert.ok(rseq && rseq.handled);
  assert.match(rseq.answer, /LOCK CMPXCHG[\s\S]*abort_ip/);

  const gs = tryMultiTurnDiscourse({
    prompt: "How do German Strings in Umbra, DuckDB, and Arrow StringView accelerate analytical sorts and filters via a 4-byte inline prefix?",
    history: [],
  });
  assert.ok(gs && gs.handled);
  assert.match(gs.answer, /12[\s\S]*prefix\[4\]/);

  const gal = tryMultiTurnDiscourse({
    prompt: "How does GaLore (Gradient Low-Rank Projection) achieve full-rank LLM pretraining in LoRA-like optimizer memory?",
    history: [],
  });
  assert.ok(gal && gal.handled);
  assert.match(gal.answer, />65\\%[\s\S]*full rank/);

  const biot = trySolveWordProblem(
    "Calculate the Biot number and lumped-capacitance thermal time constant for characteristic length 5 mm, convection coefficient 100 W/(m^2*K), thermal conductivity 200 W/(m*K), density 2700 kg/m^3, and specific heat 900 J/(kg*K)",
  );
  assert.ok(biot && biot.handled);
  assert.equal(biot.route, "general:biot_number_and_lumped_capacitance_cooling");
  assert.match(biot.answer, /0\.00250[\s\S]*121\.5000\\text\{ s\}/);
});
