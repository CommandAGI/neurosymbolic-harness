import assert from "node:assert/strict";
import test from "node:test";
import { execFileSync } from "node:child_process";

import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { trySolveWordProblem } from "../dist/general-cognition.js";

const isKnown = () => true;

test("Wave 69.1: Epistemic Beta Posterior Mean + Variance QA & LC Tank Resonant Frequency Conservation", async () => {
  const eng1 = new EpistemicComprehensionEngine();
  const r1 = await eng1.ingest(
    "A Beta posterior has alpha 2 and beta 3. Posterior mean is 65%.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.ok(r1.gaps.some((g) => g.kind === "quantitative_inconsistency" && /40%/i.test(g.detail)));
  assert.ok(r1.probes.some((p) => p.kind === "beta_distribution_mean_reconciliation" && p.passed === false));

  const fix1 = await eng1.tryResolveClarificationAsync("Posterior mean is 40%");
  assert.equal(fix1?.handled, true);
  assert.equal(fix1?.report?.verdict, "UNDERSTOOD");

  const qa1 = eng1.tryAnswerFollowUp("Based on that Beta posterior, what is the posterior variance?");
  assert.equal(qa1?.route, "comprehension:admitted_beta_variance_query");
  assert.match(qa1?.answer || "", /= 0\.04\b/);

  const engLc = new EpistemicComprehensionEngine();
  const rLc = await engLc.ingest(
    "Tank inductance is 100 uH. Tank capacitance is 100 nF. Resonant frequency is 80 kHz.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(rLc.verdict, "UNDERSTOOD");
  assert.ok(rLc.gaps.some((g) => g.kind === "quantitative_inconsistency" && /50\.3292 kHz/i.test(g.detail)));

  const fixLc = await engLc.tryResolveClarificationAsync("Resonant frequency is 50.3292 kHz");
  assert.equal(fixLc?.handled, true);
  assert.equal(fixLc?.report?.verdict, "UNDERSTOOD");
});

test("Wave 69.2: ProofPlanner — Riesz Representation Theorem on Hilbert Spaces & Caratheodory Convex Hull Theorem (+ Falsifiers)", () => {
  const planner = new SoftHardProofPlanner();

  const rzOk = planner.proveMathGoal("Prove the Riesz representation theorem for continuous linear functionals on Hilbert spaces.");
  assert.equal(rzOk.verdict, "HARD_VERIFIED");
  assert.match(rzOk.markdownSummary, /‖y_φ‖₂ = 13/);

  const rzBad = planner.proveMathGoal("Prove the Riesz representation theorem holds on incomplete pre-Hilbert spaces.");
  assert.equal(rzBad.verdict, "FALSIFIED");
  assert.match(rzBad.markdownSummary, /1_\{\[0,1\]\} ∉ C/);

  const carOk = planner.proveMathGoal("Prove Caratheodory's convex hull theorem in R^d.");
  assert.equal(carOk.verdict, "HARD_VERIFIED");
  assert.match(carOk.markdownSummary, /m ≤ d \+ 1/);

  const carBad = planner.proveMathGoal("Prove Caratheodory's theorem guarantees at most d points (2 vertices of a triangle in R^2).");
  assert.equal(carBad.verdict, "FALSIFIED");
  assert.match(carBad.markdownSummary, /\(1\/3, 1\/3\)/);
});

test("Wave 69.3: Multi-Turn KDTree2D -> range_box_kdtree & Stoer-Wagner Global Min-Cut in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "Write a Python `KDTree2D` class supporting 2D spatial nearest-neighbor queries.",
    history: [],
  });
  assert.ok(t1 && t1.handled && t1.pythonCodeToVerify);
  assert.equal(t1.route, "discourse:code_kdtree2d_nearest_neighbor");
  execFileSync("python3", ["-I", "-c", t1.pythonCodeToVerify], { timeout: 4000 });

  const t2 = tryMultiTurnDiscourse({
    prompt: "Now extend that `KDTree2D` with `range_box_kdtree(tree, x_lo, x_hi, y_lo, y_hi)` for rectangular range queries.",
    history: [
      { role: "user", text: "Write KDTree2D" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2 && t2.handled && t2.pythonCodeToVerify);
  assert.equal(t2.route, "discourse:code_multiturn_kdtree2d_box_range");
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { timeout: 4000 });

  const bk = tryMultiTurnDiscourse({
    prompt: "Write a Python function `bron_kerbosch_maximal_cliques(n, edges)` enumerating all maximal cliques using Bron-Kerbosch with Tomita pivoting.",
    history: [],
  });
  assert.ok(bk && bk.handled && bk.pythonCodeToVerify);
  assert.equal(bk.route, "discourse:code_bron_kerbosch_pivoted_cliques");
  execFileSync("python3", ["-I", "-c", bk.pythonCodeToVerify], { timeout: 4000 });
});

test("Wave 69.4: DiskANN/Vamana SSD Search, Linux eBPF RINGBUF vs PERF_EVENT_ARRAY, Liger/Cut Cross-Entropy & Stokes Settling", () => {
  const disk = tryMultiTurnDiscourse({
    prompt: "How does DiskANN use the Vamana graph and hybrid DRAM PQ + 4 KiB NVMe SSD sector layout to search a billion vectors?",
    history: [],
  });
  assert.ok(disk && disk.handled);
  assert.match(disk.answer, /Vamana[\s\S]*io_uring/);

  const rb = tryMultiTurnDiscourse({
    prompt: "Why did Linux eBPF introduce BPF_MAP_TYPE_RINGBUF over per-CPU BPF_MAP_TYPE_PERF_EVENT_ARRAY?",
    history: [],
  });
  assert.ok(rb && rb.handled);
  assert.match(rb.answer, /MPSC[\s\S]*BPF_RB_NO_WAKEUP/);

  const liger = tryMultiTurnDiscourse({
    prompt: "How do Liger-Kernel and Cut Cross-Entropy eliminate multi-gigabyte FP32 logit tensor materialization in 256k-vocab LLMs?",
    history: [],
  });
  assert.ok(liger && liger.handled);
  assert.match(liger.answer, /41\.9\\text\{ GB\}[\s\S]*logsumexp/);

  const stokes = trySolveWordProblem(
    "Using Stokes' law, find the terminal settling velocity of a sphere with particle radius 25 um, particle density 2500 kg/m^3, fluid density 1000 kg/m^3, and dynamic viscosity 1 mPa*s",
  );
  assert.ok(stokes && stokes.handled);
  assert.match(stokes.answer, /2\.0431\\text\{ mm\/s\}[\s\S]*Valid Stokes Laminar Regime/);
});
