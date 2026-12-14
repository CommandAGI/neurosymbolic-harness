import assert from "node:assert/strict";
import test from "node:test";
import { execFileSync } from "node:child_process";

import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { trySolveWordProblem } from "../dist/general-cognition.js";

const isKnown = () => true;

test("Wave 67.1: Epistemic Pareto Heavy-Tail Mean + Tail Exceedance QA & Wien Blackbody Displacement Conservation", async () => {
  const eng1 = new EpistemicComprehensionEngine();
  const r1 = await eng1.ingest(
    "A Pareto distribution has shape 3 and minimum 10. Pareto mean is 22.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.ok(r1.gaps.some((g) => g.kind === "quantitative_inconsistency" && /15\b/i.test(g.detail)));
  assert.ok(r1.probes.some((p) => p.kind === "pareto_heavy_tail_mean_reconciliation" && p.passed === false));

  const fix1 = await eng1.tryResolveClarificationAsync("Pareto mean is 15");
  assert.equal(fix1?.handled, true);
  assert.equal(fix1?.report?.verdict, "UNDERSTOOD");

  const qa1 = eng1.tryAnswerFollowUp("Based on that Pareto distribution, what is the tail exceedance probability above 20?");
  assert.equal(qa1?.route, "comprehension:admitted_pareto_tail_exceedance_query");
  assert.match(qa1?.answer || "", /12\.5\\?%/);

  const engWien = new EpistemicComprehensionEngine();
  const rWien = await engWien.ingest(
    "Blackbody temperature is 5000 K. Peak wavelength is 720 nm.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(rWien.verdict, "UNDERSTOOD");
  assert.ok(rWien.gaps.some((g) => g.kind === "quantitative_inconsistency" && /579\.55 nm/i.test(g.detail)));

  const fixWien = await engWien.tryResolveClarificationAsync("Peak wavelength is 579.55 nm");
  assert.equal(fixWien?.handled, true);
  assert.equal(fixWien?.report?.verdict, "UNDERSTOOD");
});

test("Wave 67.2: ProofPlanner — Bolzano-Weierstrass Sequential Compactness & Kantorovich-Rubinstein W1 Duality (+ Falsifiers)", () => {
  const planner = new SoftHardProofPlanner();

  const bwOk = planner.proveMathGoal("Prove the Bolzano-Weierstrass theorem that every bounded sequence in R^d admits a convergent subsequence.");
  assert.equal(bwOk.verdict, "HARD_VERIFIED");
  assert.match(bwOk.markdownSummary, /3\.05×10⁻⁵/);

  const bwBad = planner.proveMathGoal("Prove the Bolzano-Weierstrass theorem holds in infinite-dimensional Hilbert space l^2.");
  assert.equal(bwBad.verdict, "FALSIFIED");
  assert.match(bwBad.markdownSummary, /√2/);

  const krOk = planner.proveMathGoal("Prove the Kantorovich-Rubinstein W1 optimal transport duality theorem.");
  assert.equal(krOk.verdict, "HARD_VERIFIED");
  assert.match(krOk.markdownSummary, /primal = dual = 2\.0/);

  const krBad = planner.proveMathGoal("Prove Kantorovich-Rubinstein W1 duality holds over all continuous functions without the Lipschitz constraint.");
  assert.equal(krBad.verdict, "FALSIFIED");
  assert.match(krBad.markdownSummary, /M → \+∞/);
});

test("Wave 67.3: Multi-Turn VanEmdeBoasTree -> veb_range_collect & Myers Bit-Parallel Edit Distance in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "Write a Python `VanEmdeBoasTree` class supporting `insert`, `delete`, `successor`, and `predecessor` in O(log log U) time.",
    history: [],
  });
  assert.ok(t1 && t1.handled && t1.pythonCodeToVerify);
  assert.equal(t1.route, "discourse:code_van_emde_boas_tree");
  execFileSync("python3", ["-I", "-c", t1.pythonCodeToVerify], { timeout: 4000 });

  const t2 = tryMultiTurnDiscourse({
    prompt: "Now extend that `VanEmdeBoasTree` with `veb_range_collect(tree, lo, hi)` enumerating all keys in `[lo, hi]` using `successor`.",
    history: [
      { role: "user", text: "Write VanEmdeBoasTree" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2 && t2.handled && t2.pythonCodeToVerify);
  assert.equal(t2.route, "discourse:code_multiturn_veb_range_collect");
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { timeout: 4000 });

  const myers = tryMultiTurnDiscourse({
    prompt: "Write a Python function `myers_bitparallel_edit_distance(a, b)` computing exact Levenshtein distance via Myers' bit-parallel algorithm.",
    history: [],
  });
  assert.ok(myers && myers.handled && myers.pythonCodeToVerify);
  assert.equal(myers.route, "discourse:code_myers_bitparallel_edit_distance");
  execFileSync("python3", ["-I", "-c", myers.pythonCodeToVerify], { timeout: 4000 });
});

test("Wave 67.4: virtio & vhost-user, WiscKey/BlobDB LSM Separation, BitNet b1.58 Ternary Training & Froude Jump Solver", () => {
  const virtio = tryMultiTurnDiscourse({
    prompt: "How do virtio virtqueues and vhost-user shared-memory dataplanes avoid QEMU trap-and-emulate VMEXIT overhead?",
    history: [],
  });
  assert.ok(virtio && virtio.handled);
  assert.match(virtio.answer, /VMEXIT[\s\S]*memfd/);

  const wisckey = tryMultiTurnDiscourse({
    prompt: "How does WiscKey / RocksDB BlobDB reduce LSM-tree SSD write amplification via key-value separation?",
    history: [],
  });
  assert.ok(wisckey && wisckey.handled);
  assert.match(wisckey.answer, /1\.5\\text\{–\}3\\times[\s\S]*vLog/);

  const bitnet = tryMultiTurnDiscourse({
    prompt: "How does BitNet b1.58 train native ternary {-1, 0, +1} weights using absmean quantization to eliminate floating-point multipliers?",
    history: [],
  });
  assert.ok(bitnet && bitnet.handled);
  assert.match(bitnet.answer, /absmean[\s\S]*>70\\%/);

  const froude = trySolveWordProblem(
    "Calculate the Froude number and conjugate hydraulic jump sequent depth for open-channel flow with velocity 6 m/s and upstream depth 0.5 m",
  );
  assert.ok(froude && froude.handled);
  assert.match(froude.answer, /Supercritical[\s\S]*1\.6822/);
});
