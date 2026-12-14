import assert from "node:assert/strict";
import test from "node:test";
import { execFileSync } from "node:child_process";

import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { trySolveWordProblem } from "../dist/general-cognition.js";

const isKnown = () => true;

test("Wave 74.1: Epistemic Hash Pairwise Collisions + Key-Pairs QA & Uniform Rotation Angular-Velocity Period Conservation", async () => {
  const eng1 = new EpistemicComprehensionEngine();
  const r1 = await eng1.ingest(
    "A hash table distributes 20 keys uniformly across 100 buckets. Expected pairwise collisions is 5.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.ok(r1.gaps.some((g) => g.kind === "quantitative_inconsistency" && /1\.9\b/i.test(g.detail)));
  assert.ok(r1.probes.some((p) => p.kind === "hash_pairwise_collision_reconciliation" && p.passed === false));

  const fix1 = await eng1.tryResolveClarificationAsync("Expected pairwise collisions is 1.9");
  assert.equal(fix1?.handled, true);
  assert.equal(fix1?.report?.verdict, "UNDERSTOOD");

  const qa1 = eng1.tryAnswerFollowUp("Across that hash table, how many total distinct key pairs exist?");
  assert.equal(qa1?.route, "comprehension:admitted_hash_key_pairs_query");
  assert.match(qa1?.answer || "", /190\$? distinct key pairs/);

  const engRot = new EpistemicComprehensionEngine();
  const rRot = await engRot.ingest(
    "Rotor angular velocity is 120 rpm. Rotation period is 2 s.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(rRot.verdict, "UNDERSTOOD");
  assert.ok(rRot.gaps.some((g) => g.kind === "quantitative_inconsistency" && /0\.5 s/i.test(g.detail)));

  const fixRot = await engRot.tryResolveClarificationAsync("Rotation period is 0.5 s");
  assert.equal(fixRot?.handled, true);
  assert.equal(fixRot?.report?.verdict, "UNDERSTOOD");
});

test("Wave 74.2: ProofPlanner — Banach Open Mapping / Bounded Inverse & Radon's Convex Partition Theorem (+ Falsifiers)", () => {
  const planner = new SoftHardProofPlanner();

  const omOk = planner.proveMathGoal("Prove the Banach Open Mapping and Bounded Inverse Theorem between complete Banach spaces.");
  assert.equal(omOk.verdict, "HARD_VERIFIED");
  assert.match(omOk.markdownSummary, /2\/r/);

  const omBad = planner.proveMathGoal("Prove the Bounded Inverse Theorem holds when the target normed space is incomplete (x_n / n).");
  assert.equal(omBad.verdict, "FALSIFIED");
  assert.match(omBad.markdownSummary, /= n → \+∞/);

  const rdOk = planner.proveMathGoal("Prove Radon's convex partition theorem for d + 2 points in R^d.");
  assert.equal(rdOk.verdict, "HARD_VERIFIED");
  assert.match(rdOk.markdownSummary, /\(½, ½\)/);

  const rdBad = planner.proveMathGoal("Prove Radon's theorem holds for d + 1 points (3 vertices of a triangle in R^2).");
  assert.equal(rdBad.verdict, "FALSIFIED");
  assert.match(rdBad.markdownSummary, /strictly disjoint/);
});

test("Wave 74.3: Multi-Turn Briggs-Torczon SparseSet -> sparse_set_intersection & Morton 2D Z-Order Magic Bits in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "Write a Python Briggs-Torczon `SparseSet` class supporting O(1) `add`, `remove`, `contains`, and `clear`.",
    history: [],
  });
  assert.ok(t1 && t1.handled && t1.pythonCodeToVerify);
  assert.equal(t1.route, "discourse:code_briggs_torczon_sparse_set");
  execFileSync("python3", ["-I", "-c", t1.pythonCodeToVerify], { timeout: 4000 });

  const t2 = tryMultiTurnDiscourse({
    prompt: "Now extend that `SparseSet` with `sparse_set_intersection(a, b)`.",
    history: [
      { role: "user", text: "Write SparseSet" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2 && t2.handled && t2.pythonCodeToVerify);
  assert.equal(t2.route, "discourse:code_multiturn_sparse_set_intersection");
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { timeout: 4000 });

  const mort = tryMultiTurnDiscourse({
    prompt: "Write Python functions `morton_encode_2d(x, y)` and `morton_decode_2d(code)` interleaving bits for 2D Morton Z-order.",
    history: [],
  });
  assert.ok(mort && mort.handled && mort.pythonCodeToVerify);
  assert.equal(mort.route, "discourse:code_morton_z_order_magic_bits");
  execFileSync("python3", ["-I", "-c", mort.pythonCodeToVerify], { timeout: 4000 });
});

test("Wave 74.4: Cilium eBPF sockmap vs iptables, Meta Velox Lazy/Dictionary Vectors, PyTorch FlexAttention & Faraday Electrolysis", () => {
  const cil = tryMultiTurnDiscourse({
    prompt: "How does Cilium use cgroup eBPF and sockmap to replace linear iptables kube-proxy and bypass TCP loopback?",
    history: [],
  });
  assert.ok(cil && cil.handled);
  assert.match(cil.answer, /iptables-restore[\s\S]*BPF_PROG_TYPE_SK_MSG/);

  const vel = tryMultiTurnDiscourse({
    prompt: "How does Meta Velox execute vectorized queries directly on Dictionary and Lazy vectors with runtime filter pushdown?",
    history: [],
  });
  assert.ok(vel && vel.handled);
  assert.match(vel.answer, /DictionaryVector[\s\S]*LazyVector/);

  const flex = tryMultiTurnDiscourse({
    prompt: "How does PyTorch FlexAttention compile custom score_mod functions and BlockMask sparsity into fused FlashAttention Triton kernels?",
    history: [],
  });
  assert.ok(flex && flex.handled);
  assert.match(flex.answer, /score_mod[\s\S]*128 \\times 128/);

  const far = trySolveWordProblem(
    "Using Faraday's law of electrolysis for a current of 10 A over duration 30 min plating copper with molar mass 63.546 g/mol and valence 2, calculate the deposited mass",
  );
  assert.ok(far && far.handled);
  assert.equal(far.route, "general:faraday_electrolysis_mass_deposition");
  assert.match(far.answer, /5\.9275\\text\{ g\}/);
});
