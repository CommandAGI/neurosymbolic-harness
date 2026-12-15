import test from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";

test("Wave 84.1: Epistemic Irwin-Hall Uniform-Sum Variance + Mean QA & Thin-Lens Gaussian Imaging Conservation (116 Families!)", async () => {
  const eng1 = new EpistemicComprehensionEngine();
  const r1 = await eng1.ingest(
    "An Irwin-Hall distribution has count 12. Irwin-Hall variance is 3.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.equal(r1.quarantinedClaims.length, 1);
  assert.match(r1.gaps[0].detail, /\b1\b/);

  const fix1 = await eng1.tryResolveClarificationAsync("Irwin-Hall variance is 1");
  assert.ok(fix1 && fix1.handled);
  assert.equal(fix1.report.verdict, "UNDERSTOOD");

  const qa1 = eng1.tryAnswerFollowUp("Based on that Irwin-Hall distribution, what is the Irwin-Hall mean?");
  assert.ok(qa1 && qa1.handled);
  assert.equal(qa1.route, "comprehension:admitted_irwin_hall_mean_query");
  assert.match(qa1.answer, /\b6\b/);

  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "Lens focal length is 20 cm. Object distance is 60 cm. Image distance is 45 cm.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  assert.equal(r2.quarantinedClaims.length, 1);
  assert.match(r2.gaps[0].detail, /30 cm/);

  const fix2 = await eng2.tryResolveClarificationAsync("Image distance is 30 cm");
  assert.ok(fix2 && fix2.handled);
  assert.equal(fix2.report.verdict, "UNDERSTOOD");
});

test("Wave 84.2: ProofPlanner — Lebesgue Dominated Convergence & Fubini-Tonelli Iterated Integral (+ Falsifiers)", () => {
  const planner = new SoftHardProofPlanner();
  const p1 = planner.proveMathGoal(
    "prove Lebesgue's Dominated Convergence Theorem via Fatou's lemma on 2g - |f_n - f|",
  );
  assert.equal(p1.verdict, "HARD_VERIFIED");
  assert.match(p1.markdownSummary, /Fatou/);

  const f1 = planner.proveMathGoal(
    "prove the Dominated Convergence Theorem holds without domination on (0, 1)",
  );
  assert.equal(f1.verdict, "FALSIFIED");

  const p2 = planner.proveMathGoal(
    "prove the Fubini-Tonelli iterated integral theorem on sigma-finite product measure spaces",
  );
  assert.equal(p2.verdict, "HARD_VERIFIED");
  assert.match(p2.markdownSummary, /Tonelli/);

  const f2 = planner.proveMathGoal(
    "prove the Fubini-Tonelli theorem holds without absolute integrability for (x^2 - y^2)/(x^2 + y^2)^2 on (0, 1]^2",
  );
  assert.equal(f2.verdict, "FALSIFIED");
});

test("Wave 84.3: Multi-Turn CLRS Augmented IntervalTree -> interval_tree_stab_point & CountMinConservativeUpdate in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "write a CLRS augmented `IntervalTree` class in python with `insert(lo, hi)` and `query_overlaps(qlo, qhi)` pruning via `max_end`",
    history: [],
  });
  assert.ok(t1 && t1.handled && t1.pythonCodeToVerify);
  assert.equal(t1.route, "discourse:code_clrs_augmented_interval_tree");
  execFileSync("python3", ["-I", "-c", t1.pythonCodeToVerify], { timeout: 4000 });

  const t2 = tryMultiTurnDiscourse({
    prompt: "now extend it with `interval_tree_stab_point(tree, x)` returning all intervals containing point x",
    history: [
      { role: "user", text: "write IntervalTree" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2 && t2.handled && t2.pythonCodeToVerify);
  assert.equal(t2.route, "discourse:code_multiturn_interval_tree_stab_point");
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { timeout: 4000 });

  const t3 = tryMultiTurnDiscourse({
    prompt: "write a `CountMinConservativeUpdate` sketch class in python with `add(key, delta)` and `query(key)`",
    history: [],
  });
  assert.ok(t3 && t3.handled && t3.pythonCodeToVerify);
  assert.equal(t3.route, "discourse:code_count_min_conservative_update");
  execFileSync("python3", ["-I", "-c", t3.pythonCodeToVerify], { timeout: 4000 });
});

test("Wave 84.4: Linux composefs, Radix Partitioned Hash Join, SGLang RadixAttention & de Laval Area-Mach Ratio", () => {
  const sys = tryMultiTurnDiscourse({
    prompt: "how does Linux composefs combine EROFS, OverlayFS metacopy, and fs-verity to eliminate page-cache duplication and detect tampering?",
    history: [],
  });
  assert.ok(sys && sys.handled);
  assert.equal(sys.route, "discourse:systems_linux_composefs_erofs_fsverity");

  const db = tryMultiTurnDiscourse({
    prompt: "why does a Radix Partitioned Hash Join use multi-pass radix fanout and software write-combining buffers to avoid TLB thrashing?",
    history: [],
  });
  assert.ok(db && db.handled);
  assert.equal(db.route, "discourse:db_radix_partitioned_hash_join_tlb_sw_wc");

  const ml = tryMultiTurnDiscourse({
    prompt: "how do SGLang RadixAttention and vLLM Automatic Prefix Caching reuse KV-cache blocks across multi-turn and tree-structured requests?",
    history: [],
  });
  assert.ok(ml && ml.handled);
  assert.equal(ml.route, "discourse:ml_sglang_radixattention_and_vllm_prefix_caching");

  const dl = tryGeneralCognition(
    "For a de Laval nozzle at Mach 2.0 with gamma 1.4, calculate the exit-to-throat area-Mach ratio",
  );
  assert.ok(dl && dl.handled);
  assert.equal(dl.route, "general:delaval_nozzle_area_mach_ratio");
  assert.match(dl.answer, /1\.6875/);
});
