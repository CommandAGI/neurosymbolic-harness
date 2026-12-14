import assert from "node:assert/strict";
import test from "node:test";
import { execFileSync } from "node:child_process";

import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { trySolveWordProblem } from "../dist/general-cognition.js";

const isKnown = () => true;

test("Wave 75.1: Epistemic Laplace Variance + MAD QA & Spring-Mass Oscillation Period Conservation (100th Family!)", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest(
    "A Laplace distribution has location 0 and scale 3. Laplace variance is 9.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.ok(r1.gaps.some((g) => g.kind === "quantitative_inconsistency" && /18\b/.test(g.detail)));

  const rep1 = await eng.tryResolveClarificationAsync("Laplace variance is 18");
  assert.equal(rep1?.handled, true);
  assert.equal(rep1?.report?.verdict, "UNDERSTOOD");

  const qa1 = eng.tryAnswerFollowUp("Based on that Laplace distribution, what is the mean absolute deviation?");
  assert.equal(qa1?.route, "comprehension:admitted_laplace_mad_query");
  assert.match(qa1?.answer || "", /= 3\b/);

  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "Oscillator mass is 2 kg. Spring stiffness is 200 N/m. Oscillation period is 1.5 s.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  assert.ok(r2.gaps.some((g) => g.kind === "quantitative_inconsistency" && /0\.6283 s/.test(g.detail)));

  const rep2 = await eng2.tryResolveClarificationAsync("Oscillation period is 0.6283 s");
  assert.equal(rep2?.handled, true);
  assert.equal(rep2?.report?.verdict, "UNDERSTOOD");
});

test("Wave 75.2: ProofPlanner — Closed Graph Theorem & Banach-Alaoglu Weak-* Compactness (+ Falsifiers)", () => {
  const planner = new SoftHardProofPlanner();
  const p1 = planner.proveMathGoal(
    "prove the Closed Graph Theorem between complete Banach spaces",
  );
  assert.equal(p1.verdict, "HARD_VERIFIED");
  assert.match(p1.markdownSummary, /Bounded Inverse Theorem/);

  const f1 = planner.proveMathGoal(
    "prove the Closed Graph Theorem holds on incomplete normed space C^1([0, 1]) under sup norm for differentiation",
  );
  assert.equal(f1.verdict, "FALSIFIED");
  assert.match(f1.markdownSummary, /sin\(n x\)/);

  const p2 = planner.proveMathGoal(
    "prove the Banach-Alaoglu weak-* compactness theorem for the closed dual unit ball",
  );
  assert.equal(p2.verdict, "HARD_VERIFIED");
  assert.match(p2.markdownSummary, /Tychonoff's Theorem/);

  const f2 = planner.proveMathGoal(
    "prove the Banach-Alaoglu theorem makes the dual unit ball compact in the norm topology",
  );
  assert.equal(f2.verdict, "FALSIFIED");
  assert.match(f2.markdownSummary, /√2/);
});

test("Wave 75.3: Multi-Turn ScapegoatTree -> scapegoat_kth_element & Booth O(n) Minimal Cyclic Rotation in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "write a python `ScapegoatTree` alpha-weight-balanced BST class supporting `insert`, `search`, and subtree rebuilds",
    history: [],
  });
  assert.ok(t1 && t1.handled && t1.pythonCodeToVerify);
  assert.equal(t1.route, "discourse:code_scapegoat_tree_alpha_balanced");
  execFileSync("python3", ["-I", "-c", t1.pythonCodeToVerify], { timeout: 4000 });

  const t2 = tryMultiTurnDiscourse({
    prompt: "now extend it with `scapegoat_kth_element(tree, k)` for O(log n) order-statistic rank lookup",
    history: [
      { role: "user", text: "write ScapegoatTree" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2 && t2.handled && t2.pythonCodeToVerify);
  assert.equal(t2.route, "discourse:code_multiturn_scapegoat_kth_element");
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { timeout: 4000 });

  const t3 = tryMultiTurnDiscourse({
    prompt: "write a python function `booth_min_cyclic_rotation(s)` computing the lexicographically minimal string rotation in O(n) time",
    history: [],
  });
  assert.ok(t3 && t3.handled && t3.pythonCodeToVerify);
  assert.equal(t3.route, "discourse:code_booth_min_cyclic_rotation");
  execFileSync("python3", ["-I", "-c", t3.pythonCodeToVerify], { timeout: 4000 });
});

test("Wave 75.4: Linux userfaultfd Post-Copy Live Migration, Google Dremel Levels, DeepEP & Otto Cycle", () => {
  const s1 = tryMultiTurnDiscourse({
    prompt: "how does Linux userfaultfd enable post-copy live VM migration when pre-copy fails to converge?",
    history: [],
  });
  assert.ok(s1?.handled);
  assert.equal(s1.route, "discourse:systems_linux_userfaultfd_postcopy_live_vm_migration");

  const s2 = tryMultiTurnDiscourse({
    prompt: "how do Google Dremel repetition levels and definition levels shred nested records into columnar stripes?",
    history: [],
  });
  assert.ok(s2?.handled);
  assert.equal(s2.route, "discourse:db_google_dremel_repetition_and_definition_levels");

  const s3 = tryMultiTurnDiscourse({
    prompt: "how does DeepSeek DeepEP optimize FP8 MoE dispatch-combine all-to-all across NVLink and RDMA?",
    history: [],
  });
  assert.ok(s3?.handled);
  assert.equal(s3.route, "discourse:ml_deepseek_deepep_fp8_moe_all_to_all");

  const s4 = trySolveWordProblem(
    "For an ideal Otto cycle with compression ratio 10, specific-heat ratio 1.4, and intake temperature 300 K, calculate thermal efficiency and T2",
  );
  assert.ok(s4?.handled);
  assert.equal(s4.route, "general:otto_cycle_thermal_efficiency");
  assert.match(s4.answer, /60\.19\\%[\s\S]*753\.57/);
});
