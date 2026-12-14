import assert from "node:assert/strict";
import test from "node:test";
import { execFileSync } from "node:child_process";

import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { trySolveWordProblem } from "../dist/general-cognition.js";

const isKnown = () => true;

test("Wave 78.1: Epistemic Weibull Survival + Hazard-Rate QA & Snell's Law Refraction Conservation (104 Families!)", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest(
    "A Weibull component lifetime has scale 100 and shape 2. Survival probability at time 100 is 60%.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.ok(r1.gaps.some((g) => g.kind === "quantitative_inconsistency" && /36\.7879%/.test(g.detail)));

  const rep1 = await eng.tryResolveClarificationAsync("Survival probability at time 100 is 36.7879%");
  assert.equal(rep1?.handled, true);
  assert.equal(rep1?.report?.verdict, "UNDERSTOOD");

  const qa1 = eng.tryAnswerFollowUp("Based on that Weibull lifetime model, what is the hazard rate at time 100?");
  assert.equal(qa1?.route, "comprehension:admitted_weibull_hazard_rate_query");
  assert.match(qa1?.answer || "", /= 0\.02\b/);

  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "Incident refractive index is 1.5. Incident angle is 30 deg. Refracted refractive index is 1.0. Refracted angle is 60 deg.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  assert.ok(r2.gaps.some((g) => g.kind === "quantitative_inconsistency" && /48\.5904 deg/.test(g.detail)));

  const rep2 = await eng2.tryResolveClarificationAsync("Refracted angle is 48.5904 deg");
  assert.equal(rep2?.handled, true);
  assert.equal(rep2?.report?.verdict, "UNDERSTOOD");
});

test("Wave 78.2: ProofPlanner — Von Neumann L^2 Mean Ergodic Theorem & Mazur's Convex Hull Lemma (+ Falsifiers)", () => {
  const planner = new SoftHardProofPlanner();
  const p1 = planner.proveMathGoal(
    "prove Von Neumann's L^2 Mean Ergodic Theorem for unitary operators on a Hilbert space",
  );
  assert.equal(p1.verdict, "HARD_VERIFIED");
  assert.match(p1.markdownSummary, /2‖y‖\/N/);

  const f1 = planner.proveMathGoal(
    "prove the Mean Ergodic Theorem implies time averages always converge to 0 for every unitary operator",
  );
  assert.equal(f1.verdict, "FALSIFIED");
  assert.match(f1.markdownSummary, /\(2, 2\)/);

  const p2 = planner.proveMathGoal(
    "prove Mazur's convex hull lemma that weak convergence yields norm-convergent convex combinations",
  );
  assert.equal(p2.verdict, "HARD_VERIFIED");
  assert.match(p2.markdownSummary, /Hahn–Banach/);

  const f2 = planner.proveMathGoal(
    "prove Mazur's lemma implies the weakly convergent sequence itself converges in norm without convex combinations",
  );
  assert.equal(f2.verdict, "FALSIFIED");
  assert.match(f2.markdownSummary, /1\/√N/);
});

test("Wave 78.3: Multi-Turn AATree -> aatree_range_query & Bitap / Shift-Or Fuzzy k-Mismatch Search in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "write a python Arne Andersson `AATree` balanced BST class using `skew` and `split`",
    history: [],
  });
  assert.ok(t1 && t1.handled && t1.pythonCodeToVerify);
  assert.equal(t1.route, "discourse:code_arne_andersson_aa_tree");
  execFileSync("python3", ["-I", "-c", t1.pythonCodeToVerify], { timeout: 4000 });

  const t2 = tryMultiTurnDiscourse({
    prompt: "now extend it with `aatree_range_query(tree, lo_key, hi_key)` for pruned inclusive range scans",
    history: [
      { role: "user", text: "write AATree" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2 && t2.handled && t2.pythonCodeToVerify);
  assert.equal(t2.route, "discourse:code_multiturn_aatree_range_query");
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { timeout: 4000 });

  const t3 = tryMultiTurnDiscourse({
    prompt: "write a python function `bitap_k_mismatch(text, pattern, max_k)` implementing bit-parallel Shift-Or / Bitap fuzzy string search",
    history: [],
  });
  assert.ok(t3 && t3.handled && t3.pythonCodeToVerify);
  assert.equal(t3.route, "discourse:code_bitap_shift_or_fuzzy_search");
  execFileSync("python3", ["-I", "-c", t3.pythonCodeToVerify], { timeout: 4000 });
});

test("Wave 78.4: Linux io_uring Registered Buffers/Files, Adaptive Radix Tree (ART), EAGLE-2/Medusa & Thin-Walled Hoop Stress", () => {
  const s1 = tryMultiTurnDiscourse({
    prompt: "how do IORING_REGISTER_BUFFERS and IOSQE_FIXED_FILE eliminate per-I/O refcount overhead in Linux io_uring?",
    history: [],
  });
  assert.ok(s1?.handled);
  assert.equal(s1.route, "discourse:systems_linux_io_uring_registered_buffers_and_fixed_files");

  const s2 = tryMultiTurnDiscourse({
    prompt: "how does the Adaptive Radix Tree (ART) in HyPer and DuckDB use Node4, Node16 SIMD, Node48, and Node256 layouts?",
    history: [],
  });
  assert.ok(s2?.handled);
  assert.equal(s2.route, "discourse:db_adaptive_radix_tree_art_nodes");

  const s3 = tryMultiTurnDiscourse({
    prompt: "how does Maximal Update Parameterization (muP / muTransfer) keep optimal learning rates invariant across model width scaling?",
    history: [],
  });
  assert.ok(s3?.handled);
  assert.equal(s3.route, "discourse:ml_mup_maximal_update_parameterization_transfer");

  const s4 = trySolveWordProblem(
    "For a thin-walled cylindrical pressure vessel with internal pressure 2.5 MPa, inner radius 400 mm, and wall thickness 8 mm, calculate hoop stress and longitudinal stress",
  );
  assert.ok(s4?.handled);
  assert.equal(s4.route, "general:thin_walled_pressure_vessel_hoop_stress");
  assert.match(s4.answer, /125\.00\\text\{ MPa\}[\s\S]*62\.50\\text\{ MPa\}/);
});
