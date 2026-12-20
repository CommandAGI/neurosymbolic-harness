import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { trySymbolicMathAndPuzzles } from "../dist/systems-and-life.js";

test("Wave 220.1 (388th Family & 844th TS Test!): Rittinger Grinding Energy + Ratio QA & Scheil Solidification Solute + Liquid QA", async () => {
  const engRt = new EpistemicComprehensionEngine();
  const rRt = await engRt.ingest(
    "A ball-mill Rittinger grinding circuit has Rittinger constant 12 kWh*mm/t, product particle size 0.5 mm, and feed particle size 2 mm. Rittinger grinding energy is 7.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rRt.verdict, "UNDERSTOOD");
  assert.match(rRt.markdownSummary, /\b18\b/);
  assert.equal((await engRt.tryResolveClarificationAsync("Rittinger grinding energy is 18"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engRt.tryAnswerFollowUp("What is the Rittinger reduction ratio?")?.answer ?? "", /\*\*4\*\*/);

  const engSc = new EpistemicComprehensionEngine();
  const rSc = await engSc.ingest(
    "A directional Scheil alloy casting has partition coefficient 0.5, initial solute concentration 1.5 wt%, and solidified fraction 0.9375. Scheil solid concentration is 1.2.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rSc.verdict, "UNDERSTOOD");
  assert.match(rSc.markdownSummary, /\b3\b/);
  assert.equal((await engSc.tryResolveClarificationAsync("Scheil solid concentration is 3"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engSc.tryAnswerFollowUp("What is the Scheil remaining liquid fraction?")?.answer ?? "", /\*\*0\.0625\*\*/);
});

test("Wave 220.2: Hodge Decomposition Theorem & Whitney Smooth Embedding Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove the Hodge decomposition theorem on compact Riemannian manifolds").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove the Hodge decomposition theorem holds on non-compact R^n").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Whitney's smooth embedding theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Whitney's smooth embedding theorem embeds RP^2 into R^3").verdict,
    "FALSIFIED",
  );
});

test("Wave 220.3: Multi-Turn KirchhoffMatrixTreeTheoremCount -> verify_cayley_complete_graph_spanning_trees in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `KirchhoffMatrixTreeTheoremCount` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_kirchhoff_1847_bareiss_laplacian_cofactor_spanning_tree_count");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_cayley_complete_graph_spanning_trees()` to KirchhoffMatrixTreeTheoremCount",
    history: [
      { role: "user", text: "implement KirchhoffMatrixTreeTheoremCount" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_kirchhoff_cayley_n_to_n_minus_2_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    ["-I", "-c", `${code}\nassert verify_cayley_complete_graph_spanning_trees() is True`],
    { timeout: 4000 },
  );
});

test("Wave 220.4: PR_SET_DUMPABLE, fuzzystrmatch, CodeI/O, Scheil Solver & Audit #35 Inverse-Z / QR / Green's Theorem", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `PR_SET_DUMPABLE` core-dump and ptrace hardening", history: [] })?.route,
    "discourse:systems_linux_pr_set_dumpable_suid_dump_disable_ptrace_proc_mem_hardening",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `fuzzystrmatch` compute `dmetaphone` and `levenshtein_less_equal`?", history: [] })?.route,
    "discourse:db_postgres_fuzzystrmatch_dmetaphone_levenshtein_less_equal_early_cutoff",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `CodeIO` input-output execution trace reasoning pretraining", history: [] })?.route,
    "discourse:ml_codeio_input_output_execution_trace_cot_reasoning_transfer",
  );
  const sc = tryGeneralCognition(
    "Compute Scheil solid concentration for coefficient 0.5, concentration 1.5 wt%, and fraction 0.9375",
  );
  assert.equal(sc?.route, "general:scheil_solidification_solute");
  assert.match(sc?.answer ?? "", /\*\*3 wt%\*\*/);

  // Live Audit #35: Inverse Z-transform (positive & negative powers), Gram-Schmidt QR, and 2D Green's theorem circulation
  const iz = trySymbolicMathAndPuzzles("compute the inverse Z-transform of z^2 / ((z - 1)*(z - 2))");
  assert.equal(iz?.route, "math:inverse_z_transform");
  assert.match(iz?.answer ?? "", /2\*\(2\)\^n - 1/);

  const izNeg = trySymbolicMathAndPuzzles("compute the inverse Z-transform of 1 / (1 - 3*z^(-1))");
  assert.equal(izNeg?.route, "math:inverse_z_transform");
  assert.match(izNeg?.answer ?? "", /\(3\)\^n/);

  const qr = trySymbolicMathAndPuzzles("compute the QR decomposition of [[3, -6], [4, -8], [0, 1]]");
  assert.equal(qr?.route, "math:gram_schmidt_qr");
  assert.match(qr?.answer ?? "", /\[\[5, -10\], \[0, 1\]\]/);

  const gr = trySymbolicMathAndPuzzles(
    "use Green's theorem to compute the counterclockwise circulation of F(x, y) = [-y^3, x^3] around the circle x^2 + y^2 = 4",
  );
  assert.equal(gr?.route, "math:greens_theorem_circulation");
  assert.match(gr?.answer ?? "", /24\*pi/);
});
