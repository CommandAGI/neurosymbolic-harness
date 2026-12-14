import assert from "node:assert/strict";
import test from "node:test";
import { execFileSync } from "node:child_process";

import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { trySolveWordProblem } from "../dist/general-cognition.js";

const isKnown = () => true;

test("Wave 68.1: Epistemic Chi-Squared Variance + Std QA & Planck Photon Quantum Energy Conservation", async () => {
  const eng1 = new EpistemicComprehensionEngine();
  const r1 = await eng1.ingest(
    "A chi-squared statistic has 18 degrees of freedom. Chi-squared variance is 18.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.ok(r1.gaps.some((g) => g.kind === "quantitative_inconsistency" && /36\b/i.test(g.detail)));
  assert.ok(r1.probes.some((p) => p.kind === "chi_squared_variance_reconciliation" && p.passed === false));

  const fix1 = await eng1.tryResolveClarificationAsync("Chi-squared variance is 36");
  assert.equal(fix1?.handled, true);
  assert.equal(fix1?.report?.verdict, "UNDERSTOOD");

  const qa1 = eng1.tryAnswerFollowUp("Based on that chi-squared statistic, what is the chi-squared standard deviation?");
  assert.equal(qa1?.route, "comprehension:admitted_chi_squared_std_query");
  assert.match(qa1?.answer || "", /= 6\b/);

  const engPlanck = new EpistemicComprehensionEngine();
  const rPl = await engPlanck.ingest(
    "Laser wavelength is 620 nm. Photon energy is 3.1 eV.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(rPl.verdict, "UNDERSTOOD");
  assert.ok(rPl.gaps.some((g) => g.kind === "quantitative_inconsistency" && /2 eV/i.test(g.detail)));

  const fixPl = await engPlanck.tryResolveClarificationAsync("Photon energy is 2 eV");
  assert.equal(fixPl?.handled, true);
  assert.equal(fixPl?.report?.verdict, "UNDERSTOOD");
});

test("Wave 68.2: ProofPlanner — Baire Category Theorem & Cauchy Eigenvalue Interlacing (+ Falsifiers)", () => {
  const planner = new SoftHardProofPlanner();

  const bcOk = planner.proveMathGoal("Prove the Baire Category Theorem that in any complete metric space, a countable intersection of dense open sets is dense.");
  assert.equal(bcOk.verdict, "HARD_VERIFIED");
  assert.match(bcOk.markdownSummary, /2\^\{−n\}/);

  const bcBad = planner.proveMathGoal("Prove the Baire Category Theorem holds on the incomplete metric space of rational numbers Q.");
  assert.equal(bcBad.verdict, "FALSIFIED");
  assert.match(bcBad.markdownSummary, /ℚ \\ \{q_n\}/);

  const ciOk = planner.proveMathGoal("Prove Cauchy's eigenvalue interlacing theorem (Poincare separation theorem) for Hermitian matrices.");
  assert.equal(ciOk.verdict, "HARD_VERIFIED");
  assert.match(ciOk.markdownSummary, /4\.4142 ≥ 4 ≥ 3 ≥ 2 ≥ 1\.5858/);

  const ciBad = planner.proveMathGoal("Prove Cauchy's eigenvalue interlacing theorem holds for general non-Hermitian matrices.");
  assert.equal(ciBad.verdict, "FALSIFIED");
  assert.match(ciBad.markdownSummary, /\[−1, \+1\]/);
});

test("Wave 68.3: Multi-Turn Chu-Liu/Edmonds Arborescence -> Any-Root & Freivalds Randomized Matmul Verifier in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "Write a Python function `min_directed_arborescence(n, root, edges)` implementing Chu-Liu / Edmonds' directed minimum spanning arborescence algorithm.",
    history: [],
  });
  assert.ok(t1 && t1.handled && t1.pythonCodeToVerify);
  assert.equal(t1.route, "discourse:code_chu_liu_edmonds_arborescence");
  execFileSync("python3", ["-I", "-c", t1.pythonCodeToVerify], { timeout: 4000 });

  const t2 = tryMultiTurnDiscourse({
    prompt: "Now extend it with `min_arborescence_any_root(n, edges)` finding the optimal root via a virtual super-root.",
    history: [
      { role: "user", text: "Write min_directed_arborescence" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2 && t2.handled && t2.pythonCodeToVerify);
  assert.equal(t2.route, "discourse:code_multiturn_arborescence_super_root");
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { timeout: 4000 });

  const freiv = tryMultiTurnDiscourse({
    prompt: "Write a Python function `freivalds_verify_matmul(A, B, C, trials=20)` verifying matrix multiplication in O(k n^2) randomized time.",
    history: [],
  });
  assert.ok(freiv && freiv.handled && freiv.pythonCodeToVerify);
  assert.equal(freiv.route, "discourse:code_freivalds_randomized_matmul_verifier");
  execFileSync("python3", ["-I", "-c", freiv.pythonCodeToVerify], { timeout: 4000 });
});

test("Wave 68.4: AMD SEV-SNP & Intel TDX, FastLanes/Lance/Vortex vs Parquet, RVQ/Moshi Audio Codecs & Hertzian Contact", () => {
  const sev = tryMultiTurnDiscourse({
    prompt: "How do AMD SEV-SNP RMP tables and Intel TDX prevent a malicious hypervisor from remapping or replaying guest encrypted memory pages?",
    history: [],
  });
  assert.ok(sev && sev.handled);
  assert.match(sev.answer, /RMP[\s\S]*SEAM/);

  const lance = tryMultiTurnDiscourse({
    prompt: "Compare FastLanes, Lance, and Vortex against Apache Parquet for SIMD decoding and point random access in multimodal AI datasets.",
    history: [],
  });
  assert.ok(lance && lance.handled);
  assert.match(lance.answer, /O\(1\)[\s\S]*1024/);

  const rvq = tryMultiTurnDiscourse({
    prompt: "How do Residual Vector Quantization (RVQ) in EnCodec and Moshi / Mimi semantic-acoustic split codebooks enable full-duplex speech transformers?",
    history: [],
  });
  assert.ok(rvq && rvq.handled);
  assert.match(rvq.answer, /2\^\{80\}[\s\S]*Inner Monologue/);

  const hertz = trySolveWordProblem(
    "Calculate the Hertzian contact radius and peak contact pressure for normal load 100 N, effective radius 10 mm, and reduced modulus 115 GPa",
  );
  assert.ok(hertz && hertz.handled);
  assert.match(hertz.answer, /0\.1868\\text\{ mm\}[\s\S]*1367\.83/);
});
