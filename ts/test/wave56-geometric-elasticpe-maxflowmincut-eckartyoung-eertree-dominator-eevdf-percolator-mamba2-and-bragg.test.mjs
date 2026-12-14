import assert from "node:assert/strict";
import test from "node:test";
import { execFileSync } from "node:child_process";

import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { trySolveWordProblem } from "../dist/general-cognition.js";

const isKnown = () => true;

test("Wave 56.1: Epistemic Geometric First-Success Expectation + Survival Tail QA & Elastic Potential Energy U_s=0.5*k*x^2", async () => {
  const eng1 = new EpistemicComprehensionEngine();
  const r1 = await eng1.ingest(
    "Each retry attempt succeeds independently with probability 20%. Expected attempts until first success is 8.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.ok(r1.gaps.some((g) => g.kind === "quantitative_inconsistency" && /= 5\b/i.test(g.detail)));
  assert.ok(r1.probes.some((p) => p.kind === "geometric_first_success_reconciliation" && p.passed === false));

  const fix1 = await eng1.tryResolveClarificationAsync("Expected attempts until first success is 5");
  assert.equal(fix1?.handled, true);
  assert.equal(fix1?.report?.verdict, "UNDERSTOOD");

  const qa1 = eng1.tryAnswerFollowUp("Based on that retry model, what is the probability of needing more than 3 attempts?");
  assert.equal(qa1?.route, "comprehension:admitted_geometric_tail_query");
  assert.match(qa1?.answer || "", /^\*\*51\.2%\*\*/);

  // Elastic Potential Energy: k = 400 N/m, x = 50 cm = 0.5 m => U_s = 0.5 * 400 * 0.25 = 50 J != 90 J!
  const engEl = new EpistemicComprehensionEngine();
  const rEl = await engEl.ingest(
    "Spring stiffness is 400 N/m. Spring compression is 50 cm. Stored elastic energy is 90 J.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(rEl.verdict, "UNDERSTOOD");
  assert.ok(rEl.gaps.some((g) => g.kind === "quantitative_inconsistency" && /50 J/i.test(g.detail)));

  const fixEl = await engEl.tryResolveClarificationAsync("Stored elastic energy is 50 J");
  assert.equal(fixEl?.handled, true);
  assert.equal(fixEl?.report?.verdict, "UNDERSTOOD");
});

test("Wave 56.2: ProofPlanner — Ford-Fulkerson Max-Flow Min-Cut & Eckart-Young-Mirsky SVD Low-Rank (+ Falsifiers)", () => {
  const planner = new SoftHardProofPlanner();

  const mfOk = planner.proveMathGoal("Prove the Ford-Fulkerson max-flow min-cut theorem in capacitated networks.");
  assert.equal(mfOk.verdict, "HARD_VERIFIED");
  assert.match(mfOk.markdownSummary, /Residual Graph[\s\S]*Reach/i);

  const mfBad = planner.proveMathGoal("Prove the max-flow min-cut theorem is achieved by forward-only greedy augmenting paths without residual backward edges.");
  assert.equal(mfBad.verdict, "FALSIFIED");
  assert.match(mfBad.markdownSummary, /diamond network[\s\S]*flow = 1/i);

  const eyOk = planner.proveMathGoal("Prove the Eckart-Young-Mirsky low-rank matrix approximation theorem via truncated SVD.");
  assert.equal(eyOk.verdict, "HARD_VERIFIED");
  assert.match(eyOk.markdownSummary, /Weyl[\s\S]*diag\(5, 3, 1\)/i);

  const eyBad = planner.proveMathGoal("Prove the Eckart-Young-Mirsky theorem is achieved by keeping the top-k largest entries of A.");
  assert.equal(eyBad.verdict, "FALSIFIED");
  assert.match(eyBad.markdownSummary, /A = \[\[1, 1\], \[1, 1\]\]/);
});

test("Wave 56.3: Multi-Turn PalindromicTree (Eertree -> frequencies) & CFG Dominator Tree executed in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "Write a Python class `PalindromicTree` (Eertree) finding all distinct palindromic substrings of s in O(n) time.",
    history: [],
  });
  assert.ok(t1 && t1.handled && t1.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", t1.pythonCodeToVerify], { timeout: 4000 });

  const t2 = tryMultiTurnDiscourse({
    prompt: "Now extend `PalindromicTree` with `palindromic_substring_frequencies(s)` returning each distinct palindrome's occurrence count.",
    history: [
      { role: "user", text: "Write PalindromicTree" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2 && t2.handled && t2.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { timeout: 4000 });

  const dom = tryMultiTurnDiscourse({
    prompt: "Write a Python function `dominator_tree(n, edges, entry)` computing immediate dominators of a CFG.",
    history: [],
  });
  assert.ok(dom && dom.handled && dom.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", dom.pythonCodeToVerify], { timeout: 4000 });
});

test("Wave 56.4: Linux EEVDF vs CFS, Google Percolator 2PC, Mamba-2 SSD Duality & Bragg's Law Diffraction Solver", () => {
  const eevdf = tryMultiTurnDiscourse({
    prompt: "How does Linux 6.6+ EEVDF (Earliest Eligible Virtual Deadline First) improve on legacy CFS using virtual lag and virtual deadlines?",
    history: [],
  });
  assert.ok(eevdf && eevdf.handled);
  assert.match(eevdf.answer, /Eligibility[\s\S]*Virtual Deadline/i);

  const perc = tryMultiTurnDiscourse({
    prompt: "How does Google Percolator achieve decentralized Snapshot Isolation 2PC over Bigtable using a Primary Lock and TSO?",
    history: [],
  });
  assert.ok(perc && perc.handled);
  assert.match(perc.answer, /Primary Lock[\s\S]*single-row atomic/i);

  const m2 = tryMultiTurnDiscourse({
    prompt: "How does Mamba-2 Structured State Space Duality (SSD) unify selective SSMs with 1-semiseparable masked linear attention on GPU Tensor Cores?",
    history: [],
  });
  assert.ok(m2 && m2.handled);
  assert.match(m2.answer, /1-semiseparable[\s\S]*Tensor-Core/i);

  const bragg = trySolveWordProblem(
    "Using Bragg's law, calculate the interplanar spacing d for first-order X-ray diffraction with wavelength 1.54 Å at glancing angle 30°.",
  );
  assert.ok(bragg && bragg.handled);
  assert.match(bragg.answer, /1\.5400[\s\S]*0\.15400/);
});
