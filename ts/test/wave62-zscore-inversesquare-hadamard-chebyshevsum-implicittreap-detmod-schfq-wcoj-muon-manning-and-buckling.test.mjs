import assert from "node:assert/strict";
import test from "node:test";
import { execFileSync } from "node:child_process";

import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { trySolveWordProblem } from "../dist/general-cognition.js";

const isKnown = () => true;

test("Wave 62.1: Epistemic Gaussian Z-Score + Two-Tailed QA & Spherical Inverse-Square Intensity + Distance QA", async () => {
  const eng1 = new EpistemicComprehensionEngine();
  // X ~ Normal(100, 15^2), observed value = 130 => Z = (130 - 100)/15 = 2 != 3.2!
  const r1 = await eng1.ingest(
    "Response time follows a normal distribution with mean 100 and standard deviation 15. Observed response time is 130. Standardized z-score is 3.2.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.ok(r1.gaps.some((g) => g.kind === "quantitative_inconsistency" && /= 2\b/i.test(g.detail)));
  assert.ok(r1.probes.some((p) => p.kind === "gaussian_zscore_standardization_reconciliation" && p.passed === false));

  const fix1 = await eng1.tryResolveClarificationAsync("Standardized z-score is 2");
  assert.equal(fix1?.handled, true);
  assert.equal(fix1?.report?.verdict, "UNDERSTOOD");

  // Two-tailed P(|Z| >= 2) = erfc(2 / sqrt(2)) = 4.55% (0.0455)!
  const qa1 = eng1.tryAnswerFollowUp("Based on that normal distribution spec, what is the two-tailed probability of exceeding that z-score?");
  assert.equal(qa1?.route, "comprehension:admitted_gaussian_twotailed_z_query");
  assert.match(qa1?.answer || "", /4\.55% \(0\.0455\)/);

  // Spherical Inverse-Square Intensity: P = 1256.6371 W, r = 5 m => I = 1256.6371 / (100*pi) = 4 W/m^2 != 9 W/m^2!
  const engIso = new EpistemicComprehensionEngine();
  const rIso = await engIso.ingest(
    "Beacon acoustic power is 1256.6371 W. Sensor radial distance is 5 m. Measured wave intensity is 9 W/m^2.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(rIso.verdict, "UNDERSTOOD");
  assert.ok(rIso.gaps.some((g) => g.kind === "quantitative_inconsistency" && /4 W\/m\^2/i.test(g.detail)));

  const fixIso = await engIso.tryResolveClarificationAsync("Measured wave intensity is 4 W/m^2");
  assert.equal(fixIso?.handled, true);
  assert.equal(fixIso?.report?.verdict, "UNDERSTOOD");

  const qaIso = engIso.tryAnswerFollowUp("Based on that isotropic source spec, what is the intensity at 10 m?");
  assert.equal(qaIso?.route, "comprehension:admitted_inverse_square_intensity_query");
  assert.match(qaIso?.answer || "", /^\*\*1 W\/m\^2\*\*/);
});

test("Wave 62.2: ProofPlanner — Hadamard's Determinant Inequality & Chebyshev's Monotone Sum Inequality (+ Falsifiers)", () => {
  const planner = new SoftHardProofPlanner();

  const hadOk = planner.proveMathGoal("Prove Hadamard's determinant inequality |det(A)| <= prod ||a_j||_2 via QR factorization.");
  assert.equal(hadOk.verdict, "HARD_VERIFIED");
  assert.match(hadOk.markdownSummary, /√2 · √2/);

  const hadBad = planner.proveMathGoal("Prove Hadamard's determinant bound implies |det(A)| <= M^n where M = max |A_ij|.");
  assert.equal(hadBad.verdict, "FALSIFIED");
  assert.match(hadBad.markdownSummary, /\[\[1, 1\], \[1, −1\]\]/);

  const chebOk = planner.proveMathGoal("Prove Chebyshev's sum inequality for similarly ordered sequences.");
  assert.equal(chebOk.verdict, "HARD_VERIFIED");
  assert.match(chebOk.markdownSummary, /19 ≥ 3 · 5 = 15/);

  const chebBad = planner.proveMathGoal("Prove Chebyshev's sum inequality holds with >= for oppositely ordered sequences.");
  assert.equal(chebBad.verdict, "FALSIFIED");
  assert.match(chebBad.markdownSummary, /2 · 3 = 6 > 5/);
});

test("Wave 62.3: Multi-Turn ImplicitTreap -> Cyclic Subarray Rotate & Division-Free Composite-Mod Determinant in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "Write a Python class `ImplicitTreap` supporting O(log n) lazy `reverse_range(l, r)` and `range_sum(l, r)`.",
    history: [],
  });
  assert.ok(t1 && t1.handled && t1.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", t1.pythonCodeToVerify], { timeout: 4000 });

  const t2 = tryMultiTurnDiscourse({
    prompt: "Now extend `ImplicitTreap` with `cyclic_rotate_subarray(treap, l, r, k)` using three lazy reversals.",
    history: [
      { role: "user", text: "Write ImplicitTreap" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2 && t2.handled && t2.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { timeout: 4000 });

  const detM = tryMultiTurnDiscourse({
    prompt: "Write a Python function `det_mod_euclid(matrix, mod)` computing the modular determinant modulo a composite non-prime modulus via division-free Euclidean reduction.",
    history: [],
  });
  assert.ok(detM && detM.handled && detM.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", detM.pythonCodeToVerify], { timeout: 4000 });
});

test("Wave 62.4: Linux sch_fq + TCP EDT, Yannakakis & WCOJ Leapfrog Triejoin, Muon Newton-Schulz Optimizer, Manning Flow & Euler Buckling", () => {
  const edt = tryMultiTurnDiscourse({
    prompt: "How do Linux TCP EDT (Earliest Departure Time skb->tstamp) and sch_fq timing wheels eliminate ACK-compression microbursts compared to HTB/TBF?",
    history: [],
  });
  assert.ok(edt && edt.handled);
  assert.match(edt.answer, /skb->tstamp[\s\S]*timing wheel/i);

  const wcoj = tryMultiTurnDiscourse({
    prompt: "Compare Yannakakis's acyclic semijoin algorithm and Worst-Case Optimal Joins (WCOJ / Leapfrog Triejoin) against binary hash joins on triangle queries.",
    history: [],
  });
  assert.ok(wcoj && wcoj.handled);
  assert.match(wcoj.answer, /AGM[\s\S]*O\(N\^\{3\/2\}\)[\s\S]*Yannakakis/);

  const muon = tryMultiTurnDiscourse({
    prompt: "How does the Muon optimizer use quintic Newton-Schulz polar orthogonalization on 2D hidden matrices alongside AdamW?",
    history: [],
  });
  assert.ok(muon && muon.handled);
  assert.match(muon.answer, /U_t V_t\^\\top[\s\S]*bf16/);

  const manning = trySolveWordProblem(
    "Using Manning's equation, calculate the mean flow velocity and volumetric discharge in an open channel with Manning's roughness 0.015, hydraulic radius 1.5 m, channel slope 0.0016, and cross-sectional area 12 m^2.",
  );
  assert.ok(manning && manning.handled);
  assert.match(manning.answer, /3\.494[\s\S]*41\.932/);

  const eulerB = trySolveWordProblem(
    "Calculate Euler's column critical buckling load for a pinned steel column with Young's modulus 200 GPa, second moment of area 8000 cm^4, column length 4 m, and effective-length factor 1.0.",
  );
  assert.ok(eulerB && eulerB.handled);
  assert.match(eulerB.answer, /9869\.60/);
});
