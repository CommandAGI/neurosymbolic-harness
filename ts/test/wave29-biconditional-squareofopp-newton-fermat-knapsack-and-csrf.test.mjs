import assert from "node:assert/strict";
import test from "node:test";
import { execFileSync } from "node:child_process";

import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";

const KNOWN = new Set([
  "enclave", "unlocks", "quorum", "signature",
  "thruster", "mass", "peak", "acceleration", "thrust", "force",
  "mammal", "whale", "cold-blooded", "bird", "swim",
]);
const isKnown = (w) => KNOWN.has(String(w || "").toLowerCase());

test("Wave 29: Biconditional ('if and only if') symmetry vs 'only if', Aristotelean Square-of-Opposition (∀ vs ∃ & subcontraries), and Newton F=m*a conservation", async () => {
  // 1. Biconditional `if and only if` establishes BOTH sufficiency (Q => P) and necessity (¬Q => ¬P)!
  const engIff = new EpistemicComprehensionEngine();
  const repIff = await engIff.ingest(
    "The enclave unlocks if and only if quorum signature passes.",
    { isKnownSymbol: isKnown },
  );
  assert.equal(repIff.verdict, "UNDERSTOOD");
  assert.ok(repIff.probes.some((p) => p.kind === "biconditional_equivalence_symmetry" && p.passed === true));

  const qaSuff = engIff.tryAnswerFollowUp("Based on that policy, if quorum signature passes, does the enclave unlock?");
  assert.equal(qaSuff?.route, "comprehension:admitted_biconditional_sufficiency");
  assert.match(qaSuff?.answer || "", /^\*\*Yes — it IS guaranteed\.\*\*/);

  const qaNec = engIff.tryAnswerFollowUp("Based on that policy, if quorum signature fails, can the enclave unlock?");
  assert.equal(qaNec?.route, "comprehension:admitted_biconditional_necessity");
  assert.match(qaNec?.answer || "", /^\*\*No\*\*/);

  // 2. Aristotelean Square of Opposition:
  //    (a) Universal Negative (No M is P) + Subsumption (Every S is M) vs Existential Affirmative (Some S are P) -> logical_contradiction!
  const engSqBad = new EpistemicComprehensionEngine();
  const repSqBad = await engSqBad.ingest(
    "No mammal is cold-blooded. Every whale is a mammal. Some whales are cold-blooded.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(repSqBad.verdict, "UNDERSTOOD");
  assert.ok(repSqBad.gaps.some((g) => g.kind === "logical_contradiction"));

  //    (b) Two subcontrary existentials ("Some birds can swim. Some birds cannot swim.") -> compatible UNDERSTOOD!
  const engSubc = new EpistemicComprehensionEngine();
  const repSubc = await engSubc.ingest(
    "Some birds can swim. Some birds cannot swim.",
    { isKnownSymbol: isKnown },
  );
  assert.equal(repSubc.verdict, "UNDERSTOOD");
  assert.ok(repSubc.probes.some((p) => p.kind === "existential_subcontrary_compatibility" && p.passed === true));

  // 3. Newton's Second Law F = m * a conservation (25 kg * 4 m/s^2 = 100 N != 140 N) -> Socratic repair -> UNDERSTOOD!
  const engFma = new EpistemicComprehensionEngine();
  const repFmaBad = await engFma.ingest(
    "Thruster mass is 25 kg. Peak acceleration is 4 m/s^2. Thrust force is 140 N.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(repFmaBad.verdict, "UNDERSTOOD");
  assert.ok(repFmaBad.probes.some((p) => p.kind === "physical_law_conservation" && p.passed === false));

  const fmaFixed = await engFma.tryResolveClarificationAsync("Thrust force is 100 N");
  assert.equal(fmaFixed?.handled, true);
  assert.equal(fmaFixed?.report?.verdict, "UNDERSTOOD");
  assert.ok(fmaFixed?.report?.probes.some((p) => p.kind === "physical_law_conservation" && p.passed === true));
});

test("Wave 29: BigInt Z/mZ Fermat Little Theorem & composite falsifier, Bernoulli's inequality & domain guard, 0/1 Knapsack -> item reconstruction, FenwickTree, and XSS vs CSRF", () => {
  const planner = new SoftHardProofPlanner();

  // 1. Fermat's Little Theorem (n^7 - n divisible by 7) -> HARD_VERIFIED in Z/7Z
  const flt = planner.proveMathGoal("prove that n^7 - n is divisible by 7 for every integer n");
  assert.equal(flt.verdict, "HARD_VERIFIED");
  assert.match(flt.markdownSummary, /quotient_ring_homomorphism\(ℤ -> ℤ\/7ℤ\)/);

  // 2. False composite degree claim (n^4 - n divisible by 4) -> FALSIFIED at n = 2 (16 - 2 = 14 ≡ 2 mod 4)
  const fltBad = planner.proveMathGoal("prove or disprove: n^4 - n is divisible by 4 for every integer n");
  assert.equal(fltBad.verdict, "FALSIFIED");
  assert.match(fltBad.markdownSummary, /n = 2/);

  // 3. Bernoulli's inequality with x >= -1 -> HARD_VERIFIED; without x >= -1 ("for all real numbers x") -> FALSIFIED at x=-4, n=3!
  const bernOk = planner.proveMathGoal(
    "prove Bernoulli's inequality (1 + x)^n >= 1 + n*x for all real x >= -1 and integer n >= 0",
  );
  assert.equal(bernOk.verdict, "HARD_VERIFIED");
  assert.match(bernOk.markdownSummary, /mathematical_induction\(n\)/);

  const bernBad = planner.proveMathGoal(
    "prove or disprove: (1 + x)^n >= 1 + n*x for all real numbers x and integer n >= 0",
  );
  assert.equal(bernBad.verdict, "FALSIFIED");
  assert.match(bernBad.markdownSummary, /x = -4, n = 3/);

  // 4. Multi-turn 0/1 Knapsack -> item index reconstruction
  const k1 = tryMultiTurnDiscourse({
    prompt: "write a python function `knapsack_01(weights, values, capacity)` returning the maximum total value",
    history: [],
  });
  assert.equal(k1?.route, "discourse:code_knapsack_01");
  execFileSync("python3", ["-I", "-c", k1.pythonCodeToVerify], { timeout: 1500 });

  const k2 = tryMultiTurnDiscourse({
    prompt: "now modify it to return `(max_value, chosen_indices)` reconstructing which item indices were picked",
    history: [
      { role: "user", text: "write knapsack_01" },
      { role: "assistant", text: k1.answer },
    ],
  });
  assert.equal(k2?.route, "discourse:code_knapsack_01_reconstruct");
  execFileSync("python3", ["-I", "-c", k2.pythonCodeToVerify], { timeout: 1500 });

  // 5. FenwickTree (BIT) & XSS vs CSRF
  const bit = tryMultiTurnDiscourse({
    prompt: "write a python `FenwickTree` (Binary Indexed Tree) class supporting `update(i, delta)`, `prefix_sum(i)`, and `range_sum(left, right)` in O(log n) time",
    history: [],
  });
  assert.equal(bit?.route, "discourse:code_fenwick_tree_bit");
  execFileSync("python3", ["-I", "-c", bit.pythonCodeToVerify], { timeout: 1500 });

  const csrf = tryMultiTurnDiscourse({
    prompt: "what is the difference between XSS and CSRF, and why doesn't CORS alone protect a cookie-authenticated POST endpoint from a cross-site HTML form CSRF attack?",
    history: [],
  });
  assert.equal(csrf?.route, "discourse:sec_xss_vs_csrf_and_cors");
});
