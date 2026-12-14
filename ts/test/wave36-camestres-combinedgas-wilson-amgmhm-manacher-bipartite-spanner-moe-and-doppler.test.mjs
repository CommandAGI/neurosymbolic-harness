import assert from "node:assert/strict";
import test from "node:test";
import { execFileSync } from "node:child_process";

import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";

const KNOWN = new Set([
  "whale", "mammal", "fish",
  "initial", "final", "gas", "pressure", "volume", "temperature",
]);
const isKnown = (w) => KNOWN.has(String(w || "").toLowerCase());

test("Wave 36: Figure-II Camestres ('Every S is M. No P is M.') clash + QA & Combined Ideal Gas Law P1*V1/T1=P2*V2/T2 conservation repair (without false Boyle trigger!)", async () => {
  // 1a. Camestres contradiction: Every whale is a mammal + No fish is a mammal + Every whale is a fish -> logical_contradiction!
  const engCamBad = new EpistemicComprehensionEngine();
  const repCamBad = await engCamBad.ingest(
    "Every whale is a mammal. No fish is a mammal. Every whale is a fish.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(repCamBad.verdict, "UNDERSTOOD");
  assert.ok(repCamBad.gaps.some((g) => g.kind === "logical_contradiction"));

  // 1b. Valid Camestres + closed-book probe + follow-up QA ("is a whale a fish?" -> No!)
  const engCamOk = new EpistemicComprehensionEngine();
  const repCamOk = await engCamOk.ingest(
    "Every whale is a mammal. No fish is a mammal.",
    { isKnownSymbol: isKnown },
  );
  assert.equal(repCamOk.verdict, "UNDERSTOOD");
  assert.ok(repCamOk.probes.some((p) => p.kind === "camestres_shared_predicate_exclusion" && p.passed === true));

  const qaFish = engCamOk.tryAnswerFollowUp("Based on that passage, is a whale a fish?");
  assert.equal(qaFish?.route, "comprehension:admitted_camestres_exclusion_query");
  assert.match(qaFish?.answer || "", /^\*\*No\*\*[\s\S]*Camestres/);

  // 2. Combined Ideal Gas Law P1*V1/T1 = P2*V2/T2 (2 bar * 6 L / 300 K == 4 bar * 4.5 L / 450 K != 7 L) + Socratic repair -> UNDERSTOOD!
  const engComb = new EpistemicComprehensionEngine();
  const repCombBad = await engComb.ingest(
    "Initial gas pressure is 2 bar. Initial gas volume is 6 L. Initial gas temperature is 300 K. Final gas pressure is 4 bar. Final gas temperature is 450 K. Final gas volume is 7 L.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(repCombBad.verdict, "UNDERSTOOD");
  assert.ok(repCombBad.probes.some((p) => p.kind === "physical_law_conservation" && p.passed === false));

  const combFixed = await engComb.tryResolveClarificationAsync("Final gas volume is 4.5 L");
  assert.equal(combFixed?.handled, true);
  assert.equal(combFixed?.report?.verdict, "UNDERSTOOD");
  assert.ok(combFixed?.report?.probes.every((p) => p.passed === true));
});

test("Wave 36: Wilson's Theorem & AM-GM-HM provers, Manacher O(n) -> palindrome count, Kuhn bipartite matching, Spanner TrueTime, MoE routing collapse & Acoustic Doppler", () => {
  const planner = new SoftHardProofPlanner();

  // 1. Wilson's theorem (p-1)! ≡ -1 (mod p) + composite n=6 check & full AM-GM-HM inequality chain
  const wilson = planner.proveMathGoal(
    "prove Wilsons theorem that for every prime p, (p - 1)! is congruent to -1 mod p, and show it fails for composite n = 6",
  );
  assert.equal(wilson.verdict, "HARD_VERIFIED");
  assert.match(wilson.markdownSummary, /finite_field_inverse_pairing[\s\S]*composite_divisor_absorption/);

  const amgmhm = planner.proveMathGoal(
    "prove the AM-GM-HM inequality chain (a + b) / 2 >= sqrt(a * b) >= 2 * a * b / (a + b) for all positive real numbers a, b > 0",
  );
  assert.equal(amgmhm.verdict, "HARD_VERIFIED");
  assert.match(amgmhm.markdownSummary, /reciprocal_am_gm_duality/);

  // 2. Multi-turn Manacher O(n) -> count_palindromic_substrings & Kuhn Bipartite Matching in python3 -I
  const man1 = tryMultiTurnDiscourse({
    prompt: "write a python function `manacher_longest_palindrome(s)` finding the longest palindromic substring in strictly O(n) linear time using Manachers center-mirroring algorithm",
    history: [],
  });
  assert.equal(man1?.route, "discourse:code_manacher_longest_palindrome");
  execFileSync("python3", ["-I", "-c", man1.pythonCodeToVerify], { timeout: 1500 });

  const man2 = tryMultiTurnDiscourse({
    prompt: "now write `count_palindromic_substrings(s)` counting all palindromic substrings in strictly O(n) time using Manachers radius array",
    history: [
      { role: "user", text: "write manacher_longest_palindrome" },
      { role: "assistant", text: man1.answer },
    ],
  });
  assert.equal(man2?.route, "discourse:code_manacher_count_palindromes");
  execFileSync("python3", ["-I", "-c", man2.pythonCodeToVerify], { timeout: 1500 });

  const bip = tryMultiTurnDiscourse({
    prompt: "write a python function `max_bipartite_matching(num_left, num_right, edges)` returning the maximum matching cardinality and matched pairs in a bipartite graph",
    history: [],
  });
  assert.equal(bip?.route, "discourse:code_max_bipartite_matching");
  execFileSync("python3", ["-I", "-c", bip.pythonCodeToVerify], { timeout: 1500 });

  // 3. Spanner TrueTime, MoE Routing Collapse & Load Balancing, and Acoustic Doppler Shift (767.09 Hz vs 643.70 Hz)
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "how does Google Spanner use TrueTime GPS + atomic clock uncertainty bounds [earliest, latest] and commit-wait to achieve external consistency across global datacenters?",
      history: [],
    })?.route,
    "discourse:dist_spanner_truetime_commit_wait",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "in Mixture-of-Experts (MoE) Transformers, why does naive top-k router training suffer from expert routing collapse, and how do auxiliary load-balancing loss and capacity factors work?",
      history: [],
    })?.route,
    "discourse:ml_moe_routing_collapse_and_load_balancing",
  );

  const dop = tryGeneralCognition(
    "an ambulance siren emits a 700 Hz tone while approaching a stationary observer at 30 m/s (speed of sound 343 m/s). what frequency does the observer hear as it approaches versus after it passes and recedes at 30 m/s?",
  );
  assert.equal(dop?.route, "general:acoustic_doppler_shift");
  assert.match(dop?.answer || "", /767\.09 Hz[\s\S]*643\.70 Hz/);
});
