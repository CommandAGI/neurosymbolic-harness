import assert from "node:assert/strict";
import test from "node:test";
import { execFileSync } from "node:child_process";

import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { groundAffordancesAndRoles } from "../dist/structural/role-grounder.js";

const KNOWN = new Set([
  "primary", "secondary", "sensor", "safety", "valve",
  "initial", "final", "gas", "volume", "temperature",
]);
const isKnown = (w) => KNOWN.has(String(w || "").toLowerCase());

test("Wave 35: Constructive Dilemma ('Either A or B fires; A->C; B->C') clash + proof-by-cases QA & Charles's Law V1/T1=V2/T2 Kelvin conservation repair", async () => {
  // 1a. Proof-by-cases contradiction: (A v B) & (A -> C) & (B -> C) & ~C => logical_contradiction!
  const engDilBad = new EpistemicComprehensionEngine();
  const repDilBad = await engDilBad.ingest(
    "Either primary sensor or secondary sensor fires. If primary sensor fires, safety valve closes. If secondary sensor fires, safety valve closes. Safety valve does not close.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(repDilBad.verdict, "UNDERSTOOD");
  assert.ok(
    repDilBad.gaps.some(
      (g) => g.kind === "logical_contradiction" && /Constructive Dilemma|disjunction contradiction/i.test(g.detail),
    ),
  );

  // 1b. Consistent Constructive Dilemma + closed-book probe + follow-up QA ("does the safety valve close?" -> Yes!)
  const engDilOk = new EpistemicComprehensionEngine();
  const repDilOk = await engDilOk.ingest(
    "Either primary sensor or secondary sensor fires. If primary sensor fires, safety valve closes. If secondary sensor fires, safety valve closes.",
    { isKnownSymbol: isKnown },
  );
  assert.equal(repDilOk.verdict, "UNDERSTOOD");
  assert.ok(repDilOk.probes.some((p) => p.kind === "constructive_dilemma_proof_by_cases" && p.passed === true));

  const qaValve = engDilOk.tryAnswerFollowUp("Based on that safety spec, does the safety valve close?");
  assert.equal(qaValve?.route, "comprehension:admitted_constructive_dilemma_query");
  assert.match(qaValve?.answer || "", /^\*\*Yes\*\*/);

  // 2. Charles's Law V1/T1 = V2/T2 in Kelvin (4 L at 300 K heated to 450 K => 6 L, NOT 8 L!) + Socratic repair -> UNDERSTOOD!
  const engCh = new EpistemicComprehensionEngine();
  const repChBad = await engCh.ingest(
    "Initial gas volume is 4 L. Initial gas temperature is 300 K. Final gas temperature is 450 K. Final gas volume is 8 L.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(repChBad.verdict, "UNDERSTOOD");
  assert.ok(repChBad.probes.some((p) => p.kind === "physical_law_conservation" && p.passed === false));

  const chFixed = await engCh.tryResolveClarificationAsync("Final gas volume is 6 L");
  assert.equal(chFixed?.handled, true);
  assert.equal(chFixed?.report?.verdict, "UNDERSTOOD");
  assert.ok(chFixed?.report?.probes.some((p) => p.kind === "physical_law_conservation" && p.passed === true));
});

test("Wave 35: GCD*LCM & Basel <2 provers, Circular Kadane, Rabin-Karp -> multi-pattern, Bloom/Cuckoo deletion, Speculative Decoding, Michaelis-Menten guard & Put-Call Parity", () => {
  const planner = new SoftHardProofPlanner();

  // 1. Qualitative Michaelis-Menten inhibition comparison must NOT trigger numeric RK4 defaults (`biology.kinetics`)!
  const rgBio = groundAffordancesAndRoles(
    "in Michaelis-Menten enzyme kinetics, how do competitive inhibition and non-competitive inhibition affect V_max and K_m differently?",
    {},
  );
  assert.ok(!rgBio.inferredDomainSignals.includes("biology.kinetics"));

  // 2. GCD * LCM = a * b (625/625 pairs + 3-variable counterexample (2,2,2)) & Basel 1/n^2 < 2
  const gcdRep = planner.proveMathGoal(
    "prove that for any two positive integers a and b, gcd(a, b) * lcm(a, b) = a * b, and test whether gcd(a, b, c) * lcm(a, b, c) = a * b * c holds for three positive integers",
  );
  assert.equal(gcdRep.verdict, "HARD_VERIFIED");
  assert.match(gcdRep.markdownSummary, /three_var_refutation|\(2, 2, 2\)/);

  const baselRep = planner.proveMathGoal(
    "prove that the sum of reciprocals of squares 1 + 1/4 + 1/9 + ... + 1/n^2 converges and is strictly less than 2 for all N >= 2",
  );
  assert.equal(baselRep.verdict, "HARD_VERIFIED");
  assert.match(baselRep.markdownSummary, /telescoping_majorant/);

  // 3. Circular Kadane + Multi-turn Rabin-Karp -> Multi-pattern Rabin-Karp in python3 -I
  const circ = tryMultiTurnDiscourse({
    prompt: "write a python function `max_subarray_circular(nums)` returning the maximum sum of a non-empty circular subarray in O(n) time",
    history: [],
  });
  assert.equal(circ?.route, "discourse:code_max_subarray_circular");
  execFileSync("python3", ["-I", "-c", circ.pythonCodeToVerify], { timeout: 1500 });

  const rk1 = tryMultiTurnDiscourse({
    prompt: "write a python function `rabin_karp_search(text, pattern)` returning all starting indices using a rolling polynomial hash",
    history: [],
  });
  assert.equal(rk1?.route, "discourse:code_rabin_karp_search");
  execFileSync("python3", ["-I", "-c", rk1.pythonCodeToVerify], { timeout: 1500 });

  const rk2 = tryMultiTurnDiscourse({
    prompt: "now extend it into `rabin_karp_multi(text, patterns)` returning a dict mapping each pattern to its list of match start indices",
    history: [
      { role: "user", text: "write rabin_karp_search" },
      { role: "assistant", text: rk1.answer },
    ],
  });
  assert.equal(rk2?.route, "discourse:code_rabin_karp_multi");
  execFileSync("python3", ["-I", "-c", rk2.pythonCodeToVerify], { timeout: 1500 });

  // 4. Bloom vs Counting/Cuckoo deletion, Speculative Decoding, Michaelis-Menten Inhibition, and Put-Call Parity ($14.38)
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "why cant you delete an element from a standard Bloom filter without risking false negatives, and how do Counting Bloom filters and Cuckoo filters solve deletion?",
      history: [],
    })?.route,
    "discourse:ds_bloom_deletion_vs_counting_and_cuckoo",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "how does speculative decoding with a small draft model q(x) and large target model p(x) guarantee the exact same output distribution as sampling from p(x) alone?",
      history: [],
    })?.route,
    "discourse:ml_speculative_decoding_lossless_proof",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "in Michaelis-Menten enzyme kinetics, how do competitive inhibition and non-competitive inhibition affect V_max and K_m differently?",
      history: [],
    })?.route,
    "discourse:bio_michaelis_menten_inhibition_comparison",
  );

  const pcp = tryGeneralCognition(
    "using put-call parity with continuous compounding, if a non-dividend stock trades at $105, a 1-year European put with strike $100 trades at $4.50, and the risk-free rate is 5%, what is the no-arbitrage price of the 1-year European call?",
  );
  assert.equal(pcp?.route, "general:put_call_parity_pricing");
  assert.match(pcp?.answer || "", /\$14\.38/);
});
