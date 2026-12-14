import assert from "node:assert/strict";
import test from "node:test";
import { execFileSync } from "node:child_process";

import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { groundAffordancesAndRoles } from "../dist/structural/role-grounder.js";

const KNOWN = new Set([
  "module", "alpha", "beta",
  "branch", "resistance", "parallel", "equivalent",
]);
const isKnown = (w) => KNOWN.has(String(w || "").toLowerCase());

test("Wave 37: Symmetric Incompatibility ('A is incompatible with B') clash + QA & Parallel Resistor Network 1/R_eq=sum(1/R_i) conservation repair", async () => {
  // 1a. Incompatibility violation: Module Alpha is incompatible with Module Beta + both active -> logical_contradiction!
  const engIncBad = new EpistemicComprehensionEngine();
  const repIncBad = await engIncBad.ingest(
    "Module Alpha is incompatible with Module Beta. Module Alpha is active. Module Beta is active.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(repIncBad.verdict, "UNDERSTOOD");
  assert.ok(repIncBad.gaps.some((g) => g.kind === "logical_contradiction" && /Mutual-exclusion/i.test(g.detail)));

  // 1b. Valid incompatibility + Modus Ponendo Tollens probe + QA ("can Module Beta be active?" -> No!)
  const engIncOk = new EpistemicComprehensionEngine();
  const repIncOk = await engIncOk.ingest(
    "Module Alpha is incompatible with Module Beta. Module Alpha is active.",
    { isKnownSymbol: isKnown },
  );
  assert.equal(repIncOk.verdict, "UNDERSTOOD");
  assert.ok(repIncOk.probes.some((p) => p.kind === "exclusive_xor_elimination" && p.passed === true));

  const qaBeta = engIncOk.tryAnswerFollowUp("Based on that compatibility rule, can Module Beta be active?");
  assert.equal(qaBeta?.route, "comprehension:admitted_exclusive_xor_query");
  assert.match(qaBeta?.answer || "", /^\*\*No\*\*/);

  // 2. Parallel Resistor Equivalent Resistance 1/R_eq = 1/60 + 1/30 => 20 ohms != 45 ohms + Socratic repair -> UNDERSTOOD!
  const engRes = new EpistemicComprehensionEngine();
  const repResBad = await engRes.ingest(
    "Branch 1 resistance is 60 ohms. Branch 2 resistance is 30 ohms. Parallel equivalent resistance is 45 ohms.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(repResBad.verdict, "UNDERSTOOD");
  assert.ok(repResBad.probes.some((p) => p.kind === "physical_law_conservation" && p.passed === false));

  const resFixed = await engRes.tryResolveClarificationAsync("Parallel equivalent resistance is 20 ohms");
  assert.equal(resFixed?.handled, true);
  assert.equal(resFixed?.report?.verdict, "UNDERSTOOD");
  assert.ok(resFixed?.report?.probes.every((p) => p.passed === true));
});

test("Wave 37: 6k+5 Primes & Non-Coprime 6k+3 Falsifier, Inclusion-Exclusion, Convex Hull, Suffix+Kasai LCP -> Distinct Substrings, io_uring, Calvin, CFG & RC Time-Binding", () => {
  const planner = new SoftHardProofPlanner();

  // 1. RC role-grounder binds explicit `v_supply` ("5 V") and `time` ("2 ms")!
  const rgRc = groundAffordancesAndRoles(
    "an RC low-pass filter uses a 10 kohm resistor and a 100 nF capacitor driven by a 5 V step input. what is the capacitor voltage after 2 ms?",
    {},
  );
  assert.equal(rgRc.bindings.time, "2 ms");
  assert.equal(rgRc.bindings.v_supply, "5 V");

  // 2. Infinitely many primes of form 6k+5 -> HARD_VERIFIED (N = 6*prod(S)-1), whereas non-coprime 6k+3 -> FALSIFIED!
  const p6k5 = planner.proveMathGoal("prove that there are infinitely many prime numbers of the form 6k + 5 (congruent to 5 mod 6)");
  assert.equal(p6k5.verdict, "HARD_VERIFIED");
  assert.match(p6k5.markdownSummary, /modified_euclid_construction\(N = 6·∏S - 1\)/);

  const p6k3 = planner.proveMathGoal("prove that there are infinitely many prime numbers of the form 6k + 3");
  assert.equal(p6k3.verdict, "FALSIFIED");
  assert.match(p6k3.markdownSummary, /dirichlet_coprimality_obstruction/);

  // 3. 3-Set Principle of Inclusion-Exclusion -> HARD_VERIFIED
  const pie = planner.proveMathGoal(
    "prove the principle of inclusion-exclusion for three finite sets |A union B union C|",
  );
  assert.equal(pie.verdict, "HARD_VERIFIED");
  assert.match(pie.markdownSummary, /indicator_polynomial_expansion/);

  // 4. Convex Hull & Multi-Turn Suffix+LCP -> Count Distinct Substrings in python3 -I
  const hull = tryMultiTurnDiscourse({
    prompt: "write a python function `convex_hull(points)` computing the counter-clockwise 2D convex hull using Andrews monotone chain algorithm",
    history: [],
  });
  assert.equal(hull?.route, "discourse:code_monotone_chain_convex_hull");
  execFileSync("python3", ["-I", "-c", hull.pythonCodeToVerify], { timeout: 1500 });

  const sa1 = tryMultiTurnDiscourse({
    prompt: "write a python function `suffix_and_lcp_array(s)` computing the suffix array and Kasais O(n) LCP array",
    history: [],
  });
  assert.equal(sa1?.route, "discourse:code_suffix_and_lcp_array");
  execFileSync("python3", ["-I", "-c", sa1.pythonCodeToVerify], { timeout: 1500 });

  const sa2 = tryMultiTurnDiscourse({
    prompt: "now write `count_distinct_substrings(s)` using that suffix array and LCP array to count distinct non-empty substrings",
    history: [
      { role: "user", text: "write suffix_and_lcp_array" },
      { role: "assistant", text: sa1.answer },
    ],
  });
  assert.equal(sa2?.route, "discourse:code_suffix_lcp_distinct_substrings");
  execFileSync("python3", ["-I", "-c", sa2.pythonCodeToVerify], { timeout: 1500 });

  // 5. Linux io_uring vs epoll, Calvin vs 2PC, and Classifier-Free Guidance (CFG)
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "how does Linux io_uring reduce syscall and copy overhead compared to epoll + read/write using shared memory submission and completion ring buffers (SQ and CQ)?",
      history: [],
    })?.route,
    "discourse:sys_linux_io_uring_vs_epoll",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "how do deterministic distributed databases like Calvin eliminate Two-Phase Commit (2PC) lock waiting during transaction execution by agreeing on input log order beforehand?",
      history: [],
    })?.route,
    "discourse:dist_calvin_deterministic_vs_2pc",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "how does Classifier-Free Guidance (CFG) steer diffusion and flow-matching models without a separate classifier network, and why do very high guidance scales w >> 7 cause oversaturation artifacts?",
      history: [],
    })?.route,
    "discourse:ml_classifier_free_guidance_diffusion",
  );
});
