import assert from "node:assert/strict";
import test from "node:test";
import { execFileSync } from "node:child_process";

import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";

const KNOWN = new Set([
  "rack", "power", "budget", "server", "alpha", "beta", "gamma", "vault", "unseals", "unseal",
  "hardware", "attestation", "passes", "pass", "cluster", "memory", "node",
]);
const isKnown = (w) => KNOWN.has(String(w || "").toLowerCase());

test("Wave 25: Multi-component additive resource budget conservation & Socratic repair + Necessary vs. Sufficient ('only if') asymmetry", async () => {
  // 1. Multi-component additive overrun: 450 W + 380 W + 260 W = 1090 W > 1 kW (1000 W) fails closed!
  const eng = new EpistemicComprehensionEngine();
  const repBad = await eng.ingest(
    "Maximum rack power budget is 1 kW. Server Alpha draws 450 W. Server Beta draws 380 W. Server Gamma draws 260 W.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(repBad.verdict, "UNDERSTOOD");
  assert.ok(repBad.gaps.some((g) => g.kind === "quantitative_inconsistency" && /1090 W/.test(g.detail)));

  // Interactive Socratic repair ("Server Gamma draws 120 W") -> 450 + 380 + 120 = 950 W <= 1000 W -> UNDERSTOOD!
  const fixed = await eng.tryResolveClarificationAsync("Server Gamma draws 120 W");
  assert.equal(fixed?.handled, true);
  assert.equal(fixed?.report?.verdict, "UNDERSTOOD");

  // 2. Necessary vs. Sufficient propositional logic ("The vault unseals only if hardware attestation passes.")
  const engNec = new EpistemicComprehensionEngine();
  const repNec = await engNec.ingest("The vault unseals only if hardware attestation passes.", {
    isKnownSymbol: isKnown,
  });
  assert.equal(repNec.verdict, "UNDERSTOOD");
  assert.ok(repNec.probes.some((p) => p.kind === "necessary_vs_sufficient_asymmetry" && p.passed === true));

  // Affirming necessary condition -> NOT guaranteed (rejects affirming-the-consequent!)
  const qaAffirm = engNec.tryAnswerFollowUp(
    "Based on that policy, if hardware attestation passes, is the vault guaranteed to unseal?",
  );
  assert.equal(qaAffirm?.route, "comprehension:admitted_necessary_non_sufficiency");
  assert.match(qaAffirm?.answer || "", /NOT guaranteed[\s\S]*necessary[\s\S]*not a sufficient/i);

  // Denying necessary condition -> contrapositive guarantees NOT!
  const qaContra = engNec.tryAnswerFollowUp("If hardware attestation fails, can the vault unseal?");
  assert.equal(qaContra?.route, "comprehension:admitted_necessary_contrapositive");
  assert.match(qaContra?.answer || "", /No[\s\S]*contrapositive/i);
});

test("Wave 25: Oresme Harmonic Series Divergence, Combinatorial Nullstellensatz Polynomial Identity Prover/Falsifier, Dijkstra Path Refactor & Systems/Quant", () => {
  const planner = new SoftHardProofPlanner();

  // 1. Harmonic series divergence -> HARD_VERIFIED; false convergence claim -> FALSIFIED
  const pHarm = planner.proveMathGoal("prove that the harmonic series 1 + 1/2 + 1/3 + 1/4 + ... diverges");
  assert.equal(pHarm.verdict, "HARD_VERIFIED");
  assert.match(pHarm.markdownSummary, /oresme_dyadic_grouping/i);

  const pHarmFalse = planner.proveMathGoal("prove that the harmonic series 1 + 1/2 + 1/3 + 1/4 + ... converges");
  assert.equal(pHarmFalse.verdict, "FALSIFIED");

  // 2. False polynomial identity (a + b)^2 = a^2 + b^2 -> FALSIFIED with exact counterexample;
  //    True polynomial identity (a + b)*(a - b) = a^2 - b^2 -> HARD_VERIFIED via Combinatorial Nullstellensatz!
  const pBadPoly = planner.proveMathGoal("prove or disprove: for all real numbers a and b, (a + b)^2 = a^2 + b^2");
  assert.equal(pBadPoly.verdict, "FALSIFIED");
  assert.match(pBadPoly.markdownSummary, /a = 1, b = 1/);

  const pGoodPoly = planner.proveMathGoal("prove or disprove: for all real numbers a and b, (a + b)*(a - b) = a^2 - b^2");
  assert.equal(pGoodPoly.verdict, "HARD_VERIFIED");
  assert.match(pGoodPoly.markdownSummary, /combinatorial_nullstellensatz_grid_certificate/i);

  // 3. Dijkstra shortest distances -> multi-turn shortest path node list reconstruction
  const d1 = tryMultiTurnDiscourse({
    prompt: "write a python function `dijkstra_shortest_paths(graph, start)` returning a dict of shortest distances from `start` using `heapq`",
    history: [],
  });
  assert.equal(d1?.route, "discourse:code_dijkstra_shortest_paths");
  execFileSync("python3", ["-I", "-c", d1.pythonCodeToVerify], { timeout: 1500 });

  const d2 = tryMultiTurnDiscourse({
    prompt: "now modify it so it also returns the actual shortest path node list from `start` to a `target` node",
    history: [
      { role: "user", text: "write dijkstra_shortest_paths(graph, start)" },
      { role: "assistant", text: d1.answer },
    ],
  });
  assert.equal(d2?.route, "discourse:code_dijkstra_reconstruct_path");
  execFileSync("python3", ["-I", "-c", d2.pythonCodeToVerify], { timeout: 1500 });

  // 4. Fencing tokens, CPU false sharing, road salt freezing-point depression, and team sprint hours consistency check
  const ft = tryMultiTurnDiscourse({
    prompt: "why is a distributed lock with a TTL lease unsafe against GC pauses without fencing tokens?",
    history: [],
  });
  assert.equal(ft?.route, "discourse:dist_locks_gc_fencing_tokens");

  const fs = tryMultiTurnDiscourse({
    prompt: "what is CPU cache false sharing across 64-byte cache lines in multithreaded C++ or Rust, and how do you fix it?",
    history: [],
  });
  assert.equal(fs?.route, "discourse:sys_cpu_false_sharing_cache_line");

  const salt = tryMultiTurnDiscourse({
    prompt: "why does adding salt to icy roads melt ice even when the air temperature is -5 C?",
    history: [],
  });
  assert.equal(salt?.route, "discourse:chem_freezing_point_depression_salt_ice");

  const sprint = tryMultiTurnDiscourse({
    prompt:
      "if i have a 12-person engineering team and 30% of our sprint time goes to flaky CI retries that waste 45 minutes per developer per day, how many engineering hours per 2-week sprint (10 workdays) do we lose?",
    history: [],
  });
  assert.equal(sprint?.route, "discourse:quant_team_sprint_hours_audit");
  assert.match(sprint.answer, /90[\s\S]*Premise Consistency Check[\s\S]*288 hours/);
});
