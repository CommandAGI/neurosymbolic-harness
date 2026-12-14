import assert from "node:assert/strict";
import test from "node:test";
import { execFileSync } from "node:child_process";

import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";

const KNOWN = new Set([
  "node", "alpha", "beta", "gamma",
  "initial", "final", "gas", "pressure", "volume",
]);
const isKnown = (w) => KNOWN.has(String(w || "").toLowerCase());

test("Wave 32: Symmetric & transitive equivalence DSU closure clash + QA & Isothermal Boyle's Law P1*V1=P2*V2 conservation repair", async () => {
  // 1a. Equivalence clash: Alpha ≡ Beta, Beta ≡ Gamma, Alpha ≢ Gamma -> logical_contradiction!
  const engEqBad = new EpistemicComprehensionEngine();
  const repEqBad = await engEqBad.ingest(
    "Node Alpha is equivalent to Node Beta. Node Beta is equivalent to Node Gamma. Node Alpha is not equivalent to Node Gamma.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(repEqBad.verdict, "UNDERSTOOD");
  assert.ok(repEqBad.gaps.some((g) => g.kind === "logical_contradiction" && /Equivalence/i.test(g.detail)));

  // 1b. Valid equivalence chain + symmetry & transitivity QA ("is Node Gamma equivalent to Node Alpha?" -> Yes!)
  const engEqOk = new EpistemicComprehensionEngine();
  const repEqOk = await engEqOk.ingest(
    "Node Alpha is equivalent to Node Beta. Node Beta is equivalent to Node Gamma.",
    { isKnownSymbol: isKnown },
  );
  assert.equal(repEqOk.verdict, "UNDERSTOOD");
  assert.ok(repEqOk.probes.some((p) => p.kind === "symmetric_transitive_equivalence" && p.passed === true));

  const qaEq = engEqOk.tryAnswerFollowUp("Based on that spec, is Node Gamma equivalent to Node Alpha?");
  assert.equal(qaEq?.route, "comprehension:admitted_equivalence_closure_query");
  assert.match(qaEq?.answer || "", /^\*\*Yes\*\*/);

  // 2. Isothermal Boyle's law P1*V1 = P2*V2 (2 bar * 15 L / 6 bar = 5 L != 8 L) -> Socratic repair -> UNDERSTOOD!
  const engBoyle = new EpistemicComprehensionEngine();
  const repBoyleBad = await engBoyle.ingest(
    "Initial gas pressure is 2 bar. Initial gas volume is 15 L. Final gas pressure is 6 bar. Final gas volume is 8 L.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(repBoyleBad.verdict, "UNDERSTOOD");
  assert.ok(repBoyleBad.probes.some((p) => p.kind === "physical_law_conservation" && p.passed === false));

  const boyleFixed = await engBoyle.tryResolveClarificationAsync("Final gas volume is 5 L");
  assert.equal(boyleFixed?.handled, true);
  assert.equal(boyleFixed?.report?.verdict, "UNDERSTOOD");
  assert.ok(boyleFixed?.report?.probes.some((p) => p.kind === "physical_law_conservation" && p.passed === true));
});

test("Wave 32: K_5 & K_{3,3} non-planarity, 4k+3 primes N=4*prod-1, Bellman-Ford -> negative cycle, Longest Palindromic Substring, 2PC, sendfile, GQA KV-cache, Bohr effect & Amdahl's Law", () => {
  const planner = new SoftHardProofPlanner();

  // 1. K_5 and K_{3,3} non-planarity via Euler's formula -> HARD_VERIFIED
  const k5 = planner.proveMathGoal("prove that the complete graph K_5 (5 vertices, 10 edges) is non-planar using Euler's formula V - E + F = 2");
  assert.equal(k5.verdict, "HARD_VERIFIED");
  assert.match(k5.markdownSummary, /2E >= 3F/);

  const k33 = planner.proveMathGoal("prove that K_{3,3} is non-planar using Euler's formula");
  assert.equal(k33.verdict, "HARD_VERIFIED");
  assert.match(k33.markdownSummary, /2E >= 4F/);

  // 2. Infinitely many primes of the form 4k + 3 -> MUST use N = 4*prod(S) - 1, NOT plain Euclid N = prod(S) + 1!
  const p4k3 = planner.proveMathGoal("prove that there are infinitely many prime numbers of the form 4k + 3");
  assert.equal(p4k3.verdict, "HARD_VERIFIED");
  assert.match(p4k3.markdownSummary, /4·∏S - 1/);

  // 3. Multi-turn Bellman-Ford -> find_negative_cycle + longest_palindromic_substring executed in python3 -I
  const bf1 = tryMultiTurnDiscourse({
    prompt: "write a python function `bellman_ford(n, edges, src)` computing shortest distances in a directed graph with negative edge weights",
    history: [],
  });
  assert.equal(bf1?.route, "discourse:code_bellman_ford");
  execFileSync("python3", ["-I", "-c", bf1.pythonCodeToVerify], { timeout: 1500 });

  const bf2 = tryMultiTurnDiscourse({
    prompt: "now write `find_negative_cycle(n, edges)` that extracts and returns the actual list of vertices forming a negative-weight cycle",
    history: [
      { role: "user", text: "write bellman_ford" },
      { role: "assistant", text: bf1.answer },
    ],
  });
  assert.equal(bf2?.route, "discourse:code_bellman_ford_negative_cycle");
  execFileSync("python3", ["-I", "-c", bf2.pythonCodeToVerify], { timeout: 1500 });

  const lps = tryMultiTurnDiscourse({
    prompt: "write a python function `longest_palindromic_substring(s)` returning the longest palindromic substring of s",
    history: [],
  });
  assert.equal(lps?.route, "discourse:code_longest_palindromic_substring");
  execFileSync("python3", ["-I", "-c", lps.pythonCodeToVerify], { timeout: 1500 });

  // 4. 2PC vs Raft/Paxos, zero-copy sendfile, KV cache & GQA, Hemoglobin Bohr effect, and Amdahl's Law
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "why is Two-Phase Commit (2PC) a blocking protocol if the coordinator crashes after sending PREPARE, and how do Raft or Paxos avoid blocking?",
      history: [],
    })?.route,
    "discourse:dist_2pc_blocking_vs_consensus",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "how does Linux zero-copy sendfile() avoid user-space buffer copies and context switches compared to a normal read() + write() loop?",
      history: [],
    })?.route,
    "discourse:sys_linux_zerocopy_sendfile",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "how much GPU memory does the KV cache use in FP16, and how does Grouped-Query Attention (GQA) reduce KV cache size compared to Multi-Head Attention (MHA)?",
      history: [],
    })?.route,
    "discourse:ml_kv_cache_and_gqa",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "what is the Bohr effect in hemoglobin, and why does high CO2 / low pH in exercising muscle shift the oxygen dissociation curve to the right?",
      history: [],
    })?.route,
    "discourse:bio_hemoglobin_bohr_effect",
  );

  const amd = tryGeneralCognition(
    "by Amdahls Law, if 80% of a program can be parallelized and 20% is strictly serial, what is the speedup on 16 CPU cores and the maximum possible speedup with infinite cores?",
  );
  assert.equal(amd?.route, "general:amdahls_law_speedup");
  assert.match(amd?.answer || "", /4\.00x[\s\S]*5\.00x/);
});
