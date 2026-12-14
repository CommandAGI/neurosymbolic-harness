import assert from "node:assert/strict";
import test from "node:test";
import { execFileSync } from "node:child_process";

import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { trySolveWordProblem } from "../dist/general-cognition.js";

const KNOWN = new Set([
  "reactor", "scram", "control", "rod", "primary", "pump",
  "heater", "current", "resistance", "dissipated", "power",
]);
const isKnown = (w) => KNOWN.has(String(w || "").toLowerCase());

test("Wave 39: Destructive Dilemma ('(P=>Q) ∧ (P=>S) ∧ (¬Q ∨ ¬S) |- ¬P') clash + QA & Joule Heating P=I^2*R conservation repair", async () => {
  // 1a. Destructive Dilemma contradiction: (P => Q) & (P => S) & (¬Q v ¬S) & P -> logical_contradiction!
  const engDdBad = new EpistemicComprehensionEngine();
  const repDdBad = await engDdBad.ingest(
    "If reactor scram activates, control rod inserts. If reactor scram activates, primary pump trips. Either control rod does not insert or primary pump does not trip. Reactor scram activates.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(repDdBad.verdict, "UNDERSTOOD");
  assert.ok(repDdBad.gaps.some((g) => g.kind === "logical_contradiction" && /Destructive Dilemma/i.test(g.detail)));

  // 1b. Valid Destructive Dilemma -> UNDERSTOOD + destructive_dilemma_contrapositive probe + QA ("did reactor scram activate?" -> No!)
  const engDdOk = new EpistemicComprehensionEngine();
  const repDdOk = await engDdOk.ingest(
    "If reactor scram activates, control rod inserts. If reactor scram activates, primary pump trips. Either control rod does not insert or primary pump does not trip.",
    { isKnownSymbol: isKnown },
  );
  assert.equal(repDdOk.verdict, "UNDERSTOOD");
  assert.ok(repDdOk.probes.some((p) => p.kind === "destructive_dilemma_contrapositive" && p.passed === true));

  const qaDd = engDdOk.tryAnswerFollowUp("Based on that incident report, did reactor scram activate?");
  assert.equal(qaDd?.route, "comprehension:admitted_destructive_dilemma_query");
  assert.match(qaDd?.answer || "", /^\*\*No\*\*/);

  // 2. Joule Heating Resistive Power Conservation: (3 A)^2 * 10 ohms = 90 W != 120 W + Socratic repair -> UNDERSTOOD!
  const engJoule = new EpistemicComprehensionEngine();
  const repJouleBad = await engJoule.ingest(
    "Heater current is 3 A. Heater resistance is 10 ohms. Dissipated power is 120 W.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(repJouleBad.verdict, "UNDERSTOOD");
  assert.ok(repJouleBad.probes.some((p) => p.kind === "physical_law_conservation" && p.passed === false));

  const jouleFixed = await engJoule.tryResolveClarificationAsync("Dissipated power is 90 W");
  assert.equal(jouleFixed?.handled, true);
  assert.equal(jouleFixed?.report?.verdict, "UNDERSTOOD");
  assert.ok(jouleFixed?.report?.probes.every((p) => p.passed === true));
});

test("Wave 39: CRT + Falsifier, Lagrange Subgroup Order, Dinic -> Min s-t Cut, Z-Algorithm, x86-64 Page Walk/TLB Shootdown, Raft ReadIndex, PagedAttention & Henderson-Hasselbalch", () => {
  const planner = new SoftHardProofPlanner();

  // 1. Chinese Remainder Theorem (coprime HARD_VERIFIED; missing coprimality FALSIFIED!)
  const crtOk = planner.proveMathGoal(
    "prove the Chinese Remainder Theorem that x = a1 (mod m1) and x = a2 (mod m2) has a unique solution modulo m1 * m2 whenever gcd(m1, m2) = 1",
  );
  assert.equal(crtOk.verdict, "HARD_VERIFIED");
  assert.match(crtOk.markdownSummary, /bezout_idempotent_construction/);

  const crtBad = planner.proveMathGoal(
    "prove the Chinese Remainder Theorem that x = a1 (mod m1) and x = a2 (mod m2) has a solution for all positive moduli m1 and m2",
  );
  assert.equal(crtBad.verdict, "FALSIFIED");
  assert.match(crtBad.markdownSummary, /non_coprime_crt_parity_obstruction/);

  // 2. Lagrange's Subgroup Order Theorem (|H| divides |G|)
  const lagOk = planner.proveMathGoal(
    "prove Lagranges theorem that for every finite group G and subgroup H of G, the order of subgroup H divides the order of G",
  );
  assert.equal(lagOk.verdict, "HARD_VERIFIED");
  assert.match(lagOk.markdownSummary, /left_coset_equivalence_partition/);

  // 3. Multi-Turn Dinic's Max Flow -> Minimum s-t Cut + Z-Algorithm in python3 -I
  const d1 = tryMultiTurnDiscourse({
    prompt: "write a python function `dinic_max_flow(n, edges, source, sink)` computing maximum flow using Dinics level-graph and blocking-flow algorithm",
    history: [],
  });
  assert.equal(d1?.route, "discourse:code_dinic_max_flow");
  execFileSync("python3", ["-I", "-c", d1.pythonCodeToVerify], { timeout: 1500 });

  const d2 = tryMultiTurnDiscourse({
    prompt: "now write `min_st_cut(n, edges, source, sink)` using residual reachability to extract the minimum s-t cut `(max_flow, reachable_s, cut_edges)`",
    history: [
      { role: "user", text: "write dinic_max_flow" },
      { role: "assistant", text: d1.answer },
    ],
  });
  assert.equal(d2?.route, "discourse:code_dinic_min_st_cut");
  execFileSync("python3", ["-I", "-c", d2.pythonCodeToVerify], { timeout: 1500 });

  const zAlg = tryMultiTurnDiscourse({
    prompt: "write a python `z_array(s)` and `z_pattern_search(text, pattern)` implementing the linear-time O(n) Z-algorithm",
    history: [],
  });
  assert.equal(zAlg?.route, "discourse:code_z_algorithm_linear_search");
  execFileSync("python3", ["-I", "-c", zAlg.pythonCodeToVerify], { timeout: 1500 });

  // 4. x86-64 Page-Table Walk / HugePages / TLB Shootdown, Raft ReadIndex / LeaseRead, PagedAttention, and Henderson-Hasselbalch
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "explain x86-64 4-level page-table walks on a TLB miss, how 2 MiB HugePages expand TLB reach, and why munmap triggers multi-core IPI TLB shootdowns",
      history: [],
    })?.route,
    "discourse:sys_x86_page_walk_hugepages_tlb_shootdown",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "why can a network-partitioned Raft leader serve stale reads from local memory, and how do ReadIndex and LeaseRead guarantee linearizable reads without disk fsync?",
      history: [],
    })?.route,
    "discourse:dist_raft_readindex_and_leaseread",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "how does PagedAttention in vLLM eliminate GPU KV-cache memory fragmentation using virtual-memory block tables and Copy-on-Write prefix sharing?",
      history: [],
    })?.route,
    "discourse:ml_paged_attention_vllm_kv_blocks",
  );

  const buf = trySolveWordProblem(
    "using the Henderson-Hasselbalch equation, what is the pH of a 1 L buffer solution containing 0.20 M acetic acid (pKa = 4.76) and 0.50 M sodium acetate, and what is the pH after adding 0.05 mol HCl?",
  );
  assert.equal(buf?.route, "general:henderson_hasselbalch_buffer_ph");
  assert.match(buf?.answer || "", /5\.16[\s\S]*5\.02/);
});
