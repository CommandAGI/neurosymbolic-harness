import assert from "node:assert/strict";
import test from "node:test";
import { execFileSync } from "node:child_process";

import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { groundAffordancesAndRoles } from "../dist/structural/role-grounder.js";

const KNOWN = new Set([
  "primary", "fiber", "backup", "microwave", "carries", "traffic",
  "stock", "diluted", "solution", "concentration", "volume",
]);
const isKnown = (w) => KNOWN.has(String(w || "").toLowerCase());

test("Wave 33: Exclusive XOR ('Either A or B, but not both') clash + Modus Ponendo Tollens QA & Molar Dilution C1*V1=C2*V2 conservation repair", async () => {
  // 1a. Exclusive XOR violation: Either A or B, but not both + A active + B active -> logical_contradiction!
  const engXorBad = new EpistemicComprehensionEngine();
  const repXorBad = await engXorBad.ingest(
    "Either primary fiber or backup microwave carries traffic, but not both. Primary fiber is active. Backup microwave is active.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(repXorBad.verdict, "UNDERSTOOD");
  assert.ok(repXorBad.gaps.some((g) => g.kind === "logical_contradiction" && /Mutual-exclusion/i.test(g.detail)));

  // 1b. Valid Exclusive XOR + Modus Ponendo Tollens probe + QA ("is backup microwave active?" -> No!)
  const engXorOk = new EpistemicComprehensionEngine();
  const repXorOk = await engXorOk.ingest(
    "Either primary fiber or backup microwave carries traffic, but not both. Primary fiber is active.",
    { isKnownSymbol: isKnown },
  );
  assert.equal(repXorOk.verdict, "UNDERSTOOD");
  assert.ok(repXorOk.probes.some((p) => p.kind === "exclusive_xor_elimination" && p.passed === true));

  const qaXor = engXorOk.tryAnswerFollowUp("Based on that rule, is backup microwave active?");
  assert.equal(qaXor?.route, "comprehension:admitted_exclusive_xor_query");
  assert.match(qaXor?.answer || "", /^\*\*No\*\*/);

  // 2. Molar dilution C1*V1 = C2*V2 (2 mol/L * 25 mL / 0.5 mol/L = 100 mL != 150 mL) -> Socratic repair -> UNDERSTOOD!
  const engDil = new EpistemicComprehensionEngine();
  const repDilBad = await engDil.ingest(
    "Stock solution concentration is 2 mol/L. Stock solution volume is 25 mL. Diluted solution concentration is 0.5 mol/L. Diluted solution volume is 150 mL.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(repDilBad.verdict, "UNDERSTOOD");
  assert.ok(repDilBad.probes.some((p) => p.kind === "physical_law_conservation" && p.passed === false));

  const dilFixed = await engDil.tryResolveClarificationAsync("Diluted solution volume is 100 mL");
  assert.equal(dilFixed?.handled, true);
  assert.equal(dilFixed?.report?.verdict, "UNDERSTOOD");
  assert.ok(dilFixed?.report?.probes.some((p) => p.kind === "physical_law_conservation" && p.passed === true));
});

test("Wave 33: 4k+1 Primes & Erdos-Szekeres provers, SegmentTree -> LazySegmentTree, Edmonds-Karp max flow, DPLL parenthetical guard, LSM vs B+Tree, Anycast, DPO, Lenz's Law & Half-Life", () => {
  const planner = new SoftHardProofPlanner();

  // 1. Parenthetical English examples `(like RocksDB or Cassandra) and ...` MUST NOT trigger `logic.sat`!
  const rg = groundAffordancesAndRoles(
    "compare LSM-trees (like RocksDB or Cassandra) and B+ trees (like Postgres or InnoDB) across write amplification and compaction",
    {},
  );
  assert.ok(!rg.inferredDomainSignals.includes("logic.sat"));

  // 2. Infinitely many primes of form 4k + 1 -> quadratic Euclid (2*prod(S))^2 + 1 + Lagrange order 4
  const p4k1 = planner.proveMathGoal("prove that there are infinitely many prime numbers of the form 4k + 1");
  assert.equal(p4k1.verdict, "HARD_VERIFIED");
  assert.match(p4k1.markdownSummary, /lagrange_order_4_divisibility/);

  // 3. Erdos-Szekeres monotone subsequence theorem -> HARD_VERIFIED across all 120 permutations of {1..5}
  const es = planner.proveMathGoal(
    "prove the Erdos-Szekeres theorem that any sequence of n^2 + 1 distinct real numbers has a monotonic subsequence of length at least n + 1",
  );
  assert.equal(es.verdict, "HARD_VERIFIED");
  assert.match(es.markdownSummary, /pigeonhole_injection_on_2d_dp_labels/);

  // 4. Multi-turn SegmentTree -> LazySegmentTree & Edmonds-Karp Max Flow executed in python3 -I
  const st = tryMultiTurnDiscourse({
    prompt: "write a python `SegmentTree` class supporting point `update(idx, val)` and `range_sum(left, right)` in O(log n) time",
    history: [],
  });
  assert.equal(st?.route, "discourse:code_segment_tree");
  execFileSync("python3", ["-I", "-c", st.pythonCodeToVerify], { timeout: 1500 });

  const lst = tryMultiTurnDiscourse({
    prompt: "now extend it into a `LazySegmentTree` supporting `range_add(left, right, delta)` and `range_sum(left, right)` in O(log n) time using lazy propagation",
    history: [
      { role: "user", text: "write SegmentTree" },
      { role: "assistant", text: st.answer },
    ],
  });
  assert.equal(lst?.route, "discourse:code_lazy_segment_tree");
  execFileSync("python3", ["-I", "-c", lst.pythonCodeToVerify], { timeout: 1500 });

  const ek = tryMultiTurnDiscourse({
    prompt: "write a python function `edmonds_karp_max_flow(graph, source, sink)` computing maximum s-t network flow via BFS augmenting paths",
    history: [],
  });
  assert.equal(ek?.route, "discourse:code_edmonds_karp_max_flow");
  execFileSync("python3", ["-I", "-c", ek.pythonCodeToVerify], { timeout: 1500 });

  // 5. LSM vs B+Tree, BGP Anycast, DPO vs RLHF, Lenz's Law, and Half-Life Decay (20 mg & 30 hours)
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "compare LSM-trees (like RocksDB or Cassandra) and B+ trees (like Postgres or InnoDB) across write amplification, read amplification, range scans, and compaction",
      history: [],
    })?.route,
    "discourse:db_lsm_tree_vs_btree",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "how does BGP Anycast route traffic to the nearest edge server, and why doesnt TCP break mid-connection over Anycast?",
      history: [],
    })?.route,
    "discourse:net_bgp_anycast_and_tcp",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "how does DPO (Direct Preference Optimization) eliminate training a separate reward model compared to RLHF, and how does Z(x) cancel out?",
      history: [],
    })?.route,
    "discourse:ml_dpo_vs_rlhf_partition_cancellation",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "why does a strong magnet fall very slowly when dropped through a non-magnetic copper tube even though copper isnt ferromagnetic?",
      history: [],
    })?.route,
    "discourse:phys_lenz_law_eddy_current_copper_tube",
  );

  const hl = tryGeneralCognition(
    "if a drug has a biological half-life of 6 hours and a patient takes a 160 mg dose, how many mg remain after 18 hours and how many hours until less than 5 mg remains?",
  );
  assert.equal(hl?.route, "general:exponential_half_life_decay");
  assert.match(hl?.answer || "", /20 mg[\s\S]*30 hours/);
});
