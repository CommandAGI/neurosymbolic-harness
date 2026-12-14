import assert from "node:assert/strict";
import test from "node:test";
import { execFileSync } from "node:child_process";

import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { trySolveWordProblem } from "../dist/general-cognition.js";

const KNOWN = new Set([
  "emergency", "brake", "motor", "drive",
  "cart", "alpha", "beta", "mass", "initial", "final", "coupled", "velocity",
]);
const isKnown = (w) => KNOWN.has(String(w || "").toLowerCase());

test("Wave 38: Inhibitory Backward Modus Tollens ('P => ¬Q' + 'Q' |- '¬P') clash + QA & 1D Inelastic Momentum Conservation repair", async () => {
  // 1a. Inhibitory Modus Tollens contradiction: (P => ¬Q) & Q & P -> logical_contradiction!
  const engMtBad = new EpistemicComprehensionEngine();
  const repMtBad = await engMtBad.ingest(
    "If emergency brake activates, motor drive does not fire. Motor drive fires. Emergency brake activates.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(repMtBad.verdict, "UNDERSTOOD");
  assert.ok(repMtBad.gaps.some((g) => g.kind === "logical_contradiction"));

  // 1b. Valid Inhibitory Modus Tollens: (P => ¬Q) & Q -> UNDERSTOOD + modus_tollens_chain_deduction + QA ("did emergency brake activate?" -> No!)
  const engMtOk = new EpistemicComprehensionEngine();
  const repMtOk = await engMtOk.ingest(
    "If emergency brake activates, motor drive does not fire. Motor drive fires.",
    { isKnownSymbol: isKnown },
  );
  assert.equal(repMtOk.verdict, "UNDERSTOOD");
  assert.ok(repMtOk.probes.some((p) => p.kind === "modus_tollens_chain_deduction" && p.passed === true));

  const qaMt = engMtOk.tryAnswerFollowUp("Based on that report, did emergency brake activate?");
  assert.equal(qaMt?.route, "comprehension:admitted_modus_tollens_or_ponens_query");
  assert.match(qaMt?.answer || "", /^\*\*No\*\*/);

  // 2. 1D Inelastic Collision Momentum Conservation: (4 kg * 6 m/s + 2 kg * 0 m/s) / (4 + 2) = 4 m/s != 5 m/s + Socratic repair -> UNDERSTOOD!
  const engMom = new EpistemicComprehensionEngine();
  const repMomBad = await engMom.ingest(
    "Cart Alpha mass is 4 kg. Cart Alpha initial velocity is 6 m/s. Cart Beta mass is 2 kg. Cart Beta initial velocity is 0 m/s. Final coupled velocity is 5 m/s.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(repMomBad.verdict, "UNDERSTOOD");
  assert.ok(repMomBad.probes.some((p) => p.kind === "physical_law_conservation" && p.passed === false));

  const momFixed = await engMom.tryResolveClarificationAsync("Final coupled velocity is 4 m/s");
  assert.equal(momFixed?.handled, true);
  assert.equal(momFixed?.report?.verdict, "UNDERSTOOD");
  assert.ok(momFixed?.report?.probes.every((p) => p.passed === true));
});

test("Wave 38: Euler's Totient Theorem + Non-Coprime Obstruction, Finite Tree |E|=n-1, Aho-Corasick, Hierholzer, Dirty Ratios, UUIDv7, Ring Attention & Snell's Law", () => {
  const planner = new SoftHardProofPlanner();

  // 1. Euler's Totient Theorem (coprime HARD_VERIFIED; missing coprimality FALSIFIED!)
  const totOk = planner.proveMathGoal(
    "prove Eulers totient theorem that a^phi(n) is congruent to 1 mod n whenever gcd(a, n) = 1, and show why it fails when gcd(a, n) > 1",
  );
  assert.equal(totOk.verdict, "HARD_VERIFIED");
  assert.match(totOk.markdownSummary, /lagrange_theorem_on_unit_group/);

  const totBad = planner.proveMathGoal(
    "prove Eulers totient theorem that a^phi(n) is congruent to 1 mod n for all positive integers a and n",
  );
  assert.equal(totBad.verdict, "FALSIFIED");
  assert.match(totBad.markdownSummary, /non_coprime_divisor_obstruction/);

  // 2. Finite Tree Edge-Count Invariant (|E| = n - 1)
  const treePf = planner.proveMathGoal("prove by induction that every finite tree on n >= 1 vertices has exactly n - 1 edges");
  assert.equal(treePf.verdict, "HARD_VERIFIED");
  assert.match(treePf.markdownSummary, /maximal_simple_path_leaf_existence/);

  // 3. Aho-Corasick Multi-Pattern Automaton & Hierholzer Eulerian Path in python3 -I
  const ac = tryMultiTurnDiscourse({
    prompt: "write a python `AhoCorasick` class building a multi-pattern trie with BFS failure links and `search(text)`",
    history: [],
  });
  assert.equal(ac?.route, "discourse:code_aho_corasick_automaton");
  execFileSync("python3", ["-I", "-c", ac.pythonCodeToVerify], { timeout: 1500 });

  const ep = tryMultiTurnDiscourse({
    prompt: "write a python function `eulerian_path(edges)` finding a directed Eulerian path or circuit in O(E) time using Hierholzers algorithm",
    history: [],
  });
  assert.equal(ep?.route, "discourse:code_hierholzer_eulerian_path");
  execFileSync("python3", ["-I", "-c", ep.pythonCodeToVerify], { timeout: 1500 });

  // 4. Linux dirty ratios, UUIDv4 vs UUIDv7, Ring Attention (without FlashAttention hijack!), and Snell's Law
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "explain Linux page-cache writeback tuning: vm.dirty_background_ratio vs vm.dirty_ratio, and why hitting dirty_ratio causes synchronous write() latency spikes",
      history: [],
    })?.route,
    "discourse:sys_linux_dirty_page_writeback_ratios",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "why do random UUIDv4 primary keys thrash PostgreSQL or InnoDB B+ tree indexes compared to time-ordered UUIDv7 or Snowflake IDs?",
      history: [],
    })?.route,
    "discourse:db_uuidv4_vs_uuidv7_btree_locality",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "how does Ring Attention distribute million-token context sequences across GPUs by overlapping peer-to-peer KV-block transfers with FlashAttention online softmax?",
      history: [],
    })?.route,
    "discourse:ml_ring_attention_sequence_parallelism",
  );

  const snell = trySolveWordProblem(
    "using Snells law, a laser beam in glass (n1 = 1.52) hits a glass-water boundary (n2 = 1.33) at an angle of incidence of 45 degrees. what is the refracted angle and what is the critical angle for total internal reflection?",
  );
  assert.equal(snell?.route, "general:snells_law_and_critical_angle");
  assert.match(snell?.answer || "", /53\.91°[\s\S]*61\.04°/);
});
