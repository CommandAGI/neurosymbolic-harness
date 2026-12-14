import assert from "node:assert/strict";
import test from "node:test";
import { execFileSync } from "node:child_process";

import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";

const KNOWN = new Set([
  "database", "primary", "failover", "replica", "dns", "record",
  "carrier", "frequency", "acoustic", "wavelength", "wave", "propagation", "speed",
]);
const isKnown = (w) => KNOWN.has(String(w || "").toLowerCase());

test("Wave 30: Transitive Modus Tollens contradiction & deduction QA + Wave Dispersion v=f*lambda conservation repair", async () => {
  // 1a. Modus Tollens contradiction: If A->B, B->C, ¬C, and A -> logical_contradiction!
  const engMtBad = new EpistemicComprehensionEngine();
  const repMtBad = await engMtBad.ingest(
    "If database primary fails, failover replica promotes. If failover replica promotes, DNS record updates. DNS record does not update. Database primary fails.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(repMtBad.verdict, "UNDERSTOOD");
  assert.ok(repMtBad.gaps.some((g) => g.kind === "logical_contradiction" && /Modus/i.test(g.detail)));

  // 1b. Valid Modus Tollens chain + closed-book follow-up QA ("did database primary fail?" -> No!)
  const engMtOk = new EpistemicComprehensionEngine();
  const repMtOk = await engMtOk.ingest(
    "If database primary fails, failover replica promotes. If failover replica promotes, DNS record updates. DNS record does not update.",
    { isKnownSymbol: isKnown },
  );
  assert.equal(repMtOk.verdict, "UNDERSTOOD");
  assert.ok(repMtOk.probes.some((p) => p.kind === "modus_tollens_chain_deduction" && p.passed === true));

  const qaMt = engMtOk.tryAnswerFollowUp("Based on that report, did database primary fail?");
  assert.equal(qaMt?.route, "comprehension:admitted_modus_tollens_or_ponens_query");
  assert.match(qaMt?.answer || "", /^\*\*No\*\*/);

  // 2. Wave equation v = f * lambda conservation (500 Hz * 0.68 m = 340 m/s != 410 m/s) -> Socratic repair -> UNDERSTOOD!
  const engWave = new EpistemicComprehensionEngine();
  const repWaveBad = await engWave.ingest(
    "Carrier frequency is 500 Hz. Acoustic wavelength is 0.68 m. Wave propagation speed is 410 m/s.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(repWaveBad.verdict, "UNDERSTOOD");
  assert.ok(repWaveBad.probes.some((p) => p.kind === "physical_law_conservation" && p.passed === false));

  const waveFixed = await engWave.tryResolveClarificationAsync("Wave propagation speed is 340 m/s");
  assert.equal(waveFixed?.handled, true);
  assert.equal(waveFixed?.report?.verdict, "UNDERSTOOD");
  assert.ok(waveFixed?.report?.probes.some((p) => p.kind === "physical_law_conservation" && p.passed === true));
});

test("Wave 30: Cantor Diagonalization & Nicomachus Sum-of-Cubes provers, Tarjan SCC -> Condensation DAG, KMP LPS search, Lamport vs Vector Clocks, LoRA, Haber-Bosch & Kelly Criterion", () => {
  const planner = new SoftHardProofPlanner();

  // 1. Cantor's diagonal theorem -> HARD_VERIFIED
  const cantor = planner.proveMathGoal(
    "prove Cantor's theorem that for any set S, there is no surjection from S onto its power set P(S)",
  );
  assert.equal(cantor.verdict, "HARD_VERIFIED");
  assert.match(cantor.markdownSummary, /cantor_diagonal_construction/);

  // 2. Nicomachus's sum of cubes 1^3 + 2^3 + ... + n^3 = (n*(n+1)/2)^2 -> HARD_VERIFIED
  const cubes = planner.proveMathGoal(
    "prove by induction that 1^3 + 2^3 + ... + n^3 = (n*(n + 1)/2)^2 for every positive integer n",
  );
  assert.equal(cubes.verdict, "HARD_VERIFIED");
  assert.match(cubes.markdownSummary, /mathematical_induction\(n\)/);

  // 3. Multi-turn Tarjan SCC -> Condensation DAG executed in python3 -I
  const t1 = tryMultiTurnDiscourse({
    prompt: "write a python function `tarjan_scc(graph)` returning the list of strongly connected components of a directed graph in O(V + E) time",
    history: [],
  });
  assert.equal(t1?.route, "discourse:code_tarjan_scc");
  execFileSync("python3", ["-I", "-c", t1.pythonCodeToVerify], { timeout: 1500 });

  const t2 = tryMultiTurnDiscourse({
    prompt: "now write `condense_scc_dag(graph)` using `tarjan_scc` to build the condensation DAG between component IDs",
    history: [
      { role: "user", text: "write tarjan_scc" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_tarjan_condensation_dag");
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { timeout: 1500 });

  // 4. KMP substring search executed in python3 -I
  const kmp = tryMultiTurnDiscourse({
    prompt: "write a python function `kmp_search(text, pattern)` returning all starting indices where pattern occurs in text in O(n + m) time using the KMP LPS table",
    history: [],
  });
  assert.equal(kmp?.route, "discourse:code_kmp_substring_search");
  execFileSync("python3", ["-I", "-c", kmp.pythonCodeToVerify], { timeout: 1500 });

  // 5. Lamport vs Vector Clocks, LoRA, Haber-Bosch, and Kelly Criterion
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "what is the difference between Lamport timestamps and Vector Clocks in distributed systems?",
      history: [],
    })?.route,
    "discourse:dist_lamport_vs_vector_clocks",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "how does LoRA (Low-Rank Adaptation) fine-tune a large model with <1% trainable parameters, why is B initialized to zero, and why zero extra latency?",
      history: [],
    })?.route,
    "discourse:ml_lora_low_rank_adaptation",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "in the exothermic Haber-Bosch reaction N2 + 3H2 <-> 2NH3, why do industrial reactors run at 400-500 C and 200 atm despite Le Chateliers principle?",
      history: [],
    })?.route,
    "discourse:chem_haber_bosch_kinetics_vs_equilibrium",
  );

  const kelly = tryGeneralCognition(
    "if i have a repeatable bet with a 60% chance of winning even money (1:1 payout) and 40% chance of losing my stake, what fraction of my bankroll should i wager according to the Kelly Criterion?",
  );
  assert.equal(kelly?.route, "general:kelly_criterion_sizing");
  assert.match(kelly?.answer || "", /20\.00%/);
});
