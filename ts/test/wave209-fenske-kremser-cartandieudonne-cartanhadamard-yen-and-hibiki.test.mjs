import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 209.1 (800th TS Test Milestone!): Fenske Minimum Stages + Separation QA & Kremser Solute Recovery + Slip QA", async () => {
  const engFe = new EpistemicComprehensionEngine();
  const rFe = await engFe.ingest(
    "A total-reflux Fenske fractionator has distillate mole fraction 0.9, bottoms mole fraction 0.1, and relative volatility 3. Fenske stage parameter is 1.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rFe.verdict, "UNDERSTOOD");
  assert.match(rFe.markdownSummary, /\b4\b/);
  assert.equal((await engFe.tryResolveClarificationAsync("Fenske stage parameter is 4"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engFe.tryAnswerFollowUp("What is the Fenske separation factor?")?.answer ?? "", /\*\*81\*\*/);

  const engKr = new EpistemicComprehensionEngine();
  const rKr = await engKr.ingest(
    "A countercurrent Kremser scrubber has absorption factor 3 and theoretical tray count 1. Kremser solute recovery is 0.35.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rKr.verdict, "UNDERSTOOD");
  assert.match(rKr.markdownSummary, /\b0\.75\b/);
  assert.equal((await engKr.tryResolveClarificationAsync("Kremser solute recovery is 0.75"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engKr.tryAnswerFollowUp("What is the Kremser unabsorbed slip fraction?")?.answer ?? "", /\*\*0\.25\*\*/);
});

test("Wave 209.2: Cartan-Dieudonne Reflection Generation Theorem & Cartan-Hadamard Universal Cover Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Cartan-Dieudonné's orthogonal reflection theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Cartan-Dieudonné's theorem holds for 4-dimensional over F_2").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove the Cartan-Hadamard universal cover theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove the Cartan-Hadamard theorem holds for positive sectional curvature like the round sphere S^n").verdict,
    "FALSIFIED",
  );
});

test("Wave 209.3: Multi-Turn YenKShortestLooplessPaths -> yen_cost_spread in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `YenKShortestLooplessPaths` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_yen_1971_spur_deviation_k_shortest_loopless_paths");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `yen_cost_spread(n, edges, src, dst, k)` to YenKShortestLooplessPaths",
    history: [
      { role: "user", text: "implement YenKShortestLooplessPaths" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_yen_k_shortest_cost_spread");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    [
      "-I",
      "-c",
      `${code}\ne = [(0,1,1),(1,3,2),(0,2,2),(2,3,2),(1,2,1)]\nassert yen_cost_spread(4, e, 0, 3, 3) == 1.0`,
    ],
    { timeout: 4000 },
  );
});

test("Wave 209.4: UDP_GRO, pg_freespacemap, Kyutai Hibiki & Direct Fenske / Kremser Solvers", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux socket option `UDP_GRO` QUIC receive coalescing", history: [] })?.route,
    "discourse:systems_linux_udp_gro_receive_coalescing_quic_cmsg",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `pg_freespacemap` index free page bytes in a binary max-heap?", history: [] })?.route,
    "discourse:db_postgres_pg_freespacemap_fsm_32byte_granularity_radix_max_heap",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `Kyutai Hibiki` simultaneous streaming speech-to-speech translation", history: [] })?.route,
    "discourse:ml_kyutai_hibiki_simultaneous_streaming_speech_to_speech_translation",
  );
  const cg = tryGeneralCognition(
    "Compute the Fenske minimum stage count for distillate mole fraction 0.9, bottoms mole fraction 0.1, and relative volatility 3",
  );
  assert.equal(cg?.route, "general:fenske_minimum_stages");
  assert.match(cg?.answer ?? "", /\*\*4\*\*/);
});
