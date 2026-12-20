import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 175.1: Eötvös Number + Capillary Length QA & Roshko Number + Shedding Period QA", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest(
    "A rising gas bubble has density difference 1000 kg/m3, gravity 9.8 m/s^2, diameter 0.003 m, and surface tension 0.049 N/m. Eotvos number is 4.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /1\.8/);
  assert.equal((await eng.tryResolveClarificationAsync("Eotvos number is 1.8"))?.report?.verdict, "UNDERSTOOD");
  assert.match(eng.tryAnswerFollowUp("What is the capillary length?")?.answer ?? "", /0\.002236 m/);

  const engRo = new EpistemicComprehensionEngine();
  const rRo = await engRo.ingest(
    "A cylinder vortex street has shedding frequency 50 Hz, cylinder diameter 0.02 m, and kinematic viscosity 0.00002 m^2/s. Roshko number is 250.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rRo.verdict, "UNDERSTOOD");
  assert.match(rRo.markdownSummary, /1000/);
  assert.equal((await engRo.tryResolveClarificationAsync("Roshko number is 1000"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engRo.tryAnswerFollowUp("What is the vortex-shedding period?")?.answer ?? "", /0\.02 s/);
});

test("Wave 175.2: Myhill–Nerode & Parikh's Semilinear Theorems + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove the Myhill-Nerode theorem").verdict, "HARD_VERIFIED");
  assert.equal(planner.proveMathGoal("prove by Myhill-Nerode that a^n b^n is regular").verdict, "FALSIFIED");
  assert.equal(planner.proveMathGoal("prove Parikh's semilinear theorem").verdict, "HARD_VERIFIED");
  assert.equal(planner.proveMathGoal("prove by Parikh's theorem that a^(2^n) is context-free").verdict, "FALSIFIED");
});

test("Wave 175.3: Multi-Turn McIlroyAmericanFlagSort -> american_flag_lcp_histogram in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `McIlroyAmericanFlagSort` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_mcilroy_bostic_in_place_american_flag_radix_sort");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `american_flag_lcp_histogram(words)` to McIlroyAmericanFlagSort",
    history: [
      { role: "user", text: "implement McIlroyAmericanFlagSort" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_american_flag_lcp_histogram");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    ["-I", "-c", `${code}\nassert american_flag_lcp_histogram(['band', 'ban', 'apple', 'bandit']) == [0, 3, 4]`],
    { timeout: 4000 },
  );
});

test("Wave 175.4: Linux SO_PEEK_OFF, NanoMQ Lockless NNG Actors, LG EXAONE 3.5 & Eötvös Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `SO_PEEK_OFF` stateful MSG_PEEK cursor", history: [] })?.route,
    "discourse:systems_linux_so_peek_off_stateful_msg_peek_cursor",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `NanoMQ` scale lockless NNG actor threads for edge MQTT?", history: [] })?.route,
    "discourse:db_nanomq_nng_actor_lockless_edge_mqtt_broker",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain LG `EXAONE 3.5` long-context retrieval grounding", history: [] })?.route,
    "discourse:ml_lg_exaone_35_real_world_long_context_rag_grounding",
  );
  const cg = tryGeneralCognition(
    "Compute the Eotvos number for difference 1000 kg/m3, gravity 9.8 m/s^2, diameter 0.003 m, and tension 0.049 N/m",
  );
  assert.equal(cg?.route, "general:eotvos_bubble_buoyancy_number");
  assert.match(cg?.answer ?? "", /\*\*1\.8\*\*/);
});
