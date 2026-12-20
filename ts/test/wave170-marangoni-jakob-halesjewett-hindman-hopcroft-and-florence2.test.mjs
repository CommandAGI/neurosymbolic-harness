import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 170.1: Marangoni Number + Velocity Scale QA & Jakob Number + Latent Ratio QA", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest(
    "A thermocapillary liquid film has surface-tension gradient 0.0001 N/(m*K), length 0.02 m, temperature span 50 K, dynamic viscosity 0.001 Pa*s, and thermal diffusivity 0.0001 m^2/s. Marangoni number is 400.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /1000/);
  assert.equal((await eng.tryResolveClarificationAsync("Marangoni number is 1000"))?.report?.verdict, "UNDERSTOOD");
  assert.match(eng.tryAnswerFollowUp("What is the thermocapillary velocity scale?")?.answer ?? "", /5 m\/s/);

  const engJa = new EpistemicComprehensionEngine();
  const rJa = await engJa.ingest(
    "A boiling phase-change layer has specific heat 4.2 kJ/(kg*K), superheat 20 K, and latent heat 2100 kJ/kg. Jakob number is 0.2.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rJa.verdict, "UNDERSTOOD");
  assert.match(rJa.markdownSummary, /0\.04/);
  assert.equal((await engJa.tryResolveClarificationAsync("Jakob number is 0.04"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engJa.tryAnswerFollowUp("What is the latent-to-sensible ratio?")?.answer ?? "", /\*\*25\*\*/);
});

test("Wave 170.2: Hales–Jewett & Hindman's Finite-Sums Theorems + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove the Hales-Jewett theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove the Hales-Jewett theorem holds at dimension N = 1 for 2 colors and alphabet 2").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Hindman's finite-sums theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Hindman's theorem guarantees simultaneous monochromatic all finite sums and all finite products").verdict,
    "FALSIFIED",
  );
});

test("Wave 170.3: Multi-Turn HopcroftDFAMinimizer -> dfa_accepts_and_state_count in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `HopcroftDFAMinimizer` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_hopcroft_smaller_half_dfa_minimization");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `dfa_accepts_and_state_count(min_dfa, word)` to HopcroftDFAMinimizer",
    history: [
      { role: "user", text: "implement HopcroftDFAMinimizer" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_dfa_accepts_and_state_count");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    ["-I", "-c", `${code}\nt = {(0,'0'):1,(0,'1'):2,(1,'0'):1,(1,'1'):2,(2,'0'):1,(2,'1'):2}; m = HopcroftDFAMinimizer.minimize({0,1,2}, ['0','1'], t, 0, {2}); assert dfa_accepts_and_state_count(m, '0101') == (True, 2)`],
    { timeout: 4000 },
  );
});

test("Wave 170.4: Linux TCP_MAXSEG, EMQX 100M MQTT, Microsoft Florence-2 & Marangoni Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `TCP_MAXSEG` MSS clamping", history: [] })?.route,
    "discourse:systems_linux_tcp_maxseg_socket_mss_ceiling",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `EMQX` scale MQTT 5.0 topic tries across 100M connections?", history: [] })?.route,
    "discourse:db_emqx_erlang_mnesia_rlog_mqtt_topic_trie",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Microsoft `Florence-2` unified sequence-to-sequence vision tasks", history: [] })?.route,
    "discourse:ml_microsoft_florence2_unified_seq2seq_vision_foundation",
  );
  const cg = tryGeneralCognition(
    "Compute the Marangoni number for gradient 0.0001 N/(m*K), length 0.02 m, span 50 K, viscosity 0.001 Pa*s, and diffusivity 0.0001 m^2/s",
  );
  assert.equal(cg?.route, "general:marangoni_thermocapillary_number");
  assert.match(cg?.answer ?? "", /\*\*1000\*\*/);
});
