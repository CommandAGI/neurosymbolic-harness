import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 194.1: Blake-Kozeny Packed-Bed Reynolds + Ergun Friction QA & Hersey Lubrication Number + Stribeck Regime QA", async () => {
  const engBk = new EpistemicComprehensionEngine();
  const rBk = await engBk.ingest(
    "A packed catalyst column has fluid density 1000 kg/m3, superficial velocity 0.03 m/s, pellet diameter 0.004 m, dynamic viscosity 0.002 Pa*s, and bed void fraction 0.4. Blake-Kozeny Reynolds number is 40.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rBk.verdict, "UNDERSTOOD");
  assert.match(rBk.markdownSummary, /\b100\b/);
  assert.equal((await engBk.tryResolveClarificationAsync("Blake-Kozeny Reynolds number is 100"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engBk.tryAnswerFollowUp("What is the Ergun friction factor?")?.answer ?? "", /\*\*3\.25\*\*/);

  const engHe = new EpistemicComprehensionEngine();
  const rHe = await engHe.ingest(
    "A lubricated thrust pad has dynamic viscosity 0.4 Pa*s, rotational speed 50 rev/s, and nominal contact pressure 1000 Pa. Hersey number is 0.08.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rHe.verdict, "UNDERSTOOD");
  assert.match(rHe.markdownSummary, /0\.02/);
  assert.equal((await engHe.tryResolveClarificationAsync("Hersey number is 0.02"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engHe.tryAnswerFollowUp("What is the Stribeck lubrication regime?")?.answer ?? "", /full-film hydrodynamic/);
});

test("Wave 194.2: Niven's Rational Trigonometric Theorem & Bertrand's Postulate (Chebyshev/Erdos) + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Niven's trigonometric theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove by Niven's theorem that sin(45 degrees) is rational").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Bertrand's postulate").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Legendre's conjecture follows from Bertrand's postulate").verdict,
    "FALSIFIED",
  );
});

test("Wave 194.3: Multi-Turn BoyerMooreBadCharGoodSuffix -> boyer_moore_first_index_or_neg1 in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `BoyerMooreBadCharGoodSuffix` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_boyer_moore_1977_bad_char_and_good_suffix_string_search");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `boyer_moore_first_index_or_neg1(text, pattern)` to BoyerMooreBadCharGoodSuffix",
    history: [
      { role: "user", text: "implement BoyerMooreBadCharGoodSuffix" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_boyer_moore_first_index_or_neg1");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    ["-I", "-c", `${code}\nassert boyer_moore_first_index_or_neg1('HERE IS A SIMPLE EXAMPLE', 'EXAMPLE') == 17`],
    { timeout: 4000 },
  );
});

test("Wave 194.4: Linux TCP_CORK, pg_auto_failover, AllenAI TULU 3 RLVR & Hersey Direct Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `TCP_CORK` explicit packet frame coalescing", history: [] })?.route,
    "discourse:systems_linux_tcp_cork_explicit_mss_frame_coalescing_with_sendfile",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `pg_auto_failover` coordinate primary-secondary monitor state machines?", history: [] })?.route,
    "discourse:db_pg_auto_failover_monitor_keeper_fsm_synchronous_standby_ha",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `AllenAI` `TÜLU 3` open RLVR post-training recipe", history: [] })?.route,
    "discourse:ml_allenai_tulu_3_open_sft_dpo_and_rlvr_verifiable_rewards_recipe",
  );
  const cg = tryGeneralCognition("Compute the Hersey number for viscosity 0.4 Pa*s, speed 50 rev/s, and pressure 1000 Pa");
  assert.equal(cg?.route, "general:hersey_lubrication_number");
  assert.match(cg?.answer ?? "", /\*\*0\.02\*\*/);
});
