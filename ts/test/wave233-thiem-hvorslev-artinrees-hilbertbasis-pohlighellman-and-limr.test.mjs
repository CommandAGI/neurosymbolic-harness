import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 233.1: Thiem Confined Steady Pumping (#413) & Hvorslev Borehole Slug Conductivity (#414) Epistemic Audit", async () => {
  const engTm = new EpistemicComprehensionEngine();
  const rTm = await engTm.ingest(
    "A confined Thiem pumping well has aquifer transmissivity 120 m2/d, drawdown difference 4 m, and radial log resistance 0.8. Thiem steady pumping rate is 240.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rTm.verdict, "UNDERSTOOD");
  assert.match(rTm.markdownSummary, /\b600\b/);
  assert.equal((await engTm.tryResolveClarificationAsync("Thiem steady pumping rate is 600"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engTm.tryAnswerFollowUp("What is the Thiem specific capacity?")?.answer ?? "", /\*\*150 m2\/d\*\*/);

  const engHv = new EpistemicComprehensionEngine();
  const rHv = await engHv.ingest(
    "A piezometer Hvorslev slug test has casing radius 0.2 m, screen length 0.5 m, basic time lag 0.4 d, and intake shape factor 5. Hvorslev slug conductivity is 1.8.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rHv.verdict, "UNDERSTOOD");
  assert.match(rHv.markdownSummary, /0\.5/);
  assert.equal((await engHv.tryResolveClarificationAsync("Hvorslev slug conductivity is 0.5"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engHv.tryAnswerFollowUp("What is the Hvorslev casing cross-section factor?")?.answer ?? "", /\*\*0\.04 m2\*\*/);
});

test("Wave 233.2: Artin-Rees Lemma & Hilbert's Basis Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove the Artin-Rees lemma on I-adic filtrations over Noetherian rings").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove the Artin-Rees lemma over non-Noetherian rings in infinitely many variables").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Hilbert's basis theorem for polynomial rings over Noetherian rings").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Hilbert's basis theorem for polynomial rings in infinitely many indeterminates").verdict,
    "FALSIFIED",
  );
});

test("Wave 233.3: Multi-Turn PohligHellmanSmoothOrderDlog -> verify_pohlig_hellman_smooth_prime_dlog in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `PohligHellmanSmoothOrderDlog` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_pohlig_hellman_1978_prime_power_crt_discrete_log");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_pohlig_hellman_smooth_prime_dlog()` to PohligHellmanSmoothOrderDlog",
    history: [
      { role: "user", text: "implement PohligHellmanSmoothOrderDlog" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_pohlig_hellman_smooth_prime_crt_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_pohlig_hellman_smooth_prime_dlog() is True`], { timeout: 4000 });
});

test("Wave 233.4: PR_SET_KEEPCAPS, PostgreSQL refint, LIMR Less Is More for RL & Thiem/Hvorslev Solvers", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `PR_SET_KEEPCAPS` retaining permitted capabilities across setuid drop", history: [] })
      ?.route,
    "discourse:systems_linux_pr_set_keepcaps_retain_permitted_caps_across_uid_drop",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `refint` SPI C trigger enforce referential integrity?", history: [] })?.route,
    "discourse:db_postgres_spi_refint_check_primary_foreign_key_c_triggers",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `LIMR` Less Is More for RL learning-impact matching subsampling", history: [] })?.route,
    "discourse:ml_limr_less_is_more_for_rl_learning_impact_matching",
  );
  const tm = tryGeneralCognition(
    "Compute Thiem steady pumping rate for transmissivity 120 m2/d, drawdown difference 4 m, and radial resistance 0.8",
  );
  assert.equal(tm?.route, "general:thiem_pumping_rate");
  assert.match(tm?.answer ?? "", /\*\*600 m3\/d\*\*/);
  const hv = tryGeneralCognition(
    "Compute Hvorslev slug conductivity for radius 0.2 m, length 0.5 m, time lag 0.4 d, and shape factor 5",
  );
  assert.equal(hv?.route, "general:hvorslev_slug_conductivity");
  assert.match(hv?.answer ?? "", /\*\*0\.5 m\/d\*\*/);
});
