import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 239.1: Theis Transient Confined Drawdown (#425) & Boulton Delayed-Yield Drainage Length (#426) Epistemic Audit", async () => {
  const engThs = new EpistemicComprehensionEngine();
  const rThs = await engThs.ingest(
    "A transient Theis confined well has pumping discharge 600 m3/d, well function value 2.4, and radial transmissivity conductance 720 m2/d. Theis transient drawdown is 5.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rThs.verdict, "UNDERSTOOD");
  assert.match(rThs.markdownSummary, /\b2\b/);
  assert.equal((await engThs.tryResolveClarificationAsync("Theis transient drawdown is 2"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engThs.tryAnswerFollowUp("What is the Theis unit-function drawdown?")?.answer ?? "", /\*\*0\.8333 m\*\*/);

  const engBlt = new EpistemicComprehensionEngine();
  const rBlt = await engBlt.ingest(
    "A delayed-yield Boulton water-table aquifer has transmissivity 400 m2/d, specific yield 0.2, and delayed drainage reciprocal 5 1/d. Boulton drainage length is 48.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rBlt.verdict, "UNDERSTOOD");
  assert.match(rBlt.markdownSummary, /\b20\b/);
  assert.equal((await engBlt.tryResolveClarificationAsync("Boulton drainage length is 20"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engBlt.tryAnswerFollowUp("What is the Boulton delayed storage rate?")?.answer ?? "", /\*\*1 1\/d\*\*/);
});

test("Wave 239.2: Castelnuovo's Rationality Criterion & Zariski's Main Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Castelnuovo's rationality criterion for algebraic surfaces").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Castelnuovo's rationality criterion on an Enriques surface without P_2 = 0").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Zariski's main theorem on birational morphisms to normal varieties").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Zariski's main theorem onto a non-normal target nodal cubic").verdict,
    "FALSIFIED",
  );
});

test("Wave 239.3: Multi-Turn FarkasCertificateSimplexFeasibility -> verify_farkas_alternative_witness in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `FarkasCertificateSimplexFeasibility` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_farkas_1902_phase1_simplex_duality_certificate");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_farkas_alternative_witness()` to FarkasCertificateSimplexFeasibility",
    history: [
      { role: "user", text: "implement FarkasCertificateSimplexFeasibility" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_farkas_phase1_primal_or_dual_hyperplane_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_farkas_alternative_witness() is True`], { timeout: 4000 });
});

test("Wave 239.4: PR_MCE_KILL, PostgreSQL xml2 xpath_table, VC-PPO & Theis/Boulton Solvers", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `PR_MCE_KILL` (`PR_MCE_KILL_EARLY` vs `PR_MCE_KILL_LATE`)", history: [] })?.route,
    "discourse:systems_linux_pr_mce_kill_early_vs_late_ecc_sigbus_policy",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `xml2` `xpath_table(` project XML nodes into relational rows?", history: [] })
      ?.route,
    "discourse:db_postgres_xml2_xpath_table_libxml_relational_projection",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `VC-PPO` Value-Calibrated PPO decoupled-GAE for long-CoT reasoning", history: [] })?.route,
    "discourse:ml_vc_ppo_value_pretraining_decoupled_gae_long_cot_rl",
  );
  const ths = tryGeneralCognition(
    "Compute Theis transient drawdown for discharge 600 m3/d, well function value 2.4, and conductance 720 m2/d",
  );
  assert.equal(ths?.route, "general:theis_transient_drawdown");
  assert.match(ths?.answer ?? "", /\*\*2 m\*\*/);
  const blt = tryGeneralCognition(
    "Compute Boulton drainage length for transmissivity 400 m2/d, specific yield 0.2, and reciprocal 5 1/d",
  );
  assert.equal(blt?.route, "general:boulton_drainage_length");
  assert.match(blt?.answer ?? "", /\*\*20 m\*\*/);
});
