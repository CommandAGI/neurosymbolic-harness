import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 271.1 (490TH EPISTEMIC FAMILY MILESTONE!!): Lever-Rule Phase Fraction (#489) & Sieverts Gas Solubility (#490)", async () => {
  const engLv = new EpistemicComprehensionEngine();
  const rLv = await engLv.ingest(
    "A two-phase Lever-rule eutectic solder alloy has bulk composition 38 wt%, alpha-phase composition 18 wt%, and beta-phase composition 68 wt%. Lever-rule beta phase fraction is 0.65.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rLv.verdict, "UNDERSTOOD");
  assert.match(rLv.markdownSummary, /0\.4/);
  assert.equal((await engLv.tryResolveClarificationAsync("Lever-rule beta phase fraction is 0.4"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engLv.tryAnswerFollowUp("What is the Lever-rule alpha phase fraction?")?.answer ?? "", /\*\*0\.6\*\*/);

  const engSv = new EpistemicComprehensionEngine();
  const rSv = await engSv.ingest(
    "A molten Sieverts titanium degassing bath has Sieverts solubility constant 15 ppm_per_sqrt_kpa and hydrogen partial pressure 16 kPa. Sieverts dissolved hydrogen concentration is 95.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rSv.verdict, "UNDERSTOOD");
  assert.match(rSv.markdownSummary, /60/);
  assert.equal((await engSv.tryResolveClarificationAsync("Sieverts dissolved hydrogen concentration is 60"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engSv.tryAnswerFollowUp("What is the Sieverts concentration at quadrupled partial pressure?")?.answer ?? "", /\*\*120 ppm\*\*/);
});

test("Wave 271.2: Green-Tao Primes in AP Theorem & Ellenberg-Gijswijt Cap-Set Bound + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(
    planner.proveMathGoal("prove the Green-Tao theorem on arbitrarily long arithmetic progressions in the primes").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Green-Tao theorem is a direct corollary of Szemeredi's theorem via positive prime density").verdict,
    "FALSIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Ellenberg-Gijswijt cap-set polynomial bound in F_3^n").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Ellenberg-Gijswijt cap-set bound allows cap sets in F_3^n can have size 3^n / poly(n)").verdict,
    "FALSIFIED",
  );
});

test("Wave 271.3: Multi-Turn AdmmLassoSplittingSolver -> verify_admm_lasso_kkt_subgradient in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `AdmmLassoSplittingSolver` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_boyd_2011_admm_lasso_proximal_splitting");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_admm_lasso_kkt_subgradient()` to AdmmLassoSplittingSolver",
    history: [
      { role: "user", text: "implement AdmmLassoSplittingSolver" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_admm_lasso_kkt_subgradient_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_admm_lasso_kkt_subgradient() is True`], { timeout: 4000 });
});

test("Wave 271.4: tcp_slow_start_after_idle, PostgreSQL gin_pending_list_limit, Adam-mini & Lever/Sieverts Calculators", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does Linux `tcp_slow_start_after_idle` affect persistent HTTP/2 keepalive cwnd?", history: [] })?.route,
    "discourse:systems_linux_tcp_slow_start_after_idle_persistent_keepalive_cwnd",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `gin_pending_list_limit` trigger foreground GIN fastupdate latency spikes?", history: [] })?.route,
    "discourse:db_postgres_gin_pending_list_limit_fastupdate_flush_latency_spike",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `Adam-mini` cut optimizer VRAM by 50% using Hessian block scalars?", history: [] })?.route,
    "discourse:ml_adam_mini_hessian_block_single_second_moment_50pct_vram",
  );
  const lv = tryGeneralCognition(
    "Compute Lever-rule beta phase fraction for bulk composition 38 wt%, alpha-phase composition 18 wt%, and beta-phase composition 68 wt%",
  );
  assert.equal(lv?.route, "general:lever_rule_phase_fraction");
  assert.match(lv?.answer ?? "", /\*\*0\.4\*\*/);
  const sv = tryGeneralCognition(
    "Compute Sieverts dissolved hydrogen concentration for Sieverts solubility constant 15 ppm_per_sqrt_kpa and hydrogen partial pressure 16 kPa",
  );
  assert.equal(sv?.route, "general:sieverts_gas_solubility");
  assert.match(sv?.answer ?? "", /\*\*60 ppm\*\*/);
});
