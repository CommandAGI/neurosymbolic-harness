import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 285.1: Kerr Nonlinear B-Integral (#517) & Spitzer Plasma Resistivity (#518)", async () => {
  const engKr = new EpistemicComprehensionEngine();
  const rKr = await engKr.ingest(
    "A chirped-pulse Kerr sapphire amplifier rod has wavenumber factor 6, nonlinear Kerr index 0.02, peak pulse irradiance 25, and medium path length 0.8 m. Kerr nonlinear B-integral is 3.9.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rKr.verdict, "UNDERSTOOD");
  assert.match(rKr.markdownSummary, /2\.4/);
  assert.equal((await engKr.tryResolveClarificationAsync("Kerr nonlinear B-integral is 2.4"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engKr.tryAnswerFollowUp("What is the Kerr nonlinear refractive index increment?")?.answer ?? "", /\*\*0\.5\*\*/);

  const engSp = new EpistemicComprehensionEngine();
  const rSp = await engSp.ingest(
    "A fully-ionized Spitzer deuterium plasma column has Spitzer constant 0.5, effective ion charge 2, Coulomb logarithm 16, and electron temperature 4 eV. Spitzer plasma resistivity is 4.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rSp.verdict, "UNDERSTOOD");
  assert.match(rSp.markdownSummary, /\b2\b/);
  assert.equal((await engSp.tryResolveClarificationAsync("Spitzer plasma resistivity is 2"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engSp.tryAnswerFollowUp("What is the Spitzer electrical plasma conductivity?")?.answer ?? "", /\*\*0\.5\*\*/);
});

test("Wave 285.2: Blackwell's Approachability Theorem & Aumann's Agreement Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(
    planner.proveMathGoal("prove Blackwell's approachability theorem for vector-payoff repeated games").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Blackwell's approachability theorem shows the halfspace condition suffices for non-convex target sets").verdict,
    "FALSIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Aumann's agreement theorem under common priors").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Aumann's agreement theorem holds without a common prior").verdict,
    "FALSIFIED",
  );
});

test("Wave 285.3: Multi-Turn BaumWelchForwardBackward -> verify_forward_backward_marginal_consistency in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `BaumWelchForwardBackward` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_baum_welch_log_sum_exp_forward_backward");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_forward_backward_marginal_consistency()` to BaumWelchForwardBackward",
    history: [
      { role: "user", text: "implement BaumWelchForwardBackward" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_baum_welch_forward_backward_marginal_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_forward_backward_marginal_consistency() is True`], { timeout: 4000 });
});

test("Wave 285.4: tcp_reordering, PostgreSQL enable_partitionwise_join, SCAM Optimizer & Direct Calculators", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does Linux `tcp_reordering` raise dupthresh under packet spraying?", history: [] })?.route,
    "discourse:systems_linux_tcp_reordering_dynamic_dupthresh_packet_spraying",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `enable_partitionwise_join` keep per-partition Hash Joins inside work_mem?", history: [] })?.route,
    "discourse:db_postgres_enable_partitionwise_join_co_partitioned_hash_memory",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `SCAM optimizer` compress adaptive momentum in rotated gradient subspaces?", history: [] })?.route,
    "discourse:ml_scam_subspace_compressed_adaptive_momentum_llm",
  );
  const kr = tryGeneralCognition(
    "Compute Kerr nonlinear B-integral for wavenumber factor 6, Kerr index 0.02, pulse irradiance 25, and path length 0.8 m",
  );
  assert.equal(kr?.route, "general:kerr_nonlinear_b_integral");
  assert.match(kr?.answer ?? "", /\*\*2\.4 rad\*\*/);
  const sp = tryGeneralCognition(
    "Compute Spitzer plasma resistivity for Spitzer constant 0.5, ion charge 2, Coulomb logarithm 16, and electron temperature 4 eV",
  );
  assert.equal(sp?.route, "general:spitzer_plasma_resistivity");
  assert.match(sp?.answer ?? "", /\*\*2\*\*/);
});
