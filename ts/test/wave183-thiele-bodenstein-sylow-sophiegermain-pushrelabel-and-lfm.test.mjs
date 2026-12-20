import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 183.1: Porous Catalyst Thiele Modulus + Effectiveness QA & Bodenstein Number + Tanks-in-Series QA", async () => {
  const engTh = new EpistemicComprehensionEngine();
  const rTh = await engTh.ingest(
    "A porous catalyst slab has half-thickness 0.002 m, first-order rate constant 90 1/s, and effective pore diffusivity 0.00001 m2/s. Thiele modulus is 2.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rTh.verdict, "UNDERSTOOD");
  assert.match(rTh.markdownSummary, /\b6\b/);
  assert.equal((await engTh.tryResolveClarificationAsync("Thiele modulus is 6"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engTh.tryAnswerFollowUp("What is the Thiele effectiveness factor?")?.answer ?? "", /0\.1667/);

  const engBo = new EpistemicComprehensionEngine();
  const rBo = await engBo.ingest(
    "A tubular packed-bed reactor has interstitial velocity 0.4 m/s, bed length 3 m, and axial dispersion coefficient 0.02 m2/s. Bodenstein number is 24.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rBo.verdict, "UNDERSTOOD");
  assert.match(rBo.markdownSummary, /\b60\b/);
  assert.equal((await engBo.tryResolveClarificationAsync("Bodenstein number is 60"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engBo.tryAnswerFollowUp("What is the Bodenstein tanks-in-series count?")?.answer ?? "", /\*\*30\*\*/);
});

test("Wave 183.2: Sylow's p-Subgroup Theorems & Sophie Germain's Fermat Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Sylow's p-subgroup theorems").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove by Sylow's theorems the converse of Lagrange that every divisor d of |G| has a subgroup").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Sophie Germain's Fermat theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove by Sophie Germain's theorem that a^4 + 4*b^4 is prime for all integers a, b > 1").verdict,
    "FALSIFIED",
  );
});

test("Wave 183.3: Multi-Turn GoldbergTarjanPushRelabelMaxFlow -> push_relabel_min_st_cut in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `GoldbergTarjanPushRelabelMaxFlow` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_goldberg_tarjan_1988_fifo_push_relabel_preflow_max_flow");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `push_relabel_min_st_cut(n, edges, s, t)` to GoldbergTarjanPushRelabelMaxFlow",
    history: [
      { role: "user", text: "implement GoldbergTarjanPushRelabelMaxFlow" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_push_relabel_min_st_cut");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    [
      "-I",
      "-c",
      `${code}\ne = [(0,1,16),(0,2,13),(1,2,10),(2,1,4),(1,3,12),(3,2,9),(2,4,14),(4,3,7),(3,5,20),(4,5,4)]; fl, s_set = push_relabel_min_st_cut(6, e, 0, 5); assert fl == 23 and 0 in s_set and 5 not in s_set`,
    ],
    { timeout: 4000 },
  );
});

test("Wave 183.4: Linux TCP_AO, pg_analytics CustomScan, Liquid AI LFM & Thiele/Bodenstein Solvers", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `TCP_AO` RFC 5925 cryptographic MAC key rollover", history: [] })?.route,
    "discourse:systems_linux_tcp_ao_rfc5925_hitless_bgp_mac_key_rollover",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `pg_analytics` accelerate vectorized CustomScan queries?", history: [] })?.route,
    "discourse:db_pg_analytics_vectorized_parquet_iceberg_fdw_pushdown",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `Liquid AI` `LFM` liquid foundation dynamical operator architecture", history: [] })?.route,
    "discourse:ml_liquid_ai_lfm_input_dependent_linear_dynamical_featurizer",
  );
  const cgTh = tryGeneralCognition(
    "Compute the Thiele modulus for half-thickness 0.002 m, rate constant 90 1/s, and diffusivity 0.00001 m2/s",
  );
  assert.equal(cgTh?.route, "general:thiele_catalyst_modulus");
  assert.match(cgTh?.answer ?? "", /\*\*6\*\*/);
  const cgBo = tryGeneralCognition(
    "Compute the Bodenstein number for velocity 0.4 m/s, length 3 m, and dispersion coefficient 0.02 m2/s",
  );
  assert.equal(cgBo?.route, "general:bodenstein_axial_dispersion_number");
  assert.match(cgBo?.answer ?? "", /\*\*60\*\*/);
});
