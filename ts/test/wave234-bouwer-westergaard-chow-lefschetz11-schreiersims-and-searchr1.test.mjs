import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 234.1 (900TH TYPESCRIPT TEST MILESTONE!!): Bouwer-Rice Slug (#415) & Westergaard Stratified Stress (#416)", async () => {
  const engBw = new EpistemicComprehensionEngine();
  const rBw = await engBw.ingest(
    "An unconfined Bouwer standpipe test has standpipe radius 0.2 m, effective screen length 0.5 m, Bouwer geometry factor 4, and log recovery slope 2.5 1/d. Bouwer recovery conductivity is 1.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rBw.verdict, "UNDERSTOOD");
  assert.match(rBw.markdownSummary, /0\.4/);
  assert.equal((await engBw.tryResolveClarificationAsync("Bouwer recovery conductivity is 0.4"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engBw.tryAnswerFollowUp("What is the Bouwer normalized decay rate?")?.answer ?? "", /\*\*10 1\/d\*\*/);

  const engWg = new EpistemicComprehensionEngine();
  const rWg = await engWg.ingest(
    "A stratified Westergaard soil foundation has surface point load 400 kN, overburden depth 5 m, and Westergaard influence factor 0.32. Westergaard vertical foundation stress is 12.4.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rWg.verdict, "UNDERSTOOD");
  assert.match(rWg.markdownSummary, /5\.12/);
  assert.equal(
    (await engWg.tryResolveClarificationAsync("Westergaard vertical foundation stress is 5.12"))?.report?.verdict,
    "UNDERSTOOD",
  );
  assert.match(engWg.tryAnswerFollowUp("What is the Westergaard depth-scaled load?")?.answer ?? "", /\*\*16 kPa\*\*/);
});

test("Wave 234.2: Chow's Analytic-to-Algebraic Theorem & Lefschetz (1,1)-Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Chow's theorem on closed analytic subvarieties of projective space").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Chow's theorem in non-compact affine complex space C^2").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove the Lefschetz (1,1)-theorem on integral Hodge classes").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove the Lefschetz (1,1)-theorem extends to integral Hodge classes in higher codimension").verdict,
    "FALSIFIED",
  );
});

test("Wave 234.3: Multi-Turn SchreierSimsPermutationGroupOrder -> verify_schreier_sims_alternating_and_dihedral in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `SchreierSimsPermutationGroupOrder` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_schreier_sims_stabilizer_chain_permutation_group_order");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_schreier_sims_alternating_and_dihedral()` to SchreierSimsPermutationGroupOrder",
    history: [
      { role: "user", text: "implement SchreierSimsPermutationGroupOrder" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_schreier_sims_s4_a4_d5_order_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_schreier_sims_alternating_and_dihedral() is True`], { timeout: 4000 });
});

test("Wave 234.4: PR_CAP_AMBIENT, PostgreSQL timetravel, Search-R1 & Bouwer/Westergaard Solvers", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `PR_CAP_AMBIENT` (`PR_CAP_AMBIENT_RAISE`) across execve", history: [] })?.route,
    "discourse:systems_linux_pr_cap_ambient_non_setuid_execve_capability_inheritance",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `timetravel` SPI trigger maintain validity intervals?", history: [] })?.route,
    "discourse:db_postgres_spi_timetravel_bitemporal_validity_interval_trigger",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `Search-R1` multi-turn interleaved search RLVR with retrieved-token masking", history: [] })
      ?.route,
    "discourse:ml_search_r1_multi_turn_interleaved_retrieval_token_masked_rlvr",
  );
  const bw = tryGeneralCognition(
    "Compute Bouwer recovery conductivity for radius 0.2 m, length 0.5 m, geometry factor 4, and slope 2.5 1/d",
  );
  assert.equal(bw?.route, "general:bouwer_rice_conductivity");
  assert.match(bw?.answer ?? "", /\*\*0\.4 m\/d\*\*/);
  const wg = tryGeneralCognition(
    "Compute Westergaard vertical foundation stress for point load 400 kN, depth 5 m, and influence factor 0.32",
  );
  assert.equal(wg?.route, "general:westergaard_vertical_stress");
  assert.match(wg?.answer ?? "", /\*\*5\.12 kPa\*\*/);
});
