import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 306.1 (560TH EPISTEMIC FAMILY MILESTONE!!): Ergun Packed-Bed Drop (#559) & Washburn Capillary Penetration (#560!)", async () => {
  const engEg = new EpistemicComprehensionEngine();
  const rEg = await engEg.ingest(
    "A catalytic Ergun fixed-bed reactor has Blake-Kozeny viscous coefficient 120 kPa*s/m, Burke-Plummer inertial coefficient 80 kPa*s2/m2, and superficial gas speed 0.5 m/s. Ergun packed-bed pressure drop is 115.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rEg.verdict, "UNDERSTOOD");
  assert.match(rEg.markdownSummary, /80/);
  assert.equal((await engEg.tryResolveClarificationAsync("Ergun packed-bed pressure drop is 80"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engEg.tryAnswerFollowUp("What is the Ergun inertial Burke-Plummer share?")?.answer ?? "", /\*\*20 kPa\*\*/);

  const engWb = new EpistemicComprehensionEngine();
  const rWb = await engWb.ingest(
    "A wetting Washburn porous ceramic wick has capillary diffusivity coefficient 9 mm2/s and imbibition duration 16 s. Washburn capillary penetration is 18.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rWb.verdict, "UNDERSTOOD");
  assert.match(rWb.markdownSummary, /\b12\b/);
  assert.equal((await engWb.tryResolveClarificationAsync("Washburn capillary penetration is 12"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engWb.tryAnswerFollowUp("What is the Washburn squared penetration product?")?.answer ?? "", /\*\*144 mm2\*\*/);
});

test("Wave 306.2: Fano's Conditional-Entropy Inequality & Data-Processing Mutual-Information Inequality + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("Prove Fano's conditional-entropy error inequality").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("Prove Fano's inequality holds without the binary entropy term h_2(P_e)").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("Prove the data-processing mutual-information inequality").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("Prove the data-processing inequality holds without the Markov condition").verdict,
    "FALSIFIED",
  );
});

test("Wave 306.3: Multi-Turn ReedSolomonVandermondeErasure -> verify_rs_any_k_of_n_shard_reconstruction in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "Implement `ReedSolomonVandermondeErasure` in Python", history: [] });
  assert.ok(t1?.handled && t1.pythonCodeToVerify);
  const t2 = tryMultiTurnDiscourse({
    prompt: "Add `verify_rs_any_k_of_n_shard_reconstruction()` to ReedSolomonVandermondeErasure",
    history: [
      { role: "user", text: "Implement `ReedSolomonVandermondeErasure` in Python" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2?.handled && t2.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { stdio: "pipe" });
});

test("Wave 306.4: tcp_probe_threshold, PostgreSQL recovery_min_apply_delay, Titans Neural Memory & Direct Calculators", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does Linux `tcp_probe_threshold` stop PLPMTUD binary search?", history: [] })?.route,
    "discourse:systems_linux_tcp_probe_threshold_plpmtud_binary_search_convergence",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does PostgreSQL `recovery_min_apply_delay` protect against accidental DROP TABLE?", history: [] })?.route,
    "discourse:db_postgres_recovery_min_apply_delay_time_delayed_drop_table_standby",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does `titan_neural_memory` update deep long-term memory via gradient surprise?", history: [] })?.route,
    "discourse:ml_titans_surprise_momentum_gradient_test_time_neural_memory",
  );
  assert.match(
    tryGeneralCognition("Compute Ergun packed-bed pressure drop for Blake-Kozeny viscous coefficient 120 kPa*s/m, Burke-Plummer inertial coefficient 80 kPa*s2/m2, and superficial gas speed 0.5 m/s")?.answer ?? "",
    /\*\*80 kPa\*\*/,
  );
  assert.match(
    tryGeneralCognition("Compute Washburn capillary penetration for capillary diffusivity coefficient 9 mm2/s and imbibition duration 16 s")?.answer ?? "",
    /\*\*12 mm\*\*/,
  );
});
