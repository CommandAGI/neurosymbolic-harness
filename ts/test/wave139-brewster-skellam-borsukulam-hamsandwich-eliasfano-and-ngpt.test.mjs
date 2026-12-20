import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 139.1: Brewster Polarization Angle + Refracted QA & Skellam Poisson-Difference Variance + Mean QA", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest(
    "Unpolarized light travels from medium of refractive index 1.0 into dielectric of refractive index 1.5. Brewster angle is 45 deg.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /56\.3099/);
  const rep1 = await eng.tryResolveClarificationAsync("Brewster angle is 56.3099 deg");
  assert.equal(rep1?.report?.verdict, "UNDERSTOOD");
  const qaRef = eng.tryAnswerFollowUp("What is the Brewster transmitted refracted angle?");
  assert.equal(qaRef?.route, "comprehension:admitted_brewster_refracted_angle_query");
  assert.match(qaRef?.answer ?? "", /33\.6901/);

  // Skellam(7, 3): catches subtraction trap Var = 7 - 3 = 4 instead of 7 + 3 = 10!
  const engSk = new EpistemicComprehensionEngine();
  const rSk = await engSk.ingest(
    "A Skellam distribution has first rate 7 and second rate 3. Skellam variance is 4.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rSk.verdict, "UNDERSTOOD");
  assert.match(rSk.markdownSummary, /10/);
  const repSk = await engSk.tryResolveClarificationAsync("Skellam variance is 10");
  assert.equal(repSk?.report?.verdict, "UNDERSTOOD");
  const qaSk = engSk.tryAnswerFollowUp("What is the Skellam mean?");
  assert.equal(qaSk?.route, "comprehension:admitted_skellam_mean_query");
  assert.match(qaSk?.answer ?? "", /4/);
});

test("Wave 139.2: Loomis-Whitney Projection Inequality & Stone-Tukey Ham-Sandwich Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove the Loomis-Whitney inequality").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove the Loomis-Whitney inequality with exponent d instead of d - 1").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove the Ham-Sandwich bisection theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove the Ham-Sandwich theorem for 3 disks in R^2").verdict,
    "FALSIFIED",
  );
});

test("Wave 139.3: Multi-Turn EliasFanoMonotone -> ef_next_geq in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "implement `EliasFanoMonotone` quasi-succinct monotone integer sequence in Python",
    history: [],
  });
  assert.equal(t1?.route, "discourse:code_elias_fano_monotone_sequence");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `ef_next_geq(ef, target)` to EliasFanoMonotone",
    history: [
      { role: "user", text: "implement EliasFanoMonotone" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_ef_next_geq");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    [
      "-I",
      "-c",
      `${code}\nef = EliasFanoMonotone([3, 10, 14, 29, 105]); assert ef_next_geq(ef, 15) == 29 and ef_next_geq(ef, 200) is None`,
    ],
    { timeout: 4000 },
  );
});

test("Wave 139.4: Linux RWF_ATOMIC, Mooncake Disaggregated KVCache, NVIDIA nGPT & Brewster Direct Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "how does Linux `RWF_ATOMIC` eliminate database doublewrite buffers?",
      history: [],
    })?.route,
    "discourse:systems_linux_rwf_atomic_nvme_untorn_database_writes",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "explain `Mooncake` disaggregated KVCache serving and TransferEngine",
      history: [],
    })?.route,
    "discourse:db_mooncake_kvcache_centric_disaggregated_serving",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "explain NVIDIA `nGPT` normalized transformer on the hypersphere",
      history: [],
    })?.route,
    "discourse:ml_ngpt_normalized_transformer_hypersphere_slerp",
  );
  const cg = tryGeneralCognition(
    "Compute Brewster's polarization angle from refractive index 1.0 to refractive index 1.5",
  );
  assert.equal(cg?.route, "general:brewster_polarization_angle");
  assert.match(cg?.answer ?? "", /56\.3099/);
});
