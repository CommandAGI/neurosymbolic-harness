import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 147.1: Manning Open-Channel Velocity + Discharge QA & Discrete-Weibull Survival + Zero-Mass QA", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest(
    "An open trapezoidal canal with Manning roughness 0.02 has hydraulic radius 1 m and bed slope 0.0016. Canal flow velocity is 3.5 m/s.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /2 m\/s/);
  const rep1 = await eng.tryResolveClarificationAsync("Canal flow velocity is 2 m/s");
  assert.equal(rep1?.report?.verdict, "UNDERSTOOD");
  const qaQ = eng.tryAnswerFollowUp("For area 12 m^2, what is the Manning volumetric discharge?");
  assert.equal(qaQ?.route, "comprehension:admitted_manning_discharge_query");
  assert.match(qaQ?.answer ?? "", /24/);

  const engDw = new EpistemicComprehensionEngine();
  const rDw = await engDw.ingest(
    "A discrete-Weibull distribution with base survival 0.5 and shape 2 is evaluated at step 2. Discrete-Weibull survival is 25%.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rDw.verdict, "UNDERSTOOD");
  assert.match(rDw.markdownSummary, /6\.25%/);
  const repDw = await engDw.tryResolveClarificationAsync("Discrete-Weibull survival is 6.25%");
  assert.equal(repDw?.report?.verdict, "UNDERSTOOD");
  const qaDw = engDw.tryAnswerFollowUp("What is the discrete-Weibull zero-step failure probability?");
  assert.equal(qaDw?.route, "comprehension:admitted_discrete_weibull_zero_mass_query");
  assert.match(qaDw?.answer ?? "", /50%/);
});

test("Wave 147.2: Krein-Milman Extreme-Point Theorem & Bauer-Fike Eigenvalue Perturbation + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove the Krein-Milman theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove the Krein-Milman theorem for the closed unit ball of L1([0,1])").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove the Bauer-Fike eigenvalue perturbation theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove the Bauer-Fike theorem holds without condition number min |mu - lambda| <= ||E|| for every matrix")
      .verdict,
    "FALSIFIED",
  );
});

test("Wave 147.3: Multi-Turn DeterministicSkipList -> dsl_range_query in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "implement Munro-Papadakis `DeterministicSkipList` 1-2-3 skip list in Python",
    history: [],
  });
  assert.equal(t1?.route, "discourse:code_munro_papadakis_deterministic_skip_list");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `dsl_range_query(dsl, lo, hi)` to DeterministicSkipList",
    history: [
      { role: "user", text: "implement DeterministicSkipList" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_dsl_range_query");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    ["-I", "-c", `${code}\ndsl = DeterministicSkipList()\nfor v in [25, 5, 15, 35, 10, 20]: dsl.insert(v)\nassert dsl_range_query(dsl, 10, 25) == [10, 15, 20, 25]`],
    { timeout: 4000 },
  );
});

test("Wave 147.4: Linux IP_BIND_ADDRESS_NO_PORT, Bufstream Iceberg Kafka, MiniCPM WSD & Manning Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `IP_BIND_ADDRESS_NO_PORT`", history: [] })?.route,
    "discourse:systems_linux_ip_bind_address_no_port_ephemeral_4tuple_scaling",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `Bufstream` enforce Protobuf schemas and write Iceberg?", history: [] })
      ?.route,
    "discourse:db_bufstream_protobuf_schema_enforced_iceberg_s3_kafka",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `MiniCPM` `WSD` warmup-stable-decay learning rate schedule", history: [] })
      ?.route,
    "discourse:ml_minicpm_wsd_warmup_stable_decay_continual_pretraining",
  );
  const cg = tryGeneralCognition(
    "Using Manning's equation with roughness 0.02, hydraulic radius 1 m, and slope 0.0016, compute flow velocity",
  );
  assert.equal(cg?.route, "general:manning_open_channel_velocity");
  assert.match(cg?.answer ?? "", /2 m\/s/);
});
