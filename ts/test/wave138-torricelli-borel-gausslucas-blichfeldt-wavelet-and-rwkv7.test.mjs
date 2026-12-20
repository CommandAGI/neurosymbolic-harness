import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 138.1: Torricelli Efflux Velocity + Stagnation Pressure QA & Borel Branching Mean + Variance QA", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest(
    "An open reservoir tank discharges through an orifice at depth 5 m. Efflux velocity is 14.2 m/s.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /9\.9045/);
  const rep1 = await eng.tryResolveClarificationAsync("Efflux velocity is 9.9045 m/s");
  assert.equal(rep1?.report?.verdict, "UNDERSTOOD");
  const qaP = eng.tryAnswerFollowUp("for fluid density 1000 kg/m3, what is the Torricelli dynamic stagnation pressure?");
  assert.equal(qaP?.route, "comprehension:admitted_torricelli_pressure_query");
  assert.match(qaP?.answer ?? "", /49\.05/);

  const engB = new EpistemicComprehensionEngine();
  const rB = await engB.ingest("A Borel distribution has branching parameter 0.6. Borel mean is 4.1.", {
    isKnownSymbol: () => true,
  });
  assert.notEqual(rB.verdict, "UNDERSTOOD");
  assert.match(rB.markdownSummary, /2\.5/);
  const repB = await engB.tryResolveClarificationAsync("Borel mean is 2.5");
  assert.equal(repB?.report?.verdict, "UNDERSTOOD");
  const qaB = engB.tryAnswerFollowUp("What is the Borel distribution variance?");
  assert.equal(qaB?.route, "comprehension:admitted_borel_variance_query");
  assert.match(qaB?.answer ?? "", /9\.375/);
});

test("Wave 138.2: Gauss-Lucas Critical-Point Convex-Hull & Blichfeldt's Lattice Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove the Gauss-Lucas theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove the Gauss-Lucas theorem for rational functions with poles").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Blichfeldt's lattice theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Blichfeldt's theorem under weak equality vol(S) >= det(Lambda)").verdict,
    "FALSIFIED",
  );
});

test("Wave 138.3: Multi-Turn FischerHeunRMQ -> fh_rmq_value in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "implement Fischer and Heun's `FischerHeunRMQ` O(1) range minimum query in Python",
    history: [],
  });
  assert.equal(t1?.route, "discourse:code_fischer_heun_rmq");
  const t2 = tryMultiTurnDiscourse({
    prompt: "extend it with `fh_rmq_value(rmq, l, r)`",
    history: [
      { role: "user", text: "implement FischerHeunRMQ" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_fh_rmq_value");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    [
      "-I",
      "-c",
      `${code}\narr = [9, 4, 7, 1, 8, 2, 6, 3]; rmq = FischerHeunRMQ(arr); assert fh_rmq_value(rmq, 1, 5) == 1 and fh_rmq_value(rmq, 4, 7) == 2`,
    ],
    { timeout: 4000 },
  );
});

test("Wave 138.4: Linux MFD_NOEXEC_SEAL, PgDog Sharded Postgres Router, RWKV-7 Goose & Torricelli Direct Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `MFD_NOEXEC_SEAL` and `vm.memfd_noexec`", history: [] })?.route,
    "discourse:systems_linux_mfd_noexec_seal_fileless_malware_defense",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `PgDog` shard and route PostgreSQL queries?", history: [] })?.route,
    "discourse:db_pgdog_rust_sharded_postgres_pooler_and_ast_router",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "explain `RWKV-7` Goose generalized delta rule and NC1 state tracking",
      history: [],
    })?.route,
    "discourse:ml_rwkv7_goose_generalized_delta_rule_nc1_state_tracking",
  );
  const cg = tryGeneralCognition("Using Torricelli's law at depth 5 m, compute the efflux velocity");
  assert.equal(cg?.route, "general:torricelli_efflux_velocity");
  assert.match(cg?.answer ?? "", /9\.9045/);
});
