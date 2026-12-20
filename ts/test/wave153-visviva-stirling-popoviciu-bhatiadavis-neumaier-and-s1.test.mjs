import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 153.1: Vis-Viva Orbital Speed + Escape Speed QA & Stirling Cycle Work + Heat Input QA", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest(
    "An orbiting spacecraft under gravitational parameter 360000 km^3/s^2 is at radius 8000 km on semi-major axis 40000 km. Vis-viva orbital speed is 12 km/s.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /9 km\/s/);
  assert.equal((await eng.tryResolveClarificationAsync("Vis-viva orbital speed is 9 km/s"))?.report?.verdict, "UNDERSTOOD");
  assert.match(eng.tryAnswerFollowUp("What is the vis-viva local escape speed?")?.answer ?? "", /9\.4868/);

  const engSt = new EpistemicComprehensionEngine();
  const rSt = await engSt.ingest(
    "An ideal Stirling engine with 2 mol working gas operates between 600 K and 300 K at volume ratio 2. Stirling net work is 5000 J.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rSt.verdict, "UNDERSTOOD");
  assert.match(rSt.markdownSummary, /3457\.8878 J/);
  assert.equal((await engSt.tryResolveClarificationAsync("Stirling net work is 3457.8878 J"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engSt.tryAnswerFollowUp("What is the Stirling isothermal heat input?")?.answer ?? "", /6915\.7756/);
});

test("Wave 153.2: Popoviciu's Variance Bound & Bhatia-Davis Mean-Conditioned Variance Bound + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Popoviciu's variance inequality").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Popoviciu's variance inequality bounds every variable by (M - m)^2 / 12").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove the Bhatia-Davis variance inequality").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove the Bhatia-Davis bound holds with strict inequality on two-point distributions").verdict,
    "FALSIFIED",
  );
});

test("Wave 153.3: Multi-Turn NeumaierAccumulator -> neumaier_dot_product in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `NeumaierAccumulator` compensated summation in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_neumaier_compensated_summation");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `neumaier_dot_product(u, v)` to NeumaierAccumulator",
    history: [
      { role: "user", text: "implement NeumaierAccumulator" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_neumaier_dot_product");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert neumaier_dot_product([1.0, 1e16, 1.0, -1e16], [1.0, 1.0, 1.0, 1.0]) == 2.0`], {
    timeout: 4000,
  });
});

test("Wave 153.4: Linux F_SETLEASE, ClickHouse Keeper NuRaft, s1 Budget Forcing & Vis-Viva Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `F_SETLEASE` file lease delegation", history: [] })?.route,
    "discourse:systems_linux_f_setlease_kernel_cache_coherency_delegation",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `ClickHouse Keeper` replace JVM ZooKeeper?", history: [] })?.route,
    "discourse:db_clickhouse_keeper_cpp_nuraft_zookeeper_replacement",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `OpenVLA` dual DINOv2 and SigLIP robot action tokenization", history: [] })?.route,
    "discourse:ml_openvla_dinov2_siglip_fused_open_x_embodiment",
  );
  const cg = tryGeneralCognition(
    "Using the vis-viva equation for gravitational parameter 360000, radius 8000 km, and semi-major axis 40000 km, compute speed",
  );
  assert.equal(cg?.route, "general:vis_viva_orbital_speed");
  assert.match(cg?.answer ?? "", /9 km\/s/);
});
