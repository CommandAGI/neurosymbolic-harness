import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 198.1: Plasma Beta + Magnetic Pressure QA & Hall Parameter + Cross-Field Reduction QA", async () => {
  const engPb = new EpistemicComprehensionEngine();
  const rPb = await engPb.ingest(
    "A confined fusion plasma torus has kinetic plasma pressure 180 Pa, magnetic permeability 0.001 H/m, and magnetic field 0.3 T. Plasma beta is 1.2.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rPb.verdict, "UNDERSTOOD");
  assert.match(rPb.markdownSummary, /\b4\b/);
  assert.equal((await engPb.tryResolveClarificationAsync("Plasma beta is 4"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engPb.tryAnswerFollowUp("What is the plasma beta magnetic pressure?")?.answer ?? "", /\*\*45 Pa\*\*/);

  const engHp = new EpistemicComprehensionEngine();
  const rHp = await engHp.ingest(
    "A Hall-thruster discharge channel has electron cyclotron frequency 250000 rad/s and electron collision time 0.00002 s. Hall parameter is 1.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rHp.verdict, "UNDERSTOOD");
  assert.match(rHp.markdownSummary, /\b5\b/);
  assert.equal((await engHp.tryResolveClarificationAsync("Hall parameter is 5"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engHp.tryAnswerFollowUp("What is the Hall cross-field conductivity reduction factor?")?.answer ?? "", /\*\*26\*\*/);
});

test("Wave 198.2: Mertens's Third Prime-Product Theorem & Stickelberger's Cyclotomic Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Mertens's third prime-product theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Mertens's third prime-product theorem without e^gamma asymptotic to ln(x) with constant 1").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Stickelberger's cyclotomic class-group theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Stickelberger's theorem for the unscaled fractional Stickelberger raw theta in Z[G]").verdict,
    "FALSIFIED",
  );
});

test("Wave 198.3: Multi-Turn TarjanBiconnectedComponents -> bcc_articulation_points in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `TarjanBiconnectedComponents` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_hopcroft_tarjan_1973_edge_stack_biconnected_components");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `bcc_articulation_points(n, edges)` to TarjanBiconnectedComponents",
    history: [
      { role: "user", text: "implement TarjanBiconnectedComponents" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_tarjan_bcc_articulation_points");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    ["-I", "-c", `${code}\nassert bcc_articulation_points(5, [(0,1),(1,2),(2,0),(2,3),(3,4),(4,2)]) == [2]`],
    { timeout: 4000 },
  );
});

test("Wave 198.4: SO_PRIORITY, Barman PostgreSQL Zero-RPO, Falcon3-10B & Direct Plasma Beta / Hall Solvers", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux socket option `SO_PRIORITY` sk_priority and tc qdisc mapping", history: [] })?.route,
    "discourse:systems_linux_so_priority_sk_priority_tc_qdisc_band_mapping",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `Barman` achieve zero-RPO PostgreSQL WAL streaming backup via pg_receivewal?", history: [] })?.route,
    "discourse:db_barman_synchronous_pg_receivewal_zero_rpo_remote_backup",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `Falcon3-10B` depth-upscaled GQA architecture", history: [] })?.route,
    "discourse:ml_tii_falcon3_10b_depth_upscaled_gqa_synthetic_curriculum",
  );
  const cg = tryGeneralCognition(
    "Compute the Hall parameter for electron cyclotron frequency 250000 rad/s and collision time 0.00002 s",
  );
  assert.equal(cg?.route, "general:hall_electron_parameter");
  assert.match(cg?.answer ?? "", /\*\*5\*\*/);
});
