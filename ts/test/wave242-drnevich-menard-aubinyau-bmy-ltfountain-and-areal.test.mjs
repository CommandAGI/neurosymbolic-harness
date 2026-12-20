import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 242.1: Drnevich Hyperbolic Secant Modulus (#431) & Menard Pressuremeter Modulus (#432) Epistemic Audit", async () => {
  const engDr = new EpistemicComprehensionEngine();
  const rDr = await engDr.ingest(
    "A cyclic Drnevich torsional shear sample has initial shear modulus 150 MPa, cyclic shear strain 0.0006, and reference threshold strain 0.0004. Drnevich secant shear modulus is 115.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rDr.verdict, "UNDERSTOOD");
  assert.match(rDr.markdownSummary, /\b60\b/);
  assert.equal((await engDr.tryResolveClarificationAsync("Drnevich secant shear modulus is 60"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engDr.tryAnswerFollowUp("What is the Drnevich normalized strain ratio?")?.answer ?? "", /\*\*1\.5\*\*/);

  const engMn = new EpistemicComprehensionEngine();
  const rMn = await engMn.ingest(
    "A borehole Menard pressuremeter test has Poisson ratio 0.25, mean cavity volume 600 cm3, pressure increment 180 kPa, and volume expansion 15 cm3. Menard pressuremeter modulus is 9500.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rMn.verdict, "UNDERSTOOD");
  assert.match(rMn.markdownSummary, /\b18000\b/);
  assert.equal((await engMn.tryResolveClarificationAsync("Menard pressuremeter modulus is 18000"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engMn.tryAnswerFollowUp("What is the Menard cavity stiffness slope?")?.answer ?? "", /\*\*12 kPa\/cm3\*\*/);
});

test("Wave 242.2: Aubin-Yau Kahler-Einstein Theorem & Bogomolov-Miyaoka-Yau Inequality + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove the Aubin-Yau Kahler-Einstein theorem for negative first Chern class").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove the Aubin-Yau theorem holds on the blowup of CP^2 at one point with positive first Chern class").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove the Bogomolov-Miyaoka-Yau inequality for surfaces of general type").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove the Bogomolov-Miyaoka-Yau inequality allows c_1^2 = 4 * c_2 on a surface of general type").verdict,
    "FALSIFIED",
  );
});

test("Wave 242.3: Multi-Turn LubyTransformFountainPeelingDecoder -> verify_lt_fountain_erasure_recovery in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `LubyTransformFountainPeelingDecoder` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_luby_2002_rateless_fountain_bipartite_ripple_peeling");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_lt_fountain_erasure_recovery()` to LubyTransformFountainPeelingDecoder",
    history: [
      { role: "user", text: "implement LubyTransformFountainPeelingDecoder" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_lt_fountain_ripple_peeling_erasure_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_lt_fountain_erasure_recovery() is True`], { timeout: 4000 });
});

test("Wave 242.4: PR_SET_FPEMU/FPEXC, PostgreSQL passwordcheck, AReaL Async RL & Drnevich/Menard Solvers", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `PR_SET_FPEMU` and `PR_SET_FPEXC` floating-point trap delivery", history: [] })?.route,
    "discourse:systems_linux_pr_set_fpemu_pr_set_fpexc_floating_point_trap_delivery",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `passwordcheck` enforce password complexity on ALTER ROLE?", history: [] })?.route,
    "discourse:db_postgres_passwordcheck_check_password_hook_plaintext_rejection",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `AReaL` Ant Reasoning RL decoupled asynchronous rollout generation", history: [] })?.route,
    "discourse:ml_areal_decoupled_interruptible_async_rollout_staleness_bounded_ppo",
  );
  const dr = tryGeneralCognition(
    "Compute Drnevich secant shear modulus for initial modulus 150 MPa, shear strain 0.0006, and threshold strain 0.0004",
  );
  assert.equal(dr?.route, "general:drnevich_secant_modulus");
  assert.match(dr?.answer ?? "", /\*\*60 MPa\*\*/);
  const mn = tryGeneralCognition(
    "Compute Menard pressuremeter modulus for Poisson ratio 0.25, volume 600 cm3, pressure increment 180 kPa, and volume expansion 15 cm3",
  );
  assert.equal(mn?.route, "general:menard_pressuremeter_modulus");
  assert.match(mn?.answer ?? "", /\*\*18000 kPa\*\*/);
});
