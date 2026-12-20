import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 270.1 (270TH WAVE MILESTONE!!): Nabarro-Herring Creep (#487) & Coble Grain-Boundary Creep (#488)", async () => {
  const engNh = new EpistemicComprehensionEngine();
  const rNh = await engNh.ingest(
    "A polycrystalline Nabarro-Herring alumina ceramic has geometric factor 14, lattice diffusivity 2, tensile stress 50 MPa, atomic volume factor 0.01, and grain size 10 um. Nabarro-Herring creep rate is 0.42.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rNh.verdict, "UNDERSTOOD");
  assert.match(rNh.markdownSummary, /0\.14/);
  assert.equal((await engNh.tryResolveClarificationAsync("Nabarro-Herring creep rate is 0.14"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engNh.tryAnswerFollowUp("What is the Nabarro-Herring halved-grain creep rate?")?.answer ?? "", /\*\*0\.56\*\*/);

  const engCb = new EpistemicComprehensionEngine();
  const rCb = await engCb.ingest(
    "A nanocrystalline Coble zirconia membrane has boundary factor 33, boundary diffusivity product 4, applied stress 20 MPa, and grain diameter 10 um. Coble grain-boundary creep rate is 1.15.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rCb.verdict, "UNDERSTOOD");
  assert.match(rCb.markdownSummary, /2\.64/);
  assert.equal((await engCb.tryResolveClarificationAsync("Coble grain-boundary creep rate is 2.64"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engCb.tryAnswerFollowUp("What is the Coble halved-grain creep rate?")?.answer ?? "", /\*\*21\.12\*\*/);
});

test("Wave 270.2: Ratner Unipotent Orbit-Closure Theorem & Szemeredi Regularity Lemma + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(
    planner.proveMathGoal("prove Ratner's orbit-closure theorem for unipotent flows on homogeneous spaces").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Ratner's orbit-closure theorem holds for diagonalizable geodesic flows").verdict,
    "FALSIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Szemeredi's regularity lemma for finite graphs").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Szemeredi's regularity lemma admits a single-exponential upper bound in 1/eps").verdict,
    "FALSIFIED",
  );
});

test("Wave 270.3: Multi-Turn FrankWolfeConditionalGradient -> verify_frank_wolfe_duality_gap in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `FrankWolfeConditionalGradient` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_frank_wolfe_1956_projection_free_conditional_gradient");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_frank_wolfe_duality_gap()` to FrankWolfeConditionalGradient",
    history: [
      { role: "user", text: "implement FrankWolfeConditionalGradient" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_frank_wolfe_simplex_duality_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_frank_wolfe_duality_gap() is True`], { timeout: 4000 });
});

test("Wave 270.4: overcommit_ratio, PostgreSQL lock_timeout, LOMO & Nabarro-Herring/Coble Calculators", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does Linux `overcommit_ratio` enforce deterministic CommitLimit memory accounting?", history: [] })?.route,
    "discourse:systems_linux_vm_overcommit_ratio_strict_commitlimit_mode2",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `lock_timeout` prevent ALTER TABLE AccessExclusiveLock queue pileups?", history: [] })?.route,
    "discourse:db_postgres_lock_timeout_ddl_access_exclusive_queue_pileup",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `LOMO` eliminate gradient buffer memory via fused backward hooks?", history: [] })?.route,
    "discourse:ml_lomo_fused_backward_hook_zero_gradient_buffer_full_ft",
  );
  const nh = tryGeneralCognition(
    "Compute Nabarro-Herring creep rate for geometric factor 14, lattice diffusivity 2, tensile stress 50 MPa, atomic volume factor 0.01, and grain size 10 um",
  );
  assert.equal(nh?.route, "general:nabarro_herring_creep");
  assert.match(nh?.answer ?? "", /\*\*0\.14 1\/h\*\*/);
  const cb = tryGeneralCognition(
    "Compute Coble grain-boundary creep rate for boundary factor 33, boundary diffusivity product 4, applied stress 20 MPa, and grain diameter 10 um",
  );
  assert.equal(cb?.route, "general:coble_creep_rate");
  assert.match(cb?.answer ?? "", /\*\*2\.64 1\/h\*\*/);
});
