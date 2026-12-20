import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 307.1: Stokes Terminal Settling Speed (#561) & Wen-Yu Fluidization Onset Speed (#562)", async () => {
  const engSk = new EpistemicComprehensionEngine();
  const rSk = await engSk.ingest(
    "A sedimenting Stokes silica microsphere has buoyancy-gravity factor 1800, squared particle diameter 0.04 mm2, and dynamic fluid viscosity 2. Stokes terminal settling speed is 3.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rSk.verdict, "UNDERSTOOD");
  assert.match(rSk.markdownSummary, /\b2\b/);
  assert.equal((await engSk.tryResolveClarificationAsync("Stokes terminal settling speed is 2"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engSk.tryAnswerFollowUp("What is the Stokes ten-second settling distance?")?.answer ?? "", /\*\*20 mm\*\*/);

  const engWy = new EpistemicComprehensionEngine();
  const rWy = await engWy.ingest(
    "A bubbling Wen-Yu fluidized catalyst bed has onset Reynolds number 1.5, kinematic gas viscosity 0.02, and particle diameter 0.5. Wen-Yu fluidization onset speed is 0.14.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rWy.verdict, "UNDERSTOOD");
  assert.match(rWy.markdownSummary, /0\.06/);
  assert.equal((await engWy.tryResolveClarificationAsync("Wen-Yu fluidization onset speed is 0.06"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engWy.tryAnswerFollowUp("What is the Wen-Yu double-onset operating speed?")?.answer ?? "", /\*\*0\.12\*\*/);
});

test("Wave 307.2: Slepian-Wolf Distributed Source-Coding & Wyner-Ziv Side-Information Rate-Distortion + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("Prove the Slepian-Wolf distributed lossless source-coding theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("Prove the Slepian-Wolf theorem shows separate decoders without joint decoding achieve H(X | Y)").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("Prove the Wyner-Ziv side-information rate-distortion theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("Prove the Wyner-Ziv theorem has zero rate loss over encoder-informed for every discrete source and distortion").verdict,
    "FALSIFIED",
  );
});

test("Wave 307.3: Multi-Turn Crc32PolynomialRemainder -> verify_crc32_ieee8023_check_value_and_burst_detection in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "Implement `Crc32PolynomialRemainder` in Python", history: [] });
  assert.ok(t1?.handled && t1.pythonCodeToVerify);
  const t2 = tryMultiTurnDiscourse({
    prompt: "Add `verify_crc32_ieee8023_check_value_and_burst_detection()` to Crc32PolynomialRemainder",
    history: [
      { role: "user", text: "Implement `Crc32PolynomialRemainder` in Python" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2?.handled && t2.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { stdio: "pipe" });
});

test("Wave 307.4: tcp_probe_interval, PostgreSQL hot_standby_feedback, Hyena Hierarchy & Direct Calculators", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does Linux `tcp_probe_interval` reclaim full MTU after tunnel recovery?", history: [] })?.route,
    "discourse:systems_linux_tcp_probe_interval_periodic_pmtu_upward_reprobe",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does PostgreSQL `hot_standby_feedback` trade off query cancels against primary bloat?", history: [] })?.route,
    "discourse:db_postgres_hot_standby_feedback_xmin_bloat_vs_query_cancel_tradeoff",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does `hyena_hierarchy` replace quadratic attention with implicit FFT long convolutions?", history: [] })?.route,
    "discourse:ml_hyena_hierarchy_implicit_fft_long_convolution_gating",
  );
  assert.match(
    tryGeneralCognition("Compute Stokes terminal settling speed for buoyancy-gravity factor 1800, squared particle diameter 0.04 mm2, and dynamic fluid viscosity 2")?.answer ?? "",
    /\*\*2 mm\/s\*\*/,
  );
  assert.match(
    tryGeneralCognition("Compute Wen-Yu fluidization onset speed for onset Reynolds number 1.5, kinematic gas viscosity 0.02, and particle diameter 0.5")?.answer ?? "",
    /\*\*0\.06 m\/s\*\*/,
  );
});
