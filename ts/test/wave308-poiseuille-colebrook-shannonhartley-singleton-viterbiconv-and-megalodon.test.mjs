import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 308.1: Hagen-Poiseuille Pipe Flow (#563) & Colebrook Turbulent Head Loss (#564)", async () => {
  const engHp = new EpistemicComprehensionEngine();
  const rHp = await engHp.ingest(
    "A microfluidic Hagen-Poiseuille glass capillary has fourth-power radius factor 18, pressure drop 45 kPa, and eight-viscosity-length denominator 90. Hagen-Poiseuille pipe flow is 14.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rHp.verdict, "UNDERSTOOD");
  assert.match(rHp.markdownSummary, /\b9\b/);
  assert.equal((await engHp.tryResolveClarificationAsync("Hagen-Poiseuille pipe flow is 9"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engHp.tryAnswerFollowUp("What is the Hagen-Poiseuille hydraulic conductance?")?.answer ?? "", /\*\*0\.2\*\*/);

  const engCb = new EpistemicComprehensionEngine();
  const rCb = await engCb.ingest(
    "A turbulent Colebrook industrial steel pipeline has Darcy friction factor 0.02, length-to-diameter ratio 500, and velocity head 1.4 m. Colebrook turbulent head loss is 21.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rCb.verdict, "UNDERSTOOD");
  assert.match(rCb.markdownSummary, /\b14\b/);
  assert.equal((await engCb.tryResolveClarificationAsync("Colebrook turbulent head loss is 14"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engCb.tryAnswerFollowUp("What is the Colebrook dimensionless resistance K-factor?")?.answer ?? "", /\*\*10\*\*/);
});

test("Wave 308.2: Shannon-Hartley AWGN Capacity Theorem & Singleton MDS Code Bound + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("Prove the Shannon-Hartley AWGN capacity theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("Prove the Shannon-Hartley theorem shows infinite bandwidth gives unbounded infinite capacity at fixed signal power").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("Prove Singleton's MDS minimum-distance bound").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("Prove Singleton's bound gives a nontrivial binary MDS code of length n = 7, dimension k = 4, distance d = 4").verdict,
    "FALSIFIED",
  );
});

test("Wave 308.3: Multi-Turn ViterbiConvolutionalHardDecoder -> verify_viterbi_rate_half_k3_error_correction in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "Implement `ViterbiConvolutionalHardDecoder` in Python", history: [] });
  assert.ok(t1?.handled && t1.pythonCodeToVerify);
  const t2 = tryMultiTurnDiscourse({
    prompt: "Add `verify_viterbi_rate_half_k3_error_correction()` to ViterbiConvolutionalHardDecoder",
    history: [
      { role: "user", text: "Implement `ViterbiConvolutionalHardDecoder` in Python" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2?.handled && t2.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { stdio: "pipe" });
});

test("Wave 308.4: tcp_keepalive_probes, PostgreSQL wal_keep_size, Megalodon CEMA & Direct Calculators", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does Linux `tcp_keepalive_probes` abort dead idle TCP peers?", history: [] })?.route,
    "discourse:systems_linux_tcp_keepalive_probes_unacked_idle_abort_count",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does PostgreSQL `wal_keep_size` cushion slotless standbys?", history: [] })?.route,
    "discourse:db_postgres_wal_keep_size_slotless_standby_wal_cushion",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does `megalodon_cema` combine CEMA with Timestep Normalization?", history: [] })?.route,
    "discourse:ml_megalodon_cema_timestep_norm_unlimited_context_pretraining",
  );
  assert.match(
    tryGeneralCognition("Compute Hagen-Poiseuille pipe flow for fourth-power radius factor 18, pressure drop 45 kPa, and eight-viscosity-length denominator 90")?.answer ?? "",
    /\*\*9\*\*/,
  );
  assert.match(
    tryGeneralCognition("Compute Colebrook turbulent head loss for Darcy friction factor 0.02, length-to-diameter ratio 500, and velocity head 1.4 m")?.answer ?? "",
    /\*\*14 m\*\*/,
  );
});
