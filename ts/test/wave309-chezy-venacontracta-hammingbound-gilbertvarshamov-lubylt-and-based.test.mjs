import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 309.1: Chezy Open-Channel Speed (#565) & Vena-Contracta Jet Speed (#566)", async () => {
  const engCh = new EpistemicComprehensionEngine();
  const rCh = await engCh.ingest(
    "A trapezoidal Chezy irrigation flume has Chezy roughness coefficient 50, hydraulic radius 1.6 m, and bed slope 0.001. Chezy open-channel speed is 3.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rCh.verdict, "UNDERSTOOD");
  assert.match(rCh.markdownSummary, /\b2\b/);
  assert.equal((await engCh.tryResolveClarificationAsync("Chezy open-channel speed is 2"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engCh.tryAnswerFollowUp("What is the Chezy radius-slope product?")?.answer ?? "", /\*\*0\.0016 m\*\*/);

  const engVc = new EpistemicComprehensionEngine();
  const rVc = await engVc.ingest(
    "A sharp-edged Vena-contracta discharge nozzle has velocity coefficient 0.98 and ideal gravity-head root 10 m/s. Vena contracta jet speed is 12.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rVc.verdict, "UNDERSTOOD");
  assert.match(rVc.markdownSummary, /9\.8/);
  assert.equal((await engVc.tryResolveClarificationAsync("Vena contracta jet speed is 9.8"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engVc.tryAnswerFollowUp("What is the Vena contracta kinetic head factor?")?.answer ?? "", /\*\*0\.9604\*\*/);
});

test("Wave 309.2: Hamming Sphere-Packing Bound & Gilbert-Varshamov Linear Code Existence Bound + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("Prove Hamming's sphere-packing bound").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("Prove Hamming's sphere-packing bound allows infinitely many nontrivial 2-error-correcting perfect binary codes").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("Prove the Gilbert-Varshamov linear-code existence bound").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("Prove the Gilbert-Varshamov bound is an upper bound that no q-ary code can ever exceed").verdict,
    "FALSIFIED",
  );
});

test("Wave 309.3: Multi-Turn FountainLubyTransformLtCodec -> verify_lt_peeling_belief_propagation_rateless_recovery in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "Implement `FountainLubyTransformLtCodec` in Python", history: [] });
  assert.ok(t1?.handled && t1.pythonCodeToVerify);
  const t2 = tryMultiTurnDiscourse({
    prompt: "Add `verify_lt_peeling_belief_propagation_rateless_recovery()` to FountainLubyTransformLtCodec",
    history: [
      { role: "user", text: "Implement `FountainLubyTransformLtCodec` in Python" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2?.handled && t2.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { stdio: "pipe" });
});

test("Wave 309.4: tcp_no_metrics_save, PostgreSQL log_autovacuum_min_duration, Based Linear Attention & Direct Calculators", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does Linux `tcp_no_metrics_save` isolate connections from stale ssthresh clamping?", history: [] })?.route,
    "discourse:systems_linux_tcp_no_metrics_save_route_cache_ssthresh_isolation",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does PostgreSQL `log_autovacuum_min_duration` expose per-run buffer and WAL telemetry?", history: [] })?.route,
    "discourse:db_postgres_log_autovacuum_min_duration_buffer_wal_telemetry",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does `based_linear_attention` close the MQAR recall gap in SRAM?", history: [] })?.route,
    "discourse:ml_based_taylor_expansion_sliding_window_hybrid_recall",
  );
  assert.match(
    tryGeneralCognition("Compute Chezy open-channel speed for Chezy roughness coefficient 50, hydraulic radius 1.6 m, and bed slope 0.001")?.answer ?? "",
    /\*\*2 m\/s\*\*/,
  );
  assert.match(
    tryGeneralCognition("Compute Vena contracta jet speed for velocity coefficient 0.98 and ideal gravity-head root 10 m/s")?.answer ?? "",
    /\*\*9\.8 m\/s\*\*/,
  );
});
