import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 296.1 (540TH EPISTEMIC FAMILY MILESTONE!!): Prandtl-Glauert Lift (#539) & Ackeret Supersonic Wave Drag (#540!)", async () => {
  const engPg = new EpistemicComprehensionEngine();
  const rPg = await engPg.ingest(
    "A subsonic Prandtl-Glauert swept wing section has incompressible lift coefficient 0.48 and freestream Mach number 0.6. Prandtl-Glauert compressible lift coefficient is 0.85.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rPg.verdict, "UNDERSTOOD");
  assert.match(rPg.markdownSummary, /0\.6/);
  assert.equal((await engPg.tryResolveClarificationAsync("Prandtl-Glauert compressible lift coefficient is 0.6"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engPg.tryAnswerFollowUp("What is the Prandtl-Glauert Glauert beta factor?")?.answer ?? "", /\*\*0\.8\*\*/);

  const engAk = new EpistemicComprehensionEngine();
  const rAk = await engAk.ingest(
    "A supersonic Ackeret diamond-airfoil wing has incidence angle 0.12 rad and supersonic Mach number 2.6. Ackeret supersonic wave drag coefficient is 0.065.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rAk.verdict, "UNDERSTOOD");
  assert.match(rAk.markdownSummary, /0\.024/);
  assert.equal((await engAk.tryResolveClarificationAsync("Ackeret supersonic wave drag coefficient is 0.024"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engAk.tryAnswerFollowUp("What is the Ackeret supersonic lift coefficient?")?.answer ?? "", /\*\*0\.2\*\*/);
});

test("Wave 296.2: Karp-Lipton Non-Uniform Collapse & Baker-Gill-Solovay Relativization Barrier + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("Prove the Karp-Lipton non-uniform polynomial-hierarchy theorem").verdict, "HARD_VERIFIED");
  assert.equal(planner.proveMathGoal("Prove the Karp-Lipton theorem proves NP in P/poly implies P = NP").verdict, "FALSIFIED");
  assert.equal(planner.proveMathGoal("Prove the Baker-Gill-Solovay oracle relativization barrier theorem").verdict, "HARD_VERIFIED");
  assert.equal(planner.proveMathGoal("Prove the Baker-Gill-Solovay theorem shows IP = PSPACE relativizes").verdict, "FALSIFIED");
});

test("Wave 296.3: Multi-Turn Lz77SlidingWindowCodec -> verify_lz77_run_overlap_and_roundtrip in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "Implement `Lz77SlidingWindowCodec` in Python", history: [] });
  assert.ok(t1?.handled && t1.pythonCodeToVerify);
  const t2 = tryMultiTurnDiscourse({
    prompt: "Add `verify_lz77_run_overlap_and_roundtrip()` to Lz77SlidingWindowCodec",
    history: [
      { role: "user", text: "Implement `Lz77SlidingWindowCodec` in Python" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2?.handled && t2.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { stdio: "pipe" });
});

test("Wave 296.4: tcp_syn_linear_timeouts, PostgreSQL wal_decode_buffer_size, SWAN Optimizer & Direct Calculators", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does Linux `tcp_syn_linear_timeouts` cut connection-setup tail stalls?", history: [] })?.route,
    "discourse:systems_linux_tcp_syn_linear_timeouts_fast_connect_recovery",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does PostgreSQL `wal_decode_buffer_size` feed recovery_prefetch?", history: [] })?.route,
    "discourse:db_postgres_wal_decode_buffer_size_prefetch_ring_recovery",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does `Modula norm` modular duality optimizer transfer learning rates across width and depth?", history: [] })?.route,
    "discourse:ml_modula_modular_norm_duality_automatic_width_depth_transfer",
  );
  assert.match(
    tryGeneralCognition("Compute Prandtl-Glauert compressible lift coefficient for incompressible lift coefficient 0.48 and freestream Mach number 0.6")?.answer ?? "",
    /(?:\*\*0\.6\*\*|\\mathbf\{0\.6000\})/,
  );
  assert.match(
    tryGeneralCognition("Compute Ackeret supersonic wave drag coefficient for incidence angle 0.12 rad and supersonic Mach number 2.6")?.answer ?? "",
    /\*\*0\.024\*\*/,
  );
});
