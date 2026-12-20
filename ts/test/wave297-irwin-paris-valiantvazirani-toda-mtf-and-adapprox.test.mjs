import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 297.1: Irwin Fracture Stress-Intensity Factor (#541) & Paris-Erdogan Fatigue Crack-Growth Rate (#542)", async () => {
  const engIr = new EpistemicComprehensionEngine();
  const rIr = await engIr.ingest(
    "A cracked Irwin aerospace titanium panel has crack geometry factor 1.12, remote tensile stress 250 MPa, and root-pi crack factor 0.15 m0.5. Irwin stress intensity factor is 58.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rIr.verdict, "UNDERSTOOD");
  assert.match(rIr.markdownSummary, /42/);
  assert.equal((await engIr.tryResolveClarificationAsync("Irwin stress intensity factor is 42"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engIr.tryAnswerFollowUp("What is the Irwin squared intensity index?")?.answer ?? "", /\*\*1764 MPa2\*m\*\*/);

  const engPf = new EpistemicComprehensionEngine();
  const rPf = await engPf.ingest(
    "A cyclically loaded Paris alloy specimen has Paris prefactor 0.0005, stress-intensity range 10 MPa_m0.5, and Paris exponent 3. Paris crack growth rate is 0.92.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rPf.verdict, "UNDERSTOOD");
  assert.match(rPf.markdownSummary, /0\.5/);
  assert.equal((await engPf.tryResolveClarificationAsync("Paris crack growth rate is 0.5"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engPf.tryAnswerFollowUp("What is the Paris crack extension over 100 cycles?")?.answer ?? "", /\*\*50 um\*\*/);
});

test("Wave 297.2: Valiant-Vazirani Unique-SAT Isolation & Toda's PH-in-P^#P Counting Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("Prove the Valiant-Vazirani unique-SAT randomized isolation theorem").verdict, "HARD_VERIFIED");
  assert.equal(planner.proveMathGoal("Prove the Valiant-Vazirani theorem gives a deterministic many-one reduction SAT to USAT without randomness").verdict, "FALSIFIED");
  assert.equal(planner.proveMathGoal("Prove Toda's polynomial-hierarchy counting theorem").verdict, "HARD_VERIFIED");
  assert.equal(planner.proveMathGoal("Prove Toda's theorem proves #P is contained in PH").verdict, "FALSIFIED");
});

test("Wave 297.3: Multi-Turn MoveToFrontTransformMtf -> verify_mtf_bwt_small_integer_concentration in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "Implement `MoveToFrontTransformMtf` in Python", history: [] });
  assert.ok(t1?.handled && t1.pythonCodeToVerify);
  const t2 = tryMultiTurnDiscourse({
    prompt: "Add `verify_mtf_bwt_small_integer_concentration()` to MoveToFrontTransformMtf",
    history: [
      { role: "user", text: "Implement `MoveToFrontTransformMtf` in Python" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2?.handled && t2.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { stdio: "pipe" });
});

test("Wave 297.4: tcp_backlog_ack_defer, PostgreSQL max_sync_workers_per_subscription, Adapprox & Direct Calculators", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does Linux `tcp_backlog_ack_defer` coalesce ACKs during release_sock()?", history: [] })?.route,
    "discourse:systems_linux_tcp_backlog_ack_defer_coalesced_socket_release",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does PostgreSQL `max_sync_workers_per_subscription` parallelize initial COPY tablesync?", history: [] })?.route,
    "discourse:db_postgres_max_sync_workers_per_subscription_initial_tablesync_parallelism",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does `Adapprox` generalize Adafactor beyond rank-1 second moments?", history: [] })?.route,
    "discourse:ml_adapprox_randomized_low_rank_second_moment_adam_approximation",
  );
  assert.match(
    tryGeneralCognition("Compute Irwin stress intensity factor for crack geometry factor 1.12, remote tensile stress 250 MPa, and root-pi crack factor 0.15 m0.5")?.answer ?? "",
    /\*\*42 MPa\*m\^0\.5\*\*/,
  );
  assert.match(
    tryGeneralCognition("Compute Paris crack growth rate for Paris prefactor 0.0005, stress-intensity range 10 MPa_m0.5, and Paris exponent 3")?.answer ?? "",
    /\*\*0\.5 um\/cycle\*\*/,
  );
});
