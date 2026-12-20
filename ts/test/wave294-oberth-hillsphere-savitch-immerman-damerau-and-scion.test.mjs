import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 294.1: Oberth Periapsis Speed (#535) & Hill Sphere Radius (#536)", async () => {
  const engOb = new EpistemicComprehensionEngine();
  const rOb = await engOb.ingest(
    "A hyperbolic Oberth planetary flyby trajectory has hyperbolic excess speed 6 km/s and periapsis escape speed 8 km/s. Oberth periapsis speed is 13.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rOb.verdict, "UNDERSTOOD");
  assert.match(rOb.markdownSummary, /10/);
  assert.equal((await engOb.tryResolveClarificationAsync("Oberth periapsis speed is 10"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engOb.tryAnswerFollowUp("What is the Oberth specific hyperbolic energy?")?.answer ?? "", /\*\*18 km2\/s2\*\*/);

  const engHs = new EpistemicComprehensionEngine();
  const rHs = await engHs.ingest(
    "A circumsolar Hill planetary gravity domain has orbital semi-major axis 150 million_km and cube-root reduced mass factor 0.01. Hill sphere radius is 2.4.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rHs.verdict, "UNDERSTOOD");
  assert.match(rHs.markdownSummary, /1\.5/);
  assert.equal((await engHs.tryResolveClarificationAsync("Hill sphere radius is 1.5"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engHs.tryAnswerFollowUp("What is the Hill retrograde stability boundary?")?.answer ?? "", /\*\*0\.75 million_km\*\*/);
});

test("Wave 294.2: Savitch's NSPACE Theorem & Immerman-Szelepcsenyi Complementation Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("Prove Savitch's NSPACE theorem").verdict, "HARD_VERIFIED");
  assert.equal(planner.proveMathGoal("Prove Savitch's theorem gives linear space NSPACE(s) = DSPACE(s)").verdict, "FALSIFIED");
  assert.equal(planner.proveMathGoal("Prove the Immerman-Szelepcsenyi inductive-counting complementation theorem").verdict, "HARD_VERIFIED");
  assert.equal(planner.proveMathGoal("Prove the Immerman-Szelepcsenyi theorem proves NP = coNP via inductive counting in polynomial time").verdict, "FALSIFIED");
});

test("Wave 294.3: Multi-Turn WagnerFischerDamerauEditDistance -> verify_damerau_adjacent_transposition_metric in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "Implement `WagnerFischerDamerauEditDistance` in Python", history: [] });
  assert.ok(t1?.handled && t1.pythonCodeToVerify);
  const t2 = tryMultiTurnDiscourse({
    prompt: "Add `verify_damerau_adjacent_transposition_metric()` to WagnerFischerDamerauEditDistance",
    history: [
      { role: "user", text: "Implement `WagnerFischerDamerauEditDistance` in Python" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2?.handled && t2.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { stdio: "pipe" });
});

test("Wave 294.4: tcp_invalid_ratelimit, PostgreSQL checkpoint_flush_after, Scion Optimizer & Direct Calculators", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does Linux `tcp_invalid_ratelimit` stop duplicate-ACK ping-pong storms?", history: [] })?.route,
    "discourse:systems_linux_tcp_invalid_ratelimit_duplicate_ack_storm_guard",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does PostgreSQL `checkpoint_flush_after` pace checkpointer OS writeback?", history: [] })?.route,
    "discourse:db_postgres_checkpoint_flush_after_nvme_writeback_pacing",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does `Scion optimizer` enforce induced operator-norm steepest descent?", history: [] })?.route,
    "discourse:ml_scion_spectral_constrained_operator_norm_optimizer",
  );
  assert.match(
    tryGeneralCognition("Compute Oberth periapsis speed for hyperbolic excess speed 6 km/s and periapsis escape speed 8 km/s")?.answer ?? "",
    /\*\*10 km\/s\*\*/,
  );
  assert.match(
    tryGeneralCognition("Compute Hill sphere radius for orbital semi-major axis 150 million_km and cube-root reduced mass factor 0.01")?.answer ?? "",
    /\*\*1\.5 million_km\*\*/,
  );
});
