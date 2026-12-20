import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 312.1: Levenspiel CSTR Conversion (#571) & Rankine Active Lateral Earth Pressure (#572)", async () => {
  const engLv = new EpistemicComprehensionEngine();
  const rLv = await engLv.ingest(
    "An isothermal Levenspiel CSTR mixed tank has first-order rate constant 0.75 1/s and reactor space time 4 s. Levenspiel CSTR fractional conversion is 0.92.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rLv.verdict, "UNDERSTOOD");
  assert.match(rLv.markdownSummary, /0\.75/);
  assert.equal((await engLv.tryResolveClarificationAsync("Levenspiel CSTR fractional conversion is 0.75"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engLv.tryAnswerFollowUp("What is the Levenspiel CSTR reaction number?")?.answer ?? "", /\*\*3\*\*/);

  const engRk = new EpistemicComprehensionEngine();
  const rRk = await engRk.ingest(
    "A cohesionless Rankine retaining backfill has vertical overburden stress 125 kPa and active earth-pressure coefficient 0.32. Rankine active lateral pressure is 58.4.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rRk.verdict, "UNDERSTOOD");
  assert.match(rRk.markdownSummary, /\b40\b/);
  assert.equal((await engRk.tryResolveClarificationAsync("Rankine active lateral pressure is 40"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engRk.tryAnswerFollowUp("What is the Rankine reciprocal passive coefficient?")?.answer ?? "", /\*\*3\.125\*\*/);
});

test("Wave 312.2: Dolev-Strong Authenticated Broadcast & Bracha Asynchronous Byzantine Reliable Broadcast + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("Prove Dolev-Strong authenticated Byzantine broadcast in f + 1 rounds").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("Prove Dolev-Strong achieves deterministic broadcast in f rounds").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("Prove Bracha's asynchronous Byzantine reliable broadcast").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("Prove Bracha's reliable broadcast terminates even when the sender crashes").verdict,
    "FALSIFIED",
  );
});

test("Wave 312.3: Multi-Turn BerlekampMasseyMinimalLfsr -> verify_berlekamp_massey_recurrence_prediction in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "Implement `BerlekampMasseyMinimalLfsr` in Python", history: [] });
  assert.ok(t1?.handled && t1.pythonCodeToVerify);
  const t2 = tryMultiTurnDiscourse({
    prompt: "Add `verify_berlekamp_massey_recurrence_prediction()` to BerlekampMasseyMinimalLfsr",
    history: [
      { role: "user", text: "Implement `BerlekampMasseyMinimalLfsr` in Python" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2?.handled && t2.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { stdio: "pipe" });
});

test("Wave 312.4: somaxconn, enable_group_by_reordering, FourierFT & Direct Calculators (#571-#572)", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does Linux `somaxconn` clamp completed TCP accept queues?", history: [] })?.route,
    "discourse:systems_linux_net_core_somaxconn_accept_queue_min_clamp",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does PostgreSQL `enable_group_by_reordering` exploit index sort prefixes?", history: [] })?.route,
    "discourse:db_postgres_enable_group_by_reordering_incremental_sort_prefix",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does `FourierFT` decouple PEFT parameter count via sparse 2D spectral coefficients?", history: [] })?.route,
    "discourse:ml_fourierft_sparse_2d_spectral_coefficient_peft",
  );
  assert.match(
    tryGeneralCognition("Compute Levenspiel CSTR fractional conversion for first-order rate constant 0.75 1/s and reactor space time 4 s")?.answer ?? "",
    /\*\*0\.75\*\*/,
  );
  assert.match(
    tryGeneralCognition("Compute Rankine active lateral pressure for vertical overburden stress 125 kPa and active earth-pressure coefficient 0.32")?.answer ?? "",
    /\*\*40 kPa\*\*/,
  );
});
