import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 295.1: Roche Rigid-Body Tidal Limit (#537) & Breguet Jet-Cruise Range (#538)", async () => {
  const engRl = new EpistemicComprehensionEngine();
  const rRl = await engRl.ingest(
    "A planetary Roche tidal stability zone has Roche prefactor 1.26, primary radius 60 thousand_km, and cube-root density ratio 1.25. Roche tidal limit is 125.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rRl.verdict, "UNDERSTOOD");
  assert.match(rRl.markdownSummary, /94\.5/);
  assert.equal((await engRl.tryResolveClarificationAsync("Roche tidal limit is 94.5"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engRl.tryAnswerFollowUp("What is the Roche clearance altitude above primary?")?.answer ?? "", /\*\*34\.5 thousand_km\*\*/);

  const engBr = new EpistemicComprehensionEngine();
  const rBr = await engBr.ingest(
    "A transonic Breguet long-haul airliner has cruise speed 900 km/h, thrust specific fuel rate 0.6 1/h, lift-to-drag ratio 18, and log weight ratio 0.4. Breguet cruise range is 13500.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rBr.verdict, "UNDERSTOOD");
  assert.match(rBr.markdownSummary, /10800/);
  assert.equal((await engBr.tryResolveClarificationAsync("Breguet cruise range is 10800"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engBr.tryAnswerFollowUp("What is the Breguet flight endurance?")?.answer ?? "", /\*\*12 h\*\*/);
});

test("Wave 295.2: Mahaney's Sparse NP-Completeness Theorem & Ladner's NP-Intermediate Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("Prove Mahaney's sparse NP-completeness theorem").verdict, "HARD_VERIFIED");
  assert.equal(planner.proveMathGoal("Prove Mahaney's theorem holds for sparse NP-hard under randomized reductions without collapse").verdict, "FALSIFIED");
  assert.equal(planner.proveMathGoal("Prove Ladner's NP-intermediate theorem").verdict, "HARD_VERIFIED");
  assert.equal(planner.proveMathGoal("Prove Ladner's theorem establishes every language in NP is either in P or NP-complete").verdict, "FALSIFIED");
});

test("Wave 295.3: Multi-Turn UkkonenBandedEditDistance -> verify_ukkonen_exponential_band_exactness in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "Implement `UkkonenBandedEditDistance` in Python", history: [] });
  assert.ok(t1?.handled && t1.pythonCodeToVerify);
  const t2 = tryMultiTurnDiscourse({
    prompt: "Add `verify_ukkonen_exponential_band_exactness()` to UkkonenBandedEditDistance",
    history: [
      { role: "user", text: "Implement `UkkonenBandedEditDistance` in Python" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2?.handled && t2.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { stdio: "pipe" });
});

test("Wave 295.4: tcp_reflect_tos, PostgreSQL bgwriter_flush_after, Dion Optimizer & Direct Calculators", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does Linux `tcp_reflect_tos` preserve DSCP QoS symmetry on SYN-ACKs?", history: [] })?.route,
    "discourse:systems_linux_tcp_reflect_tos_dscp_synack_qos_symmetry",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does PostgreSQL `bgwriter_flush_after` smooth background LRU writeback?", history: [] })?.route,
    "discourse:db_postgres_bgwriter_flush_after_background_lru_writeback",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does `SLTrain` combine sparse and low-rank parameterization during LLM pretraining?", history: [] })?.route,
    "discourse:ml_sltrain_sparse_plus_low_rank_additive_llm_pretraining",
  );
  assert.match(
    tryGeneralCognition("Compute Roche tidal limit for Roche prefactor 1.26, primary radius 60 thousand_km, and cube-root density ratio 1.25")?.answer ?? "",
    /\*\*94\.5 thousand_km\*\*/,
  );
  assert.match(
    tryGeneralCognition("Compute Breguet cruise range for cruise speed 900 km/h, thrust specific fuel rate 0.6 1/h, lift-to-drag ratio 18, and log weight ratio 0.4")?.answer ?? "",
    /\*\*10800 km\*\*/,
  );
});
