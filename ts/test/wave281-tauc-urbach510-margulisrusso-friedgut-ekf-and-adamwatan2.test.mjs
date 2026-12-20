import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 281.1: Tauc Optical Bandgap Ordinate (#509) & Urbach Sub-Bandgap Tail (#510!)", async () => {
  const engTc = new EpistemicComprehensionEngine();
  const rTc = await engTc.ingest(
    "An amorphous Tauc thin-film semiconductor has Tauc slope constant 5, incident photon energy 3.24 eV, and optical bandgap 1.8 eV. Tauc absorption ordinate is 9.2.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rTc.verdict, "UNDERSTOOD");
  assert.match(rTc.markdownSummary, /\b6\b/);
  assert.equal((await engTc.tryResolveClarificationAsync("Tauc absorption ordinate is 6"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engTc.tryAnswerFollowUp("What is the Tauc above-bandgap excess photon energy?")?.answer ?? "", /\*\*1\.44 eV\*\*/);

  const engUr = new EpistemicComprehensionEngine();
  const rUr = await engUr.ingest(
    "A disordered Urbach chalcogenide glass film has Urbach focal bandgap 1.7 eV, sub-bandgap photon energy 1.4 eV, and Urbach tail width 0.05 eV. Urbach tail decay exponent is 9.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rUr.verdict, "UNDERSTOOD");
  assert.match(rUr.markdownSummary, /\b6\b/);
  assert.equal((await engUr.tryResolveClarificationAsync("Urbach tail decay exponent is 6"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engUr.tryAnswerFollowUp("What is the Urbach sub-bandgap energy deficit?")?.answer ?? "", /\*\*0\.3 eV\*\*/);
});

test("Wave 281.2: Margulis-Russo Sharp-Threshold Formula & Friedgut's Junta Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(
    planner.proveMathGoal("prove the Margulis-Russo sharp-threshold influence formula for monotone Boolean functions").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Margulis-Russo formula holds for non-monotone Boolean functions").verdict,
    "FALSIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Friedgut's junta theorem for low-influence Boolean functions").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Friedgut's junta theorem guarantees linear O(K) junta size").verdict,
    "FALSIFIED",
  );
});

test("Wave 281.3: Multi-Turn ExtendedKalmanFilterEkf -> verify_ekf_nonlinear_range_bearing_convergence in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `ExtendedKalmanFilterEkf` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_extended_kalman_filter_jacobian_joseph_update");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_ekf_nonlinear_range_bearing_convergence()` to ExtendedKalmanFilterEkf",
    history: [
      { role: "user", text: "implement ExtendedKalmanFilterEkf" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_ekf_range_bearing_jacobian_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_ekf_nonlinear_range_bearing_convergence() is True`], { timeout: 4000 });
});

test("Wave 281.4: tcp_dsack, PostgreSQL deadlock_timeout, AdamW-atan2 & Direct Calculators", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does Linux `tcp_dsack` undo spurious cwnd reductions?", history: [] })?.route,
    "discourse:systems_linux_tcp_dsack_rfc2883_spurious_retransmit_undo",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `deadlock_timeout` avoid lock-table spinlock contention?", history: [] })?.route,
    "discourse:db_postgres_deadlock_timeout_deferred_wait_for_graph_cycle_scan",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `AdamW-atan2` preserve exact scale invariance without epsilon?", history: [] })?.route,
    "discourse:ml_adamw_atan2_epsilon_free_scale_invariant_update",
  );
  const tc = tryGeneralCognition(
    "Compute Tauc absorption ordinate for slope constant 5, photon energy 3.24 eV, and optical bandgap 1.8 eV",
  );
  assert.equal(tc?.route, "general:tauc_absorption_ordinate");
  assert.match(tc?.answer ?? "", /\*\*6\*\*/);
  const ur = tryGeneralCognition(
    "Compute Urbach tail decay exponent for focal bandgap 1.7 eV, photon energy 1.4 eV, and tail width 0.05 eV",
  );
  assert.equal(ur?.route, "general:urbach_tail_exponent");
  assert.match(ur?.answer ?? "", /\*\*6\*\*/);
});
