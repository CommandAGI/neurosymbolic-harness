import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 282.1: Burstein-Moss Bandgap Shift (#511) & Varshni Thermal Bandgap (#512)", async () => {
  const engBm = new EpistemicComprehensionEngine();
  const rBm = await engBm.ingest(
    "A degenerately-doped Burstein-Moss indium-tin-oxide film has Fermi wavevector factor 12, inverse electron mass ratio 3, and inverse hole mass ratio 1. Burstein-Moss bandgap shift is 64.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rBm.verdict, "UNDERSTOOD");
  assert.match(rBm.markdownSummary, /48/);
  assert.equal((await engBm.tryResolveClarificationAsync("Burstein-Moss bandgap shift is 48"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engBm.tryAnswerFollowUp("What is the Burstein-Moss conduction-band share?")?.answer ?? "", /\*\*0\.75\*\*/);

  const engVr = new EpistemicComprehensionEngine();
  const rVr = await engVr.ingest(
    "A heated Varshni gallium-arsenide crystal wafer has zero-kelvin bandgap 1.52 eV, Varshni thermal coefficient 0.0005 eV/K, crystal temperature 300 K, and Debye-Varshni temperature 200 K. Varshni thermal bandgap is 1.28.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rVr.verdict, "UNDERSTOOD");
  assert.match(rVr.markdownSummary, /1\.43/);
  assert.equal((await engVr.tryResolveClarificationAsync("Varshni thermal bandgap is 1.43"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engVr.tryAnswerFollowUp("What is the Varshni thermal bandgap shrinkage?")?.answer ?? "", /\*\*0\.09 eV\*\*/);
});

test("Wave 282.2: FKN Degree-1 Fourier Theorem & Arrow's Impossibility Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(
    planner.proveMathGoal("prove the Friedgut-Kalai-Naor degree-1 Fourier theorem").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the FKN theorem holds for all real-valued unit-variance functions").verdict,
    "FALSIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Arrow's impossibility theorem for social welfare functions").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Arrow's impossibility theorem holds for exactly 2 alternatives").verdict,
    "FALSIFIED",
  );
});

test("Wave 282.3: Multi-Turn UnscentedKalmanFilterUkf -> verify_ukf_second_order_nonlinear_moment_accuracy in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `UnscentedKalmanFilterUkf` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_unscented_kalman_filter_merwe_sigma_points");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_ukf_second_order_nonlinear_moment_accuracy()` to UnscentedKalmanFilterUkf",
    history: [
      { role: "user", text: "implement UnscentedKalmanFilterUkf" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_ukf_quadratic_moment_ superiority_over_ekf");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_ukf_second_order_nonlinear_moment_accuracy() is True`], { timeout: 4000 });
});

test("Wave 282.4: tcp_orphan_retries, PostgreSQL max_locks_per_transaction, FOCUS Optimizer & Direct Calculators", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does Linux `tcp_orphan_retries` bound FIN retries on closed sockets?", history: [] })?.route,
    "discourse:systems_linux_tcp_orphan_retries_closed_fd_fin_probe_backoff",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `max_locks_per_transaction` size the global partitioned lock table?", history: [] })?.route,
    "discourse:db_postgres_max_locks_per_transaction_partitioned_shared_lock_table",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `FOCUS optimizer` guide sign updates via a parameter-space attractor?", history: [] })?.route,
    "discourse:ml_focus_first_order_concentrated_updating_attractor_sign_llm",
  );
  const bm = tryGeneralCognition(
    "Compute Burstein-Moss bandgap shift for wavevector factor 12, electron mass ratio 3, and hole mass ratio 1",
  );
  assert.equal(bm?.route, "general:burstein_moss_shift");
  assert.match(bm?.answer ?? "", /\*\*48\*\*/);
  const vr = tryGeneralCognition(
    "Compute Varshni thermal bandgap for zero-kelvin bandgap 1.52 eV, thermal coefficient 0.0005 eV/K, crystal temperature 300 K, and Debye-Varshni temperature 200 K",
  );
  assert.equal(vr?.route, "general:varshni_thermal_bandgap");
  assert.match(vr?.answer ?? "", /\*\*1\.43 eV\*\*/);
});
