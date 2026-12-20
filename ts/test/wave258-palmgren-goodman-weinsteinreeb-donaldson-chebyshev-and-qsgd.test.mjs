import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 258.1: Palmgren-Miner Cumulative Damage (#463) & Goodman Fatigue Utilization (#464) Epistemic Audit, Repair & Follow-Ups", async () => {
  const engPm = new EpistemicComprehensionEngine();
  const rPm = await engPm.ingest(
    "A two-stage Palmgren rotor shaft experiences low-block cycles 15000, low-block endurance life 50000, high-block cycles 4500, and high-block endurance life 10000. Palmgren cumulative damage index is 0.42.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rPm.verdict, "UNDERSTOOD");
  assert.match(rPm.markdownSummary, /0\.75/);
  assert.equal((await engPm.tryResolveClarificationAsync("Palmgren cumulative damage index is 0.75"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engPm.tryAnswerFollowUp("What is the Palmgren remaining life fraction?")?.answer ?? "", /\*\*0\.25\*\*/);

  const engGd = new EpistemicComprehensionEngine();
  const rGd = await engGd.ingest(
    "A rotating Goodman axle fillet has alternating stress amplitude 135 MPa, endurance limit 300 MPa, tensile mean stress 210 MPa, and ultimate tensile strength 600 MPa. Goodman fatigue utilization ratio is 0.45.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rGd.verdict, "UNDERSTOOD");
  assert.match(rGd.markdownSummary, /0\.8/);
  assert.equal((await engGd.tryResolveClarificationAsync("Goodman fatigue utilization ratio is 0.8"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engGd.tryAnswerFollowUp("What is the Goodman fatigue safety factor?")?.answer ?? "", /\*\*1\.25\*\*/);
});

test("Wave 258.2: Weinstein Conjecture on Closed Reeb Orbits (Taubes) & Donaldson Diagonalizability Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(
    planner.proveMathGoal("prove the Weinstein conjecture on closed Reeb orbits for closed contact 3-manifolds via Taubes").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Weinstein conjecture for Reeb orbits implies Seifert conjecture holds for smooth volume-preserving").verdict,
    "FALSIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Donaldson's diagonalizability theorem for definite smooth closed 4-manifolds").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Donaldson's diagonalizability theorem holds for all topological 4-manifolds").verdict,
    "FALSIFIED",
  );
});

test("Wave 258.3: Multi-Turn ChebyshevSemiIterativeSpd -> verify_chebyshev_three_term_acceleration in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `ChebyshevSemiIterativeSpd` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_golub_varga_1961_chebyshev_semi_iterative_spd");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_chebyshev_three_term_acceleration()` to ChebyshevSemiIterativeSpd",
    history: [
      { role: "user", text: "implement ChebyshevSemiIterativeSpd" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_chebyshev_inner_product_free_spd_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_chebyshev_three_term_acceleration() is True`], { timeout: 4000 });
});

test("Wave 258.4: Linux tcp_limit_output_bytes, PostgreSQL wal_init_zero, QSGD & Direct Solvers", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does Linux `tcp_limit_output_bytes` bound TCP Small Queues?", history: [] })?.route,
    "discourse:systems_linux_tcp_limit_output_bytes_tsq_bufferbloat_cap",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `wal_init_zero = off` avoid redundant CoW writes?", history: [] })?.route,
    "discourse:db_postgres_wal_init_zero_cow_filesystem_allocation",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `QSGD` preserve unbiased stochastic gradients under quantization?", history: [] })?.route,
    "discourse:ml_qsgd_quantized_sgd_unbiased_stochastic_rounding",
  );
  const pm = tryGeneralCognition(
    "Compute Palmgren cumulative damage index for low-block cycles 15000, low-block endurance life 50000, high-block cycles 4500, and high-block endurance life 10000",
  );
  assert.equal(pm?.route, "general:palmgren_miner_damage");
  assert.match(pm?.answer ?? "", /\*\*0\.75\*\*/);
  const gd = tryGeneralCognition(
    "Compute Goodman fatigue utilization ratio for alternating amplitude 135 MPa, endurance limit 300 MPa, mean stress 210 MPa, and tensile strength 600 MPa",
  );
  assert.equal(gd?.route, "general:goodman_fatigue_utilization");
  assert.match(gd?.answer ?? "", /\*\*0\.8\*\*/);
});
