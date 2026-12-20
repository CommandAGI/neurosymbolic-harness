import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 251.1: Matlock Soft-Clay Cyclic p-y (#449) & Vlasov Thin-Walled Warping Stress (#450) Epistemic Audit, Repair & Follow-Ups", async () => {
  const engMt = new EpistemicComprehensionEngine();
  const rMt = await engMt.ingest(
    "A soft-clay Matlock offshore pile element has ultimate lateral resistance 160 kN/m, lateral deflection 0.01 m, and half-resistance reference deflection 0.08 m. Matlock cyclic lateral resistance is 95.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rMt.verdict, "UNDERSTOOD");
  assert.match(rMt.markdownSummary, /\b40\b/);
  assert.equal((await engMt.tryResolveClarificationAsync("Matlock cyclic lateral resistance is 40"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engMt.tryAnswerFollowUp("What is the Matlock deflection ratio?")?.answer ?? "", /\*\*0\.125\*\*/);

  const engVl = new EpistemicComprehensionEngine();
  const rVl = await engVl.ingest(
    "A thin-walled Vlasov open I-girder has warping bimoment 18 kN*m2, sectorial area 0.04 m2, and warping constant 0.006 m6. Vlasov warping stress is 54.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rVl.verdict, "UNDERSTOOD");
  assert.match(rVl.markdownSummary, /120/);
  assert.equal((await engVl.tryResolveClarificationAsync("Vlasov warping stress is 120"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engVl.tryAnswerFollowUp("What is the Vlasov bimoment curvature ratio?")?.answer ?? "", /\*\*3000 kN\/m4\*\*/);
});

test("Wave 251.2: Andreotti-Grauert Finity Theorem & Quillen Determinant Line Bundle Curvature + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(
    planner.proveMathGoal("prove the Andreotti-Grauert finity theorem for cohomology on strongly q-convex complex spaces").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Andreotti-Grauert finity theorem implies H^0(X, F) is finite-dimensional on Stein 1-convex C^n").verdict,
    "FALSIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Quillen determinant line bundle curvature formula via Bismut-Freed superconnections").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Quillen determinant line bundle naive L^2 norm without analytic torsion is continuous").verdict,
    "FALSIFIED",
  );
});

test("Wave 251.3: Multi-Turn LanczosSymmetricTridiagonal -> verify_lanczos_tridiagonal_orthogonality in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `LanczosSymmetricTridiagonal` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_lanczos_1950_symmetric_krylov_tridiagonalization");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_lanczos_tridiagonal_orthogonality()` to LanczosSymmetricTridiagonal",
    history: [
      { role: "user", text: "implement LanczosSymmetricTridiagonal" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_lanczos_krylov_tridiagonal_similarity_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_lanczos_tridiagonal_orthogonality() is True`], { timeout: 4000 });
});

test("Wave 251.4: Linux tcp_moderate_rcvbuf, PostgreSQL commit_siblings, CAME Optimizer & Direct Solvers", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does Linux `tcp_moderate_rcvbuf` auto-tune socket receive buffers?", history: [] })?.route,
    "discourse:systems_linux_tcp_moderate_rcvbuf_dynamic_bdp_autotuning",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `commit_siblings` gate `commit_delay` group commit?", history: [] })?.route,
    "discourse:db_postgres_commit_delay_commit_siblings_group_wal_fsync",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `CAME` confidence-guided memory-efficient optimizer stabilize Adafactor?", history: [] })?.route,
    "discourse:ml_came_confidence_guided_adafactor_residual_stabilization",
  );
  const mt = tryGeneralCognition(
    "Compute Matlock cyclic lateral resistance for ultimate resistance 160 kN/m, lateral deflection 0.01 m, and reference deflection 0.08 m",
  );
  assert.equal(mt?.route, "general:matlock_lateral_resistance");
  assert.match(mt?.answer ?? "", /\*\*40 kN\/m\*\*/);
  const vl = tryGeneralCognition(
    "Compute Vlasov warping stress for bimoment 18 kN*m2, sectorial area 0.04 m2, and warping constant 0.006 m6",
  );
  assert.equal(vl?.route, "general:vlasov_warping_stress");
  assert.match(vl?.answer ?? "", /\*\*120 kPa\*\*/);
});
