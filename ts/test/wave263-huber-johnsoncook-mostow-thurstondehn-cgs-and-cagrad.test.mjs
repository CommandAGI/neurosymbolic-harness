import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 263.1: Huber Biaxial Distortion (#473) & Johnson-Cook Viscoplastic Flow (#474)", async () => {
  const engHu = new EpistemicComprehensionEngine();
  const rHu = await engHu.ingest(
    "A biaxial Huber titanium skin panel has longitudinal principal stress 80 MPa and transverse principal stress 30 MPa. Huber equivalent stress is 95.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rHu.verdict, "UNDERSTOOD");
  assert.match(rHu.markdownSummary, /70/);
  assert.equal((await engHu.tryResolveClarificationAsync("Huber equivalent stress is 70"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engHu.tryAnswerFollowUp("What is the Huber distortion invariant?")?.answer ?? "", /\*\*4900 MPa\^2\*\*/);

  const engJc = new EpistemicComprehensionEngine();
  const rJc = await engJc.ingest(
    "A high-rate Johnson-Cook armor plate has quasi-static flow stress 600 MPa, strain-rate sensitivity 0.05, logarithmic strain-rate ratio 4, and thermal softening factor 0.75. Johnson-Cook dynamic flow stress is 410.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rJc.verdict, "UNDERSTOOD");
  assert.match(rJc.markdownSummary, /540/);
  assert.equal((await engJc.tryResolveClarificationAsync("Johnson-Cook dynamic flow stress is 540"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engJc.tryAnswerFollowUp("What is the Johnson-Cook isothermal rate-hardened stress?")?.answer ?? "", /\*\*720 MPa\*\*/);
});

test("Wave 263.2: Mostow Strong Rigidity Theorem & Thurston Hyperbolic Dehn Surgery + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(
    planner.proveMathGoal("prove Mostow's strong rigidity theorem for closed hyperbolic n-manifolds (n >= 3)").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Mostow's strong rigidity theorem holds for closed hyperbolic surfaces (n = 2)").verdict,
    "FALSIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Thurston's hyperbolic Dehn surgery theorem on 1-cusped hyperbolic 3-manifolds").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Thurston's hyperbolic Dehn surgery theorem increases hyperbolic volume Vol(M_{p/q}) > Vol(M)").verdict,
    "FALSIFIED",
  );
});

test("Wave 263.3: Multi-Turn SonneveldCgsSolver -> verify_cgs_nonsymmetric_residual_decay in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `SonneveldCgsSolver` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_sonneveld_1989_conjugate_gradient_squared_cgs");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_cgs_nonsymmetric_residual_decay()` to SonneveldCgsSolver",
    history: [
      { role: "user", text: "implement SonneveldCgsSolver" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_sonneveld_cgs_squared_polynomial_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_cgs_nonsymmetric_residual_decay() is True`], { timeout: 4000 });
});

test("Wave 263.4: tcp_early_retrans, PostgreSQL hash_mem_multiplier, CAGrad & Huber/Johnson-Cook Calculators", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does Linux `tcp_early_retrans` recover tail losses on short flows?", history: [] })?.route,
    "discourse:systems_linux_tcp_early_retrans_rfc5827_tlp_short_flows",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `hash_mem_multiplier` scale Hash Join work_mem?", history: [] })?.route,
    "discourse:db_postgres_hash_mem_multiplier_hash_join_work_mem_scaling",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `CAGrad` guarantee Pareto-stationary multi-task descent?", history: [] })?.route,
    "discourse:ml_cagrad_conflict_averse_gradient_descent_worst_task_rate",
  );
  const hu = tryGeneralCognition("Compute Huber equivalent stress for longitudinal principal stress 80 MPa and transverse principal stress 30 MPa");
  assert.equal(hu?.route, "general:huber_equivalent_stress");
  assert.match(hu?.answer ?? "", /\*\*70 MPa\*\*/);
  const jc = tryGeneralCognition(
    "Compute Johnson-Cook dynamic flow stress for quasi-static flow stress 600 MPa, strain-rate sensitivity 0.05, logarithmic strain-rate ratio 4, and thermal softening factor 0.75",
  );
  assert.equal(jc?.route, "general:johnson_cook_dynamic_stress");
  assert.match(jc?.answer ?? "", /\*\*540 MPa\*\*/);
});
