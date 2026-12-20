import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 253.1: Bandis Fracture Closure (#453) & Deere RQD (#454) Epistemic Audit, Repair & Follow-Ups", async () => {
  const engBd = new EpistemicComprehensionEngine();
  const rBd = await engBd.ingest(
    "A mated Bandis rock fracture has normal compressive stress 10 MPa, maximum closure aperture 0.6 mm, and initial normal stiffness 25 MPa/mm. Bandis joint normal closure is 0.51.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rBd.verdict, "UNDERSTOOD");
  assert.match(rBd.markdownSummary, /0\.24/);
  assert.equal((await engBd.tryResolveClarificationAsync("Bandis joint normal closure is 0.24"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engBd.tryAnswerFollowUp("What is the Bandis half-closure stress?")?.answer ?? "", /\*\*15 MPa\*\*/);

  const engDe = new EpistemicComprehensionEngine();
  const rDe = await engDe.ingest(
    "A diamond-drilled Deere borehole core run has intact pieces over 10cm totaling 1.95 m and total core run length 2.5 m. Deere rock quality designation is 46.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rDe.verdict, "UNDERSTOOD");
  assert.match(rDe.markdownSummary, /\b78\b/);
  assert.equal((await engDe.tryResolveClarificationAsync("Deere rock quality designation is 78"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engDe.tryAnswerFollowUp("What is the Deere fractured core loss length?")?.answer ?? "", /\*\*0\.55 m\*\*/);
});

test("Wave 253.2: Bott Residue Formula & Duistermaat-Heckman Exact Stationary Phase Formula + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(
    planner.proveMathGoal("prove Bott's residue formula localizing characteristic numbers to zeros of holomorphic vector fields").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Bott's residue formula shows each isolated residue is always an integer").verdict,
    "FALSIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Duistermaat-Heckman exact stationary phase formula on symplectic manifolds").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Duistermaat-Heckman formula holds for every Morse function without periodic Hamiltonian S^1 flow").verdict,
    "FALSIFIED",
  );
});

test("Wave 253.3: Multi-Turn HestenesStiefelCgSolver -> verify_hestenes_stiefel_a_conjugacy in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `HestenesStiefelCgSolver` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_hestenes_stiefel_1952_spd_conjugate_gradient");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_hestenes_stiefel_a_conjugacy()` to HestenesStiefelCgSolver",
    history: [
      { role: "user", text: "implement HestenesStiefelCgSolver" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_hestenes_stiefel_a_orthogonality_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_hestenes_stiefel_a_conjugacy() is True`], { timeout: 4000 });
});

test("Wave 253.4: Linux ip_local_reserved_ports, PostgreSQL vacuum_buffer_usage_limit, LAMB Optimizer & Direct Solvers", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does Linux `ip_local_reserved_ports` protect daemon ports from ephemeral collisions?", history: [] })?.route,
    "discourse:systems_linux_ip_local_reserved_ports_ephemeral_bind_protection",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `vacuum_buffer_usage_limit` size BufferAccessStrategy rings?", history: [] })?.route,
    "discourse:db_postgres_vacuum_buffer_usage_limit_bas_ring_sizing",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `LAMB` layer-wise trust ratio scale large-batch Adam updates?", history: [] })?.route,
    "discourse:ml_lamb_layerwise_adaptive_moments_trust_ratio_large_batch",
  );
  const bd = tryGeneralCognition(
    "Compute Bandis joint normal closure for stress 10 MPa, aperture 0.6 mm, and stiffness 25 MPa/mm",
  );
  assert.equal(bd?.route, "general:bandis_joint_closure");
  assert.match(bd?.answer ?? "", /\*\*0\.24 mm\*\*/);
  const de = tryGeneralCognition(
    "Compute Deere rock quality designation for intact core totaling 1.95 m and run length 2.5 m",
  );
  assert.equal(de?.route, "general:deere_rqd");
  assert.match(de?.answer ?? "", /\*\*78%\*\*/);
});
