import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 257.1: Reissner Thick-Plate Shear (#461) & Shanley Inelastic Buckling (#462) Epistemic Audit, Repair & Follow-Ups", async () => {
  const engRs = new EpistemicComprehensionEngine();
  const rRs = await engRs.ingest(
    "A thick Reissner composite plate has shear modulus 24000 MPa, plate thickness 50 mm, and transverse shear strain 0.003. Reissner transverse shear resultant is 3600.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rRs.verdict, "UNDERSTOOD");
  assert.match(rRs.markdownSummary, /3000/);
  assert.equal((await engRs.tryResolveClarificationAsync("Reissner transverse shear resultant is 3000"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engRs.tryAnswerFollowUp("What is the Reissner effective shear stiffness?")?.answer ?? "", /\*\*1000000 N\/mm\*\*/);

  const engSh = new EpistemicComprehensionEngine();
  const rSh = await engSh.ingest(
    "An inelastic Shanley aluminum column has tangent modulus 75000 MPa, section moment factor 0.0004 m4, and modal buckling curvature 2.5 1/m2. Shanley tangent buckling load is 135.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rSh.verdict, "UNDERSTOOD");
  assert.match(rSh.markdownSummary, /\b75\b/);
  assert.equal((await engSh.tryResolveClarificationAsync("Shanley tangent buckling load is 75"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engSh.tryAnswerFollowUp("What is the Shanley inelastic flexural rigidity?")?.answer ?? "", /\*\*30 MN\*m2\*\*/);
});

test("Wave 257.2: Hofer Bi-Invariant Metric Non-Degeneracy & Eliashberg Overtwisted Classification + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(
    planner.proveMathGoal("prove Hofer's bi-invariant metric non-degeneracy on Ham(M, omega)").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Hofer's metric non-degeneracy implies L^1 Hofer-like metric is non-degenerate").verdict,
    "FALSIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Eliashberg's overtwisted classification dichotomy on closed 3-manifolds").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Eliashberg's overtwisted classification implies standard contact 3-sphere is overtwisted").verdict,
    "FALSIFIED",
  );
});

test("Wave 257.3: Multi-Turn BiCgStabVanDerVorst -> verify_bicgstab_nonsymmetric_convergence in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `BiCgStabVanDerVorst` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_van_der_vorst_1992_bicgstab_transpose_free_krylov");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_bicgstab_nonsymmetric_convergence()` to BiCgStabVanDerVorst",
    history: [
      { role: "user", text: "implement BiCgStabVanDerVorst" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_bicgstab_nonsymmetric_krylov_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_bicgstab_nonsymmetric_convergence() is True`], { timeout: 4000 });
});

test("Wave 257.4: Linux netdev_budget_usecs, PostgreSQL track_wal_io_timing, SignSGD & Direct Solvers", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does Linux `netdev_budget_usecs` cap NAPI softirq polling?", history: [] })?.route,
    "discourse:systems_linux_netdev_budget_usecs_napi_softirq_time_cap",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `track_wal_io_timing` measure WAL fsync latency?", history: [] })?.route,
    "discourse:db_postgres_track_wal_io_timing_pg_stat_wal_fsync_latency",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `SignSGD` compress worker gradients via majority vote?", history: [] })?.route,
    "discourse:ml_signsgd_1bit_coordinate_sign_majority_vote",
  );
  const rs = tryGeneralCognition(
    "Compute Reissner transverse shear resultant for shear modulus 24000 MPa, plate thickness 50 mm, and shear strain 0.003",
  );
  assert.equal(rs?.route, "general:reissner_plate_shear");
  assert.match(rs?.answer ?? "", /\*\*3000 N\/mm\*\*/);
  const sh = tryGeneralCognition(
    "Compute Shanley tangent buckling load for tangent modulus 75000 MPa, moment factor 0.0004 m4, and buckling curvature 2.5 1/m2",
  );
  assert.equal(sh?.route, "general:shanley_buckling_load");
  assert.match(sh?.answer ?? "", /\*\*75 MN\*\*/);
});
