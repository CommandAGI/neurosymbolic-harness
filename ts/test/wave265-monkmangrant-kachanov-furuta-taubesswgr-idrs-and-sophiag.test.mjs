import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 265.1: Monkman-Grant Rupture (#477) & Kachanov Continuum Creep Damage (#478)", async () => {
  const engMg = new EpistemicComprehensionEngine();
  const rMg = await engMg.ingest(
    "A nickel-base Monkman-Grant boiler tube has ductility constant 180, steady creep rate 0.09 1/h, and rate exponent 0.5. Monkman-Grant rupture time is 320.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rMg.verdict, "UNDERSTOOD");
  assert.match(rMg.markdownSummary, /600/);
  assert.equal((await engMg.tryResolveClarificationAsync("Monkman-Grant rupture time is 600"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engMg.tryAnswerFollowUp("What is the Monkman-Grant accumulated creep strain?")?.answer ?? "", /\*\*54\*\*/);

  const engKa = new EpistemicComprehensionEngine();
  const rKa = await engKa.ingest(
    "A cavitated Kachanov steam header has nominal membrane stress 180 MPa and isotropic damage variable 0.25. Kachanov net effective stress is 195.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rKa.verdict, "UNDERSTOOD");
  assert.match(rKa.markdownSummary, /240/);
  assert.equal((await engKa.tryResolveClarificationAsync("Kachanov net effective stress is 240"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engKa.tryAnswerFollowUp("What is the Kachanov continuity integrity factor?")?.answer ?? "", /\*\*0\.75\*\*/);
});

test("Wave 265.2: Furuta 10/8-Theorem & Taubes SW = Gr Equivalence + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(
    planner.proveMathGoal("prove Furuta's 10/8-theorem for smooth closed spin 4-manifolds").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Furuta's 10/8-theorem proves the 11/8-conjecture b_2 >= (11/8)|sigma|").verdict,
    "FALSIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Taubes's SW = Gr equivalence theorem on closed symplectic 4-manifolds with b_2^+ > 1").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Taubes's SW = Gr theorem is chamber-independent when b_2^+ = 1").verdict,
    "FALSIFIED",
  );
});

test("Wave 265.3: Multi-Turn SonneveldIdrSSolver -> verify_idrs_finite_subspace_reduction in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `SonneveldIdrSSolver` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_sonneveld_van_gijzen_2008_idr_s_krylov");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_idrs_finite_subspace_reduction()` to SonneveldIdrSSolver",
    history: [
      { role: "user", text: "implement SonneveldIdrSSolver" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_idrs_sonneveld_subspace_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_idrs_finite_subspace_reduction() is True`], { timeout: 4000 });
});

test("Wave 265.4: sched_cfs_bandwidth_slice_us, PostgreSQL wal_writer_delay, Sophia-G & Monkman-Grant/Kachanov Calculators", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does Linux `sched_cfs_bandwidth_slice_us` reduce cgroup quota lock contention?", history: [] })?.route,
    "discourse:systems_linux_sched_cfs_bandwidth_slice_us_quota_lock_contention",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `wal_writer_delay` bound asynchronous commit WAL flush windows?", history: [] })?.route,
    "discourse:db_postgres_wal_writer_delay_flush_after_asynchronous_commit",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `IMTL-G` enforce equal unit-gradient projections across multi-task losses?", history: [] })?.route,
    "discourse:ml_imtl_g_impartial_equal_cosine_projection_multitask",
  );
  const mg = tryGeneralCognition("Compute Monkman-Grant rupture time for ductility constant 180, steady creep rate 0.09 1/h, and rate exponent 0.5");
  assert.equal(mg?.route, "general:monkman_grant_rupture_time");
  assert.match(mg?.answer ?? "", /\*\*600 h\*\*/);
  const ka = tryGeneralCognition("Compute Kachanov net effective stress for nominal membrane stress 180 MPa and isotropic damage variable 0.25");
  assert.equal(ka?.route, "general:kachanov_effective_stress");
  assert.match(ka?.answer ?? "", /\*\*240 MPa\*\*/);
});
