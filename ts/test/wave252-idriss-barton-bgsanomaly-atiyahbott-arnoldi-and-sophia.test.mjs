import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 252.1: Seed-Idriss Liquefaction Resistance (#451) & Barton Rock-Joint Shear (#452) Epistemic Audit, Repair & Follow-Ups", async () => {
  const engId = new EpistemicComprehensionEngine();
  const rId = await engId.ingest(
    "A level-ground Idriss sand deposit has reference cyclic resistance 0.16, magnitude scaling factor 1.25, and overburden correction factor 0.9. Idriss adjusted liquefaction resistance is 0.34.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rId.verdict, "UNDERSTOOD");
  assert.match(rId.markdownSummary, /0\.18/);
  assert.equal((await engId.tryResolveClarificationAsync("Idriss adjusted liquefaction resistance is 0.18"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engId.tryAnswerFollowUp("What is the Idriss unoverburdened magnitude resistance?")?.answer ?? "", /\*\*0\.2\*\*/);

  const engBa = new EpistemicComprehensionEngine();
  const rBa = await engBa.ingest(
    "A rough Barton rock discontinuity has effective normal stress 2 MPa, basic friction ratio 0.55, roughness dilation slope 0.15, and joint wall compressive strength 200 MPa. Barton joint shear strength is 3.4.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rBa.verdict, "UNDERSTOOD");
  assert.match(rBa.markdownSummary, /1\.7/);
  assert.equal((await engBa.tryResolveClarificationAsync("Barton joint shear strength is 1.7"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engBa.tryAnswerFollowUp("What is the Barton dilation friction increment?")?.answer ?? "", /\*\*0\.3\*\*/);
});

test("Wave 252.2: Bismut-Gillet-Soule Analytic Torsion Anomaly & Atiyah-Bott Fixed-Point Formula + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(
    planner.proveMathGoal("prove the Bismut-Gillet-Soule analytic torsion anomaly formula under Kahler metric change").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Bismut-Gillet-Soule anomaly implies Ray-Singer holomorphic torsion is metric-independent").verdict,
    "FALSIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Atiyah-Bott holomorphic Lefschetz fixed-point formula on compact elliptic complexes").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Atiyah-Bott fixed-point formula naive 1 / det(I - df) valid for identity map").verdict,
    "FALSIFIED",
  );
});

test("Wave 252.3: Multi-Turn ArnoldiKrylovHessenberg -> verify_arnoldi_hessenberg_relation in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `ArnoldiKrylovHessenberg` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_arnoldi_1951_nonsymmetric_krylov_hessenberg_projection");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_arnoldi_hessenberg_relation()` to ArnoldiKrylovHessenberg",
    history: [
      { role: "user", text: "implement ArnoldiKrylovHessenberg" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_arnoldi_aq_equals_qh_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_arnoldi_hessenberg_relation() is True`], { timeout: 4000 });
});

test("Wave 252.4: Linux tcp_autocorking, PostgreSQL wal_compression zstd, Sophia-G Optimizer & Direct Solvers", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does Linux `tcp_autocorking` coalesce small send() calls?", history: [] })?.route,
    "discourse:systems_linux_tcp_autocorking_inflight_skb_coalescing",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `wal_compression = zstd` shrink full-page writes?", history: [] })?.route,
    "discourse:db_postgres_wal_compression_zstd_fpw_checkpoint_spike_mitigation",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `Sophia-G` clip Gauss-Newton-Bartlett diagonal Hessian steps?", history: [] })?.route,
    "discourse:ml_sophia_g_gauss_newton_bartlett_clipped_second_order_llm",
  );
  const id = tryGeneralCognition(
    "Compute Idriss adjusted liquefaction resistance for resistance 0.16, scaling factor 1.25, and correction factor 0.9",
  );
  assert.equal(id?.route, "general:idriss_liquefaction_resistance");
  assert.match(id?.answer ?? "", /\*\*0\.18\*\*/);
  const ba = tryGeneralCognition(
    "Compute Barton joint shear strength for stress 2 MPa, friction ratio 0.55, slope 0.15, and compressive strength 200 MPa",
  );
  assert.equal(ba?.route, "general:barton_joint_shear");
  assert.match(ba?.answer ?? "", /\*\*1\.7 MPa\*\*/);
});
