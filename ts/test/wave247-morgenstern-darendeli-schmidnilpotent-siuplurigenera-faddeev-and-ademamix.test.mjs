import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 247.1: Morgenstern-Price Safety Factor (#441) & Darendeli Cyclic Shear Modulus (#442) Epistemic Audit, Socratic Repair & Follow-Ups", async () => {
  const engMp = new EpistemicComprehensionEngine();
  const rMp = await engMp.ingest(
    "A layered Morgenstern embankment slope has cohesive slice resistance 180 kN/m, frictional slice resistance 300 kN/m, interslice scaling lambda 1.1, and sliding gravity drive 340 kN/m. Morgenstern safety factor is 0.92.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rMp.verdict, "UNDERSTOOD");
  assert.match(rMp.markdownSummary, /1\.5/);
  assert.equal((await engMp.tryResolveClarificationAsync("Morgenstern safety factor is 1.5"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engMp.tryAnswerFollowUp("What is the Morgenstern scaled friction resistance?")?.answer ?? "", /\*\*330 kN\/m\*\*/);

  const engDa = new EpistemicComprehensionEngine();
  const rDa = await engDa.ingest(
    "A confining-stress Darendeli soil element has maximum shear modulus 180 MPa, cyclic shear strain 0.0009, reference shear strain 0.0001, and curvature exponent 0.5. Darendeli cyclic shear modulus is 105.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rDa.verdict, "UNDERSTOOD");
  assert.match(rDa.markdownSummary, /\b45\b/);
  assert.equal((await engDa.tryResolveClarificationAsync("Darendeli cyclic shear modulus is 45"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engDa.tryAnswerFollowUp("What is the Darendeli normalized modulus ratio?")?.answer ?? "", /\*\*0\.25\*\*/);
});

test("Wave 247.2: Schmid's Nilpotent Orbit Theorem & Siu's Invariance of Plurigenera + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(
    planner.proveMathGoal("prove Schmid's nilpotent orbit theorem for degenerating variations of polarized Hodge structures").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Schmid's nilpotent orbit theorem implies period map extends into compact period domain D").verdict,
    "FALSIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Siu's invariance of plurigenera for smooth projective families").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Siu's invariance of plurigenera holds for all non-Kahler compact complex deformations").verdict,
    "FALSIFIED",
  );
});

test("Wave 247.3: Multi-Turn FaddeevLeVerrierCharPoly -> verify_faddeev_leverrier_cayley_hamilton in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `FaddeevLeVerrierCharPoly` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_faddeev_leverrier_trace_adjugate_charpoly_inverse");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_faddeev_leverrier_cayley_hamilton()` to FaddeevLeVerrierCharPoly",
    history: [
      { role: "user", text: "implement FaddeevLeVerrierCharPoly" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_faddeev_leverrier_cayley_hamilton_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_faddeev_leverrier_cayley_hamilton() is True`], { timeout: 4000 });
});

test("Wave 247.4: IORING_SETUP_COOP_TASKRUN, PostgreSQL Bottom-Up Index Deletion, AdEMAMix & Direct Solvers", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux io_uring `IORING_SETUP_COOP_TASKRUN`", history: [] })?.route,
    "discourse:systems_linux_ioring_setup_coop_taskrun_no_ipi_completion",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL bottom-up B-tree index deletion prevent version-churn splits?", history: [] })?.route,
    "discourse:db_postgres_btree_bottom_up_index_deletion_version_churn",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `AdEMAMix` combine fast and slow gradient EMAs?", history: [] })?.route,
    "discourse:ml_ademamix_dual_fast_slow_gradient_ema_optimizer",
  );
  const mp = tryGeneralCognition(
    "Compute Morgenstern safety factor for cohesive slice resistance 180 kN/m, frictional slice resistance 300 kN/m, lambda 1.1, and gravity drive 340 kN/m",
  );
  assert.equal(mp?.route, "general:morgenstern_price_safety");
  assert.match(mp?.answer ?? "", /\*\*1\.5\*\*/);
  const da = tryGeneralCognition(
    "Compute Darendeli cyclic shear modulus for modulus 180 MPa, cyclic shear strain 0.0009, reference shear strain 0.0001, and exponent 0.5",
  );
  assert.equal(da?.route, "general:darendeli_cyclic_modulus");
  assert.match(da?.answer ?? "", /\*\*45 MPa\*\*/);
});
