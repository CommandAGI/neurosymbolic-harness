import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 215.1: Pomerantsev Volumetric Heat Number + Flux QA & Rebinder Drying Number + Evaporative QA", async () => {
  const engPo = new EpistemicComprehensionEngine();
  const rPo = await engPo.ingest(
    "A fuel-pin Pomerantsev ceramic pellet has volumetric heat source 500000 W/m3, half-thickness 0.01 m, thermal conductivity 2.5 W/(m*K), and temperature span 10 K. Pomerantsev number is 0.8.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rPo.verdict, "UNDERSTOOD");
  assert.match(rPo.markdownSummary, /\b2\b/);
  assert.equal((await engPo.tryResolveClarificationAsync("Pomerantsev number is 2"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engPo.tryAnswerFollowUp("What is the Pomerantsev conductive flux scale?")?.answer ?? "", /\*\*2500 W\/m2\*\*/);

  const engRb = new EpistemicComprehensionEngine();
  const rRb = await engRb.ingest(
    "A convective Rebinder pasta dryer has specific heat 2 kJ/(kg*K), temperature rise 30 K, vaporization enthalpy 2400 kJ/kg, and moisture decrement 0.1. Rebinder number is 0.9.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rRb.verdict, "UNDERSTOOD");
  assert.match(rRb.markdownSummary, /\b0\.25\b/);
  assert.equal((await engRb.tryResolveClarificationAsync("Rebinder number is 0.25"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engRb.tryAnswerFollowUp("What is the Rebinder evaporative enthalpy load?")?.answer ?? "", /\*\*240 kJ\/kg\*\*/);
});

test("Wave 215.2: Hurewicz Homotopy-Homology Theorem & Poincare Duality Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove the Hurewicz theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove the Hurewicz theorem gives a direct isomorphism for n = 1 on the figure-eight S^1 vee S^1").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Poincare duality for closed oriented manifolds").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Poincare duality holds for non-orientable RP^2 over Z").verdict,
    "FALSIFIED",
  );
});

test("Wave 215.3: Multi-Turn MehlhornDynamicPerfectHashing -> verify_zero_secondary_collisions in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `MehlhornDynamicPerfectHashing` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_dietzfelbinger_mehlhorn_1994_fks_dynamic_perfect_hashing");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_zero_secondary_collisions(keys)` to MehlhornDynamicPerfectHashing",
    history: [
      { role: "user", text: "implement MehlhornDynamicPerfectHashing" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_fks_mehlhorn_perfect_hashing_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    ["-I", "-c", `${code}\nassert verify_zero_secondary_collisions([3, 17, 42, 99, 1024, 65537, 999983]) is True`],
    { timeout: 4000 },
  );
});

test("Wave 215.4: MADV_WIPEONFORK, PostgreSQL earthdistance+cube, LIMO 817-Sample Reasoning & Pomerantsev/Rebinder Solvers", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `MADV_WIPEONFORK` secret memory zeroing across fork", history: [] })?.route,
    "discourse:systems_linux_madv_wipeonfork_zeroed_child_anonymous_secret_pages",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `earthdistance` and `cube` index 3D chordal spatial queries?", history: [] })?.route,
    "discourse:db_postgres_earthdistance_cube_3d_chordal_gist_knn_radius_index",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `LIMO` Less-Is-More 817-sample reasoning curation", history: [] })?.route,
    "discourse:ml_limo_817_sample_cognitive_scaffolding_elicitation_hypothesis",
  );
  const po = tryGeneralCognition(
    "Compute the Pomerantsev number for heat source 500000 W/m3, thickness 0.01 m, conductivity 2.5 W/(m*K), and span 10 K",
  );
  assert.equal(po?.route, "general:pomerantsev_heat_number");
  assert.match(po?.answer ?? "", /\*\*2\*\*/);
});
