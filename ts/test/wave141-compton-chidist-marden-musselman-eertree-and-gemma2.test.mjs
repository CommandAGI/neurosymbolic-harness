import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 141.1: Compton X-Ray Scattering Shift + Scattered Wavelength QA & Chi(k) Mean + Variance QA", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest(
    "An X-ray photon undergoes Compton scattering off a free electron at angle 90 deg. Compton wavelength shift is 4.8526 pm.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /2\.4263 pm/);
  const rep1 = await eng.tryResolveClarificationAsync("Compton wavelength shift is 2.4263 pm");
  assert.equal(rep1?.report?.verdict, "UNDERSTOOD");
  const qaLam = eng.tryAnswerFollowUp("for incident wavelength 20 pm, what is the Compton scattered wavelength?");
  assert.equal(qaLam?.route, "comprehension:admitted_compton_scattered_wavelength_query");
  assert.match(qaLam?.answer ?? "", /22\.4263/);

  const engCd = new EpistemicComprehensionEngine();
  const rCd = await engCd.ingest("A chi distribution has 2 degrees of freedom. Chi mean is 2.", {
    isKnownSymbol: () => true,
  });
  assert.notEqual(rCd.verdict, "UNDERSTOOD");
  assert.match(rCd.markdownSummary, /1\.2533/);
  const repCd = await engCd.tryResolveClarificationAsync("Chi mean is 1.2533");
  assert.equal(repCd?.report?.verdict, "UNDERSTOOD");
  const qaCd = engCd.tryAnswerFollowUp("What is the chi distribution variance?");
  assert.equal(qaCd?.route, "comprehension:admitted_chi_variance_query");
  assert.match(qaCd?.answer ?? "", /0\.4292/);
});

test("Wave 141.2: Siebeck-Marden Cubic Steiner-Inellipse & Musselman's Circle Reflection Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Marden's cubic derivative theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Marden's theorem roots always equal the incenter for every scalene triangle").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Musselman's circle theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Musselman's theorem circles always concur at the centroid G for every scalene triangle")
      .verdict,
    "FALSIFIED",
  );
});

test("Wave 141.3: Multi-Turn SleatorTarjanLinkCutTree -> lct_path_xor in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "implement `SleatorTarjanLinkCutTree` dynamic forest with splay and make_root in Python",
    history: [],
  });
  assert.equal(t1?.route, "discourse:code_sleator_tarjan_link_cut_tree");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `lct_path_xor(lct, u, v)` to SleatorTarjanLinkCutTree",
    history: [
      { role: "user", text: "implement SleatorTarjanLinkCutTree" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_lct_path_xor");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    [
      "-I",
      "-c",
      `${code}\nlct = SleatorTarjanLinkCutTree([5, 9, 12, 7]); lct.link(0, 1); lct.link(1, 2); lct.link(2, 3); assert lct_path_xor(lct, 0, 3) == (5 ^ 9 ^ 12 ^ 7)`,
    ],
    { timeout: 4000 },
  );
});

test("Wave 141.4: Linux kcmp(2), SpiceDB Google Zanzibar Zookie/NewEnemy, Gemma 2 Soft-Capping & Compton Direct Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "explain Linux `kcmp` and `KCMP_FILE` KASLR-safe pointer ordering",
      history: [],
    })?.route,
    "discourse:systems_linux_kcmp_kaslr_safe_kernel_object_identity",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "how does `SpiceDB` implement Google Zanzibar Zookie tokens against the New Enemy problem?",
      history: [],
    })?.route,
    "discourse:db_spicedb_zanzibar_zookie_new_enemy_rebac",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "explain `Gemma 2` logit soft-capping, local-global sliding-window attention, and distillation",
      history: [],
    })?.route,
    "discourse:ml_gemma2_interleaved_local_global_and_logit_soft_capping",
  );
  const cg = tryGeneralCognition("Compute the Compton scattering wavelength shift at angle 90 deg");
  assert.equal(cg?.route, "general:compton_wavelength_shift");
  assert.match(cg?.answer ?? "", /2\.4263/);
});
