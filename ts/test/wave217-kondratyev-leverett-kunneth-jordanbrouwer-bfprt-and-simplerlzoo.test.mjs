import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 217.1: Kondratyev Uniformity Factor + Conductance QA & Leverett Capillary Function + Pore Length QA", async () => {
  const engKn = new EpistemicComprehensionEngine();
  const rKn = await engKn.ingest(
    "A regular-regime Kondratyev calorimeter has volumetric heat capacity 2000000 J/(m3*K), body volume 0.003 m3, cooling rate 0.003 1/s, convection coefficient 150 W/(m2*K), and surface area 0.2 m2. Kondratyev uniformity factor is 0.2.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rKn.verdict, "UNDERSTOOD");
  assert.match(rKn.markdownSummary, /\b0\.6\b/);
  assert.equal((await engKn.tryResolveClarificationAsync("Kondratyev uniformity factor is 0.6"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engKn.tryAnswerFollowUp("What is the Kondratyev surface conductance?")?.answer ?? "", /\*\*30 W\/K\*\*/);

  const engLv = new EpistemicComprehensionEngine();
  const rLv = await engLv.ingest(
    "A sandstone Leverett core plug has capillary pressure 50 Pa, interfacial tension 0.04 N/m, permeability 0.00000009 m2, and porosity 0.25. Leverett capillary function is 2.1.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rLv.verdict, "UNDERSTOOD");
  assert.match(rLv.markdownSummary, /\b0\.75\b/);
  assert.equal((await engLv.tryResolveClarificationAsync("Leverett capillary function is 0.75"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engLv.tryAnswerFollowUp("What is the Leverett pore length scale?")?.answer ?? "", /\*\*600 um\*\*/);
});

test("Wave 217.2: Kunneth Tensor-Tor Formula & Jordan-Brouwer Separation Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove the Kunneth formula").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove the Kunneth formula holds as a pure tensor product over Z without Tor").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove the Jordan-Brouwer separation theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove the Jordan-Brouwer separation theorem holds on a torus T^2").verdict,
    "FALSIFIED",
  );
});

test("Wave 217.3: Multi-Turn BlumFloydPrattRivestTarjanSelect -> verify_bfprt_linear_select_all_ranks in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `BlumFloydPrattRivestTarjanSelect` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_bfprt_1973_deterministic_linear_median_of_medians_select");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_bfprt_linear_select_all_ranks(arr)` to BlumFloydPrattRivestTarjanSelect",
    history: [
      { role: "user", text: "implement BlumFloydPrattRivestTarjanSelect" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_bfprt_median_of_medians_all_ranks_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    ["-I", "-c", `${code}\nassert verify_bfprt_linear_select_all_ranks([9, -2, 14, 0, 9, 3, -7, 21, 5, 11, 2, 8]) is True`],
    { timeout: 4000 },
  );
});

test("Wave 217.4: PR_SET_NO_NEW_PRIVS, PostgreSQL seg GiST, SimpleRL-Zoo & Leverett Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `PR_SET_NO_NEW_PRIVS` setuid privilege escalation lock", history: [] })?.route,
    "discourse:systems_linux_pr_set_no_new_privs_execve_setuid_seccomp_prerequisite",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `seg` GiST interval-uncertainty range indexing work?", history: [] })?.route,
    "discourse:db_postgres_seg_laboratory_measurement_uncertainty_interval_gist",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `SimpleRL-Zoo` zero-SFT base-model rule-based RL scaling", history: [] })?.route,
    "discourse:ml_simplerl_zoo_zero_sft_rule_based_rl_across_base_model_families",
  );
  const lv = tryGeneralCognition(
    "Compute the Leverett J-function for pressure 50 Pa, tension 0.04 N/m, permeability 0.00000009 m2, and porosity 0.25",
  );
  assert.equal(lv?.route, "general:leverett_j_function");
  assert.match(lv?.answer ?? "", /\*\*0\.75\*\*/);
});
