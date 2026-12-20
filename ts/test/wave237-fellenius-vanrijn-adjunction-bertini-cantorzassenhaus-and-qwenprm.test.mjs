import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 237.1: Fellenius Ordinary Slices (#421) & Van Rijn Reference Concentration (#422) Epistemic Audit", async () => {
  const engFl = new EpistemicComprehensionEngine();
  const rFl = await engFl.ingest(
    "A rotational Fellenius slip circle has cohesive arc resistance 120 kN/m, frictional normal resistance 240 kN/m, and tangential gravity drive 200 kN/m. Fellenius ordinary safety factor is 1.1.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rFl.verdict, "UNDERSTOOD");
  assert.match(rFl.markdownSummary, /1\.8/);
  assert.equal(
    (await engFl.tryResolveClarificationAsync("Fellenius ordinary safety factor is 1.8"))?.report?.verdict,
    "UNDERSTOOD",
  );
  assert.match(engFl.tryAnswerFollowUp("What is the Fellenius total resisting shear?")?.answer ?? "", /\*\*360 kN\/m\*\*/);

  const engVr = new EpistemicComprehensionEngine();
  const rVr = await engVr.ingest(
    "An estuarine VanRijn suspension layer has relative grain height 0.5, transport stage 4, and dimensionless particle parameter 1. VanRijn reference concentration is 0.22.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rVr.verdict, "UNDERSTOOD");
  assert.match(rVr.markdownSummary, /0\.06/);
  assert.equal(
    (await engVr.tryResolveClarificationAsync("VanRijn reference concentration is 0.06"))?.report?.verdict,
    "UNDERSTOOD",
  );
  assert.match(engVr.tryAnswerFollowUp("What is the VanRijn stage power factor?")?.answer ?? "", /\*\*8\*\*/);
});

test("Wave 237.2: Adjunction Formula for Smooth Hypersurfaces & Bertini's Smoothness Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove the Adjunction formula for smooth hypersurfaces").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove the Adjunction formula computes geometric genus without conductor on a singular nodal cubic").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Bertini's smoothness theorem in characteristic zero").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Bertini's smoothness theorem holds in positive characteristic").verdict,
    "FALSIFIED",
  );
});

test("Wave 237.3: Multi-Turn CantorZassenhausFpFactorization -> verify_cantor_zassenhaus_quartic_roots in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `CantorZassenhausFpFactorization` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_cantor_zassenhaus_1981_equal_degree_polynomial_splitting");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_cantor_zassenhaus_quartic_roots()` to CantorZassenhausFpFactorization",
    history: [
      { role: "user", text: "implement CantorZassenhausFpFactorization" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_cantor_zassenhaus_fp_quartic_root_split_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_cantor_zassenhaus_quartic_roots() is True`], { timeout: 4000 });
});

test("Wave 237.4: PR_SET_TSC, PostgreSQL sepgsql, Qwen2.5-Math-PRM & Fellenius/VanRijn Solvers", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `PR_SET_TSC` (`PR_TSC_SIGSEGV`) trapping RDTSC for replay", history: [] })?.route,
    "discourse:systems_linux_pr_set_tsc_cr4_tsd_rdtsc_trap_deterministic_replay",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `sepgsql` enforce SELinux mandatory access control?", history: [] })?.route,
    "discourse:db_postgres_sepgsql_selinux_mandatory_access_control_object_hooks",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `Qwen2.5-Math-PRM` consensus filtering between MC rollouts and LLM judge", history: [] })
      ?.route,
    "discourse:ml_qwen25_math_prm_mc_llm_judge_consensus_filtering",
  );
  const fl = tryGeneralCognition(
    "Compute Fellenius ordinary safety factor for cohesive arc resistance 120 kN/m, frictional normal resistance 240 kN/m, and gravity drive 200 kN/m",
  );
  assert.equal(fl?.route, "general:fellenius_safety_factor");
  assert.match(fl?.answer ?? "", /\*\*1\.8\*\*/);
  const vr = tryGeneralCognition(
    "Compute VanRijn reference concentration for relative height 0.5, transport stage 4, and particle parameter 1",
  );
  assert.equal(vr?.route, "general:vanrijn_reference_concentration");
  assert.match(vr?.answer ?? "", /\*\*0\.06\*\*/);
});
