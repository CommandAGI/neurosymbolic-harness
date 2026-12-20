import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 235.1: Newmark Circular Footing Stress (#417) & Vesic Cavity Rigidity Index (#418) Epistemic Audit", async () => {
  const engNw = new EpistemicComprehensionEngine();
  const rNw = await engNw.ingest(
    "A circular Newmark loaded footing has uniform contact pressure 250 kPa, footing radius 4 m, and target depth 3 m. Newmark centerline vertical stress is 95.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rNw.verdict, "UNDERSTOOD");
  assert.match(rNw.markdownSummary, /\b196\b/);
  assert.equal(
    (await engNw.tryResolveClarificationAsync("Newmark centerline vertical stress is 196"))?.report?.verdict,
    "UNDERSTOOD",
  );
  assert.match(engNw.tryAnswerFollowUp("What is the Newmark influence coefficient?")?.answer ?? "", /\*\*0\.784\*\*/);

  const engVs = new EpistemicComprehensionEngine();
  const rVs = await engVs.ingest(
    "An elastoplastic Vesic soil cavity has shear modulus 18000 kPa, cohesion intercept 30 kPa, and frictional shear component 60 kPa. Vesic rigidity index is 85.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rVs.verdict, "UNDERSTOOD");
  assert.match(rVs.markdownSummary, /\b200\b/);
  assert.equal((await engVs.tryResolveClarificationAsync("Vesic rigidity index is 200"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engVs.tryAnswerFollowUp("What is the Vesic total shear strength?")?.answer ?? "", /\*\*90 kPa\*\*/);
});

test("Wave 235.2: Hard Lefschetz Theorem & Hodge Index Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove the Hard Lefschetz theorem on compact Kahler manifolds").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove the Hard Lefschetz theorem holds on the non-Kahler Hopf surface").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove the Hodge index theorem on compact Kahler surfaces").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove the Hodge index theorem makes the intersection form positive-definite on H^{1,1}").verdict,
    "FALSIFIED",
  );
});

test("Wave 235.3: Multi-Turn ToddCoxeterCosetEnumeration -> verify_todd_coxeter_s3_and_a4_presentations in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `ToddCoxeterCosetEnumeration` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_todd_coxeter_1936_hlt_union_find_coset_enumeration");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_todd_coxeter_s3_and_a4_presentations()` to ToddCoxeterCosetEnumeration",
    history: [
      { role: "user", text: "implement ToddCoxeterCosetEnumeration" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_todd_coxeter_coxeter_group_s3_a4_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_todd_coxeter_s3_and_a4_presentations() is True`], { timeout: 4000 });
});

test("Wave 235.4: PR_SET_SECUREBITS, PostgreSQL pgstattuple, DeepCoder-14B & Newmark/Vesic Solvers", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `PR_SET_SECUREBITS` and `SECBIT_NOROOT` capability sandboxes", history: [] })?.route,
    "discourse:systems_linux_pr_set_securebits_secbit_noroot_pure_capability_sandbox",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `pgstattuple` `pgstattuple_approx` skip visibility-map pages?", history: [] })
      ?.route,
    "discourse:db_postgres_pgstattuple_approx_visibility_map_dead_bloat_scan",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `DeepCoder-14B` iterative context lengthening and overlong filtering", history: [] })?.route,
    "discourse:ml_deepcoder_14b_iterative_context_lengthening_overlong_filtering_code_rlvr",
  );
  const nw = tryGeneralCognition("Compute Newmark centerline vertical stress for pressure 250 kPa, radius 4 m, and depth 3 m");
  assert.equal(nw?.route, "general:newmark_circular_footing_stress");
  assert.match(nw?.answer ?? "", /\*\*196 kPa\*\*/);
  const vs = tryGeneralCognition("Compute Vesic rigidity index for shear modulus 18000 kPa, cohesion 30 kPa, and shear component 60 kPa");
  assert.equal(vs?.route, "general:vesic_rigidity_index");
  assert.match(vs?.answer ?? "", /\*\*200\*\*/);
});
