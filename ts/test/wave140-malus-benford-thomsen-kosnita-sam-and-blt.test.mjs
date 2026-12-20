import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 140.1: Malus Polarizer Intensity + Blocked QA & Benford First-Digit Probability + Uniform-Baseline Ratio QA", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest(
    "Linearly polarized light of incident intensity 800 W/m^2 passes through an analyzer rotated by 60 deg. Transmitted intensity is 400 W/m^2.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /200 W\/m\^2/);
  const rep1 = await eng.tryResolveClarificationAsync("Transmitted intensity is 200 W/m^2");
  assert.equal(rep1?.report?.verdict, "UNDERSTOOD");
  const qaBlk = eng.tryAnswerFollowUp("What is the Malus blocked intensity?");
  assert.equal(qaBlk?.route, "comprehension:admitted_malus_blocked_intensity_query");
  assert.match(qaBlk?.answer ?? "", /600/);

  const engBf = new EpistemicComprehensionEngine();
  const rBf = await engBf.ingest(
    "A Benford first-digit distribution in base 10 evaluates leading digit 1. Benford probability is 11.111%.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rBf.verdict, "UNDERSTOOD");
  assert.match(rBf.markdownSummary, /30\.103%/);
  const repBf = await engBf.tryResolveClarificationAsync("Benford probability is 30.103%");
  assert.equal(repBf?.report?.verdict, "UNDERSTOOD");
  const qaBf = engBf.tryAnswerFollowUp("What is the Benford uniform-baseline ratio?");
  assert.equal(qaBf?.route, "comprehension:admitted_benford_uniform_ratio_query");
  assert.match(qaBf?.answer ?? "", /2\.7093/);
});

test("Wave 140.2: Thomsen's 6-Cycle Parallel-Walk & Kosnita's Circumcenter-Concurrency Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Thomsen's triangle theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Thomsen's figure closes in 3 steps P_3 = P_0 for every starting point").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Kosnita's theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Kosnita's theorem coincides with the circumcenter O for every scalene triangle").verdict,
    "FALSIFIED",
  );
});

test("Wave 140.3: Multi-Turn PrioritySearchTree -> pst_three_sided_query in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "implement McCreight's 2D `PrioritySearchTree` in Python",
    history: [],
  });
  assert.equal(t1?.route, "discourse:code_mccreight_priority_search_tree");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `pst_three_sided_query(pst, x_lo, x_hi, y_max)` to PrioritySearchTree",
    history: [
      { role: "user", text: "implement PrioritySearchTree" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_pst_three_sided_query");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    [
      "-I",
      "-c",
      `${code}\npts = [(1.0, 5.0), (2.0, 2.0), (3.0, 8.0), (4.0, 1.0), (5.0, 4.0)]\npst = PrioritySearchTree(pts)\nassert pst_three_sided_query(pst, 1.5, 4.5, 3.0) == [(2.0, 2.0), (4.0, 1.0)]`,
    ],
    { timeout: 4000 },
  );
});

test("Wave 140.4: Linux AT_EXECVE_CHECK, Feldera DBSP Z-Sets, MatFormer + Mixture-of-Depths & Malus Direct Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "explain Linux `AT_EXECVE_CHECK` for Python and shell script verification",
      history: [],
    })?.route,
    "discourse:systems_linux_at_execve_check_script_integrity",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "how does `Feldera` `DBSP` perform incremental view maintenance with Z-sets?",
      history: [],
    })?.route,
    "discourse:db_feldera_dbsp_zset_incremental_view_maintenance",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "explain `MatFormer` nested Matryoshka FFN sub-model extraction and speculative draft slicing",
      history: [],
    })?.route,
    "discourse:ml_matformer_nested_matryoshka_ffn_elastic_deployment",
  );
  const cg = tryGeneralCognition(
    "Using Malus's law for incident intensity 800 W/m^2 through an analyzer at 60 deg, compute transmitted intensity",
  );
  assert.equal(cg?.route, "general:malus_polarizer_intensity");
  assert.match(cg?.answer ?? "", /200 W\/m\^2/);
});
