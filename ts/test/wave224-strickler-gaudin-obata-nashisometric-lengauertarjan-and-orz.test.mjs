import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 224.1: Strickler Smoothness Coefficient + Grain Scale QA & Gaudin Passing Fraction + Oversize QA", async () => {
  const engSt = new EpistemicComprehensionEngine();
  const rSt = await engSt.ingest(
    "A gravel-bed Strickler river reach has median grain diameter 0.015625 m. Strickler smoothness coefficient is 65.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rSt.verdict, "UNDERSTOOD");
  assert.match(rSt.markdownSummary, /\b42\.2\b/);
  assert.equal((await engSt.tryResolveClarificationAsync("Strickler smoothness coefficient is 42.2"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engSt.tryAnswerFollowUp("What is the Strickler sixth-root grain scale?")?.answer ?? "", /\*\*0\.5\*\*/);

  const engGd = new EpistemicComprehensionEngine();
  const rGd = await engGd.ingest(
    "A crushed-ore Gaudin classifier has sieve aperture 1 mm, size modulus 16 mm, and distribution exponent 0.5. Gaudin passing fraction is 0.6.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rGd.verdict, "UNDERSTOOD");
  assert.match(rGd.markdownSummary, /\b0\.25\b/);
  assert.equal((await engGd.tryResolveClarificationAsync("Gaudin passing fraction is 0.25"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engGd.tryAnswerFollowUp("What is the Gaudin retained oversize fraction?")?.answer ?? "", /\*\*0\.75\*\*/);
});

test("Wave 224.2: Obata Sphere Rigidity Eigenvalue Theorem & Nash Smooth Isometric Embedding Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Obata's sphere rigidity theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Obata's theorem implies RP^n achieves lambda_1 = n*k").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Nash's smooth isometric embedding theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Nash's isometric embedding theorem embeds the flat 2-torus C^2 isometrically into R^3").verdict,
    "FALSIFIED",
  );
});

test("Wave 224.3: Multi-Turn LengauerTarjanDominatorTree -> verify_lengauer_tarjan_against_vertex_deletion in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `LengauerTarjanDominatorTree` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_lengauer_tarjan_1979_semidominator_path_compression_idom");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_lengauer_tarjan_against_vertex_deletion()` to LengauerTarjanDominatorTree",
    history: [
      { role: "user", text: "implement LengauerTarjanDominatorTree" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_lengauer_tarjan_irreducible_cfg_idom_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_lengauer_tarjan_against_vertex_deletion() is True`], { timeout: 4000 });
});

test("Wave 224.4: PR_SET_TAGGED_ADDR_CTRL, PostgreSQL ltree, Open-Reasoner-Zero & Strickler Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `PR_SET_TAGGED_ADDR_CTRL` ARM64 MTE pointer tagging", history: [] })?.route,
    "discourse:systems_linux_pr_set_tagged_addr_ctrl_arm64_tbi_mte_sync_async_heap_safety",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `ltree` hierarchical materialized-path GiST ancestry queries work?", history: [] })?.route,
    "discourse:db_postgres_ltree_materialized_path_gist_lquery_ancestor_descendant",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `Open-Reasoner-Zero` minimalist vanilla PPO + GAE=1/1 large-scale RLVR", history: [] })?.route,
    "discourse:ml_open_reasoner_zero_vanilla_ppo_gae_1_1_minimalist_rlvr_scaling",
  );
  const st = tryGeneralCognition("Compute Strickler smoothness coefficient for diameter 0.015625 m");
  assert.equal(st?.route, "general:strickler_smoothness_coefficient");
  assert.match(st?.answer ?? "", /\*\*42\.2\*\*/);
});
