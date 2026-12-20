import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 223.1: Holtan Infiltration Rate + Storage QA & Bazin Discharge Coefficient + Roughness Ratio QA", async () => {
  const engHl = new EpistemicComprehensionEngine();
  const rHl = await engHl.ingest(
    "A vegetated Holtan prairie catchment has steady infiltration 8 mm/hr, vegetative index 0.5, available pore storage 16 mm, and Holtan exponent 1.5. Holtan infiltration rate is 22.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rHl.verdict, "UNDERSTOOD");
  assert.match(rHl.markdownSummary, /\b40\b/);
  assert.equal((await engHl.tryResolveClarificationAsync("Holtan infiltration rate is 40"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engHl.tryAnswerFollowUp("What is the Holtan storage enhancement?")?.answer ?? "", /\*\*32 mm\/hr\*\*/);

  const engBz = new EpistemicComprehensionEngine();
  const rBz = await engBz.ingest(
    "A masonry Bazin aqueduct has roughness parameter 0.45 m0.5 and hydraulic radius 0.81 m. Bazin discharge coefficient is 74.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rBz.verdict, "UNDERSTOOD");
  assert.match(rBz.markdownSummary, /\b58\b/);
  assert.equal((await engBz.tryResolveClarificationAsync("Bazin discharge coefficient is 58"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engBz.tryAnswerFollowUp("What is the Bazin relative roughness term?")?.answer ?? "", /\*\*0\.5\*\*/);
});

test("Wave 223.2: Synge Positive-Sectional-Curvature Theorem & Preissman Negative-Curvature Abelian Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Synge's theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Synge's theorem forces odd-dimensional lens space S^3 / Z_3 to be simply connected").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Preissman's theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Preissman's theorem holds on a flat torus").verdict,
    "FALSIFIED",
  );
});

test("Wave 223.3: Multi-Turn EdmondsMatroidIntersection -> verify_edmonds_matroid_minimax_rank_duality in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `EdmondsMatroidIntersection` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_edmonds_1970_exchange_digraph_matroid_intersection");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_edmonds_matroid_minimax_rank_duality()` to EdmondsMatroidIntersection",
    history: [
      { role: "user", text: "implement EdmondsMatroidIntersection" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_edmonds_matroid_minimax_rank_duality_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_edmonds_matroid_minimax_rank_duality() is True`], { timeout: 4000 });
});

test("Wave 223.4: PR_SET_SYSCALL_USER_DISPATCH, PostgreSQL hstore, DeepScaleR-1.5B & Bazin Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `PR_SET_SYSCALL_USER_DISPATCH` Wine/Proton fast user-space syscall interception", history: [] })?.route,
    "discourse:systems_linux_pr_set_syscall_user_dispatch_sigsys_selector_wine_emulation",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `hstore` binary key-value GiST/GIN containment indexing work?", history: [] })?.route,
    "discourse:db_postgres_hstore_flat_key_value_gin_gist_containment_index",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `DeepScaleR-1.5B-Preview` iterative context-lengthening math RL", history: [] })?.route,
    "discourse:ml_deepscaler_1_5b_iterative_context_window_lengthening_8k_16k_24k_grpo",
  );
  const bz = tryGeneralCognition(
    "Compute Bazin discharge coefficient for parameter 0.45 m0.5 and hydraulic radius 0.81 m",
  );
  assert.equal(bz?.route, "general:bazin_discharge_coefficient");
  assert.match(bz?.answer ?? "", /\*\*58\*\*/);
});
