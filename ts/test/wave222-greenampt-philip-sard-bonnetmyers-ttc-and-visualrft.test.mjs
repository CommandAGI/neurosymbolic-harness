import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 222.1: Green-Ampt Infiltration Rate + Capillary Drive QA & Philip Infiltration + Sorptive QA", async () => {
  const engGa = new EpistemicComprehensionEngine();
  const rGa = await engGa.ingest(
    "A sandy-loam Green-Ampt soil column has saturated conductivity 12 mm/hr, suction head 200 mm, moisture deficit 0.3, and infiltrated depth 40 mm. Green-Ampt infiltration rate is 18.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rGa.verdict, "UNDERSTOOD");
  assert.match(rGa.markdownSummary, /\b30\b/);
  assert.equal((await engGa.tryResolveClarificationAsync("Green-Ampt infiltration rate is 30"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engGa.tryAnswerFollowUp("What is the Green-Ampt capillary drive?")?.answer ?? "", /\*\*60 mm\*\*/);

  const engPh = new EpistemicComprehensionEngine();
  const rPh = await engPh.ingest(
    "A ponded Philip vadose profile has sorptivity 20 mm/hr0.5, hydraulic transmissivity 6 mm/hr, and ponding duration 4 hr. Philip cumulative infiltration is 38.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rPh.verdict, "UNDERSTOOD");
  assert.match(rPh.markdownSummary, /\b64\b/);
  assert.equal((await engPh.tryResolveClarificationAsync("Philip cumulative infiltration is 64"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engPh.tryAnswerFollowUp("What is the Philip sorptive component?")?.answer ?? "", /\*\*40 mm\*\*/);
});

test("Wave 222.2: Sard Critical-Values Theorem & Bonnet-Myers Diameter Bound Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Sard's theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Sard's theorem holds for Whitney C^1 maps from R^2 to R").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove the Bonnet-Myers diameter bound theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove the Bonnet-Myers theorem guarantees compactness on a paraboloid").verdict,
    "FALSIFIED",
  );
});

test("Wave 222.3: Multi-Turn ShapleyScarfTopTradingCycles -> verify_ttc_core_blocking_coalition_free in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `ShapleyScarfTopTradingCycles` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_shapley_scarf_gale_1974_top_trading_cycles_housing_core");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_ttc_core_blocking_coalition_free()` to ShapleyScarfTopTradingCycles",
    history: [
      { role: "user", text: "implement ShapleyScarfTopTradingCycles" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_ttc_unique_strict_core_coalition_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_ttc_core_blocking_coalition_free() is True`], { timeout: 4000 });
});

test("Wave 222.4: PR_SET_IO_FLUSHER, PostgreSQL unaccent, Visual-RFT & Green-Ampt Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `PR_SET_IO_FLUSHER` OOM-exempt user-space block-daemon deadlock defense", history: [] })?.route,
    "discourse:systems_linux_pr_set_io_flusher_pf_memalloc_noio_userspace_block_daemon",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `unaccent` strip diacritics in full-text search pipelines?", history: [] })?.route,
    "discourse:db_postgres_unaccent_diacritic_folding_tsearch_immutable_wrapper",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `Visual-RFT` rule-based visual reinforcement fine-tuning", history: [] })?.route,
    "discourse:ml_visual_rft_verifiable_iou_cls_reward_few_shot_vlm_grpo",
  );
  const ga = tryGeneralCognition(
    "Compute Green-Ampt infiltration rate for conductivity 12 mm/hr, head 200 mm, deficit 0.3, and depth 40 mm",
  );
  assert.equal(ga?.route, "general:green_ampt_infiltration");
  assert.match(ga?.answer ?? "", /\*\*30 mm\/hr\*\*/);
});
