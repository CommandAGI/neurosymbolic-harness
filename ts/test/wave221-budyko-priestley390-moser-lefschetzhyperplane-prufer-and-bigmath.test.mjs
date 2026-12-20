import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 221.1 (390th Epistemic Family!): Budyko Dryness Index + Energy QA & Priestley-Taylor Evaporation + Equilibrium Fraction QA", async () => {
  const engBu = new EpistemicComprehensionEngine();
  const rBu = await engBu.ingest(
    "A temperate Budyko river basin has net radiation 3000 MJ/m2, vaporization heat 2.5 MJ/kg, and annual precipitation 800 mm. Budyko dryness index is 0.6.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rBu.verdict, "UNDERSTOOD");
  assert.match(rBu.markdownSummary, /\b1\.5\b/);
  assert.equal((await engBu.tryResolveClarificationAsync("Budyko dryness index is 1.5"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engBu.tryAnswerFollowUp("What is the Budyko precipitation energy equivalent?")?.answer ?? "", /\*\*2000 MJ\/m2\*\*/);

  const engPt = new EpistemicComprehensionEngine();
  const rPt = await engPt.ingest(
    "A well-watered Priestley-Taylor pasture has alpha coefficient 1.26, saturation slope 0.15 kPa/K, psychrometric constant 0.06 kPa/K, and available radiation equivalent 7 mm/d. Priestley-Taylor evaporation rate is 3.8.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rPt.verdict, "UNDERSTOOD");
  assert.match(rPt.markdownSummary, /\b6\.3\b/);
  assert.equal((await engPt.tryResolveClarificationAsync("Priestley-Taylor evaporation rate is 6.3"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engPt.tryAnswerFollowUp("What is the Priestley-Taylor equilibrium fraction?")?.answer ?? "", /\*\*0\.7143\*\*/);
});

test("Wave 221.2: Moser Volume-Form Isotopy Theorem & Lefschetz Hyperplane Section Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Moser's volume-form theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Moser's volume-form theorem pulls back volume forms with unequal total volumes").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove the Lefschetz hyperplane theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove the Lefschetz hyperplane theorem holds for non-ample divisors").verdict,
    "FALSIFIED",
  );
});

test("Wave 221.3: Multi-Turn PruferTreeSequenceBijection -> verify_cayley_all_four_vertex_trees in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `PruferTreeSequenceBijection` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_prufer_1918_labeled_tree_sequence_bijection");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_cayley_all_four_vertex_trees()` to PruferTreeSequenceBijection",
    history: [
      { role: "user", text: "implement PruferTreeSequenceBijection" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_prufer_cayley_bijection_16_trees_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_cayley_all_four_vertex_trees() is True`], { timeout: 4000 });
});

test("Wave 221.4: PR_SET_TIMERSLACK, PostgreSQL isn, Big-Math-Verified & Priestley-Taylor Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `PR_SET_TIMERSLACK` timer-coalescing wakeup jitter control", history: [] })?.route,
    "discourse:systems_linux_pr_set_timerslack_hrtimer_coalescing_jitter_bound",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `isn` validate ISBN-13 and EAN-13 check digits?", history: [] })?.route,
    "discourse:db_postgres_isn_isbn13_ean13_gtin_64bit_check_digit_validation",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `Big-Math-Verified` 250k RL-curated math problems", history: [] })?.route,
    "discourse:ml_big_math_verified_250k_pass_rate_filtered_rl_math_corpus",
  );
  const pt = tryGeneralCognition(
    "Compute Priestley-Taylor evaporation for alpha 1.26, slope 0.15 kPa/K, constant 0.06 kPa/K, and equivalent 7 mm/d",
  );
  assert.equal(pt?.route, "general:priestley_taylor_evaporation");
  assert.match(pt?.answer ?? "", /\*\*6\.3 mm\/d\*\*/);
});
