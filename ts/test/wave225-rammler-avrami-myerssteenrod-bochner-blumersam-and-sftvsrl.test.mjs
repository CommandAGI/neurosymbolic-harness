import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 225.1: Rammler Attenuation Exponent + Size Ratio QA & Avrami Extended Volume + Time Power QA", async () => {
  const engRm = new EpistemicComprehensionEngine();
  const rRm = await engRm.ingest(
    "A pulverized-coal Rammler cyclone has particle size 0.15 mm, characteristic size 0.05 mm, and uniformity index 2. Rammler attenuation exponent is 3.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rRm.verdict, "UNDERSTOOD");
  assert.match(rRm.markdownSummary, /\b9\b/);
  assert.equal((await engRm.tryResolveClarificationAsync("Rammler attenuation exponent is 9"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engRm.tryAnswerFollowUp("What is the Rammler normalized size ratio?")?.answer ?? "", /\*\*3\*\*/);

  const engAv = new EpistemicComprehensionEngine();
  const rAv = await engAv.ingest(
    "An isothermal Avrami polymer melt has rate constant 0.05, crystallization time 2 s, and growth exponent 3. Avrami extended volume fraction is 1.2.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rAv.verdict, "UNDERSTOOD");
  assert.match(rAv.markdownSummary, /\b0\.4\b/);
  assert.equal((await engAv.tryResolveClarificationAsync("Avrami extended volume fraction is 0.4"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engAv.tryAnswerFollowUp("What is the Avrami time power factor?")?.answer ?? "", /\*\*8\*\*/);
});

test("Wave 225.2: Myers-Steenrod Isometry Lie-Group Theorem & Bochner Harmonic 1-Form Vanishing Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove the Myers-Steenrod theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove the Myers-Steenrod theorem makes volume-preserving diffeomorphisms a finite Lie group").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Bochner's vanishing theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Bochner's theorem implies non-negative Ricci forces b_1 = 0 on a flat torus").verdict,
    "FALSIFIED",
  );
});

test("Wave 225.3: Multi-Turn BlumerSuffixAutomaton -> count_distinct_substrings_via_sam in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `BlumerSuffixAutomaton` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_blumer_1985_online_linear_suffix_automaton_dawg");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `count_distinct_substrings_via_sam(s)` to BlumerSuffixAutomaton",
    history: [
      { role: "user", text: "implement BlumerSuffixAutomaton" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_sam_endpos_distinct_substring_counter");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert count_distinct_substrings_via_sam('ababa') == 9`], { timeout: 4000 });
});

test("Wave 225.4: MADV_COLD/PAGEOUT, PostgreSQL btree_gin, SFT-Memorizes-RL-Generalizes & Avrami Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `MADV_COLD` and `MADV_PAGEOUT` proactive user-space LRU reclamation", history: [] })?.route,
    "discourse:systems_linux_madv_cold_madv_pageout_userspace_proactive_lru_reclaim",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `btree_gin` accelerate low-cardinality composite scalar + array GIN scans?", history: [] })?.route,
    "discourse:db_postgres_btree_gin_composite_scalar_plus_array_jsonb_bitmap_elimination",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `SFT-Memorizes-RL-Generalizes` Chu et al. OOD rule generalization study", history: [] })?.route,
    "discourse:ml_chu_2025_sft_memorizes_rl_generalizes_ood_rule_transfer",
  );
  const av = tryGeneralCognition("Compute Avrami extended volume fraction for constant 0.05, time 2 s, and exponent 3");
  assert.equal(av?.route, "general:avrami_extended_volume");
  assert.match(av?.answer ?? "", /\*\*0\.4\*\*/);
});
