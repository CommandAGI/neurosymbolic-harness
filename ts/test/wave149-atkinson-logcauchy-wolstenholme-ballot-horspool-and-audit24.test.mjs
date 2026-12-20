import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { trySymbolicMathAndPuzzles } from "../dist/systems-and-life.js";

test("Wave 149.1: Ideal Atkinson Cycle + Over-Expansion QA, Log-Cauchy Median + Q75 QA, & Audit #24 Celarent Verb Syllogism", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest(
    "An ideal Atkinson cycle engine has compression ratio 8, expansion ratio 12, and adiabatic index 1.4. Atkinson thermal efficiency is 72%.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /60\.1249%/);
  const rep1 = await eng.tryResolveClarificationAsync("Atkinson thermal efficiency is 60.1249%");
  assert.equal(rep1?.report?.verdict, "UNDERSTOOD");
  assert.equal(
    eng.tryAnswerFollowUp("What is the Atkinson over-expansion ratio?")?.route,
    "comprehension:admitted_atkinson_expansion_ratio_query",
  );

  const engLc = new EpistemicComprehensionEngine();
  const rLc = await engLc.ingest("A log-Cauchy distribution has location 2 and scale 1. Log-Cauchy median is 12.", {
    isKnownSymbol: () => true,
  });
  assert.notEqual(rLc.verdict, "UNDERSTOOD");
  assert.match(rLc.markdownSummary, /7\.3891/);
  const repLc = await engLc.tryResolveClarificationAsync("Log-Cauchy median is 7.3891");
  assert.equal(repLc?.report?.verdict, "UNDERSTOOD");
  const qaLc = engLc.tryAnswerFollowUp("What is the log-Cauchy upper quartile?");
  assert.equal(qaLc?.route, "comprehension:admitted_log_cauchy_q75_query");
  assert.match(qaLc?.answer ?? "", /20\.0855/);

  // Live Audit #24: Celarent Action-Verb Universal Negation Syllogism (3/3 lifted + NOT_UNDERSTOOD contradiction!)
  const engSyl = new EpistemicComprehensionEngine();
  const rSyl = await engSyl.ingest(
    "Every flight controller is a safety-critical module. No safety-critical module uses dynamic heap allocation. Flight controller uses dynamic heap allocation.",
    { isKnownSymbol: () => true },
  );
  assert.equal(rSyl.structuralCoverage, 1);
  assert.notEqual(rSyl.verdict, "UNDERSTOOD");
  assert.ok(rSyl.quarantinedClaims.length >= 1);
});

test("Wave 149.2: Wolstenholme's Congruence & Bertrand's Ballot Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Wolstenholme's congruence theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Wolstenholme's theorem holds for p = 3").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Bertrand's ballot theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Bertrand's ballot theorem gives positive probability when p = q").verdict,
    "FALSIFIED",
  );
});

test("Wave 149.3: BoyerMooreHorspool -> bmh_count_non_overlapping & Audit #24 Cubic / GCD+LCM / Exact Poisson", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "implement Nigel Horspool's `BoyerMooreHorspool` string search in Python",
    history: [],
  });
  assert.equal(t1?.route, "discourse:code_nigel_horspool_string_search");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `bmh_count_non_overlapping(bmh, text)` to BoyerMooreHorspool",
    history: [
      { role: "user", text: "implement BoyerMooreHorspool" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_bmh_count_non_overlapping");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert bmh_count_non_overlapping(BoyerMooreHorspool('aa'), 'aaaaa') == 2`], {
    timeout: 4000,
  });

  // Live Audit #24 math fixes: Cubic, Two-Integer GCD/LCM, & Exact Poisson
  const cub = trySymbolicMathAndPuzzles("solve x^3 - 6x^2 + 11x - 6 = 0");
  assert.equal(cub?.route, "math:cubic_equation_solve");
  assert.match(cub?.answer ?? "", /x_\{1\} = 1[\s\S]*x_\{2\} = 2[\s\S]*x_\{3\} = 3/);

  const gl = trySymbolicMathAndPuzzles("find the GCD, LCM, and prime factorization of 360 and 84");
  assert.equal(gl?.route, "math:gcd_lcm_bezout");
  assert.match(gl?.answer ?? "", /\*\*12\*\*[\s\S]*\*\*2520\*\*/);

  const pois = trySymbolicMathAndPuzzles("For X ~ Poisson(4), what is P(X <= 2)?");
  assert.equal(pois?.route, "math:poisson_distribution_exact");
  assert.match(pois?.answer ?? "", /0\.238103/);
});

test("Wave 149.4: Linux MAP_SYNC, Coroot eBPF Observability, DeepSeek-VL2 & Atkinson Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `MAP_SYNC` on DAX persistent memory", history: [] })?.route,
    "discourse:systems_linux_map_sync_dax_pmem_metadata_durability",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `Coroot` perform zero-instrumentation eBPF observability?", history: [] })?.route,
    "discourse:db_coroot_ebpf_zero_instrumentation_observability_slo",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `DeepSeek-VL2` dynamic tiling and MLA MoE", history: [] })?.route,
    "discourse:ml_deepseek_vl2_dynamic_tiling_and_mla_moe_vlm",
  );
  const cg = tryGeneralCognition(
    "For an Atkinson cycle with compression ratio 8, expansion ratio 12, and adiabatic index 1.4, compute thermal efficiency",
  );
  assert.equal(cg?.route, "general:atkinson_cycle_thermal_efficiency");
  assert.match(cg?.answer ?? "", /60\.1249%/);
});
