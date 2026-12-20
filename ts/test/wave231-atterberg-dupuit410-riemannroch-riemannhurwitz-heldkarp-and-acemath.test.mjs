import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 231.1: Atterberg Liquidity Index (#409) & Dupuit-Forchheimer Phreatic Seepage (#410) Epistemic Audit", async () => {
  const engAt = new EpistemicComprehensionEngine();
  const rAt = await engAt.ingest(
    "A remolded Atterberg silty clay has natural water content 38, plastic limit 20, and liquid limit 44. Atterberg liquidity index is 0.25.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rAt.verdict, "UNDERSTOOD");
  assert.match(rAt.markdownSummary, /0\.75/);
  assert.equal((await engAt.tryResolveClarificationAsync("Atterberg liquidity index is 0.75"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engAt.tryAnswerFollowUp("What is the Atterberg plasticity index?")?.answer ?? "", /\*\*24\*\*/);

  const engDp = new EpistemicComprehensionEngine();
  const rDp = await engDp.ingest(
    "An unconfined Dupuit phreatic embankment has hydraulic conductivity 4 m/d, upstream water table head 10 m, downstream water table head 6 m, and seepage length 32 m. Dupuit unit seepage discharge is 9.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rDp.verdict, "UNDERSTOOD");
  assert.match(rDp.markdownSummary, /\b4\b/);
  assert.equal((await engDp.tryResolveClarificationAsync("Dupuit unit seepage discharge is 4"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engDp.tryAnswerFollowUp("What is the Dupuit squared head drop?")?.answer ?? "", /\*\*64 m2\*\*/);
});

test("Wave 231.2: Riemann-Roch Theorem & Riemann-Hurwitz Ramification Genus Formula + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove the Riemann-Roch theorem for compact Riemann surfaces").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove the Riemann-Roch theorem without the canonical specialty term").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove the Riemann-Hurwitz ramification genus formula").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove the Riemann-Hurwitz formula under wild ramification with tame formula").verdict,
    "FALSIFIED",
  );
});

test("Wave 231.3: Multi-Turn BellmanHeldKarpExactTsp -> verify_bellman_held_karp_against_permutations in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `BellmanHeldKarpExactTsp` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_bellman_held_karp_1962_subset_dp_exact_tsp");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_bellman_held_karp_against_permutations()` to BellmanHeldKarpExactTsp",
    history: [
      { role: "user", text: "implement BellmanHeldKarpExactTsp" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_bellman_held_karp_asymmetric_permutation_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_bellman_held_karp_against_permutations() is True`], { timeout: 4000 });
});

test("Wave 231.4: MADV_HWPOISON/SOFT_OFFLINE, PostgreSQL tsm_system_rows, AceMath & Atterberg/Dupuit Solvers", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `MADV_HWPOISON` and `MADV_SOFT_OFFLINE` ECC DRAM fault injection", history: [] })
      ?.route,
    "discourse:systems_linux_madv_hwpoison_madv_soft_offline_ecc_mce_fault_injection",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `tsm_system_rows` `TABLESAMPLE SYSTEM_ROWS(n)` sample exact rows?", history: [] })
      ?.route,
    "discourse:db_postgres_tsm_system_rows_exact_count_block_wraparound_sampler",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain NVIDIA `AceMath` cross-domain math SFT and AceMath-RM reward modeling", history: [] })?.route,
    "discourse:ml_acemath_nvidia_cross_domain_math_sft_rm_iterative_alignment",
  );
  const at = tryGeneralCognition("Compute Atterberg liquidity index for natural water content 38, plastic limit 20, and liquid limit 44");
  assert.equal(at?.route, "general:atterberg_liquidity_index");
  assert.match(at?.answer ?? "", /\*\*0\.75\*\*/);
  const dp = tryGeneralCognition(
    "Compute Dupuit unit seepage discharge for hydraulic conductivity 4 m/d, upstream water table head 10 m, downstream water table head 6 m, and seepage length 32 m",
  );
  assert.equal(dp?.route, "general:dupuit_phreatic_seepage");
  assert.match(dp?.answer ?? "", /\*\*4 m2\/d\*\*/);
});
