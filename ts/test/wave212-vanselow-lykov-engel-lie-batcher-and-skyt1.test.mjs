import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 212.1: Vanselow Selectivity + Mole Ratio QA & Lykov Drying Number + Reciprocal QA", async () => {
  const engVa = new EpistemicComprehensionEngine();
  const rVa = await engVa.ingest(
    "A zeolite Vanselow ion exchanger has exchanger species-A fraction 0.6, exchanger species-B fraction 0.4, aqueous species-B activity 0.8, and aqueous species-A activity 0.3. Vanselow selectivity coefficient is 1.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rVa.verdict, "UNDERSTOOD");
  assert.match(rVa.markdownSummary, /\b4\b/);
  assert.equal((await engVa.tryResolveClarificationAsync("Vanselow selectivity coefficient is 4"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engVa.tryAnswerFollowUp("What is the Vanselow solid-phase mole ratio?")?.answer ?? "", /\*\*1\.5\*\*/);

  const engLy = new EpistemicComprehensionEngine();
  const rLy = await engLy.ingest(
    "A hygroscopic timber drying slab has moisture diffusivity 0.0000003 m2/s and thermal diffusivity 0.0000015 m2/s. Lykov number is 0.7.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rLy.verdict, "UNDERSTOOD");
  assert.match(rLy.markdownSummary, /\b0\.2\b/);
  assert.equal((await engLy.tryResolveClarificationAsync("Lykov number is 0.2"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engLy.tryAnswerFollowUp("What is the Lykov reciprocal thermal-moisture ratio?")?.answer ?? "", /\*\*5\*\*/);
});

test("Wave 212.2: Engel's Ad-Nilpotent Lie Algebra Theorem & Lie's Solvable Triangularization Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Engel's Lie algebra theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Engel's theorem holds for infinite-dimensional Golod-Shafarevich Lie algebras").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Lie's solvable Lie algebra triangularization theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Lie's triangularization theorem holds over R for real rotation Lie algebras").verdict,
    "FALSIFIED",
  );
});

test("Wave 212.3: Multi-Turn BatcherOddEvenMergesortNetwork -> verify_batcher_zero_one_principle in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `BatcherOddEvenMergesortNetwork` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_batcher_1968_odd_even_mergesort_comparator_network");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_batcher_zero_one_principle(n_pow2)` to BatcherOddEvenMergesortNetwork",
    history: [
      { role: "user", text: "implement BatcherOddEvenMergesortNetwork" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_batcher_zero_one_principle_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    ["-I", "-c", `${code}\nassert verify_batcher_zero_one_principle(4) is True and verify_batcher_zero_one_principle(8) is True`],
    { timeout: 4000 },
  );
});

test("Wave 212.4: SO_DOMAIN / SO_PROTOCOL, PostgreSQL bloom Index, Berkeley Sky-T1-32B & Direct Vanselow / Lykov Solvers", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux socket options `SO_DOMAIN` and `SO_PROTOCOL` getsockopt introspection", history: [] })?.route,
    "discourse:systems_linux_so_domain_so_protocol_fd_handoff_introspection",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `bloom` signature-file index accelerate multi-column equality subsets?", history: [] })?.route,
    "discourse:db_postgres_bloom_signature_file_arbitrary_column_subset_equality_index",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `Berkeley Sky-T1-32B` rejection-sampled reasoning distillation", history: [] })?.route,
    "discourse:ml_berkeley_sky_t1_32b_rejection_sampled_reasoning_distillation",
  );
  const cg = tryGeneralCognition(
    "Compute the Lykov number for moisture diffusivity 0.0000003 m2/s and thermal diffusivity 0.0000015 m2/s",
  );
  assert.equal(cg?.route, "general:lykov_drying_number");
  assert.match(cg?.answer ?? "", /\*\*0\.2\*\*/);
});
