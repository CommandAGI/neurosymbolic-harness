import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 207.1: Monod Specific Growth Rate + Saturation Fraction QA & Haldane Growth Rate + Optimal Substrate QA", async () => {
  const engMo = new EpistemicComprehensionEngine();
  const rMo = await engMo.ingest(
    "A continuous chemostat bioreactor has maximum growth rate 0.9 1/h, substrate concentration 6 g/L, and Monod saturation constant 3 g/L. Monod specific growth rate is 0.25.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rMo.verdict, "UNDERSTOOD");
  assert.match(rMo.markdownSummary, /\b0\.6\b/);
  assert.equal((await engMo.tryResolveClarificationAsync("Monod specific growth rate is 0.6"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engMo.tryAnswerFollowUp("What is the Monod substrate saturation fraction?")?.answer ?? "", /\*\*0\.6667\*\*/);

  const engHa = new EpistemicComprehensionEngine();
  const rHa = await engHa.ingest(
    "A phenol-degrading Haldane bioreactor has maximum growth rate 1.2 1/h, substrate concentration 4 g/L, saturation constant 2 g/L, and Haldane inhibition constant 8 g/L. Haldane growth rate is 0.2.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rHa.verdict, "UNDERSTOOD");
  assert.match(rHa.markdownSummary, /\b0\.6\b/);
  assert.equal((await engHa.tryResolveClarificationAsync("Haldane growth rate is 0.6"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engHa.tryAnswerFollowUp("What is the Haldane optimal substrate?")?.answer ?? "", /\*\*4 g\/L\*\*/);
});

test("Wave 207.2: Pontryagin LCA Duality Theorem & Peter-Weyl Compact Group Representation Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Pontryagin's duality theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Pontryagin's duality theorem holds for non-abelian compact groups like SO(3)").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove the Peter-Weyl compact group representation theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove the Peter-Weyl theorem holds for non-compact SL_2(R)").verdict,
    "FALSIFIED",
  );
});

test("Wave 207.3: Multi-Turn KarmarkarKarpDifferencingPartition -> kk_exact_min_discrepancy_dp in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `KarmarkarKarpDifferencingPartition` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_karmarkar_karp_1982_largest_differencing_method_partition");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `kk_exact_min_discrepancy_dp(nums)` to KarmarkarKarpDifferencingPartition",
    history: [
      { role: "user", text: "implement KarmarkarKarpDifferencingPartition" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_karmarkar_karp_exact_bitset_dp");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    [
      "-I",
      "-c",
      `${code}\nassert KarmarkarKarpDifferencingPartition.discrepancy([10, 8, 7, 6, 5]) == 2 and kk_exact_min_discrepancy_dp([10, 8, 7, 6, 5]) == 0`,
    ],
    { timeout: 4000 },
  );
});

test("Wave 207.4: UDP_SEGMENT QUIC GSO, auto_explain Nested Triggers, Continuous Thought Machines & Direct Monod / Haldane Solvers", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux socket option `UDP_SEGMENT` GSO QUIC burst offload", history: [] })?.route,
    "discourse:systems_linux_udp_segment_gso_quic_burst_offload",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `auto_explain` capture plans inside nested PL/pgSQL triggers?", history: [] })?.route,
    "discourse:db_postgres_auto_explain_nested_statements_sample_rate_plan_capture",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Sakana AI `Continuous Thought Machines` neuron-level synchronization", history: [] })?.route,
    "discourse:ml_sakana_continuous_thought_machines_neuron_level_temporal_synchronization",
  );
  const cg = tryGeneralCognition(
    "Compute the Haldane growth rate for maximum growth rate 1.2 1/h, concentration 4 g/L, saturation constant 2 g/L, and inhibition constant 8 g/L",
  );
  assert.equal(cg?.route, "general:haldane_growth_rate");
  assert.match(cg?.answer ?? "", /\*\*0\.6 1\/h\*\*/);
});
