import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 211.1 (370th Epistemic Family Milestone!): Streeter-Phelps Deficit Rate + Purification QA & Gapon Selectivity + SAR QA", async () => {
  const engSp = new EpistemicComprehensionEngine();
  const rSp = await engSp.ingest(
    "A Streeter-Phelps river reach has deoxygenation rate 0.25 1/d, ultimate BOD 24 mg/L, reaeration rate 0.5 1/d, and initial oxygen deficit 4 mg/L. Streeter-Phelps initial deficit rate is 1.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rSp.verdict, "UNDERSTOOD");
  assert.match(rSp.markdownSummary, /\b4\b/);
  assert.equal((await engSp.tryResolveClarificationAsync("Streeter-Phelps initial deficit rate is 4"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engSp.tryAnswerFollowUp("What is the Streeter-Phelps self-purification ratio?")?.answer ?? "", /\*\*2\*\*/);

  const engGa = new EpistemicComprehensionEngine();
  const rGa = await engGa.ingest(
    "A sodic clay Gapon exchanger has adsorbed sodium fraction 0.2, adsorbed calcium fraction 0.8, aqueous calcium molarity 9 mmol/L, and aqueous sodium molarity 1.5 mmol/L. Gapon selectivity coefficient is 1.4.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rGa.verdict, "UNDERSTOOD");
  assert.match(rGa.markdownSummary, /\b0\.5\b/);
  assert.equal((await engGa.tryResolveClarificationAsync("Gapon selectivity coefficient is 0.5"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engGa.tryAnswerFollowUp("What is the Gapon sodium adsorption ratio?")?.answer ?? "", /\*\*0\.5\*\*/);
});

test("Wave 211.2: Frobenius Real Division Algebra Theorem & Hurwitz Normed Composition Algebra 1-2-4-8 Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Frobenius's real associative division algebra theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Frobenius's division algebra theorem holds for non-associative octonions").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Hurwitz's composition algebra theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Hurwitz's composition algebra theorem holds for 16-dimensional sedenions").verdict,
    "FALSIFIED",
  );
});

test("Wave 211.3: Multi-Turn EdmondsKarpCapacityScalingMaxFlow -> capacity_scaling_saturated_source_share in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `EdmondsKarpCapacityScalingMaxFlow` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_edmonds_karp_gabow_1972_bit_scaling_max_flow");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `capacity_scaling_saturated_source_share(n, edges, s, t)` to EdmondsKarpCapacityScalingMaxFlow",
    history: [
      { role: "user", text: "implement EdmondsKarpCapacityScalingMaxFlow" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_capacity_scaling_saturated_source_share");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    [
      "-I",
      "-c",
      `${code}\ne = [(0,1,16),(0,2,13),(1,2,10),(2,1,4),(1,3,12),(3,2,9),(2,4,14),(4,3,7),(3,5,20),(4,5,4)]\nassert capacity_scaling_saturated_source_share(6, e, 0, 5) == round(23 / 29, 6)`,
    ],
    { timeout: 4000 },
  );
});

test("Wave 211.4: SO_ATTACH_REUSEPORT_EBPF, old_snapshot_threshold, Prime Intellect SYNTHETIC-1 & Direct Streeter-Phelps / Gapon Solvers", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux socket option `SO_ATTACH_REUSEPORT_EBPF` QUIC DCID steering", history: [] })?.route,
    "discourse:systems_linux_so_attach_reuseport_ebpf_sk_reuseport_quic_cid_steering",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how did PostgreSQL `old_snapshot_threshold` handle snapshot too old pruning?", history: [] })?.route,
    "discourse:db_postgres_old_snapshot_threshold_snapshot_too_old_removal_history",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `Prime Intellect SYNTHETIC-1` verifiable reasoning traces", history: [] })?.route,
    "discourse:ml_prime_intellect_synthetic_1_decentralized_verifiable_reasoning_traces",
  );
  const cg = tryGeneralCognition(
    "Compute the Gapon selectivity coefficient for sodium fraction 0.2, calcium fraction 0.8, calcium molarity 9 mmol/L, and sodium molarity 1.5 mmol/L",
  );
  assert.equal(cg?.route, "general:gapon_selectivity_coefficient");
  assert.match(cg?.answer ?? "", /\*\*0\.5\*\*/);
});
