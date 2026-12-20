import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 180.1: Azzalini Skew-Normal Delta Shift + Mean QA & Boussinesq Plume Number + Reduced Gravity QA", async () => {
  const engSn = new EpistemicComprehensionEngine();
  const rSn = await engSn.ingest(
    "An Azzalini skew-normal distribution has location 2, scale 5, and slant 0.75. Skew-normal delta shift is 4.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rSn.verdict, "UNDERSTOOD");
  assert.match(rSn.markdownSummary, /\b3\b/);
  assert.equal((await engSn.tryResolveClarificationAsync("Skew-normal delta shift is 3"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engSn.tryAnswerFollowUp("What is the skew-normal mean?")?.answer ?? "", /4\.3937/);

  const engBq = new EpistemicComprehensionEngine();
  const rBq = await engBq.ingest(
    "A stratified Boussinesq plume flow has velocity 5 m/s, gravitational acceleration 10 m/s2, thermal expansion coefficient 0.004 1/K, temperature excess 25 K, and layer depth 4 m. Boussinesq number is 1.2.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rBq.verdict, "UNDERSTOOD");
  assert.match(rBq.markdownSummary, /2\.5/);
  assert.equal((await engBq.tryResolveClarificationAsync("Boussinesq number is 2.5"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engBq.tryAnswerFollowUp("What is the Boussinesq reduced gravity?")?.answer ?? "", /\*\*1 m\/s2\*\*/);
});

test("Wave 180.2: Cobham's Automatic Sequence Theorem & Regular Pumping Lemma + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Cobham's automatic sequence theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Cobham's theorem for bases 2 and 4 forces periodicity").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove the pumping lemma for regular languages").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove that {a^n b^n : n >= 0} is regular via the pumping lemma").verdict,
    "FALSIFIED",
  );
});

test("Wave 180.3: Multi-Turn EdmondsBlossomGeneralMatching -> edmonds_gallai_unmatched_count_and_perfect in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `EdmondsBlossomGeneralMatching` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_jack_edmonds_1965_blossom_odd_cycle_shrinking_matching");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `edmonds_gallai_unmatched_count_and_perfect(n, edges)` to EdmondsBlossomGeneralMatching",
    history: [
      { role: "user", text: "implement EdmondsBlossomGeneralMatching" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_edmonds_gallai_unmatched_count_and_perfect");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    [
      "-I",
      "-c",
      `${code}\nassert edmonds_gallai_unmatched_count_and_perfect(6, [(0,1),(1,2),(2,3),(3,4),(4,0),(0,5)]) == (0, True)`,
    ],
    { timeout: 4000 },
  );
});

test("Wave 180.4: Linux TCP_CONGESTION, Epsio Incremental SQL Views, Zyphra Zamba2 & Boussinesq Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `TCP_CONGESTION` per-socket congestion control", history: [] })?.route,
    "discourse:systems_linux_tcp_congestion_per_socket_bbr_dctcp_cubic_selection",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `Epsio` maintain incremental materialized view updates?", history: [] })?.route,
    "discourse:db_epsio_streaming_differential_ivm_over_binlog_wal",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Sakana AI `Transformer-Squared` singular-value expert self-adaptation", history: [] })?.route,
    "discourse:ml_sakana_transformer_squared_svd_singular_value_expert_adaptation",
  );
  const cg = tryGeneralCognition(
    "Compute the Boussinesq number for velocity 5 m/s, acceleration 10 m/s2, expansion coefficient 0.004 1/K, temperature excess 25 K, and depth 4 m",
  );
  assert.equal(cg?.route, "general:boussinesq_buoyant_plume_number");
  assert.match(cg?.answer ?? "", /\*\*2\.5\*\*/);
});
