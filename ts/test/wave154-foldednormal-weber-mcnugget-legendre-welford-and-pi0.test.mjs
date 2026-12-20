import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 154.1: Folded-Normal Second Moment + RMS QA & Fluid Droplet Weber Number + Dynamic Pressure QA", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest(
    "A folded-normal distribution has underlying mean 3 and underlying std 4. Folded-normal second moment is 16.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /25/);
  assert.equal((await eng.tryResolveClarificationAsync("Folded-normal second moment is 25"))?.report?.verdict, "UNDERSTOOD");
  assert.match(eng.tryAnswerFollowUp("What is the folded-normal RMS value?")?.answer ?? "", /\b5\b/);

  const engWb = new EpistemicComprehensionEngine();
  const rWb = await engWb.ingest(
    "A liquid droplet of density 1000 kg/m3 and diameter 2 mm travels at speed 3 m/s with surface tension 0.072 N/m. Weber number is 400.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rWb.verdict, "UNDERSTOOD");
  assert.match(rWb.markdownSummary, /250/);
  assert.equal((await engWb.tryResolveClarificationAsync("Weber number is 250"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engWb.tryAnswerFollowUp("What is the droplet dynamic stagnation pressure?")?.answer ?? "", /4500/);
});

test("Wave 154.2: Sylvester-Frobenius Coin Theorem & Legendre's Factorial p-Adic Valuation + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove the Chicken McNugget Frobenius coin theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove the Frobenius coin theorem for a = 4, b = 6").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Legendre's factorial p-adic valuation formula").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Legendre's factorial formula for composite base p = 6").verdict,
    "FALSIFIED",
  );
});

test("Wave 154.3: Multi-Turn WelfordOnlineStats -> chan_parallel_merge_welford in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `WelfordOnlineStats` single-pass variance in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_welford_single_pass_online_variance");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `chan_parallel_merge_welford(a, b)` to WelfordOnlineStats",
    history: [
      { role: "user", text: "implement WelfordOnlineStats" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_chan_parallel_merge_welford");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    [
      "-I",
      "-c",
      `${code}\na, b = WelfordOnlineStats(), WelfordOnlineStats()\nfor x in [10.0, 12.0]: a.update(x)\nfor x in [14.0, 16.0]: b.update(x)\nassert abs(chan_parallel_merge_welford(a, b).population_variance() - 5.0) < 1e-9`,
    ],
    { timeout: 4000 },
  );
});

test("Wave 154.4: Linux CLONE_INTO_CGROUP, Manticore Search C++, Physical Intelligence pi0 & Weber Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `CLONE_INTO_CGROUP` in clone3", history: [] })?.route,
    "discourse:systems_linux_clone3_clone_into_cgroup_race_free_accounting",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `Manticore Search` combine RT full-text and columnar storage?", history: [] })?.route,
    "discourse:db_manticore_search_cpp_columnar_rt_fulltext_vector",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `Physical Intelligence pi0` flow matching action expert", history: [] })?.route,
    "discourse:ml_physical_intelligence_pi0_vlm_flow_matching_action_expert",
  );
  const cg = tryGeneralCognition(
    "Compute the Weber number for density 1000 kg/m3, diameter 2 mm, speed 3 m/s, and surface tension 0.072 N/m",
  );
  assert.equal(cg?.route, "general:weber_droplet_number");
  assert.match(cg?.answer ?? "", /250/);
});
