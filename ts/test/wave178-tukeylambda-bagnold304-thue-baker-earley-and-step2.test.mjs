import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 178.1 (304th Family!): Tukey Lambda IQR + Support Span QA & Bagnold Number + Rheological Regime QA", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest(
    "A Tukey lambda quantile distribution has shape exponent 2. Tukey lambda interquartile range is 1.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /0\.5/);
  assert.equal(
    (await eng.tryResolveClarificationAsync("Tukey lambda interquartile range is 0.5"))?.report?.verdict,
    "UNDERSTOOD",
  );
  assert.match(eng.tryAnswerFollowUp("What is the Tukey support span?")?.answer ?? "", /\*\*1\*\*/);

  const engBa = new EpistemicComprehensionEngine();
  const rBa = await engBa.ingest(
    "A sheared granular slurry has particle density 2500 kg/m3, grain diameter 0.002 m, linear concentration 16, shear rate 625 1/s, and interstitial viscosity 0.05 Pa*s. Bagnold number is 120.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rBa.verdict, "UNDERSTOOD");
  assert.match(rBa.markdownSummary, /500/);
  assert.equal((await engBa.tryResolveClarificationAsync("Bagnold number is 500"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engBa.tryAnswerFollowUp("What is the Bagnold rheological regime?")?.answer ?? "", /grain-inertia collisional/);
});

test("Wave 178.2: Thue's Diophantine Finiteness & Baker's Linear Forms in Logarithms Theorems + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Thue's Diophantine finiteness theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Thue's theorem holds at degree 2 on Pell equation x^2 - 2*y^2 = 1").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Baker's linear forms in logarithms theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Baker's theorem without rational linear independence for log(2) and log(8)").verdict,
    "FALSIFIED",
  );
});

test("Wave 178.3: Multi-Turn EarleyChartParser -> earley_accepts_and_chart_sizes in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `EarleyChartParser` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_jay_earley_1970_dotted_item_chart_parser");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `earley_accepts_and_chart_sizes(grammar, start, tokens)` to EarleyChartParser",
    history: [
      { role: "user", text: "implement EarleyChartParser" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_earley_accepts_and_chart_sizes");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    ["-I", "-c", `${code}\ng = {'E': [('E', '+', 'T'), ('T',)], 'T': [('n',)]}; ok, sz = earley_accepts_and_chart_sizes(g, 'E', ['n', '+', 'n']); assert ok and len(sz) == 4`],
    { timeout: 4000 },
  );
});

test("Wave 178.4: Linux TCP_KEEPIDLE, Rocicorp Zero IVM ZQL, StepFun Step-2 1T MoE & Bagnold Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `TCP_KEEPIDLE` per-socket keepalive vs NAT conntrack", history: [] })?.route,
    "discourse:systems_linux_tcp_keepidle_per_socket_nat_conntrack_keepalive",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `Rocicorp Zero` stream incremental IVM ZQL deltas?", history: [] })?.route,
    "discourse:db_rocicorp_zero_incremental_view_maintenance_zql_sync",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain StepFun `Step-2` 1T fine-grained MoE with factorized MLA", history: [] })?.route,
    "discourse:ml_stepfun_step2_1t_fine_grained_moe_factorized_mla",
  );
  const cg = tryGeneralCognition(
    "Compute the Bagnold number for density 2500 kg/m3, diameter 0.002 m, concentration 16, rate 625 1/s, and viscosity 0.05 Pa*s",
  );
  assert.equal(cg?.route, "general:bagnold_granular_shear_number");
  assert.match(cg?.answer ?? "", /\*\*500\*\*/);
});
