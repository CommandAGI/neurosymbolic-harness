import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 168.1: Brinkman Number + Viscous Regime QA & Dean Number + Curvature Ratio QA", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest(
    "A viscous polymer channel has dynamic viscosity 0.5 Pa*s, velocity 4 m/s, thermal conductivity 0.2 W/(m*K), and wall temperature difference 20 K. Brinkman number is 5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /\b2\b/);
  assert.equal((await eng.tryResolveClarificationAsync("Brinkman number is 2"))?.report?.verdict, "UNDERSTOOD");
  assert.match(eng.tryAnswerFollowUp("What is the viscous-to-conductive regime?")?.answer ?? "", /viscous-dissipation dominated/);

  const engDe = new EpistemicComprehensionEngine();
  const rDe = await engDe.ingest(
    "A curved toroidal pipe has Reynolds number 800, tube diameter 0.02 m, and bend radius 0.16 m. Dean number is 400.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rDe.verdict, "UNDERSTOOD");
  assert.match(rDe.markdownSummary, /200/);
  assert.equal((await engDe.tryResolveClarificationAsync("Dean number is 200"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engDe.tryAnswerFollowUp("What is the pipe curvature ratio?")?.answer ?? "", /0\.0625/);
});

test("Wave 168.2: Borsuk–Ulam & Lusternik–Schnirelmann Theorems + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove the Borsuk-Ulam antipodal theorem").verdict, "HARD_VERIFIED");
  assert.equal(planner.proveMathGoal("prove the Borsuk-Ulam theorem for maps from S^1 into R^2").verdict, "FALSIFIED");
  assert.equal(planner.proveMathGoal("prove the Lusternik-Schnirelmann sphere cover theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Lusternik-Schnirelmann precludes 3 closed sets on S^1 without antipodal points").verdict,
    "FALSIFIED",
  );
});

test("Wave 168.3: Multi-Turn PrattTopDownOperatorParser -> pratt_eval_ast in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `PrattTopDownOperatorParser` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_vaughan_pratt_top_down_operator_precedence");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `pratt_eval_ast(node, env)` to PrattTopDownOperatorParser",
    history: [
      { role: "user", text: "implement PrattTopDownOperatorParser" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_pratt_eval_ast");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    ["-I", "-c", `${code}\np = PrattTopDownOperatorParser(); assert pratt_eval_ast(p.parse('2 ^ 3 ^ 2 + x * 4'), {'x': 5}) == 532.0`],
    { timeout: 4000 },
  );
});

test("Wave 168.4: Linux IP_PKTINFO, OpenObserve Parquet S3, Mistral Pixtral 2D-RoPE & Dean Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `IP_PKTINFO` multi-homed UDP source-IP pinning", history: [] })?.route,
    "discourse:systems_linux_ip_pktinfo_multihomed_udp_source_ip",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `OpenObserve` index logs in Parquet on S3?", history: [] })?.route,
    "discourse:db_openobserve_parquet_s3_hybrid_inverted_observability",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Mistral `Pixtral` variable-resolution 2D RoPE", history: [] })?.route,
    "discourse:ml_mistral_pixtral_variable_resolution_2d_rope_break_tokens",
  );
  const cg = tryGeneralCognition("Compute the Dean number for Reynolds 800, diameter 0.02 m, and bend radius 0.16 m");
  assert.equal(cg?.route, "general:dean_curved_pipe_number");
  assert.match(cg?.answer ?? "", /\*\*200\*\*/);
});
