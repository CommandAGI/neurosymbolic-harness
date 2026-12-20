import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { trySymbolicMathAndPuzzles } from "../dist/systems-and-life.js";

test("Wave 167.1: Graetz Number + Inverse Thermal Length QA, Wrapped-Cauchy Circular Variance + Std QA, & Live Audit #27 Barbara DMA", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest(
    "A thermal-entrance tube has diameter 0.02 m, axial distance 0.5 m, Reynolds number 1000, and Prandtl number 5. Graetz number is 50.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /200/);
  assert.equal((await eng.tryResolveClarificationAsync("Graetz number is 200"))?.report?.verdict, "UNDERSTOOD");
  assert.match(eng.tryAnswerFollowUp("What is the inverse Graetz dimensionless thermal length?")?.answer ?? "", /0\.005/);

  const engWc = new EpistemicComprehensionEngine();
  const rWc = await engWc.ingest(
    "A wrapped-Cauchy circular distribution has mean resultant concentration 0.6. Wrapped-Cauchy circular variance is 0.7.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rWc.verdict, "UNDERSTOOD");
  assert.match(rWc.markdownSummary, /0\.4/);
  assert.equal((await engWc.tryResolveClarificationAsync("Wrapped-Cauchy circular variance is 0.4"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engWc.tryAnswerFollowUp("What is the circular standard deviation?")?.answer ?? "", /1\.0108 rad/);

  const engDma = new EpistemicComprehensionEngine();
  const rDma = await engDma.ingest(
    "All zero-copy DMA rings pin physical pages. Ring buffer alpha is a zero-copy DMA ring. Ring buffer alpha does not pin physical pages.",
  );
  assert.equal(rDma.verdict, "NOT_UNDERSTOOD");
  assert.equal(rDma.claims.length, 3);
  assert.ok(rDma.gaps.some((g) => g.kind === "logical_contradiction"));
});

test("Wave 167.2: Weitzenböck's & Barrow's Triangle Inequalities + Falsifiers + Symbolic Taylor Series", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Weitzenbock's triangle inequality").verdict, "HARD_VERIFIED");
  assert.equal(planner.proveMathGoal("prove Weitzenbock's inequality with constant 8").verdict, "FALSIFIED");
  assert.equal(planner.proveMathGoal("prove Barrow's angle-bisector inequality").verdict, "HARD_VERIFIED");
  assert.equal(planner.proveMathGoal("prove Barrow's inequality with factor 3").verdict, "FALSIFIED");

  const taylor = trySymbolicMathAndPuzzles("find the Taylor series of sin(x) + cos(x) around x = 0 up to x^5");
  assert.equal(taylor?.route, "math:taylor_series");
  assert.match(taylor?.answer ?? "", /1 \+ x - x\^2\/2 - x\^3\/6 \+ x\^4\/24 \+ x\^5\/120/);
});

test("Wave 167.3: Multi-Turn DudaAsymmetricNumeralSystem -> rans_bits_per_symbol in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `DudaAsymmetricNumeralSystem` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_duda_rans_asymmetric_numeral_system");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `rans_bits_per_symbol(final_state, initial_state, count)` to DudaAsymmetricNumeralSystem",
    history: [
      { role: "user", text: "implement DudaAsymmetricNumeralSystem" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_rans_bits_per_symbol");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    ["-I", "-c", `${code}\nr = DudaAsymmetricNumeralSystem({'a': 192, 'b': 64}, 8); s = r.encode(list('aaaba')); assert r.decode(s, 5) == list('aaaba') and 0.6 < rans_bits_per_symbol(s, 256, 5) < 1.0`],
    { timeout: 4000 },
  );
});

test("Wave 167.4: Linux TCP_THIN_LINEAR_TIMEOUTS, Litestream LTX WAL, Phi-4 PTS & Graetz Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `TCP_THIN_LINEAR_TIMEOUTS`", history: [] })?.route,
    "discourse:systems_linux_tcp_thin_linear_timeouts",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `Litestream` replicate SQLite WAL to S3 via LTX?", history: [] })?.route,
    "discourse:db_litestream_sqlite_shadow_wal_ltx_s3_replication",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Microsoft `Phi-4` synthetic data curriculum and pivotal token DPO", history: [] })?.route,
    "discourse:ml_microsoft_phi4_synthetic_curriculum_pivotal_token_dpo",
  );
  const cg = tryGeneralCognition("Compute the Graetz number for diameter 0.02 m, distance 0.5 m, Reynolds 1000, and Prandtl 5");
  assert.equal(cg?.route, "general:graetz_thermal_entrance_number");
  assert.match(cg?.answer ?? "", /\*\*200\*\*/);
});
