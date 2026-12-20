import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 166.1 (280th Family!): Ekman Number + Spiral Depth QA & Hartmann Number + Lorentz Ratio QA", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest(
    "A rotating ocean layer has eddy viscosity 0.02 m^2/s, Coriolis parameter 0.0001 1/s, and depth 100 m. Ekman number is 0.1.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /0\.02/);
  assert.equal((await eng.tryResolveClarificationAsync("Ekman number is 0.02"))?.report?.verdict, "UNDERSTOOD");
  assert.match(eng.tryAnswerFollowUp("What is the Ekman layer depth?")?.answer ?? "", /20 m/);

  const engHa = new EpistemicComprehensionEngine();
  const rHa = await engHa.ingest(
    "A liquid-metal MHD duct has magnetic field 2 T, half-width 0.05 m, electrical conductivity 10000 S/m, and dynamic viscosity 0.0025 Pa*s. Hartmann number is 80.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rHa.verdict, "UNDERSTOOD");
  assert.match(rHa.markdownSummary, /200/);
  assert.equal((await engHa.tryResolveClarificationAsync("Hartmann number is 200"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engHa.tryAnswerFollowUp("What is the Lorentz-to-viscous ratio?")?.answer ?? "", /40000/);
});

test("Wave 166.2: Schur's Monochromatic Sum Theorem & Gale's Hex No-Draw Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Schur's monochromatic sum theorem").verdict, "HARD_VERIFIED");
  assert.equal(planner.proveMathGoal("prove Schur's theorem holds at N = 4 for 2 colors").verdict, "FALSIFIED");
  assert.equal(planner.proveMathGoal("prove Gale's Hex no-draw theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove the Hex no-draw theorem on a chessboard 4-neighbor orthogonal grid").verdict,
    "FALSIFIED",
  );
});

test("Wave 166.3: Multi-Turn CharikarCountSketch -> count_sketch_l2_second_moment in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement Charikar's `CharikarCountSketch` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_charikar_signed_count_sketch");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `count_sketch_l2_second_moment(cs)` to CharikarCountSketch",
    history: [
      { role: "user", text: "implement CharikarCountSketch" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_count_sketch_l2_second_moment");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    ["-I", "-c", `${code}\ncs = CharikarCountSketch(5, 32); cs.add('x', 10); assert count_sketch_l2_second_moment(cs) >= 80`],
    { timeout: 4000 },
  );
});

test("Wave 166.4: Linux SO_MARK fwmark, Polars Streaming LazyFrame, Qwen3 Hybrid Thinking & Hartmann Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `SO_MARK` fwmark policy routing with `ip rule`", history: [] })?.route,
    "discourse:systems_linux_so_mark_fwmark_policy_routing",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `Polars` execute morsel-driven streaming `LazyFrame` queries?", history: [] })?.route,
    "discourse:db_polars_morsel_streaming_arrow_lazyframe_engine",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `Qwen3` unified thinking budget hybrid MoE", history: [] })?.route,
    "discourse:ml_alibaba_qwen3_unified_thinking_budget_hybrid_moe",
  );
  const cg = tryGeneralCognition(
    "Compute the Hartmann number for field 2 T, half-width 0.05 m, conductivity 10000 S/m, and viscosity 0.0025 Pa*s",
  );
  assert.equal(cg?.route, "general:hartmann_mhd_number");
  assert.match(cg?.answer ?? "", /\*\*200\*\*/);
});
