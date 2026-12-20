import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { trySymbolicMathAndPuzzles } from "../dist/systems-and-life.js";

test("Wave 184.1 (316th Family!): Stanton Number + Skin Friction QA & Chilton-Colburn jH Factor + Skin Friction QA", async () => {
  const engSt = new EpistemicComprehensionEngine();
  const rSt = await engSt.ingest(
    "A forced-convection duct flow has heat-transfer coefficient 600 W/(m2*K), fluid density 1000 kg/m3, bulk velocity 0.5 m/s, and specific heat 400 J/(kg*K). Stanton number is 0.012.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rSt.verdict, "UNDERSTOOD");
  assert.match(rSt.markdownSummary, /0\.003/);
  assert.equal((await engSt.tryResolveClarificationAsync("Stanton number is 0.003"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engSt.tryAnswerFollowUp("What is the Stanton Reynolds skin friction?")?.answer ?? "", /\*\*0\.006\*\*/);

  const engCb = new EpistemicComprehensionEngine();
  const rCb = await engCb.ingest(
    "A turbulent boundary-layer exchanger has Stanton number 0.004 and Prandtl number 8. Colburn jH factor is 0.04.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rCb.verdict, "UNDERSTOOD");
  assert.match(rCb.markdownSummary, /0\.016/);
  assert.equal((await engCb.tryResolveClarificationAsync("Colburn jH factor is 0.016"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engCb.tryAnswerFollowUp("What is the Colburn skin friction coefficient?")?.answer ?? "", /\*\*0\.032\*\*/);
});

test("Wave 184.2: Nakayama's Lemma & Krull's Principal Ideal Theorem (Hauptidealsatz) + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Nakayama's lemma").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Nakayama's lemma without finite generation for M = Q over Z_{(p)}").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Krull's principal ideal theorem (Hauptidealsatz)").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Krull's principal ideal theorem guarantees height 1 for zero-divisor f").verdict,
    "FALSIFIED",
  );
});

test("Wave 184.3: Multi-Turn GusfieldZAlgorithmStringMatcher -> gusfield_z_pattern_occurrences in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `GusfieldZAlgorithmStringMatcher` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_dan_gusfield_1997_linear_time_z_box_lcp_array");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `gusfield_z_pattern_occurrences(text, pattern)` to GusfieldZAlgorithmStringMatcher",
    history: [
      { role: "user", text: "implement GusfieldZAlgorithmStringMatcher" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_gusfield_z_pattern_occurrences");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    ["-I", "-c", `${code}\nassert gusfield_z_pattern_occurrences('abababa', 'aba') == [0, 2, 4]`],
    { timeout: 4000 },
  );
});

test("Wave 184.4: Linux SO_RESERVE_MEM, Spice.ai DataFusion, Nous DisTrO, Stanton Solver & Audit #29 Inverse Laplace / Hessian / DFT", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `SO_RESERVE_MEM` pre-reserved locked socket memory reclamation shield", history: [] })?.route,
    "discourse:systems_linux_so_reserve_mem_locked_skbuff_cgroup_pressure_shield",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `Spice.ai` accelerate federated Arrow DataFusion SQL caches?", history: [] })?.route,
    "discourse:db_spice_ai_arrow_datafusion_federated_local_sql_accelerator",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Nous Research `DisTrO` decoupled momentum WAN training", history: [] })?.route,
    "discourse:ml_nous_research_distro_dct_compressed_decoupled_momentum_wan_training",
  );
  const cg = tryGeneralCognition(
    "Compute the Stanton number for coefficient 600 W/(m2*K), density 1000 kg/m3, velocity 0.5 m/s, and specific heat 400 J/(kg*K)",
  );
  assert.equal(cg?.route, "general:stanton_heat_transfer_number");
  assert.match(cg?.answer ?? "", /\*\*0\.003\*\*/);

  // Live Audit #29 symbolic inverse Laplace, 2D Hessian critical points, discrete convolution & DFT Parseval checks
  const invLap = trySymbolicMathAndPuzzles("Find the inverse Laplace transform of (3*s + 7)/(s^2 + 4*s + 3)");
  assert.equal(invLap?.route, "math:inverse_laplace_transform");
  assert.match(invLap?.answer ?? "", /2\*exp\(-t\)\s*\+\s*exp\(-3\*t\)/);

  const crit2d = trySymbolicMathAndPuzzles("Find and classify the critical points of f(x, y) = x^2 + y^2 - 4*x + 6*y + 13");
  assert.equal(crit2d?.route, "math:critical_points_2d");
  assert.match(crit2d?.answer ?? "", /\(2,\s*-3\)/);
  assert.match(crit2d?.answer ?? "", /local minimum/i);

  const conv = trySymbolicMathAndPuzzles("Compute the discrete convolution of [1, 2, 3] and [4, 5]");
  assert.equal(conv?.route, "math:discrete_convolution");
  assert.match(conv?.answer ?? "", /\[4,\s*13,\s*22,\s*15\]/);

  const dft = trySymbolicMathAndPuzzles("Compute the 4-point DFT of [1, 0, -1, 0]");
  assert.equal(dft?.route, "math:dft_spectrum");
  assert.match(dft?.answer ?? "", /Parseval/i);
});
