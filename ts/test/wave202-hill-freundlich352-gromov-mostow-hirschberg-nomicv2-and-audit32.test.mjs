import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { trySymbolicMathAndPuzzles } from "../dist/systems-and-life.js";

test("Wave 202.1 (352nd Family!): Hill Fractional Occupancy + Unbound QA & Freundlich Adsorbed Capacity + Distribution Ratio QA", async () => {
  const engHi = new EpistemicComprehensionEngine();
  const rHi = await engHi.ingest(
    "An allosteric tetrameric receptor has ligand concentration 6 uM, half-saturation constant 3 uM, and cooperativity exponent 2. Hill fractional occupancy is 0.35.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rHi.verdict, "UNDERSTOOD");
  assert.match(rHi.markdownSummary, /\b0\.8\b/);
  assert.equal((await engHi.tryResolveClarificationAsync("Hill fractional occupancy is 0.8"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engHi.tryAnswerFollowUp("What is the Hill unbound receptor fraction?")?.answer ?? "", /\*\*0\.2\*\*/);

  const engFr = new EpistemicComprehensionEngine();
  const rFr = await engFr.ingest(
    "An activated-carbon adsorption column has Freundlich capacity constant 4, equilibrium solute concentration 8 mg/L, and heterogeneity exponent 3. Freundlich adsorbed capacity is 3.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rFr.verdict, "UNDERSTOOD");
  assert.match(rFr.markdownSummary, /\b8\b/);
  assert.equal((await engFr.tryResolveClarificationAsync("Freundlich adsorbed capacity is 8"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engFr.tryAnswerFollowUp("What is the Freundlich distribution ratio?")?.answer ?? "", /\*\*1 L\/g\*\*/);
});

test("Wave 202.2: Gromov's Polynomial Growth Theorem & Mostow's Hyperbolic Rigidity Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Gromov's polynomial growth theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Gromov's polynomial growth theorem holds for subexponential growth like the Grigorchuk group").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Mostow's hyperbolic rigidity theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Mostow's rigidity theorem holds in dimension 2 for Riemann surfaces of genus 2").verdict,
    "FALSIFIED",
  );
});

test("Wave 202.3: Multi-Turn HirschbergLinearSpaceLCS -> hirschberg_lcs_dice_similarity in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `HirschbergLinearSpaceLCS` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_hirschberg_1975_linear_space_divide_and_conquer_lcs");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `hirschberg_lcs_dice_similarity(a, b)` to HirschbergLinearSpaceLCS",
    history: [
      { role: "user", text: "implement HirschbergLinearSpaceLCS" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_hirschberg_lcs_dice_similarity");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    ["-I", "-c", `${code}\nassert hirschberg_lcs_dice_similarity("AGGTAB", "GXTXAYB") == round(8 / 13, 6)`],
    { timeout: 4000 },
  );
});

test("Wave 202.4: SO_LINGER, pg_prewarm, Nomic Embed Text v2, Hill/Freundlich Solvers & Audit #32 Directional Derivative / Line Integral / Forced 2nd-ODE", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux socket option `SO_LINGER` RST vs blocking FIN close", history: [] })?.route,
    "discourse:systems_linux_so_linger_rst_abort_vs_blocking_fin_close",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `pg_prewarm` and autoprewarm eliminate cold-cache cliffs after restart?", history: [] })?.route,
    "discourse:db_pg_prewarm_autoprewarm_shared_buffers_restart_cache_warming",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `Nomic Embed Text v2` multilingual Matryoshka MoE bi-encoder", history: [] })?.route,
    "discourse:ml_nomic_embed_text_v2_moe_multilingual_matryoshka_bi_encoder",
  );
  const cg = tryGeneralCognition(
    "Compute the Hill fractional occupancy for ligand concentration 6 uM, constant 3 uM, and exponent 2",
  );
  assert.equal(cg?.route, "general:hill_fractional_occupancy");
  assert.match(cg?.answer ?? "", /\*\*0\.8\*\*/);

  // Live Audit #32: directional derivative, vector line integral, and forced 2nd-order ODE IVP
  const ddir = trySymbolicMathAndPuzzles(
    "compute the directional derivative of f(x, y) = x^2 * y + 2*y^2 at (2, 1) in direction [3, 4]",
  );
  assert.equal(ddir?.route, "math:directional_derivative");
  assert.match(ddir?.answer ?? "", /\b8\.8\b/);

  const lint = trySymbolicMathAndPuzzles(
    "evaluate the line integral of F(x, y) = [y, x^2] along r(t) = [t, t^2] from t = 0 to 1",
  );
  assert.equal(lint?.route, "math:vector_line_integral");
  assert.match(lint?.answer ?? "", /5\/6|0\.833333/);

  const ode2f = trySymbolicMathAndPuzzles(
    "solve the initial value problem y'' + 4*y = 12 with y(0) = 1 and y'(0) = 6",
  );
  assert.equal(ode2f?.route, "math:ode_ivp_linear_2nd");
  assert.match(ode2f?.answer ?? "", /3 - 2\*cos\(2\*t\) \+ 3\*sin\(2\*t\)/);
});
