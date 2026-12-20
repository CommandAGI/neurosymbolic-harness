import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { trySymbolicMathAndPuzzles } from "../dist/systems-and-life.js";

test("Wave 226.1 (400TH UNIQUE EPISTEMIC FAMILY & 868TH TS TEST MILESTONE!!): Penman Combination Evaporation & Thornthwaite Monthly PET", async () => {
  const engPn = new EpistemicComprehensionEngine();
  const rPn = await engPn.ingest(
    "An open-water Penman evaporation pan has saturation slope 0.18 kPa/K, radiative evaporation 6 mm/d, psychrometric constant 0.06 kPa/K, and aerodynamic drying power 2 mm/d. Penman combination evaporation is 2.4.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rPn.verdict, "UNDERSTOOD");
  assert.match(rPn.markdownSummary, /\b5\b/);
  assert.equal((await engPn.tryResolveClarificationAsync("Penman combination evaporation is 5"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engPn.tryAnswerFollowUp("What is the Penman aerodynamic weight?")?.answer ?? "", /\*\*0\.25\*\*/);

  const engTh = new EpistemicComprehensionEngine();
  const rTh = await engTh.ingest(
    "A humid Thornthwaite climate station has daylight factor 1.25, monthly mean temperature 20 C, annual heat index 50, and Thornthwaite exponent 1.5. Thornthwaite potential evapotranspiration is 85.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rTh.verdict, "UNDERSTOOD");
  assert.match(rTh.markdownSummary, /\b160\b/);
  assert.equal((await engTh.tryResolveClarificationAsync("Thornthwaite potential evapotranspiration is 160"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engTh.tryAnswerFollowUp("What is the Thornthwaite scaled thermal ratio?")?.answer ?? "", /\*\*4\*\*/);
});

test("Wave 226.2: Lichnerowicz First-Eigenvalue Bound & Cheeger-Gromoll Splitting Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Lichnerowicz's first eigenvalue theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Lichnerowicz's theorem forces lambda_1 >= 2*n on S^n").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove the Cheeger-Gromoll splitting theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove the Cheeger-Gromoll splitting theorem splits a compact torus with a closed periodic geodesic").verdict,
    "FALSIFIED",
  );
});

test("Wave 226.3: Multi-Turn ValiantBooleanMatrixCFGParser -> verify_valiant_cfg_dyck_parentheses in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `ValiantBooleanMatrixCFGParser` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_valiant_1975_subcubic_boolean_matrix_cfg_closure");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_valiant_cfg_dyck_parentheses()` to ValiantBooleanMatrixCFGParser",
    history: [
      { role: "user", text: "implement ValiantBooleanMatrixCFGParser" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_valiant_bmm_cfg_dyck_126_strings_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_valiant_cfg_dyck_parentheses() is True`], { timeout: 4000 });
});

test("Wave 226.4: MADV_DONTFORK, tablefunc crosstab, STILL-3, Thornthwaite Solver & Audit #36 3D-Divergence-Flux / 2x2-ODE / Pseudoinverse", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `MADV_DONTFORK` excluding RDMA pinned pages from fork", history: [] })?.route,
    "discourse:systems_linux_madv_dontfork_rdma_ibv_reg_mr_cow_corruption_prevention",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `tablefunc` `crosstab` pivot relational rows?", history: [] })?.route,
    "discourse:db_postgres_tablefunc_crosstab_two_query_category_safe_sql_pivot",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `Still-3` Slow-Thinking with LLMs RL parameter-tuning recipe", history: [] })?.route,
    "discourse:ml_still_3_slow_thinking_rl_on_policy_rollout_temperature_recipe",
  );
  const th = tryGeneralCognition(
    "Compute Thornthwaite potential evapotranspiration for daylight factor 1.25, temperature 20 C, heat index 50, and exponent 1.5",
  );
  assert.equal(th?.route, "general:thornthwaite_pet");
  assert.match(th?.answer ?? "", /\*\*160 mm\*\*/);

  // Live Audit #36: 3D Divergence theorem flux, 2x2 linear ODE system + phase portrait, and 4-axiom Moore-Penrose pseudoinverse
  const df = trySymbolicMathAndPuzzles(
    "use the divergence theorem to compute the outward flux of F(x, y, z) = [x^3, y^3, z^3] across the sphere x^2 + y^2 + z^2 = 4",
  );
  assert.equal(df?.route, "math:divergence_theorem_flux");
  assert.match(df?.answer ?? "", /\(384\/5\)\*pi/);

  const ode = trySymbolicMathAndPuzzles("solve the 2x2 linear ODE system x' = [[1, 2], [2, 1]] * x with x(0) = [3, 1]");
  assert.equal(ode?.route, "math:ode_system_2x2");
  assert.match(ode?.answer ?? "", /2\*exp\(3\*t\) \+ exp\(-t\)/);
  assert.match(ode?.answer ?? "", /unstable saddle/i);

  const pinv = trySymbolicMathAndPuzzles("compute the Moore-Penrose pseudoinverse of [[1, 0], [0, 1], [1, 1]]");
  assert.equal(pinv?.route, "math:moore_penrose_pseudoinverse");
  assert.match(pinv?.answer ?? "", /\[\[2\/3, -1\/3, 1\/3\], \[-1\/3, 2\/3, 1\/3\]\]/);

  const pinvSing = trySymbolicMathAndPuzzles("compute the Moore-Penrose pseudoinverse of [[1, 2], [2, 4]]");
  assert.equal(pinvSing?.route, "math:moore_penrose_pseudoinverse");
  assert.match(pinvSing?.answer ?? "", /\[\[1\/25, 2\/25\], \[2\/25, 4\/25\]\]/);
});
