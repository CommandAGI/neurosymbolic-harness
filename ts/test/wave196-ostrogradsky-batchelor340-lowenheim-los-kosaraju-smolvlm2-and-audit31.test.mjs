import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { trySymbolicMathAndPuzzles } from "../dist/systems-and-life.js";

test("Wave 196.1 (340th Family!): Ostrogradsky Internal-Heating Number + Centerline Rise QA & Batchelor Wavenumber Ratio + Schmidt QA", async () => {
  const engOs = new EpistemicComprehensionEngine();
  const rOs = await engOs.ingest(
    "An internally heated nuclear fuel pellet has volumetric heat generation 50000000 W/m3, pellet radius 0.004 m, thermal conductivity 4 W/(m*K), and temperature drop 50 K. Ostrogradsky number is 1.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rOs.verdict, "UNDERSTOOD");
  assert.match(rOs.markdownSummary, /\b4\b/);
  assert.equal((await engOs.tryResolveClarificationAsync("Ostrogradsky number is 4"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engOs.tryAnswerFollowUp("What is the Ostrogradsky centerline parabolic rise?")?.answer ?? "", /\*\*50 K\*\*/);

  const engBt = new EpistemicComprehensionEngine();
  const rBt = await engBt.ingest(
    "A high-Schmidt oceanic salt finger has kinematic viscosity 0.000001 m2/s and molecular salt diffusivity 0.00000001 m2/s. Batchelor wavenumber ratio is 4.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rBt.verdict, "UNDERSTOOD");
  assert.match(rBt.markdownSummary, /\b10\b/);
  assert.equal((await engBt.tryResolveClarificationAsync("Batchelor wavenumber ratio is 10"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engBt.tryAnswerFollowUp("What is the Batchelor Schmidt number?")?.answer ?? "", /\*\*100\*\*/);
});

test("Wave 196.2: Lowenheim-Skolem First-Order Cardinality Theorem & Los's Fundamental Ultraproduct Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove the Löwenheim-Skolem theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove the Löwenheim-Skolem theorem holds for full second-order logic").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Łoś's ultraproduct theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Łoś's theorem holds for the Fréchet cofinite filter").verdict,
    "FALSIFIED",
  );
});

test("Wave 196.3: Multi-Turn KosarajuTwoPassSCC -> kosaraju_condensation_dag_edges in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `KosarajuTwoPassSCC` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_kosaraju_sharir_1978_two_pass_transpose_dfs_scc");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `kosaraju_condensation_dag_edges(n, edges)` to KosarajuTwoPassSCC",
    history: [
      { role: "user", text: "implement KosarajuTwoPassSCC" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_kosaraju_condensation_dag_edges");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    ["-I", "-c", `${code}\nk, dag = kosaraju_condensation_dag_edges(5, [(0,1),(1,2),(2,0),(1,3),(3,4),(4,3)]); assert k == 2 and dag == [(0, 1)]`],
    { timeout: 4000 },
  );
});

test("Wave 196.4: SO_SNDBUFFORCE, pg_walinspect, SmolVLM2, Ostrogradsky Solver & Audit #31 Conservative Potential / 2D Integral / 1st-Order ODE", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `SO_SNDBUFFORCE` privileged socket send buffer override", history: [] })?.route,
    "discourse:systems_linux_so_sndbufforce_cap_net_admin_wmem_max_override",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `pg_walinspect` decode raw LSN WAL records directly inside SQL?", history: [] })?.route,
    "discourse:db_pg_walinspect_sql_lsn_wal_record_rmgr_fpi_introspection",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `SmolVLM2` video and document pixel-shuffle sub-2B multimodal model", history: [] })?.route,
    "discourse:ml_huggingface_smolvlm2_sub_2b_pixel_shuffle_video_document_vlm",
  );
  const cg = tryGeneralCognition(
    "Compute the Ostrogradsky number for heat generation 50000000 W/m3, radius 0.004 m, conductivity 4 W/(m*K), and drop 50 K",
  );
  assert.equal(cg?.route, "general:ostrogradsky_heating_number");
  assert.match(cg?.answer ?? "", /\*\*4\*\*/);

  // Live Audit #31 conservative scalar potential (+ non-conservative witness), 2D double integral, and 1st-order ODE IVP
  const pot = trySymbolicMathAndPuzzles("is F(x, y, z) = [2*x*y, x^2 + z, y] conservative, and if so find its scalar potential");
  assert.equal(pot?.route, "math:conservative_scalar_potential");
  assert.match(pot?.answer ?? "", /x\^2\*y\s*\+\s*y\*z/);

  const nonCons = trySymbolicMathAndPuzzles("is F(x, y, z) = [-y, x, 0] conservative?");
  assert.equal(nonCons?.route, "math:conservative_scalar_potential");
  assert.match(nonCons?.answer ?? "", /Not Conservative/i);

  const dbl = trySymbolicMathAndPuzzles("compute the double integral of x * y^2 over x from 0 to 2 and y from 0 to 3");
  assert.equal(dbl?.route, "math:double_integral_2d");
  assert.match(dbl?.answer ?? "", /\*\*18\*\*/);

  const ode1 = trySymbolicMathAndPuzzles("solve the initial value problem y' + 2*y = 6 with y(0) = 1");
  assert.equal(ode1?.route, "math:ode_ivp_linear_1st");
  assert.match(ode1?.answer ?? "", /3 - 2\*exp\(-2\*t\)/);
});
