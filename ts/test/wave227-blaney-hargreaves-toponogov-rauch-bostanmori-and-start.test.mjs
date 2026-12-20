import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 227.1: Blaney-Criddle Consumptive-Use Factor (#401) & Hargreaves-Samani Reference ET0 (#402) Epistemic Audit", async () => {
  const engBl = new EpistemicComprehensionEngine();
  const rBl = await engBl.ingest(
    "An irrigated Blaney crop parcel has daytime hours fraction 0.3 and mean monthly temperature 25 C. Blaney consumptive use factor is 2.4.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rBl.verdict, "UNDERSTOOD");
  assert.match(rBl.markdownSummary, /5\.85/);
  assert.equal((await engBl.tryResolveClarificationAsync("Blaney consumptive use factor is 5.85"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engBl.tryAnswerFollowUp("What is the Blaney thermal term?")?.answer ?? "", /\*\*19\.5\*\*/);

  const engHg = new EpistemicComprehensionEngine();
  const rHg = await engHg.ingest(
    "A semiarid Hargreaves weather station has extraterrestrial radiation 20 mm/d, mean temperature 22.2 C, and diurnal temperature range 16 C. Hargreaves reference evapotranspiration is 3.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rHg.verdict, "UNDERSTOOD");
  assert.match(rHg.markdownSummary, /7\.36/);
  assert.equal(
    (await engHg.tryResolveClarificationAsync("Hargreaves reference evapotranspiration is 7.36"))?.report?.verdict,
    "UNDERSTOOD",
  );
  assert.match(engHg.tryAnswerFollowUp("What is the Hargreaves root diurnal span?")?.answer ?? "", /\*\*4 C0\.5\*\*/);
});

test("Wave 227.2: Toponogov Triangle Comparison & Rauch Jacobi-Field Comparison Theorems + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Toponogov's triangle comparison theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Toponogov's triangle comparison theorem with negative sectional curvature satisfies K >= 0 hinge bound")
      .verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Rauch's Jacobi-field comparison theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Rauch's Jacobi-field comparison theorem holds beyond the first conjugate point").verdict,
    "FALSIFIED",
  );
});

test("Wave 227.3: Multi-Turn BostanMoriLinearRecurrenceNthTerm -> verify_bostan_mori_tribonacci_and_modular in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `BostanMoriLinearRecurrenceNthTerm` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_bostan_mori_2021_rational_generating_function_parity_halving");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_bostan_mori_tribonacci_and_modular()` to BostanMoriLinearRecurrenceNthTerm",
    history: [
      { role: "user", text: "implement BostanMoriLinearRecurrenceNthTerm" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_bostan_mori_tribonacci_and_fib_1e18_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_bostan_mori_tribonacci_and_modular() is True`], { timeout: 4000 });
});

test("Wave 227.4: PR_SET_NAME, PostgreSQL cube GiST, START Self-Taught Reasoner with Tools & Blaney/Hargreaves Solvers", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `PR_SET_NAME` and 16-byte `TASK_COMM_LEN` thread naming", history: [] })?.route,
    "discourse:systems_linux_pr_set_name_task_comm_len_thread_name",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `cube` extension index multidimensional hyperrectangles with GiST?", history: [] })
      ?.route,
    "discourse:db_postgres_cube_extension_nd_hyperrectangle_gist_earthdistance_knn",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `START` Self-Taught Reasoner with Tools Hint-infer and Hint-RFT", history: [] })?.route,
    "discourse:ml_start_self_taught_reasoner_with_tools_hint_infer_rft",
  );
  const bl = tryGeneralCognition("Compute Blaney consumptive use factor for fraction 0.3 and temperature 25 C");
  assert.equal(bl?.route, "general:blaney_criddle_factor");
  assert.match(bl?.answer ?? "", /\*\*5\.85\*\*/);
  const hg = tryGeneralCognition(
    "Compute Hargreaves reference evapotranspiration for radiation 20 mm/d, mean temperature 22.2 C, and diurnal range 16 C",
  );
  assert.equal(hg?.route, "general:hargreaves_samani_et0");
  assert.match(hg?.answer ?? "", /\*\*7\.36 mm\/d\*\*/);
});
