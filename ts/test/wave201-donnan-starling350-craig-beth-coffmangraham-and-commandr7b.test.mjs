import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 201.1 (350th Epistemic Family Milestone!): Gibbs-Donnan Counterion Ratio + Co-Ion QA & Starling Filtration Flux + Driving Pressure QA", async () => {
  const engDn = new EpistemicComprehensionEngine();
  const rDn = await engDn.ingest(
    "A charged dialysis membrane compartment has fixed macroion charge 3 mmol/L and external salt bath 2 mmol/L. Gibbs-Donnan counterion ratio is 0.8.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rDn.verdict, "UNDERSTOOD");
  assert.match(rDn.markdownSummary, /\b2\b/);
  assert.equal((await engDn.tryResolveClarificationAsync("Gibbs-Donnan counterion ratio is 2"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engDn.tryAnswerFollowUp("What is the Gibbs-Donnan co-ion exclusion ratio?")?.answer ?? "", /\*\*0\.5\*\*/);

  const engSt = new EpistemicComprehensionEngine();
  const rSt = await engSt.ingest(
    "A glomerular capillary bed has hydraulic permeability 0.5, capillary hydrostatic pressure 32 mmHg, interstitial hydrostatic pressure 2 mmHg, reflection coefficient 0.8, capillary oncotic pressure 25 mmHg, and interstitial oncotic pressure 5 mmHg. Starling filtration flux is 2.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rSt.verdict, "UNDERSTOOD");
  assert.match(rSt.markdownSummary, /\b7\b/);
  assert.equal((await engSt.tryResolveClarificationAsync("Starling filtration flux is 7"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engSt.tryAnswerFollowUp("What is the Starling net driving pressure?")?.answer ?? "", /\*\*14 mmHg\*\*/);
});

test("Wave 201.2: Craig's First-Order Interpolation Theorem & Beth's Definability Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Craig's first-order interpolation theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Craig's interpolation theorem holds over finite models only in finite model theory").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Beth's definability theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Beth's definability theorem holds when a model admits two distinct expansions").verdict,
    "FALSIFIED",
  );
});

test("Wave 201.3: Multi-Turn CoffmanGrahamTwoProcessorSchedule -> coffman_graham_utilization in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `CoffmanGrahamTwoProcessorSchedule` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_coffman_graham_1972_lexicographic_optimal_2_processor_dag_schedule");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `coffman_graham_utilization(n, dag_edges)` to CoffmanGrahamTwoProcessorSchedule",
    history: [
      { role: "user", text: "implement CoffmanGrahamTwoProcessorSchedule" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_coffman_graham_utilization");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    ["-I", "-c", `${code}\nassert coffman_graham_utilization(5, [(0,2),(1,2),(2,3),(2,4)]) == round(5 / 6, 6)`],
    { timeout: 4000 },
  );
});

test("Wave 201.4: SO_PASSCRED, postgres_fdw, Cohere Command R7B & Direct Donnan / Starling Solvers", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux socket option `SO_PASSCRED` SCM_CREDENTIALS authentication", history: [] })?.route,
    "discourse:systems_linux_so_passcred_scm_credentials_ucred_unix_socket_auth",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `postgres_fdw` push down remote joins and aggregates?", history: [] })?.route,
    "discourse:db_postgres_fdw_remote_join_aggregate_pushdown_async_append",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `Cohere Command R7B` interleaved sliding-window attention and RAG citations", history: [] })?.route,
    "discourse:ml_cohere_command_r7b_interleaved_sliding_global_attention_rag_citations",
  );
  const cg = tryGeneralCognition(
    "Compute the Starling filtration flux for hydraulic permeability 0.5, capillary hydrostatic pressure 32 mmHg, interstitial hydrostatic pressure 2 mmHg, reflection coefficient 0.8, capillary oncotic pressure 25 mmHg, and interstitial oncotic pressure 5 mmHg",
  );
  assert.equal(cg?.route, "general:starling_filtration_flux");
  assert.match(cg?.answer ?? "", /\*\*7\*\*/);
});
