import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 158.1: Prandtl Number + Boundary-Layer QA & U-Quadratic Variance + Midpoint QA", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest(
    "A heat-transfer fluid has specific heat 4200 J/(kg*K), dynamic viscosity 1 mPa*s, and thermal conductivity 0.6 W/(m*K). Prandtl number is 11.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /prandtl number = 7\b/i);
  assert.equal((await eng.tryResolveClarificationAsync("Prandtl number is 7"))?.report?.verdict, "UNDERSTOOD");
  assert.match(eng.tryAnswerFollowUp("Which is the thicker boundary layer?")?.answer ?? "", /momentum diffusivity dominates/);

  const engUq = new EpistemicComprehensionEngine();
  const rUq = await engUq.ingest(
    "A U-quadratic distribution spans lower bound 0 to upper bound 10. U-quadratic variance is 25.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rUq.verdict, "UNDERSTOOD");
  assert.match(rUq.markdownSummary, /15/);
  assert.equal((await engUq.tryResolveClarificationAsync("U-quadratic variance is 15"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engUq.tryAnswerFollowUp("What is the U-quadratic mean?")?.answer ?? "", /\*\*5\*\*/);
});

test("Wave 158.2: Hilton-Milner Non-Trivial Intersection & Kruskal-Katona Shadow Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove the Hilton-Milner theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove the Hilton-Milner bound holds for a trivial star without empty total intersection").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove the Kruskal-Katona theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Kruskal-Katona is minimized by the lexicographic initial segment").verdict,
    "FALSIFIED",
  );
});

test("Wave 158.3: Multi-Turn SparseSetUniverse -> sparse_set_intersect in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement Briggs-Torczon `SparseSetUniverse` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_briggs_torczon_sparse_set");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `sparse_set_intersect(a, b)` to SparseSetUniverse",
    history: [
      { role: "user", text: "implement SparseSetUniverse" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_sparse_set_intersect");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    [
      "-I",
      "-c",
      `${code}\na, b = SparseSetUniverse(20), SparseSetUniverse(20); a.add(3); a.add(9); b.add(9); assert sparse_set_intersect(a, b) == [9]`,
    ],
    { timeout: 4000 },
  );
});

test("Wave 158.4: Linux AT_EMPTY_PATH, Readyset Noria Dataflow, DeepSeek Janus-Pro & Prandtl Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `AT_EMPTY_PATH` descriptor operations", history: [] })?.route,
    "discourse:systems_linux_at_empty_path_fd_operations",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `Readyset` implement `Noria` partial-state dataflow caching?", history: [] })?.route,
    "discourse:db_readyset_noria_partial_state_sql_dataflow_cache",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain DeepSeek `Janus-Pro` decoupled visual encoders", history: [] })?.route,
    "discourse:ml_deepseek_janus_pro_decoupled_visual_encoding",
  );
  const cg = tryGeneralCognition(
    "Compute the Prandtl number for specific heat 4200 J/(kg*K), viscosity 1 mPa*s, and conductivity 0.6 W/(m*K)",
  );
  assert.equal(cg?.route, "general:prandtl_fluid_number");
  assert.match(cg?.answer ?? "", /\*\*7\*\*/);
});
