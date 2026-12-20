import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 177.1: Stefan Solidification Number + Neumann Scale QA & Generalized Pareto POT Mean + Variance QA", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest(
    "A freezing ice front has specific heat 2.0 kJ/(kg*K), subcooling 33.4 K, and latent heat of fusion 334 kJ/kg. Stefan number is 0.8.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /0\.2/);
  assert.equal((await eng.tryResolveClarificationAsync("Stefan number is 0.2"))?.report?.verdict, "UNDERSTOOD");
  assert.match(eng.tryAnswerFollowUp("What is the Neumann solidification scale?")?.answer ?? "", /0\.6325/);

  const engGp = new EpistemicComprehensionEngine();
  const rGp = await engGp.ingest(
    "A generalized Pareto exceedance distribution has scale 6 and tail index 0.25. Generalized Pareto mean is 12.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rGp.verdict, "UNDERSTOOD");
  assert.match(rGp.markdownSummary, /\b8\b/);
  assert.equal((await engGp.tryResolveClarificationAsync("Generalized Pareto mean is 8"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engGp.tryAnswerFollowUp("What is the Generalized Pareto variance?")?.answer ?? "", /\*\*128\*\*/);
});

test("Wave 177.2: Kruskal's Tree WQO Theorem & Robertson–Seymour Graph Minor Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Kruskal's tree theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Kruskal's tree theorem holds for arbitrary graphs with cycles under topological subgraph").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove the Robertson-Seymour graph minor theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove the Robertson-Seymour theorem under induced subgraph order").verdict,
    "FALSIFIED",
  );
});

test("Wave 177.3: Multi-Turn KargerSteinRandomizedMinCut -> karger_stein_cut_probability_bound in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `KargerSteinRandomizedMinCut` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_karger_stein_recursive_contraction_min_cut");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `karger_stein_cut_probability_bound(n)` to KargerSteinRandomizedMinCut",
    history: [
      { role: "user", text: "implement KargerSteinRandomizedMinCut" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_karger_stein_cut_probability_bound");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    ["-I", "-c", `${code}\ne = [(0,1),(1,2),(2,0),(3,4),(4,5),(5,3),(2,3)]; assert KargerSteinRandomizedMinCut.fast_min_cut(set(range(6)), e) == 1 and karger_stein_cut_probability_bound(8) == 0.25`],
    { timeout: 4000 },
  );
});

test("Wave 177.4: Linux TCP_QUICKACK, Hydra Postgres Columnar DuckDB, Yi-Lightning & Stefan Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `TCP_QUICKACK` one-shot delayed-ACK suppression", history: [] })?.route,
    "discourse:systems_linux_tcp_quickack_non_sticky_delayed_ack_override",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `Hydra` add columnar DuckDB analytics to PostgreSQL?", history: [] })?.route,
    "discourse:db_hydra_postgresql_columnar_access_method_duckdb_vectorized",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `Yi-Lightning` hybrid cross-layer attention MoE", history: [] })?.route,
    "discourse:ml_01ai_yi_lightning_cross_layer_kv_segmented_moe",
  );
  const cg = tryGeneralCognition(
    "Compute the Stefan number for specific heat 2.0 kJ/(kg*K), subcooling 33.4 K, and fusion 334 kJ/kg",
  );
  assert.equal(cg?.route, "general:stefan_solidification_number");
  assert.match(cg?.answer ?? "", /\*\*0\.2\*\*/);
});
