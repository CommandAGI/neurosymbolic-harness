import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { trySymbolicMathAndPuzzles } from "../dist/systems-and-life.js";

test("Wave 280.1 (508 EPISTEMIC FAMILIES, WAVE 280 & 1,084 TS TESTS MILESTONE!!): Peukert (#507) & Shepherd (#508)", async () => {
  const engPk = new EpistemicComprehensionEngine();
  const rPk = await engPk.ingest(
    "A high-rate Peukert traction battery bank has rated reference hours 20 h, nominal capacity 160 Ah, discharge current 32 A, and Peukert exponent 1.5. Peukert discharge duration is 4.8.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rPk.verdict, "UNDERSTOOD");
  assert.match(rPk.markdownSummary, /2\.5/);
  assert.equal((await engPk.tryResolveClarificationAsync("Peukert discharge duration is 2.5"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engPk.tryAnswerFollowUp("What is the Peukert effective delivered capacity?")?.answer ?? "", /\*\*80 Ah\*\*/);

  const engSh = new EpistemicComprehensionEngine();
  const rSh = await engSh.ingest(
    "A discharging Shepherd lithium-iron-phosphate cell has open-circuit potential 3.4 V, polarization constant 0.08 V, maximum cell capacity 50 Ah, discharged charge 30 Ah, internal resistance 0.02 ohm, and load current 15 A. Shepherd terminal cell voltage is 3.25.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rSh.verdict, "UNDERSTOOD");
  assert.match(rSh.markdownSummary, /2\.9/);
  assert.equal((await engSh.tryResolveClarificationAsync("Shepherd terminal cell voltage is 2.9"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engSh.tryAnswerFollowUp("What is the Shepherd total load voltage drop?")?.answer ?? "", /\*\*0\.5 V\*\*/);
});

test("Wave 280.2: Shearer's Entropy Subadditivity Lemma & Plunnecke-Ruzsa Iterated Sumset Inequality + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(
    planner.proveMathGoal("prove Shearer's entropy subadditivity lemma").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Shearer's entropy inequality holds when some coordinate is covered 0 times").verdict,
    "FALSIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Plunnecke-Ruzsa iterated sumset inequality in abelian groups").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Plunnecke-Ruzsa inequality holds verbatim for all non-abelian groups").verdict,
    "FALSIFIED",
  );
});

test("Wave 280.3: Multi-Turn RauchTungStriebelSmoother -> verify_rts_smoother_dominates_forward_filter in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `RauchTungStriebelSmoother` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_rauch_tung_striebel_fixed_interval_smoother");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_rts_smoother_dominates_forward_filter()` to RauchTungStriebelSmoother",
    history: [
      { role: "user", text: "implement RauchTungStriebelSmoother" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_rts_smoother_posterior_variance_dominance_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_rts_smoother_dominates_forward_filter() is True`], { timeout: 4000 });
});

test("Wave 280.4: fib_multipath_hash_policy, vacuum_multixact_failsafe_age, BAdam, Peukert/Shepherd & Audit #45 MST + Shapley + Bimatrix Nash", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does Linux `fib_multipath_hash_policy` enable L4 5-tuple ECMP load balancing?", history: [] })?.route,
    "discourse:systems_linux_fib_multipath_hash_policy_l4_ecmp_bgp_clos",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `vacuum_multixact_failsafe_age` prevent MultiXactId wraparound cliffs?", history: [] })?.route,
    "discourse:db_postgres_vacuum_multixact_failsafe_age_row_share_lock_cliff",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `SPAM optimizer` stabilize low-precision LLM pretraining via spike-aware clipping and momentum resets?", history: [] })?.route,
    "discourse:ml_spam_spike_aware_adam_periodic_momentum_reset_fp4_llm",
  );
  const pk = tryGeneralCognition(
    "Compute Peukert discharge duration for reference hours 20 h, nominal capacity 160 Ah, discharge current 32 A, and Peukert exponent 1.5",
  );
  assert.equal(pk?.route, "general:peukert_discharge_duration");
  assert.match(pk?.answer ?? "", /\*\*2\.5 h\*\*/);
  const sh = tryGeneralCognition(
    "Compute Shepherd terminal cell voltage for open-circuit potential 3.4 V, polarization constant 0.08 V, maximum cell capacity 50 Ah, discharged charge 30 Ah, internal resistance 0.02 ohm, and load current 15 A",
  );
  assert.equal(sh?.route, "general:shepherd_cell_voltage");
  assert.match(sh?.answer ?? "", /\*\*2\.9 V\*\*/);

  // Live Audit #45: Kruskal/Prim MST, Cooperative Game Shapley Value, & General-Sum Bimatrix Nash Equilibria
  const mst = trySymbolicMathAndPuzzles(
    "find the minimum spanning tree total weight for undirected adjacency matrix [[0, 2, 0, 6, 0], [2, 0, 3, 8, 5], [0, 3, 0, 0, 7], [6, 8, 0, 0, 9], [0, 5, 7, 9, 0]]",
  );
  assert.equal(mst?.route, "math:minimum_spanning_tree");
  assert.match(mst?.answer ?? "", /\*\*16\*\*/);

  const shapley = trySymbolicMathAndPuzzles(
    "compute the Shapley values for 3-player cooperative game v(1)=6, v(2)=12, v(3)=18, v(1,2)=24, v(1,3)=30, v(2,3)=42, v(1,2,3)=60",
  );
  assert.equal(shapley?.route, "math:shapley_value");
  assert.match(shapley?.answer ?? "", /\[12, 21, 27\]/);

  const bimat = trySymbolicMathAndPuzzles(
    "find the pure and mixed Nash equilibria for bimatrix game A = [[3, 0], [0, 2]], B = [[2, 0], [0, 3]]",
  );
  assert.equal(bimat?.route, "math:bimatrix_nash_equilibrium");
  assert.match(bimat?.answer ?? "", /\[3\/5, 2\/5\]/);
  assert.match(bimat?.answer ?? "", /\[2\/5, 3\/5\]/);
});
