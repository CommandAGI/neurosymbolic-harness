import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 195.1: Microvascular Casson Number + Stress Multiplier QA & Alfven Mach Number + Magnetic Energy Ratio QA", async () => {
  const engCs = new EpistemicComprehensionEngine();
  const rCs = await engCs.ingest(
    "A microvascular Casson blood flow has Casson yield stress 0.08 Pa, vessel diameter 0.002 m, high-shear viscosity 0.004 Pa*s, and mean blood speed 0.01 m/s. Casson number is 1.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rCs.verdict, "UNDERSTOOD");
  assert.match(rCs.markdownSummary, /\b4\b/);
  assert.equal((await engCs.tryResolveClarificationAsync("Casson number is 4"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engCs.tryAnswerFollowUp("What is the Casson apparent stress multiplier?")?.answer ?? "", /\*\*9\*\*/);

  const engAm = new EpistemicComprehensionEngine();
  const rAm = await engAm.ingest(
    "A solar-wind magnetosheath plasma has bulk flow speed 450 km/s and local Alfven wave speed 150 km/s. Alfven Mach number is 1.2.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rAm.verdict, "UNDERSTOOD");
  assert.match(rAm.markdownSummary, /\b3\b/);
  assert.equal((await engAm.tryResolveClarificationAsync("Alfven Mach number is 3"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engAm.tryAnswerFollowUp("What is the Alfven magnetic energy ratio?")?.answer ?? "", /\*\*9\*\*/);
});

test("Wave 195.2: Wedderburn's Little Theorem & Herbrand's First-Order Unsatisfiability Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Wedderburn's little theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Wedderburn's little theorem holds for infinite division rings such as quaternions H making them commutative").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Herbrand's first-order theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Herbrand's theorem gives a decidable decision procedure for all first-order validity").verdict,
    "FALSIFIED",
  );
});

test("Wave 195.3: Multi-Turn TarjanBridgeArticulationFinder -> is_two_edge_connected_graph in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `TarjanBridgeArticulationFinder` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_robert_tarjan_1974_dfs_lowlink_bridge_finder");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `is_two_edge_connected_graph(n, edges)` to TarjanBridgeArticulationFinder",
    history: [
      { role: "user", text: "implement TarjanBridgeArticulationFinder" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_is_two_edge_connected_graph");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    [
      "-I",
      "-c",
      `${code}\nassert is_two_edge_connected_graph(4, [(0,1),(1,2),(2,3),(3,0)]) and not is_two_edge_connected_graph(4, [(0,1),(1,2),(2,0),(2,3)])`,
    ],
    { timeout: 4000 },
  );
});

test("Wave 195.4: Linux SO_DONTROUTE, pg_hint_plan, Stanford Marin & Alfven Mach Direct Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `SO_DONTROUTE` direct local-subnet routing table bypass", history: [] })?.route,
    "discourse:systems_linux_so_dontroute_direct_link_subnet_gateway_bypass",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `pg_hint_plan` override PostgreSQL optimizer join orders via comment hints?", history: [] })?.route,
    "discourse:db_pg_hint_plan_planner_hook_join_order_and_scan_override",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `Stanford` `Marin` reproducible open foundation model framework", history: [] })?.route,
    "discourse:ml_stanford_crfm_marin_levanter_jax_fully_reproducible_open_lab",
  );
  const cg = tryGeneralCognition("Compute the Alfven Mach number for flow speed 450 km/s and wave speed 150 km/s");
  assert.equal(cg?.route, "general:alfven_mach_number");
  assert.match(cg?.answer ?? "", /\*\*3\*\*/);
});
