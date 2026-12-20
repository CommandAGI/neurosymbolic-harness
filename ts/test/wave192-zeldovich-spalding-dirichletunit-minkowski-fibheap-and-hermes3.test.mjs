import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 192.1: Zeldovich Combustion Activation + Zone Ratio QA & Spalding Vaporization Number + Log Driving QA", async () => {
  const engZd = new EpistemicComprehensionEngine();
  const rZd = await engZd.ingest(
    "A premixed hydrocarbon flame has burned-gas Arrhenius activation ratio 12, adiabatic flame temperature 2000 K, and unburned reactant temperature 500 K. Zeldovich number is 4.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rZd.verdict, "UNDERSTOOD");
  assert.match(rZd.markdownSummary, /\b9\b/);
  assert.equal((await engZd.tryResolveClarificationAsync("Zeldovich number is 9"))?.report?.verdict, "UNDERSTOOD");
  assert.match(
    engZd.tryAnswerFollowUp("What is the Zeldovich reaction zone thickness ratio?")?.answer ?? "",
    /0\.1111/,
  );

  const engSp = new EpistemicComprehensionEngine();
  const rSp = await engSp.ingest(
    "An evaporating fuel droplet has surface vapor mass fraction 0.6 and ambient vapor mass fraction 0.1. Spalding transfer number is 0.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rSp.verdict, "UNDERSTOOD");
  assert.match(rSp.markdownSummary, /1\.25/);
  assert.equal((await engSp.tryResolveClarificationAsync("Spalding transfer number is 1.25"))?.report?.verdict, "UNDERSTOOD");
  assert.match(
    engSp.tryAnswerFollowUp("What is the Spalding logarithmic driving factor?")?.answer ?? "",
    /0\.8109/,
  );
});

test("Wave 192.2: Dirichlet's Unit Theorem & Minkowski's Convex Body Lattice Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Dirichlet's unit theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Dirichlet's unit theorem gives infinite unit group for imaginary quadratic fields").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Minkowski's convex body theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Minkowski's convex body theorem holds without central symmetry").verdict,
    "FALSIFIED",
  );
});

test("Wave 192.3: Multi-Turn FredmanTarjanFibonacciHeap -> fib_heap_dijkstra_shortest_paths in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `FredmanTarjanFibonacciHeap` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_fredman_tarjan_1987_lazy_consolidation_fibonacci_heap");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `fib_heap_dijkstra_shortest_paths(n, edges, src)` to FredmanTarjanFibonacciHeap",
    history: [
      { role: "user", text: "implement FredmanTarjanFibonacciHeap" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_fib_heap_dijkstra_shortest_paths");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    [
      "-I",
      "-c",
      `${code}\nassert fib_heap_dijkstra_shortest_paths(4, [(0,1,4),(0,2,1),(2,1,2),(1,3,1),(2,3,5)], 0) == [0, 3, 1, 4]`,
    ],
    { timeout: 4000 },
  );
});

test("Wave 192.4: Linux SO_BPF_EXTENSIONS, pg_repack, Nous Hermes 3 & Spalding Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `SO_BPF_EXTENSIONS` socket capability probing", history: [] })?.route,
    "discourse:systems_linux_so_bpf_extensions_kernel_helper_capability_probe",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `pg_repack` rebuild bloated tables online via shadow trigger logs?", history: [] })?.route,
    "discourse:db_pg_repack_online_shadow_table_trigger_log_bloat_removal",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `Nous` `Hermes 3` structured schema and agentic tool-use post-training", history: [] })?.route,
    "discourse:ml_nous_hermes_3_xml_tool_schema_and_long_horizon_agentic_sft_dpo",
  );
  const cg = tryGeneralCognition("Compute the Spalding transfer number for surface vapor mass fraction 0.6 and ambient vapor mass fraction 0.1");
  assert.equal(cg?.route, "general:spalding_transfer_number");
  assert.match(cg?.answer ?? "", /\*\*1\.25\*\*/);
});
