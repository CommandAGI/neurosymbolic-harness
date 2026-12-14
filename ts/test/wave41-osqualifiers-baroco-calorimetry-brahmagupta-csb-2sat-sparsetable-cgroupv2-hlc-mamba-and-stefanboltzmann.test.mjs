import assert from "node:assert/strict";
import test from "node:test";
import { execFileSync } from "node:child_process";

import { decomposeGuiInstruction } from "../dist/computaco.js";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { trySolveWordProblem } from "../dist/general-cognition.js";

const KNOWN = new Set([
  "metal", "conductive", "crystal", "crystals",
  "water", "mass", "specific", "heat", "temperature", "rise", "thermal", "energy",
]);
const isKnown = (w) => KNOWN.has(String(w || "").toLowerCase());

test("Wave 41: Natural OS location qualifiers ('... on the computer'), Figure-II Baroco Syllogism & Calorimetry Q=m*c*dT conservation repair", async () => {
  // 0. Natural trailing '... on the computer' qualifiers + nested parent directory creation!
  const sgDir = decomposeGuiInstruction("create a directory wave41_lab on the computer");
  assert.ok(sgDir.some((g) => g.kind === "shell_command" && g.expectedDirectory === "wave41_lab"));

  const sgFile = decomposeGuiInstruction("create a file wave41_lab/audit.txt containing wave41_macos_gui_ok on the computer");
  const fileCmd = sgFile.find((g) => g.kind === "shell_command");
  assert.equal(fileCmd?.expectedFile?.path, "wave41_lab/audit.txt");
  assert.equal(fileCmd?.expectedFile?.content, "wave41_macos_gui_ok");
  assert.match(fileCmd?.command || "", /^mkdir -p 'wave41_lab' && /);

  const sgRead = decomposeGuiInstruction("read wave41_lab/audit.txt on the computer");
  assert.ok(sgRead.some((g) => g.kind === "shell_command" && g.expectedReadFile === "wave41_lab/audit.txt"));

  const sgList = decomposeGuiInstruction("list wave41_lab on the computer");
  assert.ok(sgList.some((g) => g.kind === "shell_command" && g.expectedListDir === "wave41_lab"));

  // 1a. Figure-II Baroco contradiction: Every metal is conductive + Some crystals are not conductive + Every crystal is a metal -> logical_contradiction!
  const engBarBad = new EpistemicComprehensionEngine();
  const repBarBad = await engBarBad.ingest(
    "Every metal is conductive. Some crystals are not conductive. Every crystal is a metal.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(repBarBad.verdict, "UNDERSTOOD");
  assert.ok(repBarBad.gaps.some((g) => g.kind === "logical_contradiction" && /Baroco/i.test(g.detail)));

  // 1b. Valid Baroco -> UNDERSTOOD + baroco_festino_existential_exclusion probe + QA ("is every crystal a metal?" -> No!)
  const engBarOk = new EpistemicComprehensionEngine();
  const repBarOk = await engBarOk.ingest(
    "Every metal is conductive. Some crystals are not conductive.",
    { isKnownSymbol: isKnown },
  );
  assert.equal(repBarOk.verdict, "UNDERSTOOD");
  assert.ok(repBarOk.probes.some((p) => p.kind === "baroco_festino_existential_exclusion" && p.passed === true));

  const qaBar = engBarOk.tryAnswerFollowUp("Based on that passage, is every crystal a metal?");
  assert.equal(qaBar?.route, "comprehension:admitted_baroco_festino_exclusion_query");
  assert.match(qaBar?.answer || "", /^\*\*No\*\*/);

  // 2. Specific Heat Calorimetry Conservation: 2 kg * 4.184 kJ/(kg*K) * 10 K = 83.68 kJ != 110 kJ + Socratic repair -> UNDERSTOOD!
  const engCal = new EpistemicComprehensionEngine();
  const repCalBad = await engCal.ingest(
    "Water mass is 2 kg. Specific heat is 4.184 kJ/(kg*K). Temperature rise is 10 K. Thermal energy is 110 kJ.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(repCalBad.verdict, "UNDERSTOOD");
  assert.ok(repCalBad.probes.some((p) => p.kind === "physical_law_conservation" && p.passed === false));

  const calFixed = await engCal.tryResolveClarificationAsync("Thermal energy is 83.68 kJ");
  assert.equal(calFixed?.handled, true);
  assert.equal(calFixed?.report?.verdict, "UNDERSTOOD");
  assert.ok(calFixed?.report?.probes.every((p) => p.passed === true));
});

test("Wave 41: Brahmagupta-Fibonacci, Cantor-Schroder-Bernstein, 2-SAT SCC, SparseTable O(1) RMQ, cgroup v2/PSI, CockroachDB HLC, Mamba SSM & Stefan-Boltzmann/Wien", () => {
  const planner = new SoftHardProofPlanner();

  // 1. Brahmagupta-Fibonacci Two-Square Identity & Cantor-Schroder-Bernstein Set Bijection
  const bf = planner.proveMathGoal(
    "prove the Brahmagupta-Fibonacci identity (a^2 + b^2)(c^2 + d^2) = (ac - bd)^2 + (ad + bc)^2 showing the product of two sums of two squares is a sum of two squares",
  );
  assert.equal(bf.verdict, "HARD_VERIFIED");
  assert.match(bf.markdownSummary, /gaussian_integer_norm_multiplicativity/);

  const csb = planner.proveMathGoal(
    "prove the Cantor-Schroder-Bernstein theorem that if there exist injections f: A -> B and g: B -> A, then there exists a bijection h: A -> B without using the Axiom of Choice",
  );
  assert.equal(csb.verdict, "HARD_VERIFIED");
  assert.match(csb.markdownSummary, /knaster_tarski_monotone_fixed_point/);

  // 2. 2-SAT Implication-Graph Solver & O(1) SparseTableRMQ in python3 -I
  const sat2 = tryMultiTurnDiscourse({
    prompt: "write a python function `solve_2sat(num_vars, clauses)` solving 2-SAT in linear O(V + E) time via Tarjan SCC on the implication graph",
    history: [],
  });
  assert.equal(sat2?.route, "discourse:code_2sat_tarjan_implication_solver");
  execFileSync("python3", ["-I", "-c", sat2.pythonCodeToVerify], { timeout: 1500 });

  const rmq = tryMultiTurnDiscourse({
    prompt: "write a python `SparseTableRMQ` class preprocessing an integer array in O(n log n) and answering `range_min(left, right)` in O(1) worst-case time",
    history: [],
  });
  assert.equal(rmq?.route, "discourse:code_sparse_table_o1_rmq");
  execFileSync("python3", ["-I", "-c", rmq.pythonCodeToVerify], { timeout: 1500 });

  // 3. Linux cgroup v2 / PSI / cpu.max, Hybrid Logical Clocks (HLC), Mamba Selective SSM, and Stefan-Boltzmann / Wien
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "explain Linux cgroup v2 memory.high vs memory.max, why containers suffer cpu.max CFS throttling latency spikes even at low average CPU, and how PSI works",
      history: [],
    })?.route,
    "discourse:sys_linux_cgroup_v2_psi_and_throttling",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "how do Hybrid Logical Clocks (HLC) and clock-skew read-restart uncertainty windows allow CockroachDB to run without Google Spanners atomic TrueTime clocks?",
      history: [],
    })?.route,
    "discourse:dist_hybrid_logical_clocks_and_read_restarts",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "how do Selective State-Space Models like Mamba achieve O(L) parallel associative scan training and O(1) recurrent inference memory, and why do hybrid SSM-Attention models still keep a few attention layers?",
      history: [],
    })?.route,
    "discourse:ml_mamba_selective_ssm_vs_attention",
  );

  const sb = trySolveWordProblem(
    "using the Stefan-Boltzmann law and Wiens displacement law, how much thermal power does an ideal blackbody sphere of surface area 2 m^2 at 1000 K radiate, and what is its peak emission wavelength?",
  );
  assert.equal(sb?.route, "general:stefan_boltzmann_and_wien_radiation");
  assert.match(sb?.answer || "", /113\.41 kW[\s\S]*2\.90 µm/);
});
