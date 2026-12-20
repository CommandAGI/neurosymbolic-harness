import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { runWorkspaceAgentTurn } from "../dist/agent-loop.js";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { trySymbolicMathAndPuzzles } from "../dist/systems-and-life.js";
import { analyzeWorkspaceOrUploadedFiles } from "../dist/uploaded-file-intelligence.js";
import { ChatWorkspaceManager } from "../dist/workspace.js";

test("Wave 131.1: Newton's Law of Cooling (Complete + Multi-Gap Incomplete Repair) & Quasi-Lindley Mean + Variance QA", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest(
    "A sample chamber with initial temperature 300 K cools in ambient temperature 80 K with cooling constant 0.05 1/min for 20 min. Chamber temperature is 210 K.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /160\.9335/);
  const rep1 = await eng.tryResolveClarificationAsync("Chamber temperature is 160.9335 K");
  assert.equal(rep1?.report?.verdict, "UNDERSTOOD");

  // Multi-gap incomplete cooling spec (Audit #20 a20_epist!)
  const engInc = new EpistemicComprehensionEngine();
  const rInc = await engInc.ingest(
    "In high-vacuum cryo-stage, a sample chamber follows Newton's law of cooling with ambient temperature 80 K.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rInc.verdict, "UNDERSTOOD");
  const repInc = await engInc.tryResolveClarificationAsync(
    "initial temperature is 300 K and cooling constant is 0.05 1/min",
  );
  assert.equal(repInc?.report?.verdict, "UNDERSTOOD");
  const qaCool = engInc.tryAnswerFollowUp("what is the temperature after 20 min under high-vacuum cryo-stage?");
  assert.equal(qaCool?.handled, true);
  assert.equal(qaCool?.route, "comprehension:admitted_newton_cooling_query");
  assert.match(qaCool?.answer ?? "", /160\.9335/);

  // Quasi-Lindley(theta=2, alpha=3): E[X] = 5 / (2*4) = 0.625, Var(X) = (9 + 12 + 2) / (4*16) = 23/64 = 0.3594
  const engQl = new EpistemicComprehensionEngine();
  const rQl = await engQl.ingest(
    "A quasi-Lindley distribution with rate 2 has weight parameter 3. Quasi-Lindley mean is 1.25.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rQl.verdict, "UNDERSTOOD");
  assert.match(rQl.markdownSummary, /0\.625/);
  const repQl = await engQl.tryResolveClarificationAsync("Quasi-Lindley mean is 0.625");
  assert.equal(repQl?.report?.verdict, "UNDERSTOOD");
  const qaQl = engQl.tryAnswerFollowUp("What is the quasi-Lindley variance?");
  assert.equal(qaQl?.route, "comprehension:admitted_quasi_lindley_variance_query");
  assert.match(qaQl?.answer ?? "", /0\.3594/);
});

test("Wave 131.2: Viviani & Pompeiu Equilateral Triangle Theorems + Scalene Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Viviani's equilateral triangle theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Viviani's theorem holds for every right triangle").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Pompeiu's equilateral triangle theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Pompeiu's theorem holds for every scalene triangle").verdict,
    "FALSIFIED",
  );
});

test("Wave 131.3: Multi-Turn PieceTable -> pt_slice_range & Audit #20 Math/Surface Fixes", async () => {
  const s1 = tryMultiTurnDiscourse({
    prompt: "implement VS Code's append-only `PieceTable` text buffer in python",
    history: [],
  });
  assert.equal(s1?.route, "discourse:code_vscode_piece_table");
  execFileSync("python3", ["-I", "-c", s1.pythonCodeToVerify], { timeout: 3000 });

  const s2 = tryMultiTurnDiscourse({
    prompt: "now extend PieceTable with `pt_slice_range(pt, start, end)`",
    history: [
      { role: "user", text: "implement PieceTable in python" },
      { role: "assistant", text: s1.answer },
    ],
  });
  assert.equal(s2?.route, "discourse:code_multiturn_pt_slice_range");
  execFileSync("python3", ["-I", "-c", s2.pythonCodeToVerify], { timeout: 3000 });

  // Audit #20 math solvers: 3x3 eigenvalues, CRT, Euler totient, 1st-order ODE IVP
  const eig = trySymbolicMathAndPuzzles("find the eigenvalues of the 3x3 matrix [[2, 0, 0], [0, 3, 4], [0, 4, 9]]");
  assert.equal(eig?.route, "math:matrix_3x3_eigenvalues");
  assert.match(eig?.answer ?? "", /\*\*1\*\*.*?\*\*2\*\*.*?\*\*11\*\*/);

  const crt = trySymbolicMathAndPuzzles("solve the system of congruences x = 2 (mod 3), x = 3 (mod 5), x = 2 (mod 7)");
  assert.equal(crt?.route, "math:chinese_remainder_theorem");
  assert.match(crt?.answer ?? "", /\*\*23\*\*/);

  const tot = trySymbolicMathAndPuzzles("what is Euler's totient phi(360) and the prime factorization of 360?");
  assert.equal(tot?.route, "math:euler_totient_factorization");
  assert.match(tot?.answer ?? "", /\*\*96\*\*/);

  const ode = trySymbolicMathAndPuzzles("solve the initial value problem dy/dx + 2y = 6 with y(0) = 1, and find y(1)");
  assert.equal(ode?.route, "math:ode_ivp_linear_1st");
  assert.match(ode?.answer ?? "", /2\.729329/);

  // Audit #20 surfaces: .world.json gravity/velocity/recolor + query, .csv delete/update, .svg recolor/rename
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "dick-w131-"));
  const ws = new ChatWorkspaceManager(tmpDir);
  await runWorkspaceAgentTurn({
    chatId: "a20",
    prompt: "create mars_sim.world.json with a Mars Rover and a Lidar Tower",
    workspaces: ws,
  });
  await runWorkspaceAgentTurn({
    chatId: "a20",
    prompt: "set gravity to -3.71 in mars_sim.world.json",
    workspaces: ws,
  });
  await runWorkspaceAgentTurn({
    chatId: "a20",
    prompt: "set velocity of Mars Rover to [8, 0, -2] in mars_sim.world.json",
    workspaces: ws,
  });
  await runWorkspaceAgentTurn({
    chatId: "a20",
    prompt: "recolor Mars Rover to orange in mars_sim.world.json",
    workspaces: ws,
  });
  const worldRaw = ws.readFile("a20", "mars_sim.world.json").content;
  const worldObj = JSON.parse(worldRaw);
  assert.deepEqual(worldObj.gravity, [0, -3.71, 0]);
  assert.deepEqual(worldObj.entities[0].vel, [8, 0, -2]);
  const fiWorld = analyzeWorkspaceOrUploadedFiles({
    prompt: "what is the gravity in mars_sim.world.json?",
    newlyUploadedFiles: [],
    workspaceTextFiles: [{ path: "mars_sim.world.json", content: worldRaw }],
  });
  assert.equal(fiWorld?.route, "file_intel:json_inspect");
  assert.match(fiWorld?.answer ?? "", /-3\.71/);

  await runWorkspaceAgentTurn({
    chatId: "a20",
    prompt: "create sensors.csv with columns sensor,reading,status and rows temp_a,42.5,ok; temp_b,99.0,fault; temp_c,45.5,ok",
    workspaces: ws,
  });
  await runWorkspaceAgentTurn({
    chatId: "a20",
    prompt: "delete row temp_b from sensors.csv",
    workspaces: ws,
  });
  const csvUpd = await runWorkspaceAgentTurn({
    chatId: "a20",
    prompt: "update reading of temp_a to 44.5 in sensors.csv and recompute the mean of reading",
    workspaces: ws,
  });
  assert.match(csvUpd.answer, /\*\*45\*\*/);

  await runWorkspaceAgentTurn({
    chatId: "a20",
    prompt: "create arch.svg with a blue rectangle labeled Gateway and a green circle labeled Worker",
    workspaces: ws,
  });
  await runWorkspaceAgentTurn({
    chatId: "a20",
    prompt: "recolor Gateway to orange in arch.svg",
    workspaces: ws,
  });
  await runWorkspaceAgentTurn({
    chatId: "a20",
    prompt: "rename Worker to ComputePool in arch.svg",
    workspaces: ws,
  });
  const svgRaw = ws.readFile("a20", "arch.svg").content;
  assert.match(svgRaw, /#fb923c/);
  assert.match(svgRaw, /ComputePool/);
  fs.rmSync(tmpDir, { recursive: true, force: true });
});

test("Wave 131.4: Linux io_uring_cmd, XTDB Bitemporal SQL, LoRA+ & Newton Cooling Direct Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does Linux `IORING_OP_URING_CMD` enable NVMe passthrough?", history: [] })?.route,
    "discourse:systems_linux_io_uring_cmd_nvme_passthrough",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `XTDB` bitemporal SQL valid-time and system-time indexing", history: [] })?.route,
    "discourse:db_xtdb_bitemporal_valid_system_time_object_storage",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "why does `LoRA+` set asymmetric learning rates for B and A?", history: [] })?.route,
    "discourse:ml_loraplus_asymmetric_b_a_learning_rates",
  );
  const nc = tryGeneralCognition(
    "Using Newton's law of cooling with initial temperature 300 K, ambient temperature 80 K, and cooling constant 0.05 1/min, find temperature after 20 min",
  );
  assert.equal(nc?.route, "general:newton_law_cooling");
  assert.match(nc?.answer ?? "", /160\.9335/);
});
