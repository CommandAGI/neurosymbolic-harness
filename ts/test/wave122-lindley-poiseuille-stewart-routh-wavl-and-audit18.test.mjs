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

test("Wave 122.1: Lindley Mean + Variance QA, Hagen-Poiseuille Flow Conservation & Audit #18 Precedence Cycle Repair", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest("A Lindley distribution has rate 1. Lindley mean is 2.2.", {
    isKnownSymbol: () => true,
  });
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /1\.5/);
  const rep1 = await eng.tryResolveClarificationAsync("Lindley mean is 1.5");
  assert.equal(rep1?.report?.verdict, "UNDERSTOOD");

  const qa1 = eng.tryAnswerFollowUp("Based on that Lindley distribution, what is the Lindley variance?");
  assert.equal(qa1?.handled, true);
  assert.equal(qa1?.route, "comprehension:admitted_lindley_variance_query");
  assert.match(qa1?.answer ?? "", /1\.75/);

  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "A laminar capillary tube of radius 1 mm and length 10 cm carries fluid of viscosity 1 mPa*s under pressure drop 8 kPa. Volumetric flow rate is 48 mL/s.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  assert.match(r2.markdownSummary, /31\.4159 mL\/s/);
  const rep2 = await eng2.tryResolveClarificationAsync("Volumetric flow rate is 31.4159 mL/s");
  assert.equal(rep2?.report?.verdict, "UNDERSTOOD");

  // Audit #18: "occurs before" Precedes DAG cycle -> Remove sentence 3 -> transitive Precedes QA!
  const eng3 = new EpistemicComprehensionEngine();
  const r3 = await eng3.ingest(
    "Event_A occurs before Event_B. Event_B occurs before Event_C. Event_C occurs before Event_A.",
  );
  assert.notEqual(r3.verdict, "UNDERSTOOD");
  const rep3 = await eng3.tryResolveClarificationAsync("Remove sentence 3.");
  assert.equal(rep3?.report?.verdict, "UNDERSTOOD");
  const qa3 = eng3.tryAnswerFollowUp("Does Event_A occur before Event_C?");
  assert.equal(qa3?.route, "comprehension:admitted_precedence_query");
  assert.match(qa3?.answer ?? "", /\*\*Yes\*\*/);
});

test("Wave 122.2: Stewart Cevian, Routh Cevian Area & Audit #18 Cauchy Mean Value Theorem Proofs + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();

  assert.equal(planner.proveMathGoal("prove Stewart's cevian theorem b^2 m + c^2 n = a(d^2 + m n)").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Stewart's theorem holds with unsigned lengths for external cevians").verdict,
    "FALSIFIED",
  );

  assert.equal(planner.proveMathGoal("prove Routh's cevian triangle area theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Routh's theorem gives strictly positive non-zero area when concurrent xyz = 1").verdict,
    "FALSIFIED",
  );

  assert.equal(
    planner.proveMathGoal(
      "Prove or disprove: Cauchy's Mean Value Theorem states that if f and g are continuous on [a, b] and differentiable on (a, b) with g'(x) != 0, there exists c in (a, b) such that (f(b) - f(a)) / (g(b) - g(a)) = f'(c) / g'(c).",
    ).verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("Prove Cauchy's Mean Value Theorem holds after dropping g'(x) != 0").verdict,
    "FALSIFIED",
  );
});

test("Wave 122.3: Multi-Turn WAVLTree -> wavl_range_sum, Hagen-Poiseuille Solver & Audit #18 Workspace/Vector/Limit Fixes", async () => {
  const w1 = tryMultiTurnDiscourse({
    prompt: "implement Haeupler, Sen and Tarjan's `WAVLTree` in python with rank-difference rebalancing",
    history: [],
  });
  assert.equal(w1?.route, "discourse:code_haeupler_sen_tarjan_wavl_tree");
  execFileSync("python3", ["-I", "-c", w1.pythonCodeToVerify], { timeout: 3000 });

  const w2 = tryMultiTurnDiscourse({
    prompt: "now extend WAVLTree with `wavl_range_sum(tree, lo_key, hi_key)`",
    history: [
      { role: "user", text: "implement WAVLTree in python" },
      { role: "assistant", text: w1.answer },
    ],
  });
  assert.equal(w2?.route, "discourse:code_multiturn_wavl_range_sum");
  execFileSync("python3", ["-I", "-c", w2.pythonCodeToVerify], { timeout: 3000 });

  const hp = tryGeneralCognition(
    "Using Hagen-Poiseuille laminar pipe flow, calculate flow rate for radius 1 mm, length 10 cm, viscosity 1 mPa*s, and pressure drop 8 kPa",
  );
  assert.equal(hp?.route, "general:hagen_poiseuille_flow");
  assert.match(hp?.answer ?? "", /31\.4159\\text\{ mL\/s\}/);

  // Audit #18 vector cross product & symbolic limit
  const vc = trySymbolicMathAndPuzzles("Compute the dot product and cross product of u = (2, -3, 1) and v = (4, 1, -2)");
  assert.equal(vc?.route, "math:vector_dot_cross");
  assert.match(vc?.answer ?? "", /\(5, 8, 14\)/);

  const lm = trySymbolicMathAndPuzzles("Evaluate the limit as x -> 0 of (sin(3x)) / x");
  assert.equal(lm?.route, "math:symbolic_limit_evaluator");
  assert.match(lm?.answer ?? "", /\*\*3\*\*/);

  // Audit #18 EDA in-place component value update + VSE unquoted clip removal + *.checklist.md toggle
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "dick-w122-"));
  const ws = new ChatWorkspaceManager(tmpDir);
  await runWorkspaceAgentTurn({
    chatId: "c1",
    prompt: "create sensor_board.eda.json with an LDO regulator, a 10k pull-up resistor, and a 100nF bypass capacitor",
    workspaces: ws,
  });
  const edaUpd = await runWorkspaceAgentTurn({
    chatId: "c1",
    prompt: "change R1 value to 4.7k in sensor_board.eda.json",
    workspaces: ws,
  });
  assert.equal(edaUpd.handled, true);
  const edaJson = JSON.parse(ws.readFile("c1", "sensor_board.eda.json").content);
  assert.equal(edaJson.components.length, 3);
  assert.equal(edaJson.components.find((c) => c.designator === "R1")?.value, "4.7k");

  await runWorkspaceAgentTurn({
    chatId: "c1",
    prompt: "create release.checklist.md with items: Run unit tests; Tag v1.2.0; Publish package",
    workspaces: ws,
  });
  assert.equal(
    analyzeWorkspaceOrUploadedFiles({
      prompt: "mark Tag v1.2.0 as done in release.checklist.md",
      newlyUploadedFiles: [],
      workspaceTextFiles: [{ path: "release.checklist.md", content: ws.readFile("c1", "release.checklist.md").content }],
    }),
    null,
  );
  await runWorkspaceAgentTurn({
    chatId: "c1",
    prompt: "mark Tag v1.2.0 as done in release.checklist.md",
    workspaces: ws,
  });
  assert.match(ws.readFile("c1", "release.checklist.md").content, /- \[x\] Tag v1\.2\.0/);
});

test("Wave 122.4: Linux fprobe Multi-Function Trampoline, KuzuDB WCOJ/CSR & Transfusion Multimodal Architecture", () => {
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "how does Linux fprobe use ftrace multi-function entry/exit trampolines to beat kretprobe attach latency?",
      history: [],
    })?.route,
    "discourse:systems_linux_fprobe_ftrace_multi_function_entry_exit",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "how does KuzuDB combine CSR adjacency lists with factorized worst-case optimal joins (WCOJ) in Cypher?",
      history: [],
    })?.route,
    "discourse:db_kuzudb_factorized_wcoj_and_csr_graph_engine",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "how does Meta's MoMa Mixture-of-Modality-Experts improve Chameleon early-fusion multimodal efficiency?",
      history: [],
    })?.route,
    "discourse:ml_moma_mixture_of_modality_experts_early_fusion",
  );
});
