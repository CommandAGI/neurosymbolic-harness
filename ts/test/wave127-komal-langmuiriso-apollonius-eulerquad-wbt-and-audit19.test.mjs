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
import { ChatWorkspaceManager } from "../dist/workspace.js";

test("Wave 127.1: Komal Mean + Variance QA & Langmuir Adsorption Isotherm Coverage Conservation", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest("A Komal distribution has rate 1. Komal mean is 2.1.", {
    isKnownSymbol: () => true,
  });
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /1\.3333/);
  const rep1 = await eng.tryResolveClarificationAsync("Komal mean is 1.3333");
  assert.equal(rep1?.report?.verdict, "UNDERSTOOD");

  const qa1 = eng.tryAnswerFollowUp("Based on that Komal distribution, what is the Komal variance?");
  assert.equal(qa1?.handled, true);
  assert.equal(qa1?.route, "comprehension:admitted_komal_variance_query");
  assert.match(qa1?.answer ?? "", /1\.5556/);

  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "A catalyst surface with Langmuir adsorption constant 0.75 bar^-1 is exposed to gas partial pressure 4 bar. Fractional surface coverage is 52%.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  assert.match(r2.markdownSummary, /75%/);
  const rep2 = await eng2.tryResolveClarificationAsync("Fractional surface coverage is 75%");
  assert.equal(rep2?.report?.verdict, "UNDERSTOOD");
});

test("Wave 127.2: Apollonius Median, Euler Quadrilateral & Audit #19 Banach Contraction Proofs + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();

  assert.equal(planner.proveMathGoal("prove Apollonius's triangle median theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Apollonius's theorem holds when D trisects BC at BD = BC/3").verdict,
    "FALSIFIED",
  );

  assert.equal(
    planner.proveMathGoal("prove Euler's quadrilateral diagonal-midpoint theorem").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Euler's quadrilateral identity holds without 4|MN|^2 for every convex quadrilateral").verdict,
    "FALSIFIED",
  );

  assert.equal(
    planner.proveMathGoal("prove Banach's contraction fixed-point theorem on a complete metric space").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("Prove or disprove: every strict contraction f: (0, 1] -> (0, 1] has a fixed point in (0, 1].").verdict,
    "FALSIFIED",
  );
});

test("Wave 127.3: Multi-Turn WeightBalancedTree -> wbt_split_count_range, Langmuir Solver & Audit #19 Fixes", async () => {
  const w1 = tryMultiTurnDiscourse({
    prompt: "implement Nievergelt and Reingold's `WeightBalancedTree` in python with (DELTA, GAMMA) = (3, 2)",
    history: [],
  });
  assert.equal(w1?.route, "discourse:code_nievergelt_reingold_weight_balanced_tree");
  execFileSync("python3", ["-I", "-c", w1.pythonCodeToVerify], { timeout: 3000 });

  const w2 = tryMultiTurnDiscourse({
    prompt: "now extend WeightBalancedTree with `wbt_split_count_range(tree, lo_key, hi_key)`",
    history: [
      { role: "user", text: "implement WeightBalancedTree in python" },
      { role: "assistant", text: w1.answer },
    ],
  });
  assert.equal(w2?.route, "discourse:code_multiturn_wbt_split_count_range");
  execFileSync("python3", ["-I", "-c", w2.pythonCodeToVerify], { timeout: 3000 });

  const lg = tryGeneralCognition(
    "Using Langmuir adsorption isotherm, calculate surface coverage for 0.75 bar^-1 at gas pressure 4 bar",
  );
  assert.equal(lg?.route, "general:langmuir_adsorption_coverage");
  assert.match(lg?.answer ?? "", /75\\%/);

  // Audit #19: 3x3 determinant & modular inverse & 3D move + YAML create/update
  const det3 = trySymbolicMathAndPuzzles("Find the determinant of the 3x3 matrix [[2, -1, 3], [0, 4, 5], [1, -2, 0]]");
  assert.equal(det3?.route, "math:matrix_3x3_det_inverse");
  assert.match(det3?.answer ?? "", /\*\*3\*\*/);

  const minv = trySymbolicMathAndPuzzles("Find the modular inverse of 17 mod 43");
  assert.equal(minv?.route, "math:modular_inverse");
  assert.match(minv?.answer ?? "", /\*\*38\*\*/);

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "dick-w127-"));
  const ws = new ChatWorkspaceManager(tmpDir);
  await runWorkspaceAgentTurn({
    chatId: "c19",
    prompt: "create rover_chassis.3d.tsx with a base plate and a lidar mast",
    workspaces: ws,
  });
  const mv = await runWorkspaceAgentTurn({
    chatId: "c19",
    prompt: "move the lidar mast to [0, 1.5, 0] in rover_chassis.3d.tsx",
    workspaces: ws,
  });
  assert.match(mv.answer, /2 total parts/);
  assert.match(ws.readFile("c19", "rover_chassis.3d.tsx").content, /\[0, 1\.5, 0\]/);

  await runWorkspaceAgentTurn({
    chatId: "c19",
    prompt: "create app_config.yaml with host: 0.0.0.0 and port: 8080",
    workspaces: ws,
  });
  await runWorkspaceAgentTurn({
    chatId: "c19",
    prompt: "update port to 9090 in app_config.yaml",
    workspaces: ws,
  });
  assert.match(ws.readFile("c19", "app_config.yaml").content, /port: 9090/);
});

test("Wave 127.4: Linux KFENCE Sampling Guard Pages, Vitess VTGate/VReplication & AQLM 2-Bit Codebooks", () => {
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "how does Linux CONFIG_KFENCE detect use-after-free and out-of-bounds bugs in production with near-zero overhead?",
      history: [],
    })?.route,
    "discourse:systems_linux_kfence_sampling_guard_page_heap_detector",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "how does Vitess use VTGate Vindexes and VReplication for online MySQL resharding?",
      history: [],
    })?.route,
    "discourse:db_vitess_vtgate_vindexes_and_vreplication_resharding",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "how does AQLM Additive Quantization of Language Models represent 2-bit weights via multi-codebook vector sums?",
      history: [],
    })?.route,
    "discourse:ml_aqlm_multi_codebook_additive_vector_quantization",
  );
});
