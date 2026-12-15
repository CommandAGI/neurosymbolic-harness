import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import os from "node:os";
import { execFileSync } from "node:child_process";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { decomposeGuiInstruction } from "../dist/computaco.js";
import { ChatWorkspaceManager } from "../dist/workspace.js";
import { runWorkspaceAgentTurn } from "../dist/agent-loop.js";

test("Wave 88.1: Epistemic Triangular Variance + Mean QA & Fresnel Normal-Incidence Reflectance Conservation (124 Families!)", async () => {
  const eng1 = new EpistemicComprehensionEngine();
  const r1 = await eng1.ingest(
    "A triangular distribution has minimum 0, maximum 12, and mode 6. Triangular variance is 12.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.equal(r1.quarantinedClaims.length, 1);
  assert.match(r1.gaps[0].detail, /\b6\b/);

  const fix1 = await eng1.tryResolveClarificationAsync("Triangular variance is 6");
  assert.ok(fix1 && fix1.handled);
  assert.equal(fix1.report.verdict, "UNDERSTOOD");

  const qa1 = eng1.tryAnswerFollowUp("Based on that triangular distribution, what is the triangular mean?");
  assert.ok(qa1 && qa1.handled);
  assert.equal(qa1.route, "comprehension:admitted_triangular_mean_query");
  assert.match(qa1.answer, /\b6\b/);

  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "Incident refractive index is 1.0. Transmitted refractive index is 1.5. Fresnel power reflectance is 12%.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  assert.equal(r2.quarantinedClaims.length, 1);
  assert.match(r2.gaps[0].detail, /4%/);

  const fix2 = await eng2.tryResolveClarificationAsync("Fresnel power reflectance is 4%");
  assert.ok(fix2 && fix2.handled);
  assert.equal(fix2.report.verdict, "UNDERSTOOD");
});

test("Wave 88.2: ProofPlanner — Lebesgue Differentiation Theorem & Weyl Essential Spectrum Invariance (+ Falsifiers)", () => {
  const planner = new SoftHardProofPlanner();
  const p1 = planner.proveMathGoal(
    "prove the Lebesgue differentiation theorem via Hardy-Littlewood maximal weak-(1,1) bound",
  );
  assert.equal(p1.verdict, "HARD_VERIFIED");
  assert.match(p1.markdownSummary, /Vitali/);

  const f1 = planner.proveMathGoal(
    "prove the Lebesgue differentiation theorem holds at every point including jump discontinuity for the Heaviside indicator",
  );
  assert.equal(f1.verdict, "FALSIFIED");

  const p2 = planner.proveMathGoal(
    "prove Weyl's essential spectrum theorem under compact self-adjoint perturbation",
  );
  assert.equal(p2.verdict, "HARD_VERIFIED");
  assert.match(p2.markdownSummary, /Weyl/);

  const f2 = planner.proveMathGoal(
    "prove Weyl's essential spectrum theorem holds for non-compact identity perturbation on l^2",
  );
  assert.equal(f2.verdict, "FALSIFIED");
});

test("Wave 88.3: Multi-Turn Yianilos VPTree -> vptree_knn & EliasFano Quasi-Succinct Compression in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "write Yianilos's `VPTree` metric ball-tree class in python with `range_search(query, tau)`",
    history: [],
  });
  assert.ok(t1 && t1.handled && t1.pythonCodeToVerify);
  assert.equal(t1.route, "discourse:code_yianilos_vptree_metric_ball_tree");
  execFileSync("python3", ["-I", "-c", t1.pythonCodeToVerify], { timeout: 4000 });

  const t2 = tryMultiTurnDiscourse({
    prompt: "now extend the VPTree with `vptree_knn(tree, query, k)` returning the k nearest points",
    history: [
      { role: "user", text: "write VPTree" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2 && t2.handled && t2.pythonCodeToVerify);
  assert.equal(t2.route, "discourse:code_multiturn_vptree_knn");
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { timeout: 4000 });

  const t3 = tryMultiTurnDiscourse({
    prompt: "write an `EliasFano` quasi-succinct monotone integer sequence class in python with `get(idx)` and `next_geq(target)`",
    history: [],
  });
  assert.ok(t3 && t3.handled && t3.pythonCodeToVerify);
  assert.equal(t3.route, "discourse:code_elias_fano_quasi_succinct");
  execFileSync("python3", ["-I", "-c", t3.pythonCodeToVerify], { timeout: 4000 });
});

test("Wave 88.4: ComputaCo Compound OS 'check current directory', Workspace Buoyancy Sim + Summary, cachestat, AQE, xLSTM & Buoyancy Delta", async () => {
  // 1. Compound OS subgoal decomposition: "open terminal on the computer and check the current directory" -> 2 steps (open_app + shell_command pwd)!
  const osSubgoals = decomposeGuiInstruction("open terminal on the computer and check the current directory");
  assert.equal(osSubgoals.length, 2);
  assert.equal(osSubgoals[0].kind, "open_app");
  assert.equal(osSubgoals[1].kind, "shell_command");
  assert.equal(osSubgoals[1].command, "pwd");

  // 2. Workspace buoyancy_sim.py authoring + execution + live workspace summary
  const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "dick-w88-ws-"));
  try {
    const ws = new ChatWorkspaceManager(tmpRoot);
    const simTurn = await runWorkspaceAgentTurn({
      workspaces: ws,
      chatId: "auv_ws",
      prompt: "write a python script `buoyancy_sim.py` in this workspace that computes net buoyancy force in N for a 12 L hull weighing 9.5 kg in seawater (1025 kg/m^3) and run it",
      activeFile: null,
      history: [],
    });
    assert.equal(simTurn.handled, true);
    assert.equal(simTurn.focusedFile, "buoyancy_sim.py");
    assert.match(simTurn.answer, /net_buoyancy_N/);

    const sumTurn = await runWorkspaceAgentTurn({
      workspaces: ws,
      chatId: "auv_ws",
      prompt: "summarize all the files we built in this workspace",
      activeFile: "buoyancy_sim.py",
      history: [],
    });
    assert.equal(sumTurn.handled, true);
    assert.match(sumTurn.answer, /buoyancy_sim\.py[\s\S]*analyze_buoyancy/);
  } finally {
    fs.rmSync(tmpRoot, { recursive: true, force: true });
  }

  // 3. Systems / DB / ML / Physics
  const sys = tryMultiTurnDiscourse({
    prompt: "how does the Linux cachestat(2) syscall inspect page-cache residency via XArray walks without mincore(2) mmap_lock VMA thrashing?",
    history: [],
  });
  assert.ok(sys && sys.handled);
  assert.equal(sys.route, "discourse:systems_linux_cachestat_vs_mincore_xarray");

  const db = tryMultiTurnDiscourse({
    prompt: "how does Adaptive Query Execution (AQE) handle join skew and dynamic broadcast demotion at shuffle checkpoints?",
    history: [],
  });
  assert.ok(db && db.handled);
  assert.equal(db.route, "discourse:db_adaptive_query_execution_aqe_skew_join_splitting");

  const ml = tryMultiTurnDiscourse({
    prompt: "how does xLSTM combine sLSTM exponential gating and mLSTM matrix covariance memory to reach parallel LLM training parity?",
    history: [],
  });
  assert.ok(ml && ml.handled);
  assert.equal(ml.route, "discourse:ml_xlstm_exponential_gating_and_matrix_memory");

  const buoy = tryGeneralCognition(
    "if we increase hull volume from 12 L to 15 L at the same 9.5 kg mass, how much extra payload mass in kg can it carry neutrally buoyant in 1025 kg/m^3 seawater?",
  );
  assert.ok(buoy && buoy.handled);
  assert.equal(buoy.route, "general:archimedes_neutral_buoyancy_payload_delta");
  assert.match(buoy.answer, /3\.0750/);
});
