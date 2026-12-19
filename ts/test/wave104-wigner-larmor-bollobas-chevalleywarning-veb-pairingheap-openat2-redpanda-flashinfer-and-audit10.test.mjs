import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { runWorkspaceAgentTurn } from "../dist/agent-loop.js";
import { decomposeGuiInstruction } from "../dist/computaco.js";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { analyzeWorkspaceOrUploadedFiles } from "../dist/uploaded-file-intelligence.js";
import { ChatWorkspaceManager } from "../dist/workspace.js";

test("Wave 104.1: Wigner Semicircle Variance + Fourth-Moment QA & Larmor Precession Frequency Conservation", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest("A Wigner semicircle distribution has radius 4. Wigner variance is 7.", {
    isKnownSymbol: () => true,
  });
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /\b4\b/);

  const rep1 = await eng.tryResolveClarificationAsync("Wigner variance is 4");
  assert.equal(rep1?.report?.verdict, "UNDERSTOOD");

  const qa1 = eng.tryAnswerFollowUp("Based on that Wigner semicircle distribution, what is the Wigner fourth moment?");
  assert.equal(qa1?.handled, true);
  assert.equal(qa1?.route, "comprehension:admitted_wigner_fourth_moment_query");
  assert.match(qa1?.answer ?? "", /\b32\b/);

  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "A nuclear spin with gyromagnetic ratio 40 MHz/T precesses in a magnetic field of 3 T. Larmor frequency is 150 MHz.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  assert.match(r2.markdownSummary, /120 MHz/);
  const rep2 = await eng2.tryResolveClarificationAsync("Larmor frequency is 120 MHz");
  assert.equal(rep2?.report?.verdict, "UNDERSTOOD");
});

test("Wave 104.2: Erdos-Ginzburg-Ziv Zero-Sum & Chevalley-Warning Polynomial Congruence Proofs + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();

  const bOk = planner.proveMathGoal("prove the Erdos-Ginzburg-Ziv theorem for 2n - 1 integers");
  assert.equal(bOk.verdict, "HARD_VERIFIED");
  assert.match(bOk.markdownSummary, /Chevalley–Warning/i);

  const bBad = planner.proveMathGoal("prove the Erdos-Ginzburg-Ziv theorem holds for 2n - 2 integers");
  assert.equal(bBad.verdict, "FALSIFIED");
  assert.match(bBad.markdownSummary, /copies of 0/i);

  const cwOk = planner.proveMathGoal("prove the Chevalley-Warning theorem over finite fields F_q");
  assert.equal(cwOk.verdict, "HARD_VERIFIED");
  assert.match(cwOk.markdownSummary, /power sums/i);

  const cwBad = planner.proveMathGoal("prove the Chevalley-Warning theorem holds when sum deg(f_j) = n");
  assert.equal(cwBad.verdict, "FALSIFIED");
  assert.match(cwBad.markdownSummary, /norm form/i);
});

test("Wave 104.3: Multi-Turn SoftHeap -> softheap_drain_ckeys, PairingHeap, openat2, Redpanda, FlashInfer & Alfven Solver", () => {
  const v1 = tryMultiTurnDiscourse({
    prompt: "implement Chazelle's `SoftHeap` in python with controlled carpooling corruption",
    history: [],
  });
  assert.equal(v1?.handled, true);
  assert.equal(v1?.route, "discourse:code_chazelle_soft_heap");
  execFileSync("python3", ["-I", "-c", v1.pythonCodeToVerify], { timeout: 3000 });

  const v2 = tryMultiTurnDiscourse({
    prompt: "now extend SoftHeap with `softheap_drain_ckeys(sh, k)` returning k `(raw, ckey)` pairs",
    history: [
      { role: "user", text: "implement SoftHeap in python" },
      { role: "assistant", text: v1.answer },
    ],
  });
  assert.equal(v2?.handled, true);
  assert.equal(v2?.route, "discourse:code_multiturn_softheap_drain_ckeys");
  execFileSync("python3", ["-I", "-c", v2.pythonCodeToVerify], { timeout: 3000 });

  const ph = tryMultiTurnDiscourse({
    prompt: "write Munro and Suwanda's bi-parental heap `Beap` in python with insert, search, and extract_min",
    history: [],
  });
  assert.equal(ph?.handled, true);
  assert.equal(ph?.route, "discourse:code_munro_suwanda_beap");
  execFileSync("python3", ["-I", "-c", ph.pythonCodeToVerify], { timeout: 3000 });

  const oa = tryMultiTurnDiscourse({
    prompt: "how does Linux openat2 with RESOLVE_BENEATH and RESOLVE_IN_ROOT eliminate symlink TOCTOU escapes?",
    history: [],
  });
  assert.equal(oa?.route, "discourse:systems_linux_openat2_resolve_beneath_toctou");

  const rp = tryMultiTurnDiscourse({
    prompt: "how does Redpanda use Seastar shard-per-core Raft and O_DIRECT tiered storage compared to Apache Kafka?",
    history: [],
  });
  assert.equal(rp?.route, "discourse:db_redpanda_seastar_raft_vs_kafka");

  const fi = tryMultiTurnDiscourse({
    prompt: "how does FlashInfer unify KV-cache layouts with BSR block-sparse matrices and cascade shared-prefix attention?",
    history: [],
  });
  assert.equal(fi?.route, "discourse:ml_flashinfer_bsr_kv_cache_and_cascade_attention");

  const alf = tryGeneralCognition(
    "Calculate the Alfven wave speed in a magnetized plasma with magnetic field 0.02 T and density 0.001 kg/m3",
  );
  assert.equal(alf?.route, "general:alfven_mhd_wave_speed");
  assert.match(alf?.answer ?? "", /564\.19/);
});

test("Wave 104.4 (Audit #10 Regressions): World Entity Move, 4-Slide Deck + Slide-N Edit, CSV Append+Recompute, Kalman Filter, JSON Expr OS & Logical Contradiction Repair", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "dick-audit10-"));
  try {
    const ws = new ChatWorkspaceManager(tmpDir);
    const chatId = "audit10_unit";

    await runWorkspaceAgentTurn({
      chatId,
      prompt: "create `hospital_corridor.world.json` with a mobile robot, two hallway walls, and an IV stand obstacle",
      workspaces: ws,
    });
    await runWorkspaceAgentTurn({
      chatId,
      prompt: "in `hospital_corridor.world.json`, move the IV stand obstacle to [2.5, 0, -1.2] and add a nurse cart",
      workspaces: ws,
      activeFile: "hospital_corridor.world.json",
    });
    const world = JSON.parse(ws.readFile(chatId, "hospital_corridor.world.json").content);
    const iv = world.entities.find((e) => e.name === "IV Stand Obstacle");
    assert.deepEqual(iv.pos, [2.5, 0, -1.2]);
    assert.equal(world.entities.length, 5);

    const notHijacked = await runWorkspaceAgentTurn({
      chatId,
      prompt: "spawn a computer, write `/tmp/sensors.json` containing `{\"lidar_hz\": 20}`, and shut down the computer",
      workspaces: ws,
      activeFile: "hospital_corridor.world.json",
    });
    assert.equal(notHijacked.handled, false);

    ws.writeFile(chatId, "motor_runs.csv", "run_id,temp_c,current_a,fault\n1,48.2,3.1,0\n2,67.5,6.4,1\n3,51.0,3.4,0\n4,72.8,7.1,1\n", "user");
    const csvIntel = analyzeWorkspaceOrUploadedFiles({
      prompt: "analyze this `motor_runs.csv` — what's the average `temp_c` and which `run_id`s faulted?",
      newlyUploadedFiles: [{ path: "motor_runs.csv", content: ws.readFile(chatId, "motor_runs.csv").content }],
    });
    assert.match(csvIntel?.answer ?? "", /Mean `temp_c`:\*\* \*\*59\.88\*\*/);
    assert.match(csvIntel?.answer ?? "", /`run_id` = \*\*2, 4\*\*/);

    const csvApp = await runWorkspaceAgentTurn({
      chatId,
      prompt: "append row `5,53.4,3.6,0` to `motor_runs.csv` and recompute the mean `temp_c`",
      workspaces: ws,
      activeFile: "motor_runs.csv",
    });
    assert.match(csvApp.answer, /58\.58/);

    const kfWrite = await runWorkspaceAgentTurn({
      chatId,
      prompt: "write `kalman_1d.py` with `kalman_step(x, p, z, q, r)` returning `(x_post, p_post)` for a 1D scalar Kalman filter",
      workspaces: ws,
    });
    assert.equal(kfWrite.handled, true);
    const kfRun = await runWorkspaceAgentTurn({
      chatId,
      prompt: "run `kalman_step(10.0, 4.0, 12.0, 1.0, 3.0)` using `kalman_1d.py`",
      workspaces: ws,
      activeFile: "kalman_1d.py",
    });
    assert.match(kfRun.answer, /\(11\.25, 1\.875\)/);

    await runWorkspaceAgentTurn({
      chatId,
      prompt: "create `board_review.slides.json` as a 4-slide deck on hospital AMR safety certification",
      workspaces: ws,
    });
    await runWorkspaceAgentTurn({
      chatId,
      prompt: "update slide 2 of `board_review.slides.json` to title `ISO 13482 Stopping Distance Validation`",
      workspaces: ws,
      activeFile: "board_review.slides.json",
    });
    const deck = JSON.parse(ws.readFile(chatId, "board_review.slides.json").content);
    assert.equal(deck.slides.length, 4);
    assert.equal(deck.slides[1].title, "ISO 13482 Stopping Distance Validation");

    const osGoals = decomposeGuiInstruction(
      "write `/tmp/sensors.json` containing `{\"lidar_hz\": 20, \"imu_hz\": 400}`, run a python command on the computer to print `imu_hz / lidar_hz`",
    );
    assert.equal(osGoals.length, 3);
    assert.match(osGoals[2].command ?? "", /python3 -c/);

    const eng = new EpistemicComprehensionEngine();
    const rBad = await eng.ingest(
      "Every safety controller is deterministic. Every PLC watchdog is a safety controller. No PLC watchdog is deterministic.",
      { isKnownSymbol: () => true },
    );
    assert.equal(rBad.verdict, "NOT_UNDERSTOOD");
    const rFix = await eng.tryResolveClarificationAsync("Every PLC watchdog is deterministic");
    assert.equal(rFix?.report?.verdict, "UNDERSTOOD");
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});
