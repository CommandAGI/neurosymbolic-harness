import test from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { decomposeGuiInstruction } from "../dist/computaco.js";
import { analyzeWorkspaceOrUploadedFiles } from "../dist/uploaded-file-intelligence.js";
import { ChatWorkspaceManager } from "../dist/workspace.js";
import { runWorkspaceAgentTurn } from "../dist/agent-loop.js";

test("Wave 90.1: Epistemic Kumaraswamy Median + Mean QA & RC Series Time-Constant Conservation (128 Families!)", async () => {
  const eng1 = new EpistemicComprehensionEngine();
  const r1 = await eng1.ingest(
    "A Kumaraswamy distribution has shape a 1 and shape b 3. Kumaraswamy median is 0.5.",
    { isKnownSymbol: () => false },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.equal(r1.quarantinedClaims.length, 1);
  assert.match(r1.gaps[0].detail, /0\.2063/);

  const fix1 = await eng1.tryResolveClarificationAsync("Kumaraswamy median is 0.2063");
  assert.ok(fix1 && fix1.handled);
  assert.equal(fix1.report.verdict, "UNDERSTOOD");

  const qa1 = eng1.tryAnswerFollowUp("Based on that Kumaraswamy distribution, what is the Kumaraswamy mean?");
  assert.ok(qa1 && qa1.handled);
  assert.equal(qa1.route, "comprehension:admitted_kumaraswamy_mean_query");
  assert.match(qa1.answer, /0\.25/);

  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "Series resistor is 2000 ohm. Filter capacitor is 50 uF. RC time constant is 250 ms.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  assert.equal(r2.quarantinedClaims.length, 1);
  assert.match(r2.gaps[0].detail, /100 ms/);

  const fix2 = await eng2.tryResolveClarificationAsync("RC time constant is 100 ms");
  assert.ok(fix2 && fix2.handled);
  assert.equal(fix2.report.verdict, "UNDERSTOOD");
});

test("Wave 90.2: ProofPlanner — Minkowski Convex Body Lattice-Point & Kirszbraun Lipschitz Extension (+ Falsifiers)", () => {
  const planner = new SoftHardProofPlanner();
  const p1 = planner.proveMathGoal(
    "prove Minkowski's convex-body lattice-point theorem for centrally symmetric convex sets of volume > 2^n det(Lambda)",
  );
  assert.equal(p1.verdict, "HARD_VERIFIED");
  assert.match(p1.markdownSummary, /Blichfeldt/);

  const f1 = planner.proveMathGoal(
    "prove Minkowski's convex-body theorem holds for an open cube of volume = 2^n",
  );
  assert.equal(f1.verdict, "FALSIFIED");

  const p2 = planner.proveMathGoal(
    "prove Kirszbraun's Lipschitz extension theorem between Hilbert spaces with exact Lipschitz constant preservation",
  );
  assert.equal(p2.verdict, "HARD_VERIFIED");
  assert.match(p2.markdownSummary, /Zorn/);

  const f2 = planner.proveMathGoal(
    "prove Kirszbraun's Lipschitz extension theorem preserves exact Lipschitz constants across arbitrary non-Hilbert Banach spaces",
  );
  assert.equal(f2.verdict, "FALSIFIED");
});

test("Wave 90.3: Multi-Turn RoaringBitmapLite -> roaring_jaccard & Pagh-Rodler CuckooHashTable in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "write a python class `RoaringBitmapLite` with 16-bit chunk containers (`list` for sparse and bitset `int` for dense) supporting `add(x)`, `__contains__(x)`, and `bitwise_and(other)`",
    history: [],
  });
  assert.ok(t1 && t1.handled && t1.pythonCodeToVerify);
  assert.equal(t1.route, "discourse:code_roaring_bitmap_lite_hybrid_chunks");
  execFileSync("python3", ["-I", "-c", t1.pythonCodeToVerify], { timeout: 4000 });

  const t2 = tryMultiTurnDiscourse({
    prompt: "now extend RoaringBitmapLite with `roaring_jaccard(bm_a, bm_b)` returning exact Jaccard similarity",
    history: [
      { role: "user", text: "write RoaringBitmapLite" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2 && t2.handled && t2.pythonCodeToVerify);
  assert.equal(t2.route, "discourse:code_multiturn_roaring_jaccard");
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { timeout: 4000 });

  const t3 = tryMultiTurnDiscourse({
    prompt: "write Pagh and Rodler's two-table `CuckooHashTable` class in python with `insert`, `get`, and `delete`",
    history: [],
  });
  assert.ok(t3 && t3.handled && t3.pythonCodeToVerify);
  assert.equal(t3.route, "discourse:code_pagh_rodler_cuckoo_hash_table");
  execFileSync("python3", ["-I", "-c", t3.pythonCodeToVerify], { timeout: 4000 });
});

test("Wave 90.4: io_uring PBUF_RING, Lehman-Yao B-Link Tree, DeepSeek NSA, RC Filter Solver & Audit #3 Root-Cause Fixes", async () => {
  const sys = tryMultiTurnDiscourse({
    prompt: "how do Linux io_uring Provided Buffer Rings (IORING_REGISTER_PBUF_RING and IOSQE_BUFFER_SELECT) eliminate idle socket buffer waste?",
    history: [],
  });
  assert.ok(sys && sys.handled);
  assert.equal(sys.route, "discourse:systems_linux_io_uring_provided_buffer_rings");

  const db = tryMultiTurnDiscourse({
    prompt: "how does Lehman and Yao's B-Link Tree use high-key and right-sibling pointers to avoid latch crabbing bottlenecks?",
    history: [],
  });
  assert.ok(db && db.handled);
  assert.equal(db.route, "discourse:db_lehman_yao_blink_tree_vs_latch_crabbing");

  const ml = tryMultiTurnDiscourse({
    prompt: "how does DeepSeek Native Sparse Attention (NSA) combine coarse compression, fine-grained block selection, and a sliding window?",
    history: [],
  });
  assert.ok(ml && ml.handled);
  assert.match(ml.route, /^discourse:ml_deepseek_.*native_sparse_attention/);

  const rc = tryGeneralCognition(
    "For an RC low-pass filter with 2 kohm resistance and 50 uF capacitance, calculate the time constant and -3 dB cutoff frequency",
  );
  assert.ok(rc && rc.handled);
  assert.equal(rc.route, "general:rc_filter_time_constant_and_cutoff");
  assert.match(rc.answer, /100\.0000\\text\{ ms\}/);
  assert.match(rc.answer, /1\.5915\\text\{ Hz\}/);

  // Audit #3 OS decomposition fixes: "check what files are in telemetry" + "delete telemetry/config.env" + stateful "cd into telemetry"
  const sgs1 = decomposeGuiInstruction(
    "on the computer, create a folder telemetry, create a file telemetry/config.env containing PORT=9100, and check what files are in telemetry",
  );
  assert.equal(sgs1[sgs1.length - 1].kind, "shell_command");
  assert.equal(sgs1[sgs1.length - 1].expectedListDir, "telemetry");

  const sgs2 = decomposeGuiInstruction(
    "on the computer, read back telemetry/config.env and then delete telemetry/config.env",
  );
  assert.equal(sgs2[sgs2.length - 1].kind, "shell_command");
  assert.equal(sgs2[sgs2.length - 1].expectedDeletedFile, "telemetry/config.env");

  const sgs3 = decomposeGuiInstruction("cd into telemetry and create a file app.log containing OK");
  assert.equal(sgs3[sgs3.length - 1].expectedFile.path, "telemetry/app.log");

  // Audit #3 CSV percentiles + anomaly/error spike detection
  const csvRes = analyzeWorkspaceOrUploadedFiles({
    prompt: "what is the mean and 95th percentile latency_ms, and are there any error spikes?",
    newlyUploadedFiles: [
      {
        path: "sensors.csv",
        content: "ts,node,latency_ms,status\n1,n1,12.4,ok\n2,n2,14.1,ok\n3,n1,185.0,error\n4,n3,11.8,ok\n5,n2,13.6,ok\n",
      },
    ],
  });
  assert.ok(csvRes && csvRes.handled);
  assert.match(csvRes.answer, /p95/);
  assert.match(csvRes.answer, /status=error/);

  // Audit #3 .eda.json filename honoring & incremental multi-turn co-editing
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "dick-eda-wave90-"));
  const ws = new ChatWorkspaceManager(tmpDir);
  const edaTurn1 = await runWorkspaceAgentTurn({
    workspaces: ws,
    chatId: "eda1",
    prompt: "create a circuit schematic `telemetry_node.eda.json` with an MCU, pressure transducer, RS-485 transceiver, and buck regulator",
  });
  assert.ok(edaTurn1.handled);
  assert.equal(edaTurn1.focusedFile, "telemetry_node.eda.json");
  const doc1 = JSON.parse(ws.readFile("eda1", "telemetry_node.eda.json").content);
  assert.equal(doc1.components.length, 4);

  const edaTurn2 = await runWorkspaceAgentTurn({
    workspaces: ws,
    chatId: "eda1",
    activeFile: "telemetry_node.eda.json",
    prompt: "add a TVS surge protection diode to that schematic",
  });
  assert.ok(edaTurn2.handled);
  assert.equal(edaTurn2.focusedFile, "telemetry_node.eda.json");
  const doc2 = JSON.parse(ws.readFile("eda1", "telemetry_node.eda.json").content);
  assert.equal(doc2.components.length, 5);
  assert.ok(doc2.components.some((c) => /TVS Surge Protection Diode/.test(c.label)));
  fs.rmSync(tmpDir, { recursive: true, force: true });
});
