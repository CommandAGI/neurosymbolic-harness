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
import { ChatWorkspaceManager } from "../dist/workspace.js";
import { runWorkspaceAgentTurn } from "../dist/agent-loop.js";

test("Wave 92.1: Epistemic Lomax Mean + Variance QA & Young Double-Slit Fringe Spacing Conservation (132 Families!)", async () => {
  const eng1 = new EpistemicComprehensionEngine();
  const r1 = await eng1.ingest(
    "A Lomax distribution has shape 3 and scale 12. Lomax mean is 10.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.equal(r1.quarantinedClaims.length, 1);
  assert.match(r1.gaps[0].detail, /\b6\b/);

  const fix1 = await eng1.tryResolveClarificationAsync("Lomax mean is 6");
  assert.ok(fix1 && fix1.handled);
  assert.equal(fix1.report.verdict, "UNDERSTOOD");

  const qa1 = eng1.tryAnswerFollowUp("Based on that Lomax distribution, what is the Lomax variance?");
  assert.ok(qa1 && qa1.handled);
  assert.equal(qa1.route, "comprehension:admitted_lomax_variance_query");
  assert.match(qa1.answer, /\b108\b/);

  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "Laser wavelength is 600 nm. Screen distance is 2 m. Slit separation is 0.4 mm. Fringe spacing is 5 mm.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  assert.equal(r2.quarantinedClaims.length, 1);
  assert.match(r2.gaps[0].detail, /3 mm/);

  const fix2 = await eng2.tryResolveClarificationAsync("Fringe spacing is 3 mm");
  assert.ok(fix2 && fix2.handled);
  assert.equal(fix2.report.verdict, "UNDERSTOOD");
});

test("Wave 92.2: ProofPlanner — Brunn-Minkowski Volume Inequality (Zero l_p Hijack!) & Knaster-Tarski Complete-Lattice Fixed-Point (+ Falsifiers)", () => {
  const planner = new SoftHardProofPlanner();
  const p1 = planner.proveMathGoal(
    "prove the Brunn-Minkowski inequality vol(A + B)^(1/n) >= vol(A)^(1/n) + vol(B)^(1/n) from Prekopa-Leindler",
  );
  assert.equal(p1.verdict, "HARD_VERIFIED");
  assert.match(p1.markdownSummary, /Prékopa–Leindler/);
  assert.doesNotMatch(p1.markdownSummary, /Triangle Inequality/);

  const f1 = planner.proveMathGoal(
    "prove the Brunn-Minkowski inequality holds for possibly empty sets when B = empty",
  );
  assert.equal(f1.verdict, "FALSIFIED");

  const p2 = planner.proveMathGoal(
    "prove the Knaster-Tarski complete-lattice fixed-point theorem for order-preserving monotone maps",
  );
  assert.equal(p2.verdict, "HARD_VERIFIED");
  assert.match(p2.markdownSummary, /lfp/);

  const f2 = planner.proveMathGoal(
    "prove the Knaster-Tarski fixed-point theorem holds on an incomplete lattice of rationals Q",
  );
  assert.equal(f2.verdict, "FALSIFIED");
});

test("Wave 92.3: Multi-Turn CritBitTree -> critbit_prefix_keys & Ertl UltraLogLog Sketch in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "write Bernstein's `CritBitTree` binary Patricia radix tree class in python with `insert(key)` and `contains(key)`",
    history: [],
  });
  assert.ok(t1 && t1.handled && t1.pythonCodeToVerify);
  assert.equal(t1.route, "discourse:code_bernstein_critbit_tree");
  execFileSync("python3", ["-I", "-c", t1.pythonCodeToVerify], { timeout: 4000 });

  const t2 = tryMultiTurnDiscourse({
    prompt: "now extend the CritBitTree with `critbit_prefix_keys(tree, prefix)` returning all matching keys in sorted order",
    history: [
      { role: "user", text: "write CritBitTree" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2 && t2.handled && t2.pythonCodeToVerify);
  assert.equal(t2.route, "discourse:code_multiturn_critbit_prefix_keys");
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { timeout: 4000 });

  const t3 = tryMultiTurnDiscourse({
    prompt: "write Ertl's `UltraLogLog` cardinality sketch class in python with `add(item)` and `estimate()`",
    history: [],
  });
  assert.ok(t3 && t3.handled && t3.pythonCodeToVerify);
  assert.equal(t3.route, "discourse:code_ertl_ultraloglog_sketch");
  execFileSync("python3", ["-I", "-c", t3.pythonCodeToVerify], { timeout: 4000 });
});

test("Wave 92.4: Verus Rust Ghost Verification, SuRF LOUDS Range Filter, Meta Transfusion, Double-Slit Solver & Audit #4 Multi-Surface Fixes", async () => {
  const sys = tryMultiTurnDiscourse({
    prompt: "how does Verus use Rust linear tracked ghost permissions to verify systems code faster than Dafny in SMT?",
    history: [],
  });
  assert.ok(sys && sys.handled);
  assert.equal(sys.route, "discourse:systems_verus_rust_linear_ghost_verification");

  const db = tryMultiTurnDiscourse({
    prompt: "how does SuRF (Succinct Range Filter) use LOUDS-Dense and LOUDS-Sparse tries to filter LSM range queries in RocksDB?",
    history: [],
  });
  assert.ok(db && db.handled);
  assert.equal(db.route, "discourse:db_surf_succinct_range_filter_louds_fst");

  const ml = tryMultiTurnDiscourse({
    prompt: "how does Meta Transfusion combine autoregressive text prediction with continuous patch diffusion in one transformer?",
    history: [],
  });
  assert.ok(ml && ml.handled);
  assert.equal(ml.route, "discourse:ml_transfusion_unified_ar_and_diffusion");

  const yds = tryGeneralCognition(
    "In a Young's double-slit experiment with 600 nm laser light, slits 0.4 mm apart, and a screen 2 m away, calculate the fringe spacing",
  );
  assert.ok(yds && yds.handled);
  assert.equal(yds.route, "general:young_double_slit_fringe_spacing");
  assert.match(yds.answer, /3\.0000\\text\{ mm\}/);

  // Audit #4 .world.json, .vse.json, and .slides.json explicit filenames & multi-entity / hyphenated duration co-editing
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "dick-audit4-wave92-"));
  const ws = new ChatWorkspaceManager(tmpDir);

  const w1 = await runWorkspaceAgentTurn({
    workspaces: ws,
    chatId: "a4",
    prompt: "create a world simulation `warehouse_sim.world.json` with two mobile AMRs, a pallet rack, and a charging dock",
  });
  assert.equal(w1.focusedFile, "warehouse_sim.world.json");
  assert.equal(JSON.parse(ws.readFile("a4", "warehouse_sim.world.json").content).entities.length, 4);

  const w2 = await runWorkspaceAgentTurn({
    workspaces: ws,
    chatId: "a4",
    activeFile: "warehouse_sim.world.json",
    prompt: "add a safety lidar beacon to that world simulation",
  });
  assert.equal(JSON.parse(ws.readFile("a4", "warehouse_sim.world.json").content).entities.length, 5);

  const v1 = await runWorkspaceAgentTurn({
    workspaces: ws,
    chatId: "a4",
    prompt: "make a launch video timeline `launch_cut.vse.json` with an intro title clip, live robot demo clip, and benchmark chart clip",
  });
  assert.equal(v1.focusedFile, "launch_cut.vse.json");

  const v2 = await runWorkspaceAgentTurn({
    workspaces: ws,
    chatId: "a4",
    activeFile: "launch_cut.vse.json",
    prompt: "add a 6-second closing call-to-action clip to that video timeline",
  });
  assert.equal(v2.focusedFile, "launch_cut.vse.json");
  assert.equal(JSON.parse(ws.readFile("a4", "launch_cut.vse.json").content).durationSec, 16);

  const s1 = await runWorkspaceAgentTurn({
    workspaces: ws,
    chatId: "a4",
    prompt: "create a 5-slide investor pitch deck `seed_deck.slides.json` for our autonomous subsea inspection AUV",
  });
  assert.equal(s1.focusedFile, "seed_deck.slides.json");
  fs.rmSync(tmpDir, { recursive: true, force: true });
});
