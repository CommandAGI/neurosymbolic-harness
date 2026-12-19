import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { runWorkspaceAgentTurn } from "../dist/agent-loop.js";
import { decomposeGuiInstruction } from "../dist/computaco.js";
import { runDesignDialogueTurn } from "../dist/conversational-design.js";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { ChatWorkspaceManager } from "../dist/workspace.js";

test("Wave 102.1: Topp-Leone Median + Midpoint CDF QA & Moseley K-Alpha X-Ray Photon Energy Conservation", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest("A Topp-Leone distribution has shape 2. Topp-Leone median is 0.72.", {
    isKnownSymbol: () => true,
  });
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /0\.4588/);

  const rep1 = await eng.tryResolveClarificationAsync("Topp-Leone median is 0.4588");
  assert.equal(rep1?.report?.verdict, "UNDERSTOOD");

  const qa1 = eng.tryAnswerFollowUp("Based on that Topp-Leone distribution, what is the Topp-Leone midpoint CDF?");
  assert.equal(qa1?.handled, true);
  assert.equal(qa1?.route, "comprehension:admitted_topp_leone_midpoint_cdf_query");
  assert.match(qa1?.answer ?? "", /0\.5625/);

  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest("An X-ray target element has atomic number 29. K-alpha X-ray energy is 9500 eV.", {
    isKnownSymbol: () => true,
  });
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  assert.match(r2.markdownSummary, /7996\.8 eV/);
  const rep2 = await eng2.tryResolveClarificationAsync("K-alpha X-ray energy is 7996.8 eV");
  assert.equal(rep2?.report?.verdict, "UNDERSTOOD");
});

test("Wave 102.2: Sylvester-Gallai Ordinary Line & Chvatal Art Gallery Proofs + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();

  const sgOk = planner.proveMathGoal("prove the Sylvester-Gallai ordinary line theorem in R^2");
  assert.equal(sgOk.verdict, "HARD_VERIFIED");
  assert.match(sgOk.markdownSummary, /Kelly/i);

  const sgBad = planner.proveMathGoal("prove the Sylvester-Gallai theorem holds in CP^2 on the Hesse configuration");
  assert.equal(sgBad.verdict, "FALSIFIED");
  assert.match(sgBad.markdownSummary, /Hesse/i);

  const agOk = planner.proveMathGoal("prove Chvatal's art gallery theorem for simple n-vertex polygons");
  assert.equal(agOk.verdict, "HARD_VERIFIED");
  assert.match(agOk.markdownSummary, /Fisk/i);

  const agBad = planner.proveMathGoal("prove Chvatal's art gallery theorem with floor(n / 4) guards");
  assert.equal(agBad.verdict, "FALSIFIED");
  assert.match(agBad.markdownSummary, /comb/i);
});

test("Wave 102.3: Multi-Turn DDSketch -> ddsketch_merge, UkkonenSuffixTree, Linux tcx, DragonflyDB Dash, SageAttention2 & Sagnac Solver", () => {
  const d1 = tryMultiTurnDiscourse({ prompt: "write the VLDB 2019 `DDSketch` quantile sketch class in python", history: [] });
  assert.equal(d1?.handled, true);
  assert.equal(d1?.route, "discourse:code_ddsketch_relative_error_quantiles");
  execFileSync("python3", ["-I", "-c", d1.pythonCodeToVerify], { timeout: 3000 });

  const d2 = tryMultiTurnDiscourse({
    prompt: "now extend DDSketch with `ddsketch_merge(a, b)` to merge two sketches losslessly",
    history: [
      { role: "user", text: "write DDSketch in python" },
      { role: "assistant", text: d1.answer },
    ],
  });
  assert.equal(d2?.handled, true);
  assert.equal(d2?.route, "discourse:code_multiturn_ddsketch_merge");
  execFileSync("python3", ["-I", "-c", d2.pythonCodeToVerify], { timeout: 3000 });

  const ukk = tryMultiTurnDiscourse({ prompt: "implement Ukkonen's linear-time suffix tree `UkkonenSuffixTree` in python", history: [] });
  assert.equal(ukk?.handled, true);
  execFileSync("python3", ["-I", "-c", ukk.pythonCodeToVerify], { timeout: 3000 });

  const tcx = tryMultiTurnDiscourse({ prompt: "how does Linux tcx (BPF_LINK_TYPE_TCX) replace legacy clsact tc qdisc eBPF attachment?", history: [] });
  assert.equal(tcx?.route, "discourse:systems_linux_tcx_ebpf_link_vs_clsact");

  const dfly = tryMultiTurnDiscourse({ prompt: "how does DragonflyDB Dash hash table and shared-nothing fiber architecture improve on Redis?", history: [] });
  assert.equal(dfly?.route, "discourse:db_dragonflydb_dash_and_shared_nothing_vs_redis");

  const sage = tryMultiTurnDiscourse({ prompt: "how does SageAttention2 combine mean-subtracted key smoothing with INT8 and FP8 attention?", history: [] });
  assert.equal(sage?.route, "discourse:ml_sageattention_int8_fp8_key_smoothing");

  const sag = tryGeneralCognition(
    "Calculate the Sagnac interferometer fringe shift and phase shift for loop area 3 m2, wavelength 600 nm, rotating at 15 rad/s",
  );
  assert.equal(sag?.route, "general:sagnac_interferometer_phase_and_fringe_shift");
  assert.match(sag?.answer ?? "", /1\.0000/);
});

test("Wave 102.4 (Audit #9 Regressions): Multi-Surface Slides/3D/VSE/SVG/Python/Checklist Co-Editing & Elliptical CSV OS Decomposition", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "dick-audit9-"));
  try {
    const ws = new ChatWorkspaceManager(tmpDir);
    const chatId = "audit9_unit";

    await runWorkspaceAgentTurn({
      chatId,
      prompt: "create `demo_day.slides.json` as a 5-slide pitch deck for an autonomous warehouse drone startup",
      workspaces: ws,
    });
    await runWorkspaceAgentTurn({
      chatId,
      prompt: "add a slide to `demo_day.slides.json` titled `Unit Economics & Payback` covering $1,800/month lease vs $9,500 manual audits",
      workspaces: ws,
      activeFile: "demo_day.slides.json",
    });
    const deck = JSON.parse(ws.readFile(chatId, "demo_day.slides.json").content);
    assert.equal(deck.slides.length, 6);
    assert.equal(deck.slides[5].title, "Unit Economics & Payback");

    await runWorkspaceAgentTurn({
      chatId,
      prompt: "create `drone_frame.3d.tsx` with a carbon center plate, 4 motor arms, and a lidar dome",
      workspaces: ws,
    });
    await runWorkspaceAgentTurn({
      chatId,
      prompt: "in `drone_frame.3d.tsx`, color the lidar dome `#00e5ff` and add a battery pack underneath",
      workspaces: ws,
      activeFile: "drone_frame.3d.tsx",
    });
    const tsx = ws.readFile(chatId, "drone_frame.3d.tsx").content;
    assert.match(tsx, /LIDAR Dome[\s\S]*#00e5ff/);
    assert.match(tsx, /name="Battery Pack" position=\{\[0, -13, 0\]\}/);

    await runWorkspaceAgentTurn({
      chatId,
      prompt: "create `demo_reel.vse.json` with 3 clips: `Warehouse Takeoff`, `Aisle Barcode Scan`, and `Auto Dock Charge`",
      workspaces: ws,
    });
    const vse = JSON.parse(ws.readFile(chatId, "demo_reel.vse.json").content);
    assert.deepEqual(vse.clips.map((c) => c.label), ["Warehouse Takeoff", "Aisle Barcode Scan", "Auto Dock Charge"]);

    const svgRes = runDesignDialogueTurn({
      prompt: "draw an architecture diagram `flight_loop.svg` showing `LiDAR` -> `SLAM` -> `MPC Planner` -> `ESC Motors`",
    });
    assert.equal(svgRes?.route, "design:vector_blueprint_svg");
    assert.match(svgRes?.workspaceMutations?.[0]?.content ?? "", /LiDAR[\s\S]*SLAM[\s\S]*MPC Planner[\s\S]*ESC Motors/);

    const pyRes = await runWorkspaceAgentTurn({
      chatId,
      prompt: "write `battery_sim.py` with `flight_minutes(capacity_wh, hover_watts, reserve_frac=0.2)` returning usable hover time in minutes",
      workspaces: ws,
    });
    assert.equal(pyRes.handled, true);

    await runWorkspaceAgentTurn({
      chatId,
      prompt: "create `launch_checklist.md` with a markdown checklist of 4 items for tomorrow's warehouse drone demo, then check off the first item",
      workspaces: ws,
    });
    const cl = ws.readFile(chatId, "launch_checklist.md").content;
    assert.equal((cl.match(/^- \[[ x]\] /gm) || []).length, 4);
    assert.match(cl, /^- \[x\] /m);

    const osGoals = decomposeGuiInstruction(
      "on the computer, create `/tmp/telemetry.csv` with `ts,rpm\\n1,4200\\n2,4500\\n3,4350`, run a python one-liner on the computer to print the mean rpm,",
    );
    assert.equal(osGoals.length, 3);
    assert.equal(osGoals[1].expectedFile?.path, "/tmp/telemetry.csv");
    assert.match(osGoals[2].command ?? "", /python3 -c/);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});
