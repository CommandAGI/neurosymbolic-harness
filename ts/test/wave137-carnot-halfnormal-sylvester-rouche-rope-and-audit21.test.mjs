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
import { trySymbolicMathAndPuzzles } from "../dist/systems-and-life.js";
import { analyzeWorkspaceOrUploadedFiles } from "../dist/uploaded-file-intelligence.js";
import { ChatWorkspaceManager } from "../dist/workspace.js";

test("Wave 137.1: Carnot Heat Engine (Complete + Multi-Gap Incomplete Socratic Repair + Work QA) & Half-Normal Mean + Variance QA", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest(
    "A Carnot heat engine operates between hot reservoir 600 K and cold reservoir 300 K. Carnot thermal efficiency is 68%.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /50%/);
  const rep1 = await eng.tryResolveClarificationAsync("Carnot thermal efficiency is 50%");
  assert.equal(rep1?.report?.verdict, "UNDERSTOOD");

  // Multi-gap incomplete Carnot specification -> Socratic repair -> Work output QA!
  const engInc = new EpistemicComprehensionEngine();
  const rInc = await engInc.ingest(
    "A Carnot heat engine operates without specifying its hot and cold reservoir temperatures.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rInc.verdict, "UNDERSTOOD");
  const repInc = await engInc.tryResolveClarificationAsync(
    "the hot reservoir temperature is 800 K and the cold reservoir temperature is 200 K",
  );
  assert.equal(repInc?.report?.verdict, "UNDERSTOOD");
  const qaWork = engInc.tryAnswerFollowUp("for heat input 1200 J, what is the Carnot work output?");
  assert.equal(qaWork?.route, "comprehension:admitted_carnot_work_query");
  assert.match(qaWork?.answer ?? "", /900/);

  // Half-Normal(sigma=5): E[X] = 5 * sqrt(2/pi) = 3.9894, Var(X) = 25 * (1 - 2/pi) = 9.0845
  const engHn = new EpistemicComprehensionEngine();
  const rHn = await engHn.ingest("A half-normal distribution has scale 5. Half-normal mean is 5.2.", {
    isKnownSymbol: () => true,
  });
  assert.notEqual(rHn.verdict, "UNDERSTOOD");
  assert.match(rHn.markdownSummary, /3\.9894/);
  const repHn = await engHn.tryResolveClarificationAsync("Half-normal mean is 3.9894");
  assert.equal(repHn?.report?.verdict, "UNDERSTOOD");
  const qaHn = engHn.tryAnswerFollowUp("What is the half-normal variance?");
  assert.equal(qaHn?.route, "comprehension:admitted_half_normal_variance_query");
  assert.match(qaHn?.answer ?? "", /9\.0845/);
});

test("Wave 137.2: Sylvester-Gallai, Rouche's Theorem & Jordan Block 2x2 Falsifier + Symmetric Proof", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove the Sylvester-Gallai theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove the Sylvester-Gallai theorem over the complex numbers in CP^2").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Rouche's theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Rouche's theorem under weak inequality |g(z)| <= |f(z)|").verdict,
    "FALSIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove or disprove: every 2x2 real matrix with eigenvalues 1 and 1 is equal to the identity matrix")
      .verdict,
    "FALSIFIED",
  );
  assert.equal(
    planner.proveMathGoal(
      "prove that every 2x2 real symmetric matrix with eigenvalues 1 and 1 is equal to the identity matrix",
    ).verdict,
    "HARD_VERIFIED",
  );
});

test("Wave 137.3: Multi-Turn RopeBuffer -> rope_char_frequencies & Linux PR_SET_MDWE, ZeroFS, Liger-Kernel", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "implement a Python `RopeBuffer` binary rope with split and concat",
    history: [],
  });
  assert.equal(t1?.route, "discourse:code_boehm_rope_buffer");
  const f1 = /```python\n([\s\S]*?)```/.exec(t1?.answer ?? "")[1];
  const t2 = tryMultiTurnDiscourse({
    prompt: "now add `rope_char_frequencies(rb, lo, hi)` to that RopeBuffer",
    history: [
      { role: "user", text: "implement RopeBuffer" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_rope_char_frequencies");
  const f2 = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    [
      "-I",
      "-c",
      `${f1}\n${f2}\nrb = RopeBuffer('abracadabra'); rb.insert(5, '_xyz_'); assert rope_char_frequencies(rb, 0, 10)['a'] == 2`,
    ],
    { timeout: 4000 },
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `PR_SET_MDWE` memory-deny-write-execute", history: [] })?.route,
    "discourse:systems_linux_pr_set_mdwe_wx_enforcement",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `ZeroFS` run POSIX filesystems over S3?", history: [] })?.route,
    "discourse:db_zerofs_s3_block_nfs_9p_slatedb_filesystem",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `OLMo 2` `Peri-LN` and `QK-Norm` training stability", history: [] })?.route,
    "discourse:ml_olmo2_peri_ln_and_qk_norm_training_stability",
  );
  const cg = tryGeneralCognition(
    "Calculate the Carnot efficiency for hot reservoir 600 K and cold reservoir 300 K",
  );
  assert.equal(cg?.route, "general:carnot_thermal_efficiency");
  assert.match(cg?.answer ?? "", /50%/);
});

test("Wave 137.4: Live Audit #21 Regressions — Mid-Sentence Computer File Subgoals, Slides/VSE/3D In-Place Edits & 2nd-Order ODE / Linear Systems / Complex / Binomial", async () => {
  // 1. Mid-sentence "on that computer" file creation & Python plain-number sum
  const subgoals = decomposeGuiInstruction(
    "create a file /tmp/audit21_nums.txt on that computer containing 10 20 30 40 and run a python3 one-liner on that computer that reads /tmp/audit21_nums.txt and prints the sum of the numbers",
  );
  const shellGoals = subgoals.filter((g) => g.kind === "shell_command");
  assert.equal(shellGoals.length, 2);
  assert.equal(shellGoals[0].expectedFile?.path, "/tmp/audit21_nums.txt");
  assert.match(shellGoals[1].command, /python3 -c/);

  // 2. Workspace co-editing: .slides.json swap + speaker notes + slide-index QA without deck destruction
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "dick-a21-"));
  try {
    const ws = new ChatWorkspaceManager(tmpDir);
    await runWorkspaceAgentTurn({
      chatId: "a21",
      prompt: "create a 3-slide pitch deck in pitch.slides.json about autonomous subsea inspection drones",
      workspaces: ws,
    });
    const beforeSwap = JSON.parse(ws.readFile("a21", "pitch.slides.json").content);
    const origTitle2 = beforeSwap.slides[1].title;
    const origTitle3 = beforeSwap.slides[2].title;
    await runWorkspaceAgentTurn({
      chatId: "a21",
      prompt: "swap slide 2 and slide 3 in pitch.slides.json",
      workspaces: ws,
    });
    await runWorkspaceAgentTurn({
      chatId: "a21",
      prompt: "update speaker notes of slide 1 in pitch.slides.json to Highlight 72-hour offshore endurance",
      workspaces: ws,
    });
    const afterSlidesRaw = ws.readFile("a21", "pitch.slides.json").content;
    const afterSlides = JSON.parse(afterSlidesRaw);
    assert.equal(afterSlides.slides.length, 3);
    assert.equal(afterSlides.slides[1].title, origTitle3);
    assert.equal(afterSlides.slides[2].title, origTitle2);
    assert.equal(afterSlides.slides[0].notes, "Highlight 72-hour offshore endurance");
    const fiSlide2 = analyzeWorkspaceOrUploadedFiles({
      prompt: "what is the title of slide 2 in pitch.slides.json?",
      newlyUploadedFiles: [],
      workspaceTextFiles: [{ path: "pitch.slides.json", content: afterSlidesRaw }],
    });
    assert.equal(fiSlide2?.route, "file_intel:json_inspect");
    assert.ok((fiSlide2?.answer ?? "").includes(origTitle3));

    // 3. .vse.json clip duration resize + clip rename without appending bogus clips
    await runWorkspaceAgentTurn({
      chatId: "a21",
      prompt: 'create trailer.vse.json with clips "Hero Reveal", "Product Shot", and "Call To Action"',
      workspaces: ws,
    });
    await runWorkspaceAgentTurn({
      chatId: "a21",
      prompt: 'change duration of "Product Shot" to 6.5s in trailer.vse.json',
      workspaces: ws,
    });
    await runWorkspaceAgentTurn({
      chatId: "a21",
      prompt: 'rename "Call To Action" to "Preorder Today" in trailer.vse.json',
      workspaces: ws,
    });
    const vseObj = JSON.parse(ws.readFile("a21", "trailer.vse.json").content);
    assert.equal(vseObj.clips.length, 3);
    assert.equal(vseObj.clips[1].durationSec, 6.5);
    assert.equal(vseObj.clips[2].label, "Preorder Today");
    assert.equal(vseObj.clips[2].startSec, 10.5);

    // 4. .3d.tsx rotate + pure read question without adding bogus Box parts
    await runWorkspaceAgentTurn({
      chatId: "a21",
      prompt: "create arm_cell.3d.tsx with a base cylinder and a camera mast",
      workspaces: ws,
    });
    const countBeforeRot = (ws.readFile("a21", "arm_cell.3d.tsx").content.match(/<(box|cylinder|sphere|torus|cone|gear)\b/gi) || []).length;
    await runWorkspaceAgentTurn({
      chatId: "a21",
      prompt: "rotate camera mast to [0, 1.57, 0] in arm_cell.3d.tsx",
      workspaces: ws,
    });
    const readTurn = await runWorkspaceAgentTurn({
      chatId: "a21",
      prompt: "how many parts are in arm_cell.3d.tsx?",
      workspaces: ws,
    });
    const srcAfter = ws.readFile("a21", "arm_cell.3d.tsx").content;
    const countAfter = (srcAfter.match(/<(box|cylinder|sphere|torus|cone|gear)\b/gi) || []).length;
    assert.equal(countAfter, countBeforeRot);
    assert.match(srcAfter, /1\.57/);
    assert.match(readTurn.answer, new RegExp(`\\b${countBeforeRot}\\s+parts\\b`, "i"));
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }

  // 5. 2nd-order ODE IVP, 3x3 linear system, complex arithmetic, and exact Binomial(10, 0.3)
  const ode2 = trySymbolicMathAndPuzzles("solve y'' - 5y' + 6y = 0 with y(0) = 2, y'(0) = 5, and find y(1)");
  assert.equal(ode2?.route, "math:ode_ivp_linear_2nd");
  // y(x) = e^(2x) + e^(3x) => y(1) = e^2 + e^3 = 7.389056 + 20.085537 = 27.474593
  assert.match(ode2?.answer ?? "", /27\.474593/);

  const lin3 = trySymbolicMathAndPuzzles("solve 2x + 3y - z = 7, x - y + 2z = 3, 3x + y + z = 10");
  assert.equal(lin3?.route, "math:linear_system_solve");
  assert.match(lin3?.answer ?? "", /x = 3\.4[\s\S]*y = 0[\s\S]*z = -0\.2/);

  const cMulRes = trySymbolicMathAndPuzzles("compute (3 + 4i) * (2 - 5i)");
  assert.equal(cMulRes?.route, "math:complex_arithmetic");
  assert.match(cMulRes?.answer ?? "", /26 - 7i/);

  const binRes = trySymbolicMathAndPuzzles("For X ~ Binomial(10, 0.3), what is P(X >= 4)?");
  assert.equal(binRes?.route, "math:binomial_distribution_exact");
  assert.match(binRes?.answer ?? "", /0\.350389/);
});
