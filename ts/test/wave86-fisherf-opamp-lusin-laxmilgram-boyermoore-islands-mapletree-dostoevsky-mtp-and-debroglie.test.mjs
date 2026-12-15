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
import { runDesignDialogueTurn } from "../dist/conversational-design.js";
import { ChatWorkspaceManager } from "../dist/workspace.js";
import { runWorkspaceAgentTurn } from "../dist/agent-loop.js";

test("Wave 86.1: Epistemic Fisher-F Mean + Mode QA & Non-Inverting Op-Amp Voltage Gain Conservation (120 Families!)", async () => {
  const eng1 = new EpistemicComprehensionEngine();
  const r1 = await eng1.ingest(
    "An F-distribution has numerator df 6 and denominator df 10. F-distribution mean is 2.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.equal(r1.quarantinedClaims.length, 1);
  assert.match(r1.gaps[0].detail, /1\.25/);

  const fix1 = await eng1.tryResolveClarificationAsync("F-distribution mean is 1.25");
  assert.ok(fix1 && fix1.handled);
  assert.equal(fix1.report.verdict, "UNDERSTOOD");

  const qa1 = eng1.tryAnswerFollowUp("Based on that F-distribution, what is the F-distribution mode?");
  assert.ok(qa1 && qa1.handled);
  assert.equal(qa1.route, "comprehension:admitted_fisher_f_mode_query");
  assert.match(qa1.answer, /0\.5556/);

  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "Op-amp input voltage is 2 V. Feedback resistance is 4 kohm. Ground resistance is 1 kohm. Op-amp output voltage is 14 V.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  assert.equal(r2.quarantinedClaims.length, 1);
  assert.match(r2.gaps[0].detail, /10 V/);

  const fix2 = await eng2.tryResolveClarificationAsync("Op-amp output voltage is 10 V");
  assert.ok(fix2 && fix2.handled);
  assert.equal(fix2.report.verdict, "UNDERSTOOD");
});

test("Wave 86.2: ProofPlanner — Lusin Measurable Continuity, Lax-Milgram Coercivity & Natural Multi-Word DCT Falsification", () => {
  const planner = new SoftHardProofPlanner();
  const p1 = planner.proveMathGoal(
    "prove Lusin's theorem that every Borel measurable function on [a, b] is continuous on a compact subset of arbitrarily small complement measure",
  );
  assert.equal(p1.verdict, "HARD_VERIFIED");
  assert.match(p1.markdownSummary, /Egorov/);

  const f1 = planner.proveMathGoal(
    "prove Lusin's theorem holds with zero exceptional measure so every measurable function is everywhere continuous",
  );
  assert.equal(f1.verdict, "FALSIFIED");

  const p2 = planner.proveMathGoal(
    "prove the Lax-Milgram theorem for bounded coercive bilinear forms on a Hilbert space",
  );
  assert.equal(p2.verdict, "HARD_VERIFIED");
  assert.match(p2.markdownSummary, /Banach/);

  const f2 = planner.proveMathGoal(
    "prove the Lax-Milgram theorem holds without coercivity for degenerate bilinear forms on R^2",
  );
  assert.equal(f2.verdict, "FALSIFIED");

  // Regression guard for natural multi-word falsification phrasing caught during live 12-turn audit!
  const fDct = planner.proveMathGoal(
    "prove Lebesgue Dominated Convergence Theorem holds when dropping the integrable dominating bound",
  );
  assert.equal(fDct.verdict, "FALSIFIED");
});

test("Wave 86.3: Multi-Turn Boyer-Moore -> boyer_moore_count_nonoverlapping & count_islands -> max_island_area in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "write a Boyer-Moore string search function `boyer_moore_search(text, pattern)` in python using both bad-character and good-suffix shift tables",
    history: [],
  });
  assert.ok(t1 && t1.handled && t1.pythonCodeToVerify);
  assert.equal(t1.route, "discourse:code_full_boyer_moore_bad_char_good_suffix");
  execFileSync("python3", ["-I", "-c", t1.pythonCodeToVerify], { timeout: 4000 });

  const t2 = tryMultiTurnDiscourse({
    prompt: "now extend Boyer-Moore with `boyer_moore_count_nonoverlapping(text, pattern)` counting non-overlapping occurrences",
    history: [
      { role: "user", text: "write boyer_moore_search" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2 && t2.handled && t2.pythonCodeToVerify);
  assert.equal(t2.route, "discourse:code_multiturn_boyer_moore_nonoverlapping");
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { timeout: 4000 });

  const t3 = tryMultiTurnDiscourse({
    prompt: "write a python function `count_islands(grid)` for a 2D binary grid",
    history: [],
  });
  assert.ok(t3 && t3.handled && t3.pythonCodeToVerify);
  assert.equal(t3.route, "discourse:code_count_islands_iterative_floodfill");
  execFileSync("python3", ["-I", "-c", t3.pythonCodeToVerify], { timeout: 4000 });

  const t4 = tryMultiTurnDiscourse({
    prompt: "now extend it with `max_island_area(grid)` returning the largest connected component size",
    history: [
      { role: "user", text: "write count_islands" },
      { role: "assistant", text: t3.answer },
    ],
  });
  assert.ok(t4 && t4.handled && t4.pythonCodeToVerify);
  assert.equal(t4.route, "discourse:code_multiturn_max_island_area");
  execFileSync("python3", ["-I", "-c", t4.pythonCodeToVerify], { timeout: 4000 });
});

test("Wave 86.4: AUV Multi-Sentence Kickoff, .3d.tsx 'non-empty' Non-Wipe Guard, Linux maple_tree, Dostoevsky, MTP & de Broglie", async () => {
  // 1. Multi-sentence colloquial design kickoff
  const d1 = runDesignDialogueTurn({
    prompt: "hey! im designing a miniature autonomous underwater vehicle (AUV). help me think through the core subsystems",
    history: [],
  });
  assert.ok(d1 && d1.handled);
  assert.equal(d1.route, "design:project_kickoff");
  assert.match(d1.answer, /Miniature Autonomous Underwater Vehicle/i);

  // 2. Regression guard: asking a theorem proof containing "non-empty" while a .3d.tsx file is focused MUST NOT wipe the 3D scene!
  const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "dick-w86-3d-guard-"));
  try {
    const ws = new ChatWorkspaceManager(tmpRoot);
    const buildRes = await runWorkspaceAgentTurn({
      workspaces: ws,
      chatId: "guard_3d",
      prompt: "build a 3d model of an AUV hull",
      activeFile: null,
      history: [],
    });
    assert.equal(buildRes.handled, true);
    const focused3d = buildRes.focusedFile;
    assert.ok(focused3d && focused3d.endsWith(".3d.tsx"));
    const beforeContent = ws.readFile("guard_3d", focused3d).content;

    const proofTurn = await runWorkspaceAgentTurn({
      workspaces: ws,
      chatId: "guard_3d",
      prompt: "prove Krein-Milman theorem that every non-empty compact convex subset of a locally convex Hausdorff space is the closed convex hull of its extreme points",
      activeFile: focused3d,
      history: [],
    });
    assert.equal(proofTurn.handled, false);
    assert.equal(ws.readFile("guard_3d", focused3d).content, beforeContent);
  } finally {
    fs.rmSync(tmpRoot, { recursive: true, force: true });
  }

  // 3. Systems / DB / ML / Physics
  const sys = tryMultiTurnDiscourse({
    prompt: "how does Linux struct maple_tree replace the VMA red-black tree to enable RCU lockless page-fault lookups without mmap_lock contention?",
    history: [],
  });
  assert.ok(sys && sys.handled);
  assert.equal(sys.route, "discourse:systems_linux_maple_tree_and_per_vma_locks");

  const db = tryMultiTurnDiscourse({
    prompt: "how does Dostoevsky's Lazy Leveling Fluid LSM-tree outperform both pure Tiered and pure Leveled compaction?",
    history: [],
  });
  assert.ok(db && db.handled);
  assert.equal(db.route, "discourse:db_dostoevsky_lazy_leveling_fluid_lsm");

  const ml = tryMultiTurnDiscourse({
    prompt: "how does Multi-Token Prediction (MTP) in DeepSeek-V3 improve pretraining sample efficiency and enable self-speculative decoding?",
    history: [],
  });
  assert.ok(ml && ml.handled);
  assert.equal(ml.route, "discourse:ml_multi_token_prediction_mtp_pretraining_and_spec_decode");

  const dbrog = tryGeneralCognition("what is the de Broglie wavelength of an electron moving at 2e6 m/s?");
  assert.ok(dbrog && dbrog.handled);
  assert.equal(dbrog.route, "general:de_broglie_matter_wave_wavelength");
  assert.match(dbrog.answer, /0\.3637/);
});
