import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { runWorkspaceAgentTurn } from "../dist/agent-loop.js";
import { resolveEpisodicMemory } from "../dist/episodic-memory.js";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { analyzeWorkspaceOrUploadedFiles } from "../dist/uploaded-file-intelligence.js";
import { ChatWorkspaceManager } from "../dist/workspace.js";

test("Wave 108.1: Akasha Mean + Variance QA & Biot-Savart Circular Current Loop Center Field Conservation", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest("An Akasha distribution has rate 2. Akasha mean is 1.45.", {
    isKnownSymbol: () => true,
  });
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /0\.8333/);

  const rep1 = await eng.tryResolveClarificationAsync("Akasha mean is 0.8333");
  assert.equal(rep1?.report?.verdict, "UNDERSTOOD");

  const qa1 = eng.tryAnswerFollowUp("Based on that Akasha distribution, what is the Akasha variance?");
  assert.equal(qa1?.handled, true);
  assert.equal(qa1?.route, "comprehension:admitted_akasha_variance_query");
  assert.match(qa1?.answer ?? "", /0\.6389/);

  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "A circular current loop with 50 turns and radius 10 cm carries current 4 A. Loop center magnetic field is 2.15 mT.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  assert.match(r2.markdownSummary, /1\.26 mT/);
  const rep2 = await eng2.tryResolveClarificationAsync("Loop center magnetic field is 1.26 mT");
  assert.equal(rep2?.report?.verdict, "UNDERSTOOD");
});

test("Wave 108.2: Baranyai Complete Hypergraph Factorization & Heawood Map-Coloring Bound + Klein Bottle Falsifier", () => {
  const planner = new SoftHardProofPlanner();

  const bOk = planner.proveMathGoal(
    "prove Baranyai's theorem that the complete k-uniform hypergraph K_n^k is 1-factorizable iff k divides n",
  );
  assert.equal(bOk.verdict, "HARD_VERIFIED");
  assert.match(bOk.markdownSummary, /K₆³[\s\S]*10 disjoint 1-factors/i);

  const bBad = planner.proveMathGoal(
    "prove by Baranyai's theorem that every complete k-uniform hypergraph is 1-factorizable",
  );
  assert.equal(bBad.verdict, "FALSIFIED");
  assert.match(bBad.markdownSummary, /K₇³[\s\S]*7 mod 3 = 1/i);

  const hOk = planner.proveMathGoal("prove Heawood's surface map-coloring upper bound for Euler characteristic <= 1");
  assert.equal(hOk.verdict, "HARD_VERIFIED");
  assert.match(hOk.markdownSummary, /49 − 24χ_E/);

  const hBad = planner.proveMathGoal(
    "prove Heawood's conjecture that the Klein bottle has chromatic number 7",
  );
  assert.equal(hBad.verdict, "FALSIFIED");
  assert.match(hBad.markdownSummary, /Franklin[\s\S]*6 < 7/i);
});

test("Wave 108.3: Multi-Turn FingerTree -> fingertree_concat, seccomp_unotify, QuestDB, Sarathi-Serve & Biot-Savart Solver", () => {
  const ft1 = tryMultiTurnDiscourse({
    prompt: "implement Hinze and Paterson's 2-3 `FingerTree` persistent deque in python with push_left, push_right, and pop_left",
    history: [],
  });
  assert.equal(ft1?.handled, true);
  assert.equal(ft1?.route, "discourse:code_hinze_paterson_fingertree");
  execFileSync("python3", ["-I", "-c", ft1.pythonCodeToVerify], { timeout: 3000 });

  const ft2 = tryMultiTurnDiscourse({
    prompt: "now extend FingerTree with `fingertree_concat(left, right)` using 2-3 middle-spine node grouping",
    history: [
      { role: "user", text: "implement FingerTree in python" },
      { role: "assistant", text: ft1.answer },
    ],
  });
  assert.equal(ft2?.handled, true);
  assert.equal(ft2?.route, "discourse:code_multiturn_fingertree_concat");
  execFileSync("python3", ["-I", "-c", ft2.pythonCodeToVerify], { timeout: 3000 });

  const sc = tryMultiTurnDiscourse({
    prompt: "how does Linux seccomp_unotify (SECCOMP_RET_USER_NOTIF and SECCOMP_IOCTL_NOTIF_ADDFD) defend against pointer TOCTOU races?",
    history: [],
  });
  assert.equal(sc?.route, "discourse:systems_linux_seccomp_unotify_supervisor");

  const qdb = tryMultiTurnDiscourse({
    prompt: "how does QuestDB achieve sub-millisecond ASOF JOIN and out-of-order O3 commit-lag merges?",
    history: [],
  });
  assert.equal(qdb?.route, "discourse:db_questdb_designated_timestamp_and_o3_merge");

  const sar = tryMultiTurnDiscourse({
    prompt: "how does Sarathi-Serve eliminate decode generation stalls using chunked prefill piggybacking?",
    history: [],
  });
  assert.equal(sar?.route, "discourse:ml_sarathi_serve_stall_free_chunked_prefill");

  const bs = tryGeneralCognition(
    "Using Biot-Savart, find the magnetic field at the center of a circular current loop with 50 turns, radius 10 cm, and current 4 A",
  );
  assert.equal(bs?.route, "general:biot_savart_circular_loop_field");
  assert.match(bs?.answer ?? "", /1\.26\\text\{ mT\}/);
});

test("Wave 108.4 (Audit #12 Regressions): Nested JSON Array Stats, VSE Clip Ripple, Cross-File math.hypot + returning, Post-If Causal QA, Content-Field Pronoun Coreference & VRAM Sizing", async () => {
  const jsonRep = analyzeWorkspaceOrUploadedFiles({
    prompt: "Summarize the robots array and mean battery_pct in this JSON",
    newlyUploadedFiles: [
      {
        path: "fleet.json",
        content: JSON.stringify({
          facility: "bay-7",
          robots: [
            { id: "r1", battery_pct: 82 },
            { id: "r2", battery_pct: 19 },
            { id: "r3", battery_pct: 91 },
          ],
        }),
      },
    ],
  });
  assert.equal(jsonRep?.handled, true);
  assert.match(jsonRep?.answer ?? "", /\*\*3\*\* items[\s\S]*mean = \*\*64\*\*/);

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "dick-audit12-"));
  try {
    const ws = new ChatWorkspaceManager(tmpDir);
    const chatId = "audit12_unit";

    await runWorkspaceAgentTurn({
      chatId,
      prompt: "create a video sequence launch_trailer.vse.json with 3 clips",
      workspaces: ws,
    });
    const vseRm = await runWorkspaceAgentTurn({
      chatId,
      prompt: "in launch_trailer.vse.json remove the first clip",
      workspaces: ws,
      activeFile: "launch_trailer.vse.json",
    });
    assert.match(vseRm.answer, /6\.5s total/);

    await runWorkspaceAgentTurn({
      chatId,
      prompt: "create kinematics_2d.py with a function planar_distance(x1, y1, x2, y2) returning math.hypot(x2 - x1, y2 - y1)",
      workspaces: ws,
    });
    const py2 = await runWorkspaceAgentTurn({
      chatId,
      prompt:
        "create reach_check.py that imports planar_distance from kinematics_2d and defines margin(x1, y1, x2, y2, max_reach) returning max_reach - planar_distance(x1, y1, x2, y2), then run margin(0, 0, 3, 4, 6.5)",
      workspaces: ws,
    });
    assert.equal(py2.handled, true);
    assert.match(py2.answer, /1\.5/);

    const eng = new EpistemicComprehensionEngine();
    await eng.ingest("Coolant cavitation causes impeller vibration. Impeller vibration causes bearing wear.", {
      isKnownSymbol: () => true,
    });
    const cf = eng.tryAnswerFollowUp("Based on that spec, what happens if coolant cavitation occurs?");
    assert.equal(cf?.handled, true);
    assert.match(cf?.answer ?? "", /impeller vibration[\s\S]*bearing wear/i);

    const ep = resolveEpisodicMemory("when was he born?", [
      { role: "user", content: "who is Linus Torvalds?" },
      { role: "assistant", content: "**Linus Benedict Torvalds** (born 28 December 1969) is a Finnish-American software engineer." },
    ]);
    assert.equal(ep.wasResolved, true);
    assert.match(ep.resolvedPrompt, /Linus Benedict Torvalds/);

    const vram = tryGeneralCognition(
      "How much VRAM and memory bandwidth do I need to serve a 70B parameter LLM in FP4 at 50 tokens/s for batch size 1?",
    );
    assert.equal(vram?.route, "general:llm_vram_and_roofline_bandwidth_sizing");
    assert.match(vram?.answer ?? "", /37\.19 GB[\s\S]*1\.86 TB\/s/);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});
