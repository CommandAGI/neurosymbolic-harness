import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";

import { tryConversationalAndMissionGateway } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { ChatWorkspaceManager } from "../dist/workspace.js";
import { runWorkspaceAgentTurn } from "../dist/agent-loop.js";

test("Wave 77.1: Human Sleep-Deprivation Burnout Empathy & Multi-Turn Focused-Hours Timebox Split", () => {
  const t1 = tryConversationalAndMissionGateway(
    "honestly i've been sleeping 4 hours a night trying to finish both our hardware board rev and our investor memo and my brain feels completely fried",
    { history: [] },
  );
  assert.ok(t1?.handled);
  assert.equal(t1.route, "general:sleep_burnout_empathy_and_triage");
  assert.match(t1.answer, /hardware board rev[\s\S]*investor memo/i);

  const t2 = tryConversationalAndMissionGateway(
    "if i only have 6 focused hours tomorrow before the partner call, how should i split them so i don't blow both?",
    {
      history: [
        {
          role: "user",
          text: "honestly i've been sleeping 4 hours a night trying to finish both our hardware board rev and our investor memo and my brain feels completely fried",
        },
        { role: "assistant", text: t1.answer },
      ],
    },
  );
  assert.ok(t2?.handled);
  assert.equal(t2.route, "general:focused_hours_timebox_split");
  assert.match(t2.answer, /2\.7 hrs[\s\S]*hardware board rev[\s\S]*2\.4 hrs[\s\S]*investor memo/i);
});

test("Wave 77.2: Multi-Clause Code Complexity + Empty-Input Guard Behavior Follow-Up", () => {
  const codeMsg = [
    "```python",
    "def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:",
    "    if not intervals:",
    "        return []",
    "    ordered = sorted(intervals, key=lambda iv: iv[0])",
    "    merged = [ordered[0]]",
    "    for s, e in ordered[1:]:",
    "        if s <= merged[-1][1]:",
    "            merged[-1][1] = max(merged[-1][1], e)",
    "        else:",
    "            merged.append([s, e])",
    "    return merged",
    "```",
  ].join("\n");

  const ans = tryMultiTurnDiscourse({
    prompt: "what is its time and space complexity, and what happens if the input list is empty?",
    history: [
      { role: "user", text: "write merge_intervals" },
      { role: "assistant", text: codeMsg },
    ],
  });
  assert.ok(ans?.handled);
  assert.equal(ans.route, "discourse:code_artifact_complexity");
  assert.match(ans.answer, /O\(N \\log N\)[\s\S]*Empty-input behavior:[\s\S]*`\[\]`/);
});

test("Wave 77.3: Compound Empty + Build 3D CAD Filename Preservation & 8-Part Robotics Test Bench Synthesis", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "dick-w77-"));
  try {
    const ws = new ChatWorkspaceManager(tmpDir);
    const res = await runWorkspaceAgentTurn({
      workspaces: ws,
      chatId: "w77",
      prompt: "create an empty lab-bench.3d.tsx and build a robotics test bench with an aluminum frame and camera mast in it",
    });
    assert.equal(res.handled, true);
    assert.equal(res.focusedFile, "lab-bench.3d.tsx");
    assert.match(res.answer, /8 articulated 3D parts[\s\S]*Aluminum Camera Mast/);
    const saved = ws.readFile("w77", "lab-bench.3d.tsx");
    assert.ok(saved && /Overhead RGB-D Camera/.test(saved.content));
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});
