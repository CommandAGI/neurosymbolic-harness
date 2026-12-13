import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import {
  ARTIFACT_KINDS,
  BackgroundSubagentOrchestrator,
  ChatWorkspaceManager,
  createBlankArtifact,
} from "../dist/node.js";

test("createBlankArtifact creates genuinely empty vanilla files for all 11 CommandAGI artifact kinds", () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "dick-artifacts-test-"));
  try {
    const ws = new ChatWorkspaceManager(tmp);
    assert.equal(ARTIFACT_KINDS.length, 11);
    for (const kind of ARTIFACT_KINDS) {
      const meta = createBlankArtifact(ws, "blank-chat", kind);
      assert.ok(meta.path.length > 0);
      const loaded = ws.readFile("blank-chat", meta.path);
      assert.ok(loaded);
      if (kind === "slides") {
        const deck = JSON.parse(loaded.content);
        assert.equal(deck.slides.length, 1);
      } else if (kind === "eda") {
        const eda = JSON.parse(loaded.content);
        assert.equal(eda.components.length, 0);
        assert.equal(eda.nets.length, 0);
      }
    }
    assert.equal(ws.listFiles("blank-chat").length, 11);
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test("BackgroundSubagentOrchestrator runs 4 async specialists in parallel and streams live SSE events", async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "dick-subagents-test-"));
  try {
    const ws = new ChatWorkspaceManager(tmp);
    const orch = new BackgroundSubagentOrchestrator(ws, { stepDelayMs: 5 });
    const events = [];
    orch.onEvent((ev) => events.push(ev));

    const res = orch.spawnMissionTeam("founder-chat", "Start a small robotics hardware business");
    assert.equal(res.agents.length, 4);
    await res.done;

    assert.ok(events.length >= 12);
    const files = ws.listFiles("founder-chat").map((f) => f.path);
    assert.ok(files.includes("business-plan.md"));
    assert.ok(files.includes("financial-model.csv"));
    assert.ok(files.includes("landing.html"));
    assert.ok(files.includes("prototype.3d.tsx"));
    assert.ok(files.includes("pitch-deck.slides.json"));
    assert.equal(orch.activeCount("founder-chat"), 0);
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});
