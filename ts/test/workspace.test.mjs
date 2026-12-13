import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import {
  ChatWorkspaceManager,
  parse3dTsx,
  parseChecklist,
  parseVseDocument,
  runWorkspaceAgentTurn,
} from "../dist/node.js";

test("ChatWorkspaceManager isolates per-chat dirs, creates genuinely EMPTY files, and blocks traversal", () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "dick-ws-test-"));
  try {
    const ws = new ChatWorkspaceManager(tmp);
    const f3d = ws.createBlank("chatA", "3d");
    const fvse = ws.createBlank("chatA", "vse");
    const fw = ws.createBlank("chatA", "world");
    const fchk = ws.createBlank("chatA", "checklist");
    const fnote = ws.createBlank("chatA", "note");

    // Verify 100% blank — zero canned templates!
    assert.equal(parse3dTsx(ws.readFile("chatA", f3d.path).content).parts.length, 0);
    assert.equal(parseVseDocument(ws.readFile("chatA", fvse.path).content).clips.length, 0);
    assert.equal(JSON.parse(ws.readFile("chatA", fw.path).content).entities.length, 0);
    assert.equal(parseChecklist(ws.readFile("chatA", fchk.path).content).length, 0);
    assert.equal(ws.readFile("chatA", fnote.path).content.trim(), "# Notes");

    // Chat B is completely isolated from Chat A
    assert.equal(ws.listFiles("chatB").length, 0);
    assert.equal(ws.listFiles("chatA").length, 5);

    // Path traversal is strictly rejected
    assert.throws(() => ws.resolveSafePath("chatA", "../../etc/passwd"), /escapes workspace/);
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test("WorkspaceAgentLoop builds inside empty .3d.tsx, .vse.json, checklist.md, and runs real Python in chat cwd", async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "dick-agent-ws-"));
  try {
    const ws = new ChatWorkspaceManager(tmp);
    const chatId = "session-42";

    // 1. User creates an empty 3D scene and prompts DICK to build + document in notes.md
    const blank3d = ws.createBlank(chatId, "3d");
    const r1 = await runWorkspaceAgentTurn({
      workspaces: ws,
      chatId,
      activeFile: blank3d.path,
      prompt: "Add a pedestal with a cyan sphere and halo ring, and document the parts in notes.md",
    });
    assert.equal(r1.handled, true);
    assert.ok(r1.touchedFiles.includes(blank3d.path));
    assert.ok(r1.touchedFiles.includes("notes.md"));
    const parsed3d = parse3dTsx(ws.readFile(chatId, blank3d.path).content);
    assert.equal(parsed3d.parts.length, 3);
    assert.ok(ws.readFile(chatId, "notes.md").content.includes("Pedestal"));

    // 2. User creates an empty VSE timeline and prompts DICK to compose a launch sequence
    const blankVse = ws.createBlank(chatId, "vse");
    const r2 = await runWorkspaceAgentTurn({
      workspaces: ws,
      chatId,
      activeFile: blankVse.path,
      prompt: "Build a launch video sequence in this timeline",
    });
    assert.equal(r2.handled, true);
    const vse = parseVseDocument(ws.readFile(chatId, blankVse.path).content);
    assert.ok(vse.clips.length >= 4);

    // 3. Checklist creation + toggle on real markdown file
    const r3 = await runWorkspaceAgentTurn({
      workspaces: ws,
      chatId,
      prompt: "Add verify CAD clearances, export WebM, run benchmarks to checklist",
    });
    assert.equal(r3.handled, true);
    assert.equal(parseChecklist(ws.readFile(chatId, "checklist.md").content).length, 3);

    const r4 = await runWorkspaceAgentTurn({
      workspaces: ws,
      chatId,
      activeFile: "checklist.md",
      prompt: "check off item 1",
    });
    assert.equal(r4.handled, true);
    assert.equal(parseChecklist(ws.readFile(chatId, "checklist.md").content)[0].checked, true);

    // 4. Write & execute a real Python prime sieve in the chat's working directory
    const r5 = await runWorkspaceAgentTurn({
      workspaces: ws,
      chatId,
      prompt: "Write a prime sieve script in sieve.py",
    });
    assert.equal(r5.handled, true);
    assert.ok(r5.answer.includes("Found 25 primes <= 100"));
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});
