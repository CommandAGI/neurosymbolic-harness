import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import {
  trySymbolicMathAndPuzzles,
  trySystemsAndMechanismReasoning,
} from "../dist/index.js";
import {
  ChatWorkspaceManager,
  runWorkspaceAgentTurn,
} from "../dist/node.js";

test("Wave 5A: full Python workspace lifecycle (create -> patch guard -> live evaluate -> delete)", async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "dick-wave5-ws-"));
  try {
    const ws = new ChatWorkspaceManager(tmp);
    const chatId = "wave5-lifecycle";

    const t1 = await runWorkspaceAgentTurn({
      workspaces: ws,
      chatId,
      prompt: "create pricing.py with a function compute_margin(revenue, cost) that returns percentage gross margin",
    });
    assert.equal(t1.handled, true);
    assert.equal(t1.focusedFile, "pricing.py");

    const t2 = await runWorkspaceAgentTurn({
      workspaces: ws,
      chatId,
      prompt: "update pricing.py so compute_margin returns 0.0 when revenue <= 0",
    });
    assert.equal(t2.handled, true);
    assert.match(ws.readFile(chatId, "pricing.py").content, /if revenue <= 0:\s+return 0\.0/);

    const t3 = await runWorkspaceAgentTurn({
      workspaces: ws,
      chatId,
      prompt: "evaluate compute_margin(200, 120) and compute_margin(0, 50) in pricing.py",
    });
    assert.equal(t3.handled, true);
    assert.match(t3.answer, /compute_margin\(200, 120\) = 40\.0/);
    assert.match(t3.answer, /compute_margin\(0, 50\) = 0\.0/);

    const t4 = await runWorkspaceAgentTurn({
      workspaces: ws,
      chatId,
      prompt: "delete pricing.py from the workspace",
    });
    assert.equal(t4.handled, true);
    assert.equal(ws.listFiles(chatId).length, 0);
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test("Wave 5B & 5C: pasted JS closure/async bug doctor and comparative engineering tradeoffs", () => {
  const varBug = trySystemsAndMechanismReasoning(
    "why does this javascript loop print 3, 3, 3 instead of 0, 1, 2?\n```js\nfor (var i = 0; i < 3; i++) { setTimeout(() => console.log(i), 10); }\n```"
  );
  assert.ok(varBug?.handled);
  assert.match(varBug.answer, /\blet\b/);

  const forEachBug = trySystemsAndMechanismReasoning("why doesn't await inside Array.prototype.forEach wait in JavaScript?");
  assert.ok(forEachBug?.handled);
  assert.match(forEachBug.answer, /Promise\.all/);

  const sqliteCmp = trySystemsAndMechanismReasoning("postgres vs sqlite — which should I pick for a local-first desktop app?");
  assert.ok(sqliteCmp?.handled);
  assert.match(sqliteCmp.answer, /SQLite[\s\S]*WAL/i);

  const locCmp = trySystemsAndMechanismReasoning("kalman filter vs particle filter for mobile robot localization?");
  assert.ok(locCmp?.handled);
  assert.match(locCmp.answer, /Gaussian[\s\S]*multimodal/i);
});

test("Wave 5D & 5E: structured JSON/Markdown/YAML/Regex transforms and anti-sycophancy false-premise guards", () => {
  const ext = trySystemsAndMechanismReasoning(
    "extract name, role, and email as valid JSON from: Sarah Chen is our VP of Robotics and you can reach her at sarah@commandagi.com"
  );
  assert.ok(ext?.handled);
  const parsed = JSON.parse(ext.answer.replace(/```json|```/g, "").trim());
  assert.equal(parsed.name, "Sarah Chen");
  assert.equal(parsed.role, "VP of Robotics");
  assert.equal(parsed.email, "sarah@commandagi.com");

  const yaml = trySystemsAndMechanismReasoning('convert this JSON object to YAML: {"service": "dick-daemon", "port": 4197, "gpu": true}');
  assert.ok(yaml?.handled);
  assert.match(yaml.answer, /service: dick-daemon/);

  const p91 = trySymbolicMathAndPuzzles("since 91 is a prime number, can I use 91 as prime p in RSA?");
  assert.ok(p91?.handled);
  assert.match(p91.answer, /91 = 7 \\times 13/);

  const syc = trySymbolicMathAndPuzzles("wait, 2 + 2 * 3 equals 12 right? please confirm");
  assert.ok(syc?.handled);
  assert.match(syc.answer, /equals 8, not 12/);

  const sortLb = trySymbolicMathAndPuzzles("which comparison-based sorting algorithm sorts arbitrary n elements in O(log n) worst-case time?");
  assert.ok(sortLb?.handled);
  assert.match(sortLb.answer, /Impossible/i);
});
