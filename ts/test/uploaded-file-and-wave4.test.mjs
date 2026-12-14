import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import {
  analyzeWorkspaceOrUploadedFiles,
  runDesignDialogueTurn,
  trySymbolicMathAndPuzzles,
  tryGenerateCode,
} from "../dist/index.js";
import {
  ChatWorkspaceManager,
  runWorkspaceAgentTurn,
} from "../dist/node.js";

test("uploaded-file-intelligence computes exact CSV aggregates and argmax/argmin while ignoring summary rows", () => {
  const csv = [
    "Region,Units,Revenue_USD",
    "North_America,420,168000",
    "Europe,310,124000",
    "APAC,590,236000",
    "LATAM,180,72000",
    "Total,1500,600000",
  ].join("\n");

  const r1 = analyzeWorkspaceOrUploadedFiles({
    prompt: "analyze this sales csv — which region had the highest revenue and what is total revenue?",
    newlyUploadedFiles: [{ path: "q4_sales.csv", content: csv }],
  });
  assert.ok(r1?.handled);
  assert.equal(r1.route, "file_intel:csv_analytics");
  assert.match(r1.answer, /APAC/);
  assert.match(r1.answer, /236,000/);
  assert.match(r1.answer, /600,000/);

  const r2 = analyzeWorkspaceOrUploadedFiles({
    prompt: "which region had the lowest units in q4_sales.csv?",
    newlyUploadedFiles: [],
    workspaceTextFiles: [{ path: "q4_sales.csv", content: csv }],
  });
  assert.ok(r2?.handled);
  assert.match(r2.answer, /LATAM[\s\S]*180/);
});

test("uploaded-file-intelligence diagnoses Python tracebacks and fails closed on ungrounded markdown QA even when filename matches heading", () => {
  const log = [
    "2026-12-13T19:01:02Z INFO Starting ingestion batch 44",
    "Traceback (most recent call last):",
    '  File "/srv/pipeline/run.py", line 42, in main',
    "    process_shard(batch)",
    '  File "/srv/pipeline/transform.py", line 118, in process_shard',
    "    ratio = total_bytes / record_count",
    "ZeroDivisionError: division by zero",
  ].join("\n");

  const rLog = analyzeWorkspaceOrUploadedFiles({
    prompt: "why did our worker crash in this log?",
    newlyUploadedFiles: [{ path: "worker_crash.log", content: log }],
  });
  assert.ok(rLog?.handled);
  assert.equal(rLog.route, "file_intel:log_stacktrace");
  assert.match(rLog.answer, /ZeroDivisionError/);
  assert.match(rLog.answer, /transform\.py:118/);

  // Deliberately include "Service SLA" in the heading so filename token overlap would have caused a false positive if not stripped
  const spec =
    "# Service SLA Specification\n\nAll edge read endpoints must maintain a p99 latency below 18 ms under 25,000 req/s steady load. Failover recovery budget is 4 seconds.\n";
  const rHit = analyzeWorkspaceOrUploadedFiles({
    prompt: "what is the p99 latency SLA target in this spec?",
    newlyUploadedFiles: [{ path: "service_sla.md", content: spec }],
  });
  assert.equal(rHit?.route, "file_intel:doc_grounded_qa");
  assert.match(rHit.answer, /18 ms/);

  const rAbstain = analyzeWorkspaceOrUploadedFiles({
    prompt: "according to service_sla.md, what is the annual cloud budget?",
    newlyUploadedFiles: [],
    workspaceTextFiles: [{ path: "service_sla.md", content: spec }],
  });
  assert.equal(rAbstain?.route, "file_intel:doc_abstain_ungrounded");
  assert.match(rAbstain.answer, /does not contain a grounded mention of \*\*annual cloud budget\*\*/i);
});

test("mid-chat design pivots propagate clean subject into pronoun slide deck and EDA board turns", async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "dick-wave4-pivot-"));
  try {
    const ws = new ChatWorkspaceManager(tmp);
    const chatId = "test-pivot-pronoun";
    const history = [];

    const t1 = runDesignDialogueTurn({ prompt: "lets design a smart espresso machine", history });
    assert.ok(t1.handled);
    history.push({ role: "user", text: "lets design a smart espresso machine" }, { role: "assistant", text: t1.answer });

    const t2 = runDesignDialogueTurn({
      prompt: "actually scratch that, let's switch to designing a 6-DOF surgical robot arm",
      history,
    });
    assert.ok(t2.handled);
    assert.match(t2.frame.effectiveSubject, /Surgical Robot Arm/i);
    history.push(
      { role: "user", text: "actually scratch that, let's switch to designing a 6-DOF surgical robot arm" },
      { role: "assistant", text: t2.answer }
    );

    const t3 = await runWorkspaceAgentTurn({
      workspaces: ws,
      chatId,
      prompt: "make a pitch deck for it",
      contextSubject: t2.frame.effectiveSubject,
    });
    assert.ok(t3.handled);
    assert.equal(t3.focusedFile, "deck.slides.json");
    assert.doesNotMatch(t3.answer, /\*\*It\*\*/);
    assert.match(t3.answer, /Surgical Robot Arm/i);

    const t4 = await runWorkspaceAgentTurn({
      workspaces: ws,
      chatId,
      prompt: "lay out a circuit schematic for it",
      activeFile: "deck.slides.json",
      contextSubject: t2.frame.effectiveSubject,
    });
    assert.ok(t4.handled);
    assert.equal(t4.focusedFile, "board.eda.json");
    assert.match(t4.answer, /Surgical Robot Arm Rev A/i);
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test("Wave 4 typo-tolerant code synthesis and chained algebra/percentage/unit conversions", () => {
  const code = tryGenerateCode("cna u write a pyhton fn to revrese a linkedlist");
  assert.ok(code?.handled);
  assert.match(code.answer, /def reverse_linked_list/);

  const alg = trySymbolicMathAndPuzzles("if 3x + 7 = 22 and y = 4x - 5 what is y?");
  assert.ok(alg?.handled);
  assert.match(alg.answer, /y = 15\b/);

  const pct = trySymbolicMathAndPuzzles("whats 18% of 450 plus 12% tax");
  assert.ok(pct?.handled);
  assert.match(pct.answer, /90\.72/);

  const temp = trySymbolicMathAndPuzzles("convert 100 celsius to fahrenheit and kelvin");
  assert.ok(temp?.handled);
  assert.match(temp.answer, /212 °F[\s\S]*373\.15 K/);
});
