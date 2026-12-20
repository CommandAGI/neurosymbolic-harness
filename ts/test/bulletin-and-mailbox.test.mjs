import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(__dirname, "../..");
const pyBin = fs.existsSync(path.join(root, ".venv/bin/python"))
  ? path.join(root, ".venv/bin/python")
  : "python3";

test("Repo Bulletin & Agent Mailbox pass integrity checks and round-trip thread replies cleanly", () => {
  const mailCheck = execFileSync(pyBin, [path.join(root, "scripts/agent_mail.py"), "check"], {
    cwd: root,
    encoding: "utf8",
  });
  assert.match(mailCheck, /messages valid/);

  const bullCheck = execFileSync(pyBin, [path.join(root, "scripts/bulletin.py"), "check"], {
    cwd: root,
    encoding: "utf8",
  });
  assert.match(bullCheck, /bulletin posts valid; BULLETIN\.md present/);
  assert.ok(fs.existsSync(path.join(root, "BULLETIN.md")));
  assert.ok(fs.existsSync(path.join(root, "CLAUDE.md")));
  assert.ok(fs.existsSync(path.join(root, "AGENTS.md")));

  // Test isolated temporary mailbox reply-clearing & thread semantics without mutating repo mailbox
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "dick-mail-test-"));
  try {
    fs.copyFileSync(path.join(root, "mailbox/schema.json"), path.join(tmpDir, "schema.json"));
    const runTmpMail = (args, input = undefined) =>
      execFileSync(
        pyBin,
        [
          "-c",
          `import sys; from pathlib import Path; sys.path.insert(0, ${JSON.stringify(path.join(root, "scripts"))}); import agent_mail; agent_mail.main(sys.argv[1:], root=Path(${JSON.stringify(tmpDir)}))`,
          ...args,
        ],
        { cwd: root, encoding: "utf8", input },
      );

    runTmpMail(
      ["new", "--id", "t-01", "--from", "agy", "--to", "claude", "--kind", "task", "--subject", "UI test"],
      "Please overhaul UI.\n",
    );
    assert.match(runTmpMail(["inbox", "claude"]), /\(t-01\)/);

    runTmpMail(["reply", "t-01", "--id", "t-02", "--from", "claude", "--kind", "handoff"], "Shipped UI.\n");
    assert.equal(runTmpMail(["inbox", "claude"]).trim(), "");
    assert.match(runTmpMail(["inbox", "agy"]), /\(t-02\)/);
    assert.match(runTmpMail(["thread", "t-01"]), /Shipped UI\./);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});
