import test from "node:test";
import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { promisify } from "node:util";
import {
  ProbabilisticLogicTMS,
  buildGroundedFactHypothesis,
  runParallelVerifierEnsemble,
} from "../dist/index.js";

const execFileAsync = promisify(execFile);

const GW_DOCS = [
  {
    key: "george washington",
    name: "George Washington",
    definition:
      "George Washington (February 22, 1732 – December 14, 1799) was the first president of the United States from 1789 to 1797. Before he became president, he was the commander in chief of the Continental Army.",
    source: "wikipedia-simple",
  },
];

async function realPySandbox(language, code, testHarness) {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "dick-test-v6-"));
  try {
    const file = path.join(tmpDir, "cand.py");
    fs.writeFileSync(file, `${code}\n\n${testHarness}\n`, "utf8");
    const { stdout } = await execFileAsync("python3", [file], { timeout: 2000 });
    return { ok: true, syntaxOk: true, testsPassed: 1, testsTotal: 1, stdout };
  } catch (err) {
    return { ok: false, syntaxOk: false, testsPassed: 0, testsTotal: 1, stdout: "", error: String(err?.stderr || err?.message) };
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

test("Parallel Verifiers: kill exact user-chat hallucinations ('1.2% temperature', 'Marie Lake 2013') and pick grounded George Washington death date", async () => {
  const kgHyp = buildGroundedFactHypothesis("when did george washington die", GW_DOCS);
  assert.ok(kgHyp && kgHyp.text.includes("December 14, 1799"));

  const report = await runParallelVerifierEnsemble({
    prompt: "when did george washington die",
    docs: GW_DOCS,
    candidates: [
      {
        source: "hallucination_1",
        text: "The following are george washington, the following are george washing a small cube with 1.2% of the total temperature in the world.",
      },
      {
        source: "hallucination_2",
        text: "The first time that the first time of the world is called Marie Lake. The second time, in 2013, was created by the United States Army.",
      },
      kgHyp,
    ],
  });

  assert.equal(report.accepted, true);
  assert.equal(report.winner?.source, "kg_grounded_biographical_span");
  assert.ok(report.winner?.text.includes("December 14, 1799"));

  const h1 = report.candidates.find((c) => c.source === "hallucination_1");
  const h2 = report.candidates.find((c) => c.source === "hallucination_2");
  assert.equal(h1?.passedCritical, false, "Hallucination 1 must fail critical verifiers");
  assert.equal(h2?.passedCritical, false, "Hallucination 2 must fail critical verifiers");
});

test("Parallel Verifiers: block ALL unverified candidates when none pass (zero hallucination leak)", async () => {
  const report = await runParallelVerifierEnsemble({
    prompt: "no i asked about the death of america's first president",
    docs: GW_DOCS,
    candidates: [
      { source: "bad_0", text: "Marie Lake was created in 2013 by the United States Army soldiers." },
      { source: "bad_1", text: "A small cube has 1.2% of the total temperature." },
    ],
  });
  assert.equal(report.accepted, false);
  assert.equal(report.winner, null);
});

test("Parallel Verifiers: TMS logical contradiction & inline math error detection", async () => {
  const tms = new ProbabilisticLogicTMS();
  tms.assertBelief("penguin", "CapableOf", "fly", { negated: true, probability: 0.99, source: "kg" });

  const logicReport = await runParallelVerifierEnsemble({
    prompt: "tell me about penguins",
    docs: [{ key: "penguin", name: "Penguin", definition: "Penguins are flightless aquatic birds.", source: "kg" }],
    tms,
    candidates: [
      { source: "contradictory", text: "A penguin can fly over the ocean." },
      { source: "faithful", text: "Penguins are flightless aquatic birds and cannot fly." },
    ],
  });
  assert.equal(logicReport.accepted, true);
  assert.equal(logicReport.winner?.source, "faithful");
  assert.equal(logicReport.candidates.find((c) => c.source === "contradictory")?.passedCritical, false);

  const mathReport = await runParallelVerifierEnsemble({
    prompt: "what is 7 * 8?",
    docs: [],
    candidates: [
      { source: "wrong_math", text: "Multiplying gives 7 * 8 = 54." },
      { source: "right_math", text: "Multiplying gives 7 * 8 = 56." },
    ],
  });
  assert.equal(mathReport.accepted, true);
  assert.equal(mathReport.winner?.source, "right_math");
  assert.equal(mathReport.candidates.find((c) => c.source === "wrong_math")?.passedCritical, false);
});

test("Parallel Verifiers: live parallel Python sandbox selects passing implementation over buggy one", async () => {
  const report = await runParallelVerifierEnsemble({
    prompt: "write a python function to check if a number is prime",
    docs: [],
    codeExecutor: realPySandbox,
    candidates: [
      {
        source: "buggy_prime",
        text: "```python\ndef is_prime(n):\n    return n % 2 == 1\n```", // fails is_prime(2) and is_prime(9)!
      },
      {
        source: "syntax_error",
        text: "```python\ndef is_prime(n)\n    return True\n```",
      },
      {
        source: "correct_prime",
        text: "```python\ndef is_prime(n):\n    if n < 2:\n        return False\n    for i in range(2, int(n**0.5) + 1):\n        if n % i == 0:\n            return False\n    return True\n```",
      },
    ],
  });

  assert.equal(report.accepted, true);
  assert.equal(report.winner?.source, "correct_prime");
  assert.equal(report.candidates.find((c) => c.source === "buggy_prime")?.passedCritical, false);
  assert.equal(report.candidates.find((c) => c.source === "syntax_error")?.passedCritical, false);
});
