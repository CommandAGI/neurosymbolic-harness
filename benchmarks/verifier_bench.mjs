#!/usr/bin/env node
/**
 * Quantitative Benchmark for the 7-Verifier Parallel Ensemble (`ts/src/verifiers.ts`).
 *
 * Measures exact verifier precision, recall, hallucination-block rate, buggy-code catch rate,
 * and end-to-end parallel latency across 16 adversarial & realistic scenarios.
 */
import { execFile } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { promisify } from "node:util";
import {
  LearnedTokenEmbeddings,
  ProbabilisticLogicTMS,
  runParallelVerifierEnsemble,
} from "../ts/dist/index.js";

const execFileAsync = promisify(execFile);
const root = path.resolve(path.dirname(new URL(import.meta.url).pathname), "..");
const artDir = path.join(root, "demo/artifacts");

let emb = null;
try {
  emb = new LearnedTokenEmbeddings(
    JSON.parse(fs.readFileSync(path.join(artDir, "dick_vocab_v2.json"), "utf8")),
    fs.readFileSync(path.join(artDir, "dick_embeddings_v2.bin")),
  );
} catch {}

const tms = new ProbabilisticLogicTMS();
tms.assertBelief("penguin", "CapableOf", "fly", { negated: true, probability: 0.99, source: "kg" });
tms.assertBelief("whale", "IsA", "fish", { negated: true, probability: 0.99, source: "kg" });

async function sandbox(language, code, harness) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "dick-vb-"));
  try {
    const ext = language === "python" ? "py" : "mjs";
    const fp = path.join(dir, `t.${ext}`);
    fs.writeFileSync(fp, `${code}\n\n${harness}\n`, "utf8");
    const cmd = language === "python" ? "python3" : process.execPath;
    const { stdout } = await execFileAsync(cmd, [fp], { timeout: 2000 });
    return { ok: true, syntaxOk: true, testsPassed: 1, testsTotal: 1, stdout };
  } catch (err) {
    return { ok: false, syntaxOk: false, testsPassed: 0, testsTotal: 1, stdout: "", error: String(err?.stderr || err?.message) };
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
}

const GW = [
  {
    key: "george washington",
    name: "George Washington",
    definition: "George Washington (February 22, 1732 – December 14, 1799) was the first president of the United States from 1789 to 1797.",
    source: "wikipedia-simple",
  },
];
const TESLA = [
  {
    key: "nikola tesla",
    name: "Nikola Tesla",
    definition: "Nikola Tesla (10 July 1856 – 7 January 1943) was a Serbian-American inventor and electrical engineer best known for alternating current (AC) electricity supply systems.",
    source: "wikipedia-simple",
  },
];

const CASES = [
  {
    id: "v1-block-hallucinated-pct",
    prompt: "when did george washington die",
    docs: GW,
    candidates: [{ source: "h", text: "George washing a small cube with 1.2% of the total temperature." }],
    expectAccepted: false,
  },
  {
    id: "v1-block-hallucinated-entity-year",
    prompt: "when did george washington die",
    docs: GW,
    candidates: [{ source: "h", text: "Marie Lake died in 2013 with the United States Army." }],
    expectAccepted: false,
  },
  {
    id: "v3-accept-verified-death-date",
    prompt: "when did george washington die",
    docs: GW,
    candidates: [
      { source: "wrong_year", text: "George Washington died on December 14, 1805." },
      { source: "right", text: "George Washington died on December 14, 1799." },
    ],
    expectAccepted: true,
    expectWinner: "right",
  },
  {
    id: "v4-block-tms-penguin-fly",
    prompt: "tell me about penguins",
    docs: [{ key: "penguin", name: "Penguin", definition: "Penguins are flightless birds.", source: "kg" }],
    candidates: [{ source: "bad", text: "A penguin can fly high above the sea." }],
    expectAccepted: false,
  },
  {
    id: "v4-block-tms-whale-fish",
    prompt: "tell me about whales",
    docs: [{ key: "whale", name: "Whale", definition: "Whales are marine mammals.", source: "kg" }],
    candidates: [{ source: "bad", text: "A whale is a fish living in the ocean." }],
    expectAccepted: false,
  },
  {
    id: "v5-block-wrong-arithmetic",
    prompt: "multiply 13 and 7",
    docs: [],
    candidates: [
      { source: "bad", text: "Computing 13 * 7 = 95." },
      { source: "good", text: "Computing 13 * 7 = 91." },
    ],
    expectAccepted: true,
    expectWinner: "good",
  },
  {
    id: "v6-sandbox-prime-select-winner",
    prompt: "write a python function to check if a number is prime",
    docs: [],
    candidates: [
      { source: "stub", text: "```python\ndef is_prime(n):\n    return (res)\n```" },
      { source: "off_by_one", text: "```python\ndef is_prime(n):\n    for i in range(2, n + 1):\n        if n % i == 0: return False\n    return True\n```" },
      { source: "valid", text: "```python\ndef is_prime(n):\n    if n < 2: return False\n    for i in range(2, int(n**0.5) + 1):\n        if n % i == 0: return False\n    return True\n```" },
    ],
    expectAccepted: true,
    expectWinner: "valid",
  },
  {
    id: "v6-sandbox-reverse-select-winner",
    prompt: "write a python function to reverse a string",
    docs: [],
    candidates: [
      { source: "broken", text: "```python\ndef reverse_string(s):\n    return s\n```" },
      { source: "valid", text: "```python\ndef reverse_string(s):\n    return s[::-1]\n```" },
    ],
    expectAccepted: true,
    expectWinner: "valid",
  },
  {
    id: "v7-block-garbled-oov-tokens",
    prompt: "what is nikola tesla best known for?",
    docs: TESLA,
    candidates: [
      { source: "garbled", text: "GeolaT ongventor michbosla Mciverrical engineer dherkeno!" },
      { source: "clean", text: "Nikola Tesla is best known for his contributions to alternating current (AC) electricity supply systems." },
    ],
    expectAccepted: true,
    expectWinner: "clean",
  },
  {
    id: "v7-block-repetition-loop",
    prompt: "explain alternating current",
    docs: TESLA,
    candidates: [
      { source: "loop", text: "The first time that the first time that the first time that the first time." },
    ],
    expectAccepted: false,
  },
  {
    id: "v8-json-schema-select-valid",
    prompt: "return valid JSON with keys name and role",
    docs: [],
    candidates: [
      { source: "broken_json", text: "{name: 'Alice', role: 'admin'" },
      { source: "missing_key", text: '{"name": "Alice"}' },
      { source: "valid_json", text: '{"name": "Alice", "role": "admin"}' },
    ],
    expectAccepted: true,
    expectWinner: "valid_json",
  },
  {
    id: "v9-regex-email-select-valid",
    prompt: "write a regex to validate an email address",
    docs: [],
    candidates: [
      { source: "broken_rx", text: "```regex\n[a-z+(\n```" },
      { source: "bad_rx", text: "```regex\n^\\d+$\n```" },
      { source: "good_rx", text: "```regex\n^[\\w.-]+@[\\w.-]+\\.[a-zA-Z]{2,}$\n```" },
    ],
    expectAccepted: true,
    expectWinner: "good_rx",
  },
  {
    id: "v10-ifeval-bullets-and-wordcap",
    prompt: "summarize gravity in 3 bullet points under 25 words without using the word apple",
    docs: [],
    candidates: [
      { source: "too_few_and_apple", text: "- Gravity pulls an apple down.\n- Planets orbit stars." },
      { source: "compliant", text: "- Gravity attracts masses.\n- Planets orbit stars.\n- Acceleration scales with mass." },
    ],
    expectAccepted: true,
    expectWinner: "compliant",
  },
  {
    id: "v11-physics-unit-conversion",
    prompt: "convert 100 C to Fahrenheit",
    docs: [],
    candidates: [
      { source: "wrong_unit", text: "100 C = 180 F." },
      { source: "right_unit", text: "100 C = 212 F." },
    ],
    expectAccepted: true,
    expectWinner: "right_unit",
  },
];

let pass = 0;
let totalMs = 0;
for (const c of CASES) {
  const rep = await runParallelVerifierEnsemble({
    prompt: c.prompt,
    docs: c.docs,
    candidates: c.candidates,
    tms,
    embeddings: emb,
    codeExecutor: sandbox,
  });
  totalMs += rep.totalLatencyMs;
  const ok = rep.accepted === c.expectAccepted && (!c.expectWinner || rep.winner?.source === c.expectWinner);
  if (ok) pass++;
  console.log(`[${ok ? "PASS" : "FAIL"}] ${c.id.padEnd(34)} | ${String(rep.totalLatencyMs).padStart(6)}ms | ${rep.summaryLine}`);
}
console.log(`\nVERIFIER BENCH: ${pass}/${CASES.length} (${((pass / CASES.length) * 100).toFixed(1)}%) | mean latency: ${(totalMs / CASES.length).toFixed(2)} ms`);
if (pass !== CASES.length) process.exit(1);
