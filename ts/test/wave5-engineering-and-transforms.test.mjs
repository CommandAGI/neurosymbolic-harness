import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import {
  analyzeWorkspaceOrUploadedFiles,
  resolveEpisodicMemory,
  tryGeneralCognition,
  tryGenerateCode,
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

test("Wave 6: mortgage amortization, syllogistic set proofs, 1D SUVAT kinematics, and cross-file Python workspace imports", async () => {
  const mort = trySymbolicMathAndPuzzles(
    "if a $240,000 mortgage is amortized at 6% annual interest over 30 years, what is the monthly payment?"
  );
  assert.ok(mort?.handled);
  assert.match(mort.answer, /1,438\.92/);

  const syl = trySymbolicMathAndPuzzles("if all A are B, and no B are C, can any A be C? prove it cleanly");
  assert.ok(syl?.handled);
  assert.match(syl.answer, /\*\*No — no A can be C\*\*/);

  const kin = trySymbolicMathAndPuzzles(
    "a car accelerates uniformly from 0 to 27 m/s in 4.5 seconds. what is its acceleration and distance traveled?"
  );
  assert.ok(kin?.handled);
  assert.match(kin.answer, /6 m\/s²[\s\S]*60\.75 m/);

  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "dick-wave6-ximport-"));
  try {
    const ws = new ChatWorkspaceManager(tmp);
    const chatId = "wave6-cross-import";
    const t1 = await runWorkspaceAgentTurn({
      workspaces: ws,
      chatId,
      prompt: "create tax.py with a function apply_tax(subtotal, rate_pct) that returns subtotal * (1 + rate_pct / 100)",
    });
    assert.equal(t1.handled, true);

    const t2 = await runWorkspaceAgentTurn({
      workspaces: ws,
      chatId,
      prompt:
        "create checkout.py that imports apply_tax from tax with a function final_total(items_sum, discount, rate_pct) that returns apply_tax(max(0.0, items_sum - discount), rate_pct)",
    });
    assert.equal(t2.handled, true);

    const t3 = await runWorkspaceAgentTurn({
      workspaces: ws,
      chatId,
      prompt: "evaluate final_total(120, 20, 8.5) in checkout.py",
    });
    assert.equal(t3.handled, true);
    assert.match(t3.answer, /final_total\(120, 20, 8\.5\) = 108\.5/);
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test("Wave 7: combinatorics, 2x2 matrix inverse, vector cosine, schema-aware SQL, and multi-turn parameter teaching/updating", () => {
  assert.match(trySymbolicMathAndPuzzles("how many ways can you choose 3 committee members from 10 people?")?.answer || "", /\b120\b/);
  assert.match(
    trySymbolicMathAndPuzzles("what is the determinant and inverse of [[4, 7], [2, 6]]?")?.answer || "",
    /10[\s\S]*\[\[0\.6, -0\.7\], \[-0\.2, 0\.4\]\]/
  );
  assert.match(
    trySymbolicMathAndPuzzles("compute the dot product and cosine similarity of [3, 4, 0] and [4, 3, 0]")?.answer || "",
    /24[\s\S]*0\.96/
  );

  const sqlAnti = tryGenerateCode(
    "write a SQL query to find all customers from customers(id, name) who have zero orders in orders(id, customer_id, total)"
  );
  assert.ok(sqlAnti?.handled);
  assert.match(sqlAnti.answer, /LEFT JOIN orders c[\s\S]*ON c\.customer_id = p\.id[\s\S]*WHERE c\.id IS NULL/);

  const history = [];
  const u1 = "remember that our robot CAN bus bitrate is 1 Mbps and our control loop frequency is 500 Hz";
  const m1 = resolveEpisodicMemory(u1, history);
  assert.ok(m1.directAnswer);
  history.push({ role: "user", text: u1 }, { role: "assistant", text: m1.directAnswer });

  const u2 = "update our control loop frequency to 1000 Hz";
  const m2 = resolveEpisodicMemory(u2, history);
  assert.ok(m2.directAnswer);
  history.push({ role: "user", text: u2 }, { role: "assistant", text: m2.directAnswer });

  const m3 = resolveEpisodicMemory("what is our control loop frequency now?", history);
  assert.match(m3.directAnswer || "", /1000 Hz/);

  const statusUpd = tryGeneralCognition(
    "write a concise customer status page update for an API latency spike caused by a database failover that is now resolved"
  );
  assert.equal(statusUpd?.route, "general:status_page_update");
  assert.match(statusUpd?.answer || "", /\[Resolved\]/);
});

test("Wave 8: JSON-array tabular analytics, voltage divider, Shannon entropy, F1/softmax, pursuit kinematics & CRT traps", () => {
  const jsonTab = analyzeWorkspaceOrUploadedFiles({
    prompt: "which service has the highest p99_ms in fleet_metrics.json and what is the mean p99_ms?",
    newlyUploadedFiles: [
      {
        path: "fleet_metrics.json",
        content: JSON.stringify([
          { service: "auth-gateway", p99_ms: 14, error_rate: 0.02 },
          { service: "billing-worker", p99_ms: 89, error_rate: 1.4 },
          { service: "vector-search", p99_ms: 32, error_rate: 0.1 },
        ]),
      },
    ],
  });
  assert.equal(jsonTab?.route, "file_intel:json_table_analytics");
  assert.match(jsonTab?.answer || "", /billing-worker[\s\S]*89[\s\S]*45/);

  assert.match(
    trySymbolicMathAndPuzzles(
      "a 12V supply drives a resistive voltage divider with R1 = 3 kOhm on top and R2 = 1 kOhm to ground. what is Vout?"
    )?.answer || "",
    /\b3 V\b/
  );
  assert.match(
    trySymbolicMathAndPuzzles("what is the Shannon entropy in bits of the probability distribution [0.5, 0.25, 0.25]?")?.answer || "",
    /1\.5 bits/
  );
  assert.match(
    trySymbolicMathAndPuzzles("compute precision, recall, and F1 score given TP = 80, FP = 20, FN = 20")?.answer || "",
    /0\.8[\s\S]*0\.8[\s\S]*0\.8/
  );
  assert.match(
    trySymbolicMathAndPuzzles("compute the softmax probabilities for logits [2.0, 1.0, 0.1]")?.answer || "",
    /0\.659, 0\.2424, 0\.0986/
  );
  assert.match(
    trySymbolicMathAndPuzzles("a farmer has 17 sheep and all but 9 run away. how many sheep are left?")?.answer || "",
    /\*\*9 sheep\*\*/
  );
  assert.match(
    trySymbolicMathAndPuzzles("how many months of the year have 28 days?")?.answer || "",
    /\*\*All 12 months\*\*/
  );
});

test("Wave 9: GCD/LCM, BigInt modular pow, base conversions, NPV/CAGR/Pearson r, CIDR /26, DOM XSS & division-by-zero proof fallacy", () => {
  assert.match(trySymbolicMathAndPuzzles("what is the GCD and LCM of 84 and 126?")?.answer || "", /42[\s\S]*252/);
  assert.match(trySymbolicMathAndPuzzles("compute 7^13 mod 19")?.answer || "", /\*\*7\*\*/);
  assert.match(
    trySymbolicMathAndPuzzles("convert 255 from decimal to binary and hexadecimal")?.answer || "",
    /11111111[\s\S]*FF/
  );
  assert.match(
    trySymbolicMathAndPuzzles(
      "compute the net present value (NPV) of an initial -$1000 outlay followed by cash flows of $400, $500, and $600 in years 1, 2, and 3 at a 10% discount rate"
    )?.answer || "",
    /227\.65/
  );
  assert.match(
    trySymbolicMathAndPuzzles("revenue grew from $200,000 to $500,000 over 4 years. what is the CAGR?")?.answer || "",
    /25\.74%/
  );
  assert.match(
    trySystemsAndMechanismReasoning("how many usable host IP addresses are in a /26 IPv4 subnet?")?.answer || "",
    /\*\*62\*\*/
  );
  assert.match(
    trySystemsAndMechanismReasoning("find the security vulnerability and fix this JS snippet: element.innerHTML = userComment;")?.answer || "",
    /XSS[\s\S]*textContent/
  );
  assert.match(
    trySymbolicMathAndPuzzles("give me a positive integer that is divisible by 6 and odd")?.answer || "",
    /Impossible/
  );
});

test("Wave 10: quadratic optimization, definite integrals, geometric series divergence, thank-you follow-up guard & analogy simplification", () => {
  assert.match(
    trySymbolicMathAndPuzzles("find the x value that minimizes f(x) = 3x^2 - 12x + 7 and give the minimum value")?.answer || "",
    /x = 2[\s\S]*-5/
  );
  assert.match(
    trySymbolicMathAndPuzzles("evaluate the definite integral of 3x^2 + 2x from x = 1 to x = 3")?.answer || "",
    /\*\*34\*\*/
  );
  assert.match(
    trySymbolicMathAndPuzzles("does the infinite geometric series 1 + 2 + 4 + 8 + ... converge to -1 in standard real analysis?")?.answer || "",
    /No — the series diverges/
  );
  assert.match(
    trySymbolicMathAndPuzzles("a radioactive sample of 80 grams has a half-life of 5 days. how much remains after 15 days?")?.answer || "",
    /10 grams/
  );

  // "thanks, what are..." must NOT be swallowed by warm_acknowledgment!
  const follow = tryGeneralCognition("thanks, what are the 3 most important things I should stabilize in the next 48 hours?");
  assert.equal(follow?.route, "general:48h_stabilization_triage");

  const eli12 = tryGeneralCognition("wait explain that way simpler like I'm 12 years old using a real-world analogy", {
    history: [
      { role: "user", text: "explain how a hash table handles collisions" },
      { role: "assistant", text: "Separate chaining and open addressing resolve bucket collisions." },
    ],
  });
  assert.equal(eli12?.route, "general:analogy_simplification_hashtable");
  assert.match(eli12?.answer || "", /locker/i);
});
