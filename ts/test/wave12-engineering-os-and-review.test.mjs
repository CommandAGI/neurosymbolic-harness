import assert from "node:assert/strict";
import test from "node:test";
import {
  ComputaCoClient,
  createVariant,
  decomposeGuiInstruction,
  hasHighPriorityMultiTurnContext,
  tryMultiTurnDiscourse,
} from "../dist/index.js";

test("Wave 12: decomposeGuiInstruction handles 'in the terminal, create a folder ...' and ComputaCoClient handles /v1/browser/sessions", async () => {
  const g = decomposeGuiInstruction('in the terminal, create a folder demo and run python3 -c "print(6*7)"');
  assert.equal(g.length, 3);
  assert.equal(g[0].kind, "open_app");
  assert.equal(g[0].canonicalApp, "terminal");
  assert.equal(g[1].kind, "shell_command");
  assert.match(g[1].command, /mkdir -p 'demo'/);
  assert.equal(g[2].kind, "shell_command");
  assert.match(g[2].command, /python3 -c/);

  const browserCalls = [];
  const mockFetch = async (url, init = {}) => {
    const u = String(url);
    browserCalls.push({ method: init.method || "GET", u });
    if (u.endsWith("/v1/browser/sessions") && init.method === "POST") {
      return new Response(JSON.stringify({ id: "bs_123", place: { kind: "lightning" } }), { status: 201 });
    }
    if (u.endsWith("/v1/browser/sessions/bs_123") && (!init.method || init.method === "GET")) {
      return new Response(JSON.stringify({ id: "bs_123", url: "https://example.com/", title: "Example Domain" }), { status: 200 });
    }
    if (u.endsWith("/v1/browser/sessions/bs_123/links")) {
      return new Response(JSON.stringify({ links: [{ href: "https://iana.org/domains/example", text: "Learn more" }] }), { status: 200 });
    }
    if (u.endsWith("/v1/browser/sessions/bs_123/actions")) {
      return new Response(JSON.stringify({ outcomes: [{ index: 0, success: true, error: null }] }), { status: 200 });
    }
    if (u.endsWith("/v1/browser/sessions/bs_123/screenshot")) {
      return new Response(new Uint8Array([137, 80, 78, 71]), { status: 200 });
    }
    if (u.endsWith("/v1/browser/sessions/bs_123") && init.method === "DELETE") {
      return new Response(null, { status: 204 });
    }
    throw new Error(`Unexpected URL: ${u}`);
  };

  const cc = new ComputaCoClient({ apiKey: "cw_test", fetchImpl: mockFetch });
  const bVm = await cc.spinUpVm({ template: "browser" });
  assert.equal(bVm.isBrowserSession, true);
  const res = await cc.actWithHarness(bVm, createVariant("large"), "navigate to https://example.com");
  assert.equal(res.verified, true);
  assert.equal(res.executedActions[0].family, "browser.v1");
  await cc.destroyVm(bVm);
  assert.ok(browserCalls.some((c) => c.method === "DELETE" && c.u.endsWith("/bs_123")));
});

test("Wave 12: tryMultiTurnDiscourse optimizes O(N^2) Python loops, audits SQL CREATE TABLE schemas, and tightens drafts under word caps", () => {
  // 1. Quadratic loop optimization + order preservation follow-up
  const h1 = [];
  const p1 = "this python code is super slow on 50,000 items, how do i speed it up?\n```python\ndef common_items(a, b):\n    out = []\n    for x in a:\n        if x in b and x not in out:\n            out.append(x)\n    return out\n```";
  assert.equal(hasHighPriorityMultiTurnContext(p1, h1), true);
  const r1 = tryMultiTurnDiscourse({ prompt: p1, history: h1 });
  assert.ok(r1?.handled);
  assert.match(r1.answer, /set\(b\)/);
  h1.push({ role: "user", text: p1 }, { role: "assistant", text: r1.answer });

  const r2 = tryMultiTurnDiscourse({ prompt: "wait does using set(a) & set(b) preserve the original order of list a?", history: h1 });
  assert.ok(r2?.handled);
  assert.match(r2.answer, /does NOT preserve/i);
  h1.push({ role: "user", text: "wait" }, { role: "assistant", text: r2.answer });

  const r3 = tryMultiTurnDiscourse({ prompt: "show me the O(N) version that preserves the order of list a without duplicates", history: h1 });
  assert.ok(r3?.handled);
  assert.match(r3.answer, /dict\.fromkeys\(a\)/);

  // 2. SQL CREATE TABLE audit -> why FLOAT breaks money -> corrected DDL
  const h2 = [];
  const s1 = "review this postgres table for storing money transfers: CREATE TABLE transfers (id SERIAL, from_user INT, to_user INT, amount FLOAT, created_at TIMESTAMP);";
  const sr1 = tryMultiTurnDiscourse({ prompt: s1, history: h2 });
  assert.equal(sr1?.route, "discourse:sql_schema_review");
  h2.push({ role: "user", text: s1 }, { role: "assistant", text: sr1.answer });

  const sr2 = tryMultiTurnDiscourse({ prompt: "why is FLOAT bad for money and what exact column types should i use instead?", history: h2 });
  assert.equal(sr2?.route, "discourse:sql_float_for_money");
  h2.push({ role: "user", text: "why float" }, { role: "assistant", text: sr2.answer });

  const sr3 = tryMultiTurnDiscourse({ prompt: "write the corrected CREATE TABLE statement with constraints and an idempotency key", history: h2 });
  assert.equal(sr3?.route, "discourse:sql_corrected_ddl");
  assert.match(sr3.answer, /NUMERIC\(19, 4\)/);
  assert.match(sr3.answer, /idempotency_key TEXT NOT NULL UNIQUE/);

  // 3. Stateful prose word-cap revision
  const h3 = [
    { role: "user", text: "help me write a short cold email to a robotics VP offering our deterministic simulation testing tool" },
    { role: "assistant", text: "Subject: Intro\n\nHi [Name],\n\nI hope your week is going well. I'm reaching out to introduce our tool..." },
  ];
  const pr = tryMultiTurnDiscourse({ prompt: "make it under 60 words and cut any fluffy polite filler at the start", history: h3 });
  assert.equal(pr?.route, "discourse:stateful_prose_wordcap_revision");
  assert.doesNotMatch(pr.answer, /I hope your week is going well/i);
});
