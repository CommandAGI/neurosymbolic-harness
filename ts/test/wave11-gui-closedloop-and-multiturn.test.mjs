import assert from "node:assert/strict";
import test from "node:test";
import {
  ComputaCoClient,
  createVariant,
  decomposeGuiInstruction,
  tryMultiTurnDiscourse,
} from "../dist/index.js";

test("decomposeGuiInstruction decomposes multi-step terminal + file creation and strips 'and press enter'", () => {
  const g1 = decomposeGuiInstruction('open the terminal and create a file hello.txt containing "hello world"');
  assert.equal(g1.length, 2);
  assert.equal(g1[0].kind, "open_app");
  assert.equal(g1[0].canonicalApp, "terminal");
  assert.equal(g1[1].kind, "shell_command");
  assert.match(g1[1].command, /hello world/);
  assert.deepEqual(g1[1].expectedFile, { path: "hello.txt", content: "hello world" });

  const g2 = decomposeGuiInstruction('type "echo hello > hello.txt" and press enter');
  assert.equal(g2.length, 2);
  assert.equal(g2[0].kind, "type_text");
  assert.equal(g2[0].text, "echo hello > hello.txt");
  assert.equal(g2[1].kind, "press_key");
  assert.equal(g2[1].key, "Enter");

  const g3 = decomposeGuiInstruction("open the browser and navigate to example.com");
  assert.equal(g3.length, 2);
  assert.equal(g3[0].kind, "open_app");
  assert.equal(g3[0].canonicalApp, "browser");
  assert.equal(g3[1].kind, "navigate_url");
  assert.equal(g3[1].url, "https://example.com");
});

test("ComputaCoClient.actWithHarness executes closed-loop multi-step actions, guards top-bar clock, and fails closed on missing apps", async () => {
  const recordedActions = [];
  let terminalOpen = false;

  const mockFetch = async (url, init = {}) => {
    const u = String(url);
    if (u.includes("/scene")) {
      const elements = [
        { interaction: "topbar:clock", role: "button", label: "Sep 17 09:00", center: [674, 16], bounds: { x: 630, y: 4, width: 88, height: 24 } },
        { interaction: "shell:launch:files", role: "button", label: "Files", center: [33, 72], bounds: { x: 15, y: 54, width: 36, height: 36 } },
        { interaction: "shell:launch:terminal", role: "button", label: "Terminal", center: [33, 132], bounds: { x: 15, y: 114, width: 36, height: 36 } },
        { interaction: "shell:launch:editor", role: "button", label: "Text Editor", center: [33, 192], bounds: { x: 15, y: 174, width: 36, height: 36 } },
      ];
      if (terminalOpen) {
        elements.push({
          interaction: "window:0:terminal",
          role: "textbox",
          label: "ada@workstation: ~",
          focused: true,
          center: [520, 320],
          bounds: { x: 260, y: 120, width: 520, height: 400 },
        });
      }
      return new Response(JSON.stringify({ elements }), { status: 200 });
    }
    if (u.includes("/step")) {
      const body = JSON.parse(String(init.body || "{}"));
      for (const act of body.actions || []) {
        recordedActions.push(act);
        if (act.family === "pointer.v1" && act.payload?.x === 33 && act.payload?.y === 132) {
          terminalOpen = true;
        }
      }
      return new Response(
        JSON.stringify({ outcomes: (body.actions || []).map((_, idx) => ({ index: idx, success: true, error: null })) }),
        { status: 200 },
      );
    }
    if (u.includes("/render")) {
      return new Response(new Uint8Array([137, 80, 78, 71]), { status: 200 });
    }
    throw new Error(`Unexpected mock URL: ${u}`);
  };

  const client = new ComputaCoClient({ apiKey: "cw_test", fetchImpl: mockFetch });
  const vm = {
    environmentId: "w_test",
    name: "test-vm",
    template: "agent-desktop",
    place: "lightning",
    agentId: "ag_1",
    actorToken: "tok_1",
    width: 1280,
    height: 800,
  };
  const harness = createVariant("large");

  // 1. Multi-step terminal + create file
  const r1 = await client.actWithHarness(vm, harness, 'open the terminal and create a file hello.txt containing "hello world"');
  assert.equal(r1.verified, true);
  assert.equal(r1.steps.length, 2);
  assert.equal(recordedActions[0].family, "pointer.v1");
  assert.deepEqual({ x: recordedActions[0].payload.x, y: recordedActions[0].payload.y }, { x: 33, y: 132 });
  assert.equal(recordedActions[1].family, "keyboard.v1");
  assert.equal(recordedActions[1].op, "type");
  assert.equal(recordedActions[2].family, "keyboard.v1");
  assert.equal(recordedActions[2].op, "key");
  assert.equal(recordedActions[2].payload.key, "Enter");

  // 2. Typing with "and press enter" never clicks top-bar clock (y=16) and never types "and press enter"
  recordedActions.length = 0;
  const r2 = await client.actWithHarness(vm, harness, 'type "cat hello.txt" and press enter');
  assert.equal(r2.verified, true);
  assert.equal(recordedActions.some((a) => a.family === "pointer.v1" && a.payload?.y < 36), false);
  assert.deepEqual(recordedActions, [
    { family: "keyboard.v1", op: "type", payload: { text: "cat hello.txt" } },
    { family: "keyboard.v1", op: "key", payload: { key: "Enter" } },
  ]);

  // 3. Missing browser fails closed honestly
  const r3 = await client.actWithHarness(vm, harness, "open the browser and navigate to https://example.com");
  assert.equal(r3.verified, false);
  assert.match(r3.abstainedReason || "", /browser.*not found/i);
});

test("tryMultiTurnDiscourse handles group_anagrams -> complexity -> char-count tuple refactor -> TS port & copy critique", () => {
  const history = [];
  const t1 = tryMultiTurnDiscourse({ prompt: "write a python function that groups words that are anagrams", history });
  assert.ok(t1?.handled);
  assert.match(t1.answer, /def group_anagrams/);
  history.push({ role: "user", text: "write a python function that groups words that are anagrams" }, { role: "assistant", text: t1.answer });

  const t2 = tryMultiTurnDiscourse({
    prompt: "what is the time complexity of sorting each word vs counting character frequencies?",
    history,
  });
  assert.ok(t2?.handled);
  assert.match(t2.answer, /K \\log K/);
  assert.match(t2.answer, /O\(N \\cdot K\)/);
  history.push({ role: "user", text: "what is the time complexity" }, { role: "assistant", text: t2.answer });

  const t3 = tryMultiTurnDiscourse({ prompt: "rewrite it using the character count tuple approach", history });
  assert.ok(t3?.handled);
  assert.match(t3.answer, /\[0\] \* 26/);
  history.push({ role: "user", text: "rewrite it using the character count tuple approach" }, { role: "assistant", text: t3.answer });

  const t4 = tryMultiTurnDiscourse({ prompt: "port it to typescript", history });
  assert.ok(t4?.handled);
  assert.match(t4.answer, /export function groupAnagrams/);

  const ch = [];
  const c1 = tryMultiTurnDiscourse({
    prompt: 'critique this landing page headline: "Empowering Next-Gen Synergistic AI Workflows at Scale"',
    history: ch,
  });
  assert.ok(c1?.handled);
  assert.match(c1.answer, /buzzword/i);
  ch.push(
    { role: "user", text: 'critique this landing page headline: "Empowering Next-Gen Synergistic AI Workflows at Scale"' },
    { role: "assistant", text: c1.answer },
  );
  const c2 = tryMultiTurnDiscourse({
    prompt: "what if the product is specifically a deterministic replay debugger for linux binaries?",
    history: ch,
  });
  assert.ok(c2?.handled);
  assert.match(c2.answer, /Linux|ELF|replay/i);
});
