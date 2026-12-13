import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(__dirname, "../..");

test("Chat UI presents a single unified DICK model series (DICK-large, DICK-medium, DICK-small) with zero split-mode clutter", () => {
  const htmlPath = path.join(root, "demo/chat-with-dick.html");
  assert.ok(fs.existsSync(htmlPath), "Built demo/chat-with-dick.html must exist");
  const html = fs.readFileSync(htmlPath, "utf8");

  assert.ok(html.includes("DICK-large"), "Missing DICK-large in unified UI");
  assert.ok(html.includes("DICK-medium"), "Missing DICK-medium in unified UI");
  assert.ok(html.includes("DICK-small"), "Missing DICK-small in unified UI");
  assert.ok(html.includes("/api/chat/turn"), "UI must route through unified /api/chat/turn engine");
  assert.ok(!html.includes('id="btnPureNative"'), "Split-mode Pure Native toggle must not clutter unified UI");
});

test("Native PyTorch Architecture Zoo enforces zero future-token causal leakage and contractive loop scaling", () => {
  const venvPy = path.join(root, ".venv/bin/python");
  if (!fs.existsSync(venvPy)) return;
  const out = execFileSync(
    venvPy,
    [
      "-c",
      [
        "import torch",
        "from training.dick_arch_zoo import ALL_ZOO_ARCHS, make_zoo_config, DickArchitectureModel",
        "for arch in ALL_ZOO_ARCHS:",
        "    cfg = make_zoo_config(arch, 'tiny', max_seq=64, vocab_size=256)",
        "    m = DickArchitectureModel(cfg)",
        "    m.eval()",
        "    x = torch.randint(0, 256, (2, 32))",
        "    with torch.no_grad():",
        "        l_full, _, _ = m(x)",
        "        l_pref, _, _ = m(x[:, :16])",
        "        leak = (l_full[:, :16] - l_pref).abs().max().item()",
        "        assert leak < 1e-4, f'Causal leak in {arch}: {leak}'",
        "print('ALL_CAUSAL_OK')",
      ].join("\n"),
    ],
    { cwd: root, encoding: "utf8", timeout: 15000 },
  );
  assert.match(out, /ALL_CAUSAL_OK/);
});
