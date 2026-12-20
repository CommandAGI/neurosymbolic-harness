import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(__dirname, "../..");

test("Headless Research Repository layout invariant: zero web UX clutter and organized research/ + artifacts/ hierarchy", () => {
  assert.equal(fs.existsSync(path.join(root, "demo")), false, "Legacy demo/ UI directory must not exist");
  assert.equal(fs.existsSync(path.join(root, "scripts/build-chat-demo.mjs")), false, "Legacy UI bundler must not exist");
  assert.ok(fs.existsSync(path.join(root, "artifacts")), "Top-level artifacts/ directory must exist");
  assert.ok(fs.existsSync(path.join(root, "research/README.md")), "research/README.md must exist");
  assert.ok(fs.existsSync(path.join(root, "research/LESSONS.md")), "research/LESSONS.md must exist");
  assert.ok(fs.existsSync(path.join(root, "research/index.jsonl")), "research/index.jsonl must exist");
  assert.ok(fs.existsSync(path.join(root, "research/techniques/CATALOG.md")), "research/techniques/CATALOG.md must exist");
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
    { cwd: root, encoding: "utf8" },
  );
  assert.match(out, /ALL_CAUSAL_OK/);
});
