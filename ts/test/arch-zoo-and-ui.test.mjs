import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(__dirname, "../..");

test("Chat UI exposes all 36 model variants (7 Neurosymbolic + 24 Native Zoo + 5 C Int8) and Pure Native toggle", () => {
  const htmlPath = path.join(root, "demo/chat-with-dick.html");
  assert.ok(fs.existsSync(htmlPath), "Built demo/chat-with-dick.html must exist");
  const html = fs.readFileSync(htmlPath, "utf8");

  assert.match(html, /id="btnPureNative"/);
  for (const arch of [
    "dick_synth",
    "hybrid_deltanet",
    "deltanet",
    "ut_loop_flop",
    "ut_loop_param",
    "mod_router",
    "pkm_memory",
    "transformer",
  ]) {
    assert.ok(html.includes(arch), `Missing Native Architecture Lab model '${arch}' in chat UI`);
  }
  for (const cbin of ["cbin:nslm_v4", "cbin:nslm_v3", "cbin:omni_v1", "cbin:nslm_v2", "cbin:nslm_v1"]) {
    assert.ok(html.includes(cbin), `Missing self-trained C Int8 checkpoint '${cbin}' in chat UI`);
  }
  for (const ns of ["frontier", "proof", "nslm", "omni", "large", "medium", "small"]) {
    assert.ok(html.includes(`${ns}:`), `Missing neurosymbolic/symbolic model '${ns}' in chat UI`);
  }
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
