#!/usr/bin/env python3
"""
Local Pure-Native PyTorch Inference & Continual-Learning Lab Daemon (`scripts/dick-native-daemon.py`).

Serves 100% from-scratch native DICK architecture checkpoints (`demo/artifacts/zoo_<arch>_<scale>.pt`)
on Apple Silicon MPS / CUDA / CPU with ZERO external LLMs, ZERO pretrained distillation, and ZERO
handcrafted heuristic routing.

Features:
  - `GET  /health`   : Device, loaded checkpoint count, and available artifacts on disk.
  - `GET  /models`   : Live scan of `demo/artifacts/zoo_*.pt` + `arch_sweep_*.json` ablation metrics.
  - `POST /generate` : Pure forward-pass autoregressive generation with dynamic test-time recurrent
                       loop control (`nLoops`) and live mechanistic telemetry (`effective_depth`,
                       `mod_active_frac`, `alpha_mean`, `beta_mean`, `pkm_gate`, `flopsPerToken`,
                       `stateCacheKB_T512`, `tokPerSec`).
  - `POST /teach`    : Live online continual learning (`localized_pkm_slots` when `ProductKeyMemory`
                       is present vs `dense_weight_finetune`), demonstrating real-time memory write
                       in the chat interface.
"""
import json
import os
import pathlib
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))

from training.dick_arch_zoo import (  # noqa: E402
    ALL_ZOO_ARCHS,
    DickArchitectureModel,
    ProductKeyMemory,
    ZooConfig,
    make_zoo_config,
)

ART_DIR = pathlib.Path(os.environ.get("DICK_ARTIFACTS_DIR", str(ROOT / "demo" / "artifacts")))
HOST = os.environ.get("DICK_NATIVE_HOST", "127.0.0.1")
PORT = int(os.environ.get("DICK_NATIVE_PORT", "4197"))

if torch.cuda.is_available():
    DEVICE = "cuda"
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"

ARCH_LABELS = {
    "dick_synth": ("DICK-Synth", "Empirically Synthesized Native Architecture"),
    "hybrid_deltanet": ("DICK-Hybrid-DeltaNet", "3:1 Chunked Gated Delta-Rule SSM + Global GQA · 75% KV Reduction"),
    "deltanet": ("DICK-DeltaNet", "Pure O(1)-State Widrow-Hoff Delta-Rule Fast-Weight SSM"),
    "ut_loop_flop": ("DICK-UT-Loop (FLOP-Matched)", "Weight-Tied Universal Recurrent Depth · Dynamic Test-Time Loops"),
    "ut_loop_param": ("DICK-UT-Loop (Param-Matched)", "Widened Weight-Tied Recurrent Depth · Dynamic Test-Time Loops"),
    "mod_router": ("DICK-MoD (Causal Dynamic Depth)", "Causal Per-Token 50% Mixture-of-Depths Routing"),
    "pkm_memory": ("DICK-PKM (Continual Memory)", "O(sqrt(M)) 4,096-Slot Product-Key Memory · Localized Plasticity"),
    "transformer": ("Baseline-Transformer", "Matched-Compute Llama-3 Dense Flash GQA + RoPE + SwiGLU Control"),
}

_LOCK = threading.Lock()
_TOKENIZER = None
_LOADED_MODELS: dict[str, dict] = {}
_EFF_CACHE: dict[str, dict] = {}


def get_tokenizer() -> Tokenizer:
    global _TOKENIZER
    if _TOKENIZER is not None:
        return _TOKENIZER
    for name in ("dick_nslm_v3_tokenizer.json", "dick_nslm_v2_tokenizer.json", "dick_nslm_tokenizer.json"):
        p = ART_DIR / name
        if p.exists():
            _TOKENIZER = Tokenizer.from_file(str(p))
            return _TOKENIZER
    raise FileNotFoundError(f"No BPE tokenizer found in {ART_DIR}")


def load_sweep_metrics() -> dict[str, dict]:
    """Index measured ablation & OOD metrics by `<arch>:<scale>` from `arch_sweep_*.json` (ordered by updatedAt)."""
    metrics: dict[str, dict] = {}
    if not ART_DIR.exists():
        return metrics
    entries = []
    for p in ART_DIR.glob("arch_sweep_*.json"):
        if "negative" in p.name:
            continue
        try:
            data = json.loads(p.read_text())
            entries.append((str(data.get("updatedAt") or p.name), data))
        except Exception:
            continue
    for _, data in sorted(entries, key=lambda x: x[0]):
        for r in data.get("results", []):
            key = f"{r.get('arch')}:{r.get('scale')}"
            metrics[key] = {
                "finalPplId": r.get("finalPplId"),
                "finalPplOod": r.get("finalPplOod"),
                "idReasonMean": r.get("reasoning", {}).get("id_mean"),
                "oodExtrapMean": r.get("reasoning", {}).get("ood_mean"),
                "clNewFactAcc": r.get("continualLearning", {}).get("newFactAcc"),
                "forgettingDeltaPpl": r.get("continualLearning", {}).get("forgettingDeltaPpl"),
                "trainTokPerSec": r.get("trainTokPerSec"),
                "fwd256Ms": r.get("fwd256Ms"),
            }
    return metrics


def discover_catalog() -> list[dict]:
    sweep = load_sweep_metrics()
    catalog = []
    for scale in ("medium", "small", "tiny"):
        for arch in (
            "dick_synth",
            "hybrid_deltanet",
            "deltanet",
            "ut_loop_flop",
            "ut_loop_param",
            "mod_router",
            "pkm_memory",
            "transformer",
        ):
            ckpt_path = ART_DIR / f"zoo_{arch}_{scale}.pt"
            exists = ckpt_path.exists()
            cfg = make_zoo_config(arch, scale=scale, max_seq=384)
            # Fast analytical efficiency from lightweight CPU meta-init if not yet loaded
            key = f"zoo:{arch}:{scale}"
            if key in _LOADED_MODELS:
                eff = _LOADED_MODELS[key]["efficiency"]
            elif key in _EFF_CACHE:
                eff = _EFF_CACHE[key]
            else:
                with torch.device("meta"):
                    m_meta = DickArchitectureModel(cfg)
                    eff = m_meta.estimate_efficiency(seq_len=512)
                _EFF_CACHE[key] = eff
            title, desc = ARCH_LABELS.get(arch, (arch, "Native architecture"))
            m_info = sweep.get(f"{arch}:{scale}", {})
            catalog.append({
                "id": key,
                "arch": arch,
                "scale": scale,
                "name": f"{title} ({scale})",
                "shortDesc": desc,
                "available": exists,
                "loaded": key in _LOADED_MODELS,
                "checkpoint": ckpt_path.name,
                "recurrent": cfg.recurrent,
                "defaultLoops": cfg.default_loops,
                "hasPkm": arch in ("pkm_memory", "dick_synth"),
                "efficiency": eff,
                "metrics": m_info,
            })
    return catalog


def get_or_load_model(model_id: str) -> dict:
    # Accept `zoo:<arch>:<scale>` or `<arch>:<scale>`
    parts = model_id.split(":")
    if parts[0] == "zoo":
        parts = parts[1:]
    if len(parts) != 2:
        raise ValueError(f"Invalid native model id '{model_id}' (expected zoo:<arch>:<scale>)")
    arch, scale = parts[0], parts[1]
    if arch not in ALL_ZOO_ARCHS:
        raise ValueError(f"Unknown architecture '{arch}'")
    key = f"zoo:{arch}:{scale}"
    ckpt_path = ART_DIR / f"zoo_{arch}_{scale}.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Checkpoint {ckpt_path.name} is still training on GB10 or not synced yet."
        )
    mtime = ckpt_path.stat().st_mtime
    with _LOCK:
        cached = _LOADED_MODELS.get(key)
        if cached and cached["mtime"] == mtime:
            return cached
        raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        cfg_dict = raw.get("cfg") or {}
        valid_fields = set(ZooConfig.__dataclass_fields__.keys())
        filtered = {k: v for k, v in cfg_dict.items() if k in valid_fields}
        cfg = ZooConfig(**filtered) if filtered else make_zoo_config(arch, scale=scale, max_seq=384)
        model = DickArchitectureModel(cfg)
        model.load_state_dict(raw["state_dict"], strict=True)
        model.to(DEVICE)
        model.eval()
        eff = model.estimate_efficiency(seq_len=512)
        entry = {
            "id": key,
            "arch": arch,
            "scale": scale,
            "cfg": cfg,
            "model": model,
            "efficiency": eff,
            "mtime": mtime,
            "onlineUpdates": 0,
        }
        _LOADED_MODELS[key] = entry
        return entry


def format_chat_prompt(prompt: str, history: list) -> str:
    turns = []
    for h in (history or [])[-6:]:
        role = h.get("role", "")
        txt = (h.get("text") or "").strip()
        if not txt:
            continue
        if role == "user":
            turns.append(f"<|user|>\n{txt}")
        elif role == "assistant":
            turns.append(f"<|assistant|>\n{txt}<|end|>")
    # Ensure current user turn is at the tail once
    if not turns or not turns[-1].startswith("<|user|>\n") or turns[-1] != f"<|user|>\n{prompt.strip()}":
        turns.append(f"<|user|>\n{prompt.strip()}")
    joined = "\n".join(turns[-5:])
    return f"<|bos|>{joined}\n<|assistant|>\n"


class NativeDaemonHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return  # quiet structured daemon

    def _send_json(self, code: int, payload: dict):
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("content-type", "application/json; charset=utf-8")
        self.send_header("content-length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> dict:
        length = int(self.headers.get("content-length", "0") or "0")
        if length <= 0:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def do_GET(self):
        try:
            if self.path.startswith("/health"):
                catalog = discover_catalog()
                avail = [c["id"] for c in catalog if c["available"]]
                return self._send_json(200, {
                    "ok": True,
                    "device": DEVICE,
                    "torchVersion": torch.__version__,
                    "availableCount": len(avail),
                    "loadedCount": len(_LOADED_MODELS),
                    "availableModels": avail,
                })
            if self.path.startswith("/models"):
                return self._send_json(200, {
                    "ok": True,
                    "device": DEVICE,
                    "models": discover_catalog(),
                })
            return self._send_json(404, {"ok": False, "error": "Not found"})
        except Exception as e:
            return self._send_json(500, {"ok": False, "error": str(e)})

    def do_POST(self):
        try:
            body = self._read_json()
            if self.path.startswith("/generate"):
                model_id = str(body.get("model") or "zoo:dick_synth:small")
                prompt = str(body.get("prompt") or "").strip()
                history = body.get("history") if isinstance(body.get("history"), list) else []
                max_new = max(1, min(256, int(body.get("maxNew") or 128)))
                temperature = max(0.0, min(1.5, float(body.get("temperature", 0.30))))
                top_k = max(1, min(100, int(body.get("topK") or 32)))
                n_loops = body.get("nLoops")
                if n_loops is not None:
                    n_loops = max(1, min(12, int(n_loops)))

                entry = get_or_load_model(model_id)
                tok = get_tokenizer()
                end_id = tok.token_to_id("<|end|>") or 4
                formatted = format_chat_prompt(prompt, history)
                in_ids = tok.encode(formatted).ids[-(entry["cfg"].max_seq - 16):]
                x = torch.tensor([in_ids], dtype=torch.long, device=DEVICE)

                t0 = time.perf_counter()
                with _LOCK:
                    out_tensor, tel = entry["model"].generate(
                        x,
                        max_new=max_new,
                        temperature=temperature,
                        top_k=top_k,
                        repetition_penalty=1.14,
                        end_id=end_id,
                        n_loops=n_loops,
                    )
                    if DEVICE == "mps":
                        torch.mps.synchronize()
                    elif DEVICE == "cuda":
                        torch.cuda.synchronize()
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

                new_ids = [int(t) for t in out_tensor[0, len(in_ids):].tolist() if int(t) != end_id]
                text = tok.decode(new_ids)
                for sp in ("<|bos|>", "<|user|>", "<|assistant|>", "<|end|>", "<|ctx|>", "<|pad|>"):
                    text = text.replace(sp, "")
                # Trim if raw model begins hallucinating a subsequent `<|user|>` turn marker
                if "\nUser:" in text:
                    text = text.split("\nUser:")[0]
                text = text.strip()

                eff = entry["model"].estimate_efficiency(seq_len=512, n_loops=n_loops)
                tok_per_sec = round((len(new_ids) / max(1e-3, elapsed_ms / 1000.0)), 1)
                return self._send_json(200, {
                    "ok": True,
                    "pureNative": True,
                    "zeroExternalLlm": True,
                    "zeroHeuristics": True,
                    "model": entry["id"],
                    "arch": entry["arch"],
                    "scale": entry["scale"],
                    "device": DEVICE,
                    "text": text,
                    "tokensGenerated": len(new_ids),
                    "promptTokens": len(in_ids),
                    "latencyMs": elapsed_ms,
                    "tokPerSec": tok_per_sec,
                    "efficiency": eff,
                    "telemetry": tel,
                    "onlineUpdates": entry["onlineUpdates"],
                })

            if self.path.startswith("/teach"):
                model_id = str(body.get("model") or "zoo:pkm_memory:small")
                prompt = str(body.get("prompt") or "").strip()
                target = str(body.get("target") or "").strip()
                steps = max(5, min(60, int(body.get("steps") or 25)))
                if not prompt or not target:
                    return self._send_json(400, {"ok": False, "error": "Both prompt and target are required"})

                entry = get_or_load_model(model_id)
                tok = get_tokenizer()
                end_id = tok.token_to_id("<|end|>") or 4
                model: DickArchitectureModel = entry["model"]

                q_str = f"<|bos|><|user|>\n{prompt}\n<|assistant|>\n"
                q_ids = tok.encode(q_str).ids
                a_ids = tok.encode(target).ids + [end_id]
                seq = (q_ids + a_ids)[-model.cfg.max_seq:]
                mask_len = max(0, len(seq) - len(a_ids))
                tgt = ([-100] * mask_len + a_ids[-(len(seq) - mask_len):])

                x = torch.tensor([seq[:-1]], dtype=torch.long, device=DEVICE)
                y = torch.tensor([tgt[1:]], dtype=torch.long, device=DEVICE)

                t0 = time.perf_counter()
                with _LOCK:
                    has_pkm = any(isinstance(m, ProductKeyMemory) for m in model.modules())
                    for p in model.parameters():
                        p.requires_grad_(False)
                    trainable = []
                    if has_pkm:
                        for m in model.modules():
                            if isinstance(m, ProductKeyMemory):
                                m.values.requires_grad_(True)
                                for gp in m.gate.parameters():
                                    gp.requires_grad_(True)
                                trainable.extend([m.values, *m.gate.parameters()])
                        lr = 2.5e-2
                        mode = "localized_pkm_slots"
                    else:
                        # Update only final norm + last block FFN for baseline models
                        blocks = list(model.readout) if model.cfg.recurrent else list(model.layers[-1:])
                        for blk in blocks:
                            for p in blk.parameters():
                                p.requires_grad_(True)
                                trainable.append(p)
                        lr = 6e-4
                        mode = "last_layer_dense_finetune"

                    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.0)
                    model.train()
                    init_loss = None
                    final_loss = 0.0
                    for _ in range(steps):
                        opt.zero_grad(set_to_none=True)
                        logits, _, _ = model(x)
                        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100)
                        if init_loss is None:
                            init_loss = float(loss.item())
                        loss.backward()
                        opt.step()
                        final_loss = float(loss.item())
                    for p in model.parameters():
                        p.requires_grad_(False)
                    model.eval()
                    entry["onlineUpdates"] += 1

                    # Probe post-teach greedy recall
                    qx = torch.tensor([q_ids[-(model.cfg.max_seq - 16):]], dtype=torch.long, device=DEVICE)
                    out_t, _ = model.generate(qx, max_new=32, temperature=0.0, end_id=end_id)
                    probe_ids = [int(t) for t in out_t[0, qx.size(1):].tolist() if int(t) != end_id]
                    probe_txt = tok.decode(probe_ids).strip()

                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                updated_params = sum(p.numel() for p in trainable)
                return self._send_json(200, {
                    "ok": True,
                    "model": entry["id"],
                    "plasticityMode": mode,
                    "steps": steps,
                    "updatedParams": updated_params,
                    "totalParams": entry["efficiency"]["totalParams"],
                    "initLoss": round(init_loss or 0.0, 4),
                    "finalLoss": round(final_loss, 4),
                    "probeRecall": probe_txt,
                    "latencyMs": elapsed_ms,
                    "onlineUpdates": entry["onlineUpdates"],
                })

            return self._send_json(404, {"ok": False, "error": "Unknown endpoint"})
        except FileNotFoundError as e:
            return self._send_json(404, {"ok": False, "error": str(e)})
        except Exception as e:
            return self._send_json(500, {"ok": False, "error": str(e)})


def main():
    srv = ThreadingHTTPServer((HOST, PORT), NativeDaemonHandler)
    print(f"DICK Pure-Native Architecture Lab Daemon listening on http://{HOST}:{PORT} (device={DEVICE})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
