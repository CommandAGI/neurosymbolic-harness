#!/usr/bin/env python3
"""
RLVR v3 14-Stack x 18-Operator Compositional Coding, ML/DL/GNN/RL, Systems & DevOps Trainer on `gb10-1` GPU.

Trains a compact 354 -> 192 -> (15 frameworks + 18 capabilities) neurosymbolic policy via ReST^EM
across progressive scales (`500 -> 5,000 -> 25,000 -> 80,000` episodes), evaluated on 600 STRICTLY
UNSEEN OOD episodes covering Web+Docker+Tests, ML/DL/GNN/RL, and Systems (Go/Rust/SQL/Bash/React/Pandas).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rl_coding_v3_env import (
    CAPABILITIES_V3,
    FRAMEWORKS_V3,
    CodingEpisodeV3,
    ProjectStateV3,
    sample_coding_v3_episode,
)

TOKEN_RE = re.compile(r"[a-z0-9_+#.-]+")


def fnv1a_32(s: str) -> int:
    h = 0x811C9DC5
    for b in s.encode("utf-8"):
        h ^= b
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h


def hash_subword_vec(text: str, dim: int = 256) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    for tok in TOKEN_RE.findall(text.lower()):
        h = fnv1a_32(f"w:{tok}")
        vec[h % dim] += (1.0 if ((h >> 8) & 1) == 0 else -1.0) * 1.5
        if len(tok) >= 4:
            for i in range(len(tok) - 3):
                hg = fnv1a_32(f"g:{tok[i:i+4]}")
                vec[hg % dim] += (1.0 if ((hg >> 8) & 1) == 0 else -1.0) * 0.5
    n = float(np.linalg.norm(vec))
    return vec / n if n > 1e-6 else vec


class SemanticEncoderV3:
    def __init__(self, artifacts_dir: Path) -> None:
        v2_vocab = artifacts_dir / "dick_vocab_v2.json"
        v2_bin = artifacts_dir / "dick_embeddings_v2.bin"
        vocab_path = v2_vocab if v2_vocab.exists() else (artifacts_dir / "dick_vocab_v1.json")
        bin_path = v2_bin if v2_bin.exists() else (artifacts_dir / "dick_embeddings_v1.bin")
        vocab_json = json.loads(vocab_path.read_text(encoding="utf-8"))
        self.dim = int(vocab_json["dim"])
        vocab = vocab_json["vocab"]
        scales = np.asarray(vocab_json["scales"], dtype=np.float32)
        self.idf: dict[str, float] = vocab_json.get("idf") or {}
        q = np.frombuffer(bin_path.read_bytes(), dtype=np.int8).reshape(len(vocab), self.dim)
        mat = (q.astype(np.float32) / 127.0) * scales[:, None]
        self.mean_vec = mat[1:].mean(axis=0)
        centered = mat - self.mean_vec[None, :]
        centered[0] = 0.0
        norms = np.linalg.norm(centered, axis=1, keepdims=True)
        norms = np.where(norms < 1e-6, 1.0, norms)
        self.mat_centered = (centered / norms).astype(np.float32)
        self.tok_to_id = {w: i for i, w in enumerate(vocab)}

    def embed_semantic(self, text: str) -> np.ndarray:
        acc = np.zeros(self.dim, dtype=np.float32)
        matched = 0
        for tok in re.findall(r"[a-z0-9_+#]+", text.lower())[:24]:
            tid = self.tok_to_id.get(tok)
            if tid and tid > 0:
                acc += self.mat_centered[tid] * float(self.idf.get(tok, 1.0))
                matched += 1
        if matched == 0:
            return acc
        n = float(np.linalg.norm(acc))
        return acc / n if n > 1e-6 else acc

    def encode(self, prompt: str, prior: ProjectStateV3) -> np.ndarray:
        sem = self.embed_semantic(prompt)  # 64
        sub = hash_subword_vec(prompt, 256)  # 256
        ctx = np.asarray(prior.to_feature_vec(), dtype=np.float32)  # 34
        return np.concatenate([sem, sub, ctx], axis=0)  # 354


class CodingRlPolicyV3(nn.Module):
    def __init__(self, in_dim: int = 354, hidden: int = 192) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fw_head = nn.Linear(hidden, len(FRAMEWORKS_V3))
        self.cap_head = nn.Linear(hidden, len(CAPABILITIES_V3))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = F.gelu(self.fc1(x))
        h = F.gelu(self.fc2(h) + h)
        return self.fw_head(h), self.cap_head(h)

    def to_compact_json(self) -> dict[str, Any]:
        def arr(t: torch.Tensor) -> list[Any]:
            return np.round(t.detach().cpu().numpy(), 5).tolist()

        return {
            "version": 3,
            "inDim": self.fc1.in_features,
            "hidden": self.fc1.out_features,
            "frameworks": FRAMEWORKS_V3,
            "capabilities": CAPABILITIES_V3,
            "fc1W": arr(self.fc1.weight),
            "fc1B": arr(self.fc1.bias),
            "fc2W": arr(self.fc2.weight),
            "fc2B": arr(self.fc2.bias),
            "fwW": arr(self.fw_head.weight),
            "fwB": arr(self.fw_head.bias),
            "capW": arr(self.cap_head.weight),
            "capB": arr(self.cap_head.bias),
        }


def run_scale(
    policy: CodingRlPolicyV3,
    opt: torch.optim.Optimizer,
    enc: SemanticEncoderV3,
    device: torch.device,
    *,
    num_episodes: int,
    ood_eval: list[tuple[CodingEpisodeV3, np.ndarray]],
    seed: int,
    group_size: int = 12,
    batch_size: int = 64,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    rng = random.Random(seed)
    policy.train()

    steps = max(1, num_episodes // batch_size)
    n_fw = len(FRAMEWORKS_V3)
    n_cap = len(CAPABILITIES_V3)

    for _ in range(steps):
        eps = [sample_coding_v3_episode(rng, ood=False) for _ in range(batch_size)]
        X = torch.from_numpy(np.stack([enc.encode(e.prompt, e.prior_state) for e in eps])).to(device)
        fw_logits, cap_logits = policy(X)

        with torch.no_grad():
            fw_q = 0.80 * F.softmax(fw_logits, dim=-1) + 0.20 / n_fw
            cap_q = 0.80 * torch.sigmoid(cap_logits) + 0.20 * 0.5
            fw_samples = torch.distributions.Categorical(probs=fw_q).sample((group_size,))
            cap_samples = torch.distributions.Bernoulli(probs=cap_q).sample((group_size,))

        fw_np = fw_samples.detach().cpu().numpy()
        cap_np = cap_samples.detach().cpu().numpy()

        fw_pass = np.zeros((group_size, batch_size), dtype=np.float32)
        cap_pass = np.zeros((group_size, batch_size, n_cap), dtype=np.float32)
        exacts = np.zeros((group_size, batch_size), dtype=np.float32)

        for g in range(group_size):
            for b in range(batch_size):
                ep = eps[b]
                pfw = int(fw_np[g, b])
                pred_fw_name = FRAMEWORKS_V3[pfw]
                res_fw = ep.prior_state.framework if pred_fw_name == "inherit" else pred_fw_name
                fw_ok = (res_fw == ep.target_framework and pfw == ep.target_fw_action)
                fw_pass[g, b] = 1.0 if fw_ok else 0.0
                all_c = True
                for c in range(n_cap):
                    ok_c = (CAPABILITIES_V3[c] in ep.target_caps) == (cap_np[g, b, c] > 0.5)
                    cap_pass[g, b, c] = 1.0 if ok_c else 0.0
                    if not ok_c:
                        all_c = False
                exacts[g, b] = 1.0 if (fw_ok and all_c) else 0.0

        fw_dist = torch.distributions.Categorical(logits=fw_logits)
        cap_dist = torch.distributions.Bernoulli(logits=cap_logits)
        logp_fw = fw_dist.log_prob(fw_samples)
        logp_cap = cap_dist.log_prob(cap_samples)

        fw_w = torch.from_numpy(fw_pass).to(device)
        cap_w = torch.from_numpy(cap_pass).to(device)
        ex_w = torch.from_numpy(exacts).to(device)

        loss = (
            -(fw_w * logp_fw).sum() / fw_w.sum().clamp(min=1.0)
            - (cap_w * logp_cap).sum() / cap_w.sum().clamp(min=1.0)
            - 0.5 * (ex_w * (logp_fw + logp_cap.mean(dim=-1))).sum() / ex_w.sum().clamp(min=1.0)
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 2.0)
        opt.step()

    # Evaluate on 600 strictly UNSEEN OOD episodes!
    policy.eval()
    by_dom = {"web": [0, 0], "ml": [0, 0], "systems": [0, 0]}
    mt_ok, mt_tot = 0, 0
    with torch.no_grad():
        X_ev = torch.from_numpy(np.stack([x for _, x in ood_eval])).to(device)
        fw_l, cap_l = policy(X_ev)
        pred_fws = fw_l.argmax(dim=-1).detach().cpu().numpy()
        pred_caps_m = (torch.sigmoid(cap_l) >= 0.5).detach().cpu().numpy()

        for i, (ep, _) in enumerate(ood_eval):
            pfw = int(pred_fws[i])
            res_fw = ep.prior_state.framework if FRAMEWORKS_V3[pfw] == "inherit" else FRAMEWORKS_V3[pfw]
            pcaps = {CAPABILITIES_V3[c] for c in range(n_cap) if pred_caps_m[i, c]}
            ok = (res_fw == ep.target_framework) and (pcaps == ep.target_caps)
            by_dom[ep.domain][1] += 1
            if ok:
                by_dom[ep.domain][0] += 1
            if ep.is_multiturn:
                mt_tot += 1
                if ok:
                    mt_ok += 1

    tot_ok = sum(v[0] for v in by_dom.values())
    tot_n = sum(v[1] for v in by_dom.values())
    elapsed = round(time.perf_counter() - t0, 2)
    stats = {
        "scaleEpisodes": num_episodes,
        "elapsedSec": elapsed,
        "oodExactPassRate": round(tot_ok / max(1, tot_n), 4),
        "oodWebPassRate": round(by_dom["web"][0] / max(1, by_dom["web"][1]), 4),
        "oodMlPassRate": round(by_dom["ml"][0] / max(1, by_dom["ml"][1]), 4),
        "oodSystemsPassRate": round(by_dom["systems"][0] / max(1, by_dom["systems"][1]), 4),
        "oodMultiturnPassRate": round(mt_ok / max(1, mt_tot), 4),
    }
    print(
        f"[rlvr-coding-v3 scale={num_episodes:5d}] UNSEEN OOD={stats['oodExactPassRate']*100:5.1f}% "
        f"(web={stats['oodWebPassRate']*100:5.1f}%, ml={stats['oodMlPassRate']*100:5.1f}%, "
        f"systems={stats['oodSystemsPassRate']*100:5.1f}%, multi-turn={stats['oodMultiturnPassRate']*100:5.1f}%) ({elapsed}s)"
    )
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts-dir", default=os.path.expanduser("~/work/dick-artifacts"))
    ap.add_argument("--scales", default="500,5000,25000,80000")
    args = ap.parse_args()

    artifacts_dir = Path(args.artifacts_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    enc = SemanticEncoderV3(artifacts_dir)

    rng_ev = random.Random(20261299)
    ood_eval = []
    for _ in range(600):
        ep = sample_coding_v3_episode(rng_ev, ood=True)
        ood_eval.append((ep, enc.encode(ep.prompt, ep.prior_state)))

    torch.manual_seed(42)
    policy = CodingRlPolicyV3(in_dim=354, hidden=192).to(device)
    opt = torch.optim.AdamW(policy.parameters(), lr=3e-3, weight_decay=1e-4)

    scales = [int(x) for x in args.scales.split(",") if x.strip()]
    prog = []
    for idx, n_ep in enumerate(scales):
        for pg in opt.param_groups:
            pg["lr"] = 3e-3 * (0.7 ** idx)
        prog.append(run_scale(policy, opt, enc, device, num_episodes=n_ep, ood_eval=ood_eval, seed=300 + idx))

    out = {
        "version": 3,
        "trainedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": str(device),
        "parameterCount": sum(p.numel() for p in policy.parameters()),
        "embeddingMean": np.round(enc.mean_vec, 6).tolist(),
        "codingPolicy": policy.to_compact_json(),
        "progression": prog,
    }
    (artifacts_dir / "dick_rl_coding_v3.json").write_text(json.dumps(out), encoding="utf-8")
    (artifacts_dir / "dick_rl_coding_v3_report.json").write_text(
        json.dumps({k: v for k, v in out.items() if k not in ("codingPolicy", "embeddingMean")}, indent=2),
        encoding="utf-8",
    )
    print(f"[rlvr-coding-v3] Saved -> {artifacts_dir / 'dick_rl_coding_v3.json'} ({out['parameterCount']:,} params)")


if __name__ == "__main__":
    main()
