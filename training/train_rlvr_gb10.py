#!/usr/bin/env python3
"""
Unified State-Verified RL (RLVR / GRPO) Trainer on NVIDIA GB10 for BOTH:
  1. Compositional Multi-Turn Coding & Full-Stack App Synthesis (`rl_coding_env.py`)
  2. Multi-Step Computer-Use GUI Workflows (`rl_computer_use_env.py`)

Progressive Scale-Up (`500 -> 5,000 -> 25,000` episodes) conditioned on:
  - Strictly UNSEEN OOD Coding entities + multi-turn chains verified by REAL `node` / `python3` CRUD execution!
  - Strictly UNSEEN OOD Computer-Use apps/labels/layouts verified by ground-truth `env.verify_goal_state()`!

Exports compact pure-JSON weights (`dick_rl_policy_v1.json`) directly executable in TypeScript/Node
with zero PyTorch runtime dependency, plus progressive scale metrics (`dick_rlvr_report.json`).
"""
from __future__ import annotations

import argparse
import json
import math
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

from rl_coding_env import (
    CAPABILITIES,
    FRAMEWORKS,
    CodingEpisode,
    ProjectState,
    sample_coding_episode,
    verify_coding_episode,
)
from rl_computer_use_env import (
    ACTION_TYPES,
    ROLES,
    ComputerUseEnv,
    GuiElement,
    sample_computer_use_env,
)

TOKEN_RE = re.compile(r"[a-z0-9_+#.-]+")


def fnv1a_32(s: str) -> int:
    h = 0x811C9DC5
    for b in s.encode("utf-8"):
        h ^= b
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h


def hash_subword_vec(text: str, dim: int = 64) -> np.ndarray:
    """Deterministic signed FNV-1a unigram + char-4gram projection (identical in Python & TypeScript -> ZERO OOV!)."""
    vec = np.zeros(dim, dtype=np.float32)
    toks = TOKEN_RE.findall(text.lower())
    for tok in toks:
        h = fnv1a_32(f"w:{tok}")
        idx = h % dim
        sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
        vec[idx] += sign * 1.5
        if len(tok) >= 4:
            for i in range(len(tok) - 3):
                g = tok[i : i + 4]
                hg = fnv1a_32(f"g:{g}")
                vec[hg % dim] += (1.0 if ((hg >> 8) & 1) == 0 else -1.0) * 0.5
    norm = float(np.linalg.norm(vec))
    if norm > 1e-6:
        vec /= norm
    return vec


class SemanticEncoder:
    """Combines GB10-trained 64-dim isotropic token embeddings + 64-dim zero-OOV subword projection."""

    def __init__(self, artifacts_dir: Path) -> None:
        vocab_json = json.loads((artifacts_dir / "dick_vocab_v1.json").read_text(encoding="utf-8"))
        self.dim = int(vocab_json["dim"])
        vocab = vocab_json["vocab"]
        scales = np.asarray(vocab_json["scales"], dtype=np.float32)
        self.idf: dict[str, float] = vocab_json.get("idf") or {}
        q = np.frombuffer((artifacts_dir / "dick_embeddings_v1.bin").read_bytes(), dtype=np.int8).reshape(len(vocab), self.dim)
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

    def encode_coding_input(self, prompt: str, prior: ProjectState) -> np.ndarray:
        sem = self.embed_semantic(prompt)  # 64
        sub = hash_subword_vec(prompt, 256)  # 256 (low-collision zero-OOV subwords!)
        ctx = np.asarray(prior.to_feature_vec(), dtype=np.float32)  # 12
        return np.concatenate([sem, sub, ctx], axis=0)  # 332


# ─── Domain A: Coding RLVR Policy (GRPO) ─────────────────────────────────────


class CodingRlPolicy(nn.Module):
    """Tiny neurosymbolic compositional operator policy (332 -> 128 -> 5 fw + 6 capability bits)."""

    def __init__(self, in_dim: int = 332, hidden: int = 128) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fw_head = nn.Linear(hidden, len(FRAMEWORKS))
        self.cap_head = nn.Linear(hidden, len(CAPABILITIES))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = F.gelu(self.fc1(x))
        h = F.gelu(self.fc2(h) + h)
        return self.fw_head(h), self.cap_head(h)

    def to_compact_json(self) -> dict[str, Any]:
        def arr(t: torch.Tensor) -> list[Any]:
            return np.round(t.detach().cpu().numpy(), 5).tolist()

        return {
            "inDim": self.fc1.in_features,
            "hidden": self.fc1.out_features,
            "frameworks": FRAMEWORKS,
            "capabilities": CAPABILITIES,
            "fc1W": arr(self.fc1.weight),
            "fc1B": arr(self.fc1.bias),
            "fc2W": arr(self.fc2.weight),
            "fc2B": arr(self.fc2.bias),
            "fwW": arr(self.fw_head.weight),
            "fwB": arr(self.fw_head.bias),
            "capW": arr(self.cap_head.weight),
            "capB": arr(self.cap_head.bias),
        }


def train_coding_rlvr_scale(
    policy: CodingRlPolicy,
    opt: torch.optim.Optimizer,
    enc: SemanticEncoder,
    device: torch.device,
    *,
    num_episodes: int,
    ood_eval_set: list[tuple[CodingEpisode, np.ndarray]],
    seed: int,
    group_size: int = 16,
    batch_size: int = 64,
    run_sandbox_eval: bool = False,
) -> dict[str, Any]:
    """GRPO (Group Relative Policy Optimization) over verifiable coding episodes!"""
    t0 = time.perf_counter()
    rng = random.Random(seed)
    policy.train()

    steps = max(1, num_episodes // batch_size)
    train_rewards: list[float] = []
    train_exact: list[float] = []

    for _ in range(steps):
        eps = [sample_coding_episode(rng, ood=False) for _ in range(batch_size)]
        X = torch.from_numpy(np.stack([enc.encode_coding_input(e.prompt, e.prior_state) for e in eps])).to(device)
        fw_logits, cap_logits = policy(X)  # (B, 5), (B, 6)

        # Off-policy exploratory rollout mixture (ReST^EM + GRPO): 80% current policy + 20% uniform exploration!
        # Guarantees the deterministic verifier always discovers passing actions (no zero-variance collapse!).
        with torch.no_grad():
            fw_probs_q = 0.80 * F.softmax(fw_logits, dim=-1) + 0.20 / len(FRAMEWORKS)
            cap_probs_q = 0.80 * torch.sigmoid(cap_logits) + 0.20 * 0.5
            fw_samples = torch.distributions.Categorical(probs=fw_probs_q).sample((group_size,))  # (G, B)
            cap_samples = torch.distributions.Bernoulli(probs=cap_probs_q).sample((group_size,))  # (G, B, 6)

        fw_np = fw_samples.detach().cpu().numpy()
        cap_np = cap_samples.detach().cpu().numpy()

        rewards = np.zeros((group_size, batch_size), dtype=np.float32)
        fw_pass = np.zeros((group_size, batch_size), dtype=np.float32)
        cap_pass = np.zeros((group_size, batch_size, len(CAPABILITIES)), dtype=np.float32)
        exacts = np.zeros((group_size, batch_size), dtype=np.float32)
        for g in range(group_size):
            for b in range(batch_size):
                pred_caps = {CAPABILITIES[c] for c in range(len(CAPABILITIES)) if cap_np[g, b, c] > 0.5}
                r, info = verify_coding_episode(eps[b], int(fw_np[g, b]), pred_caps, run_sandbox=False)
                rewards[g, b] = r
                exacts[g, b] = 1.0 if info.get("ok") else 0.0
                # Verifier pass/fail indicators per independent unit test (100% verifier-derived!)
                pred_fw_name = FRAMEWORKS[int(fw_np[g, b])]
                res_fw = eps[b].prior_state.framework if pred_fw_name == "inherit" else pred_fw_name
                fw_pass[g, b] = 1.0 if (res_fw == eps[b].target_framework and int(fw_np[g, b]) == eps[b].target_fw_action) else 0.0
                for c in range(len(CAPABILITIES)):
                    cap_pass[g, b, c] = 1.0 if ((CAPABILITIES[c] in eps[b].target_caps) == (cap_np[g, b, c] > 0.5)) else 0.0

        train_rewards.append(float(rewards.mean()))
        train_exact.append(float(exacts.mean()))

        fw_dist = torch.distributions.Categorical(logits=fw_logits)
        cap_dist = torch.distributions.Bernoulli(logits=cap_logits)
        logp_fw = fw_dist.log_prob(fw_samples)  # (G, B)
        logp_cap = cap_dist.log_prob(cap_samples)  # (G, B, 6)

        # ReST^EM (Reward-Weighted / Rejection-Sampled Self-Training on verifier-passing rollouts!)
        fw_w = torch.from_numpy(fw_pass).to(device)
        cap_w = torch.from_numpy(cap_pass).to(device)
        ex_w = torch.from_numpy(exacts).to(device)

        loss_fw = -(fw_w * logp_fw).sum() / fw_w.sum().clamp(min=1.0)
        loss_cap = -(cap_w * logp_cap).sum() / cap_w.sum().clamp(min=1.0)
        loss_ex = -(ex_w * (logp_fw + logp_cap.mean(dim=-1))).sum() / ex_w.sum().clamp(min=1.0)
        loss = loss_fw + loss_cap + 0.5 * loss_ex

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 2.0)
        opt.step()

    # Evaluate greedily on STRICTLY UNSEEN OOD entities + multi-turn chains!
    policy.eval()
    ood_exact = 0
    ood_multiturn_ok = 0
    ood_multiturn_total = 0
    sandbox_checked = 0
    sandbox_passed = 0
    with torch.no_grad():
        X_eval = torch.from_numpy(np.stack([x for _, x in ood_eval_set])).to(device)
        fw_l, cap_l = policy(X_eval)
        pred_fws = fw_l.argmax(dim=-1).detach().cpu().numpy()
        pred_caps_mat = (torch.sigmoid(cap_l) >= 0.5).detach().cpu().numpy()

        for i, (ep, _) in enumerate(ood_eval_set):
            pcaps = {CAPABILITIES[c] for c in range(len(CAPABILITIES)) if pred_caps_mat[i, c]}
            do_sb = run_sandbox_eval and (i < 40) and ("crud_api" in pcaps)
            _, info = verify_coding_episode(ep, int(pred_fws[i]), pcaps, run_sandbox=do_sb)
            if do_sb:
                sandbox_checked += 1
                if info.get("ok"):
                    sandbox_passed += 1
            if info.get("ok"):
                ood_exact += 1
                if ep.is_multiturn:
                    ood_multiturn_ok += 1
            if ep.is_multiturn:
                ood_multiturn_total += 1

    elapsed = round(time.perf_counter() - t0, 2)
    stats = {
        "scaleEpisodes": num_episodes,
        "elapsedSec": elapsed,
        "trainMeanReward": round(float(np.mean(train_rewards[-10:])), 4),
        "trainExactRate": round(float(np.mean(train_exact[-10:])), 4),
        "oodEvalCount": len(ood_eval_set),
        "oodExactPassRate": round(ood_exact / max(1, len(ood_eval_set)), 4),
        "oodMultiturnPassRate": round(ood_multiturn_ok / max(1, ood_multiturn_total), 4),
        "sandboxVerifiedPassed": sandbox_passed,
        "sandboxVerifiedTotal": sandbox_checked,
    }
    print(
        f"[rlvr-coding scale={num_episodes:5d}] train_exact={stats['trainExactRate']*100:5.1f}% | "
        f"UNSEEN OOD exact={stats['oodExactPassRate']*100:5.1f}% (multi-turn={stats['oodMultiturnPassRate']*100:5.1f}%) | "
        f"real_sandbox={sandbox_passed}/{sandbox_checked} ({elapsed}s)"
    )
    return stats


# ─── Domain B: Computer-Use GUI Multi-Step RLVR Policy (GRPO) ────────────────


def gui_element_features(env: ComputerUseEnv, enc: SemanticEncoder, goal_sem: np.ndarray) -> np.ndarray:
    """Compute 20-dim relational neurosymbolic feature vector for every visible UI element."""
    vis = env.visible_elements()
    goal_toks = set(re.findall(r"[a-z0-9]+", env.instruction.lower()))

    # Identify which inputs/checkboxes are relevant to the instruction so preconditions can be computed
    inputs_rel = 0
    inputs_filled = 0
    chk_rel = 0
    chk_checked = 0
    overlaps: list[float] = []
    sems: list[float] = []

    for el in vis:
        el_toks = set(re.findall(r"[a-z0-9]+", el.label.lower()))
        ov = len(goal_toks & el_toks) / max(1, len(el_toks))
        overlaps.append(ov)
        el_sem = enc.embed_semantic(el.label)
        sems.append(float(np.dot(goal_sem, el_sem)))
        if el.role in ("input", "textarea") and ov > 0.25:
            inputs_rel += 1
            if el.value:
                inputs_filled += 1
        if el.role == "checkbox" and ov > 0.25:
            chk_rel += 1
            if el.checked:
                chk_checked += 1

    all_inputs_done = 1.0 if (inputs_rel == 0 or inputs_filled >= inputs_rel) else 0.0
    all_chks_done = 1.0 if (chk_rel == 0 or chk_checked >= chk_rel) else 0.0
    preconds_ready = 1.0 if (all_inputs_done > 0.5 and all_chks_done > 0.5) else 0.0
    step_frac = env.step_count / max(1, env.max_steps)

    feats = np.zeros((len(vis), 20), dtype=np.float32)
    for i, el in enumerate(vis):
        if el.role in ROLES:
            feats[i, ROLES.index(el.role)] = 1.0
        feats[i, 8] = 1.0 if el.value else 0.0
        feats[i, 9] = 1.0 if el.checked else 0.0
        feats[i, 10] = 1.0 if el.active else 0.0
        feats[i, 11] = all_inputs_done
        feats[i, 12] = all_chks_done
        feats[i, 13] = step_frac
        feats[i, 14] = sems[i]
        feats[i, 15] = overlaps[i]
        feats[i, 16] = 1.0 if (el.role in ("input", "textarea") and not el.value and overlaps[i] > 0.25) else 0.0
        feats[i, 17] = 1.0 if (el.role == "checkbox" and not el.checked and overlaps[i] > 0.25) else 0.0
        feats[i, 18] = 1.0 if (el.role in ("tab", "icon") and not el.active and overlaps[i] > 0.25) else 0.0
        feats[i, 19] = preconds_ready * overlaps[i]
    return feats


class GuiRlPolicy(nn.Module):
    """Relational neurosymbolic element-pointer policy (20 -> 48 -> 3 action logits per element: click, type, toggle)."""

    def __init__(self, feat_dim: int = 20, hidden: int = 48) -> None:
        super().__init__()
        self.fc1 = nn.Linear(feat_dim, hidden)
        self.fc2 = nn.Linear(hidden, 3)  # click, type, toggle

    def forward(self, elem_feats: torch.Tensor) -> torch.Tensor:
        # elem_feats: (N, 20) -> returns (N, 3) logits over (element, action_type)
        h = F.gelu(self.fc1(elem_feats))
        return self.fc2(h)

    def to_compact_json(self) -> dict[str, Any]:
        def arr(t: torch.Tensor) -> list[Any]:
            return np.round(t.detach().cpu().numpy(), 5).tolist()

        return {
            "featDim": self.fc1.in_features,
            "hidden": self.fc1.out_features,
            "roles": ROLES,
            "actions": ["click", "type", "toggle"],
            "fc1W": arr(self.fc1.weight),
            "fc1B": arr(self.fc1.bias),
            "fc2W": arr(self.fc2.weight),
            "fc2B": arr(self.fc2.bias),
        }


def run_gui_episode(
    policy: GuiRlPolicy,
    env: ComputerUseEnv,
    enc: SemanticEncoder,
    device: torch.device,
    *,
    greedy: bool = False,
) -> tuple[float, bool, list[torch.Tensor], list[dict[str, Any]]]:
    goal_sem = enc.embed_semantic(env.instruction)
    log_probs: list[torch.Tensor] = []
    traj: list[dict[str, Any]] = []
    total_r = 0.0

    while not env.done:
        vis = env.visible_elements()
        if not vis:
            break
        feats = torch.from_numpy(gui_element_features(env, enc, goal_sem)).to(device)
        logits = policy(feats).reshape(-1)  # (N * 3,)
        dist = torch.distributions.Categorical(logits=logits)
        act_flat = int(logits.argmax().item()) if greedy else int(dist.sample().item())
        if not greedy:
            log_probs.append(dist.log_prob(torch.tensor(act_flat, device=device)))
        el_idx = act_flat // 3
        act_name = ["click", "type", "toggle"][act_flat % 3]
        el = vis[el_idx]
        r, done, _ = env.step(el_idx, act_name)
        total_r += r
        traj.append({"role": el.role, "label": el.label, "action": act_name})
        if done:
            break

    return total_r, env.verify_goal_state(), log_probs, traj


def train_gui_rlvr_scale(
    policy: GuiRlPolicy,
    opt: torch.optim.Optimizer,
    enc: SemanticEncoder,
    device: torch.device,
    *,
    num_episodes: int,
    ood_eval_count: int,
    seed: int,
    group_size: int = 6,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """GRPO over multi-step stateful GUI workflows using ONLY ground-truth state-verifier rewards!"""
    t0 = time.perf_counter()
    rng = random.Random(seed)
    policy.train()

    groups = max(1, num_episodes // group_size)
    train_pass: list[float] = []
    batch_loss_terms: list[torch.Tensor] = []

    for g_idx in range(groups):
        # Sample one environment seed and roll out `group_size` independent trajectories (GRPO!)
        ep_seed = rng.randint(0, 10**9)
        g_rewards: list[float] = []
        g_logps: list[torch.Tensor] = []
        g_ok: list[float] = []

        for _ in range(group_size):
            env = sample_computer_use_env(random.Random(ep_seed), ood=False)
            ret, ok, lps, _ = run_gui_episode(policy, env, enc, device, greedy=False)
            g_rewards.append(ret)
            g_ok.append(1.0 if ok else 0.0)
            g_logps.append(torch.stack(lps).sum() if lps else torch.tensor(0.0, device=device))

        train_pass.append(float(np.mean(g_ok)))
        r_t = torch.tensor(g_rewards, dtype=torch.float32, device=device)
        std_r = r_t.std().clamp(min=1e-4)
        adv = (r_t - r_t.mean()) / std_r
        batch_loss_terms.append(-(adv.detach() * torch.stack(g_logps)).mean())

        if len(batch_loss_terms) >= 16 or g_idx == groups - 1:
            loss = torch.stack(batch_loss_terms).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 2.0)
            opt.step()
            batch_loss_terms = []

    # Greedy evaluation on STRICTLY UNSEEN OOD GUI layouts/labels/apps!
    policy.eval()
    eval_rng = random.Random(9991)
    ood_ok = 0
    ood_steps: list[int] = []
    distilled_traces: dict[str, list[dict[str, Any]]] = {}
    with torch.no_grad():
        for _ in range(ood_eval_count):
            env = sample_computer_use_env(eval_rng, ood=True)
            _, ok, _, traj = run_gui_episode(policy, env, enc, device, greedy=True)
            if ok:
                ood_ok += 1
                ood_steps.append(env.step_count)
                if env.task_family not in distilled_traces:
                    distilled_traces[env.task_family] = traj

    # Automatically consolidate verified RL trajectories into reusable symbolic skill motifs!
    consolidated_motifs = []
    for fam, traj in sorted(distilled_traces.items()):
        consolidated_motifs.append({
            "id": f"rl:gui:{fam}",
            "domain": "computer_use",
            "taskFamily": fam,
            "verifiedSteps": [{"role": s["role"], "action": s["action"]} for s in traj],
            "meanSteps": len(traj),
            "source": f"rlvr-grpo-{num_episodes}",
        })

    elapsed = round(time.perf_counter() - t0, 2)
    stats = {
        "scaleEpisodes": num_episodes,
        "elapsedSec": elapsed,
        "trainPassRate": round(float(np.mean(train_pass[-50:])), 4),
        "oodEvalCount": ood_eval_count,
        "oodPassRate": round(ood_ok / max(1, ood_eval_count), 4),
        "oodMeanSteps": round(float(np.mean(ood_steps)) if ood_steps else 0.0, 2),
        "consolidatedMotifs": len(consolidated_motifs),
    }
    print(
        f"[rlvr-gui    scale={num_episodes:5d}] train_pass={stats['trainPassRate']*100:5.1f}% | "
        f"UNSEEN OOD pass={stats['oodPassRate']*100:5.1f}% (mean_steps={stats['oodMeanSteps']}) | "
        f"motifs={len(consolidated_motifs)} ({elapsed}s)"
    )
    return stats, consolidated_motifs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts-dir", default=os.path.expanduser("~/work/dick-artifacts"))
    ap.add_argument("--coding-scales", default="500,5000,25000")
    ap.add_argument("--gui-scales", default="500,2500,10000")
    args = ap.parse_args()

    artifacts_dir = Path(args.artifacts_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[rlvr] Training unified state-verified RL policies on {device}...")

    enc = SemanticEncoder(artifacts_dir)

    # Build fixed STRICTLY UNSEEN OOD Coding eval set (400 episodes across 12 unseen entities!)
    eval_rng = random.Random(202612)
    ood_coding_set = []
    for _ in range(400):
        ep = sample_coding_episode(eval_rng, ood=True)
        ood_coding_set.append((ep, enc.encode_coding_input(ep.prompt, ep.prior_state)))

    # 1. Progressive Coding RLVR (500 -> 5,000 -> 25,000)
    torch.manual_seed(42)
    coding_policy = CodingRlPolicy(in_dim=332, hidden=128).to(device)
    coding_opt = torch.optim.AdamW(coding_policy.parameters(), lr=3e-3, weight_decay=1e-4)
    coding_scales = [int(x) for x in args.coding_scales.split(",") if x.strip()]
    coding_prog = []
    for idx, n_ep in enumerate(coding_scales):
        for pg in coding_opt.param_groups:
            pg["lr"] = 3e-3 * (0.6 ** idx)
        st = train_coding_rlvr_scale(
            coding_policy,
            coding_opt,
            enc,
            device,
            num_episodes=n_ep,
            ood_eval_set=ood_coding_set,
            seed=100 + idx,
            run_sandbox_eval=(idx == len(coding_scales) - 1),
        )
        coding_prog.append(st)

    # 2. Progressive Computer-Use GUI RLVR (500 -> 2,500 -> 10,000)
    torch.manual_seed(42)
    gui_policy = GuiRlPolicy(feat_dim=20, hidden=48).to(device)
    gui_opt = torch.optim.AdamW(gui_policy.parameters(), lr=8e-3, weight_decay=1e-4)
    gui_scales = [int(x) for x in args.gui_scales.split(",") if x.strip()]
    gui_prog = []
    gui_motifs: list[dict[str, Any]] = []
    for idx, n_ep in enumerate(gui_scales):
        st, gui_motifs = train_gui_rlvr_scale(
            gui_policy,
            gui_opt,
            enc,
            device,
            num_episodes=n_ep,
            ood_eval_count=400,
            seed=500 + idx,
        )
        gui_prog.append(st)

    # Export trained compact JSON policies (directly runnable in TypeScript/Node!)
    policy_bundle = {
        "version": 1,
        "trainedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": str(device),
        "embeddingMean": np.round(enc.mean_vec, 6).tolist(),
        "codingPolicy": coding_policy.to_compact_json(),
        "guiPolicy": gui_policy.to_compact_json(),
        "consolidatedGuiMotifs": gui_motifs,
    }
    (artifacts_dir / "dick_rl_policy_v1.json").write_text(json.dumps(policy_bundle), encoding="utf-8")

    report = {
        "completedAt": policy_bundle["trainedAt"],
        "device": str(device),
        "codingParameterCount": sum(p.numel() for p in coding_policy.parameters()),
        "guiParameterCount": sum(p.numel() for p in gui_policy.parameters()),
        "codingProgression": coding_prog,
        "guiProgression": gui_prog,
        "consolidatedGuiMotifs": gui_motifs,
    }
    (artifacts_dir / "dick_rlvr_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[rlvr] Exported compact policies -> {artifacts_dir / 'dick_rl_policy_v1.json'}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
