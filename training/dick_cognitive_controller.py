#!/usr/bin/env python3
"""
Learned Compositional Cognitive Controller (`training/dick_cognitive_controller.py`).

Generalizes `DickCircuitEnergyNet` beyond a fixed 10-circuit taxonomy into a 100% from-scratch
Dual-Tower + State-to-Signature Cross-Attention neural controller (`DickCognitiveControllerNet`)
operating over dynamically registered typed operator, ontological claim, and abstraction-bridge
signature cards — including operators and packs registered at test time after freezing weights!

Separates semantic compatibility (`energy_compat`) from epistemic readiness (`uncertainty`,
`verif_req`) and supports multi-step compositional chaining (`transition_energy`).
"""
from __future__ import annotations

import json
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

VERIF_REQUIREMENT_CLASSES = [
    "formal_proof",
    "numerical_reference",
    "sandbox_test",
    "source_attribution",
    "abstain",
]


def format_state_text(state: dict[str, Any]) -> str:
    prompt = str(state.get("prompt", "")).strip()
    active_goal = state.get("activeTaskGoal") or "none"
    active_op = state.get("activeTargetOperatorId") or "none"
    doc_dom = state.get("latestDocumentDomain") or "none"
    units = ",".join(state.get("detectedUnitTokens") or []) or "none"
    cont = "yes" if state.get("isContinuationTrigger") else "no"
    ui = "yes" if state.get("hasUiControls") else "no"
    return (
        f"[GOAL] {prompt} "
        f"[FRAME] goal={active_goal} op={active_op} cont={cont} "
        f"[DOC] {doc_dom} [UI] {ui} [UNITS] {units}"
    )


def format_card_text(card: dict[str, Any]) -> str:
    cid = card.get("id", "")
    kind = card.get("kind", "operator")
    dom = card.get("domain", "")
    title = card.get("title", "")
    ctx = card.get("context", "")
    in_sig = ", ".join(
        f"{p.get('name')}:{p.get('type')}[{p.get('unit') or 'none'}]"
        for p in (card.get("input_signature") or [])
    )
    out_sig = ", ".join(
        f"{p.get('name')}:{p.get('type')}[{p.get('unit') or 'none'}]"
        for p in (card.get("output_signature") or [])
    )
    pre = "; ".join((card.get("preconditions") or [])[:4])
    post = "; ".join((card.get("postconditions") or [])[:3])
    return (
        f"[{kind.upper()}] id={cid} domain={dom} title={title} "
        f"[CTX] {ctx} [IN] {in_sig or 'void'} [OUT] {out_sig or 'void'} "
        f"[PRE] {pre} [POST] {post}"
    )


def extract_state_num_features(state: dict[str, Any]) -> list[float]:
    prompt = str(state.get("prompt", ""))
    n_toks = len(prompt.split())
    n_units = len(state.get("detectedUnitTokens") or [])
    return [
        1.0 if state.get("hasActiveTaskFrame") else 0.0,
        1.0 if state.get("hasUploadedDocument") else 0.0,
        1.0 if state.get("hasUiControls") else 0.0,
        min(1.5, n_units / 4.0),
        1.0 if state.get("isContinuationTrigger") else 0.0,
        min(2.0, n_toks / 32.0),
    ]


def extract_card_struct_features(
    state: dict[str, Any],
    card: dict[str, Any],
    bound_keys: set[str] | None = None,
    unit_conflict: bool = False,
    missing_required: bool = False,
) -> list[float]:
    in_sig = card.get("input_signature") or []
    out_sig = card.get("output_signature") or []
    cost_ms = float(card.get("cost_prior_ms", 25.0))
    bkeys = bound_keys or set()
    if in_sig:
        cov = sum(1 for p in in_sig if p.get("name") in bkeys) / max(1, min(3, len(in_sig)))
    else:
        cov = 0.5
    is_cont_match = (
        1.0
        if (
            state.get("isContinuationTrigger")
            and state.get("activeTargetOperatorId") == card.get("id")
        )
        else 0.0
    )
    return [
        1.0 if card.get("kind") == "bridge" else 0.0,
        1.0 if card.get("is_induced") else 0.0,
        min(1.5, len(in_sig) / 5.0),
        min(1.5, len(out_sig) / 4.0),
        math.log1p(max(0.0, cost_ms)) / 7.0,
        min(1.0, cov),
        is_cont_match,
        1.0 if (unit_conflict or missing_required) else 0.0,
    ]


class GatedSequenceEncoder(nn.Module):
    """Shared BPE sequence encoder: Embedding + 2x Bi-Gated Conv1d + 4-Head Self-Attention."""

    def __init__(self, emb: nn.Embedding, dim: int = 256, n_heads: int = 4):
        super().__init__()
        self.emb = emb
        self.dim = dim
        self.conv3 = nn.Conv1d(dim, dim * 2, kernel_size=3, padding=1)
        self.conv5 = nn.Conv1d(dim, dim * 2, kernel_size=5, padding=2)
        self.self_attn = nn.MultiheadAttention(dim, num_heads=n_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.pool_gate = nn.Linear(dim, 1)

    def forward(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # ids: (B, T), 0 = pad
        mask = ids != 0  # (B, T) bool: True where valid
        fmask = mask.float().unsqueeze(-1)
        x = self.emb(ids) * fmask

        h1 = self.conv3(x.transpose(1, 2)).transpose(1, 2)
        a1, g1 = h1.chunk(2, dim=-1)
        x = x + (a1 * torch.sigmoid(g1)) * fmask

        h2 = self.conv5(x.transpose(1, 2)).transpose(1, 2)
        a2, g2 = h2.chunk(2, dim=-1)
        x = self.norm1(x + (a2 * torch.sigmoid(g2)) * fmask)

        # Guard against all-pad row in MultiheadAttention
        safe_kpm = ~mask
        all_pad = safe_kpm.all(dim=1)
        if all_pad.any():
            safe_kpm = safe_kpm.clone()
            safe_kpm[all_pad, 0] = False

        attn_out, _ = self.self_attn(x, x, x, key_padding_mask=safe_kpm, need_weights=False)
        seq = self.norm2(x + attn_out * fmask)

        scores = self.pool_gate(seq).squeeze(-1).masked_fill(~mask, -1e4)
        weights = F.softmax(scores, dim=-1)
        pooled = (seq * weights.unsqueeze(-1)).sum(dim=1)
        pooled = F.normalize(pooled, p=2, dim=-1, eps=1e-6)
        return seq, pooled, safe_kpm


class DickCognitiveControllerNet(nn.Module):
    """
    Learned Compositional Cognitive Controller over Dynamically Registered Typed Operators & Bridges.

    Outputs per candidate (state, operator_card):
      - `energy_compat`: calibrated compatibility energy E_cal in R (lower = more compatible; p = sigmoid(-E_cal))
      - `info_gain`: expected information gain in (0, 1)
      - `pred_log_cost`: predicted log(1 + wall_ms) >= 0
      - `epistemic_uncertainty`: calibrated epistemic uncertainty in (0, 1) (high on missing premises, bad units, OOD, hypotheses)
      - `verif_logits`: 5-way logits over VERIF_REQUIREMENT_CLASSES
    Plus `transition_energy(u_state, v_op1, v_op2)` for multi-step operator composition!
    """

    def __init__(self, vocab_size: int = 16384, dim: int = 256, n_heads: int = 4):
        super().__init__()
        self.vocab_size = vocab_size
        self.dim = dim
        self.n_heads = n_heads

        self.emb = nn.Embedding(vocab_size, dim, padding_idx=0)
        self.state_enc = GatedSequenceEncoder(self.emb, dim=dim, n_heads=n_heads)
        self.card_enc = GatedSequenceEncoder(self.emb, dim=dim, n_heads=n_heads)

        self.state_num_proj = nn.Sequential(
            nn.Linear(6, 32),
            nn.SiLU(),
            nn.Linear(32, 32),
        )
        self.card_struct_proj = nn.Sequential(
            nn.Linear(8, 32),
            nn.SiLU(),
            nn.Linear(32, 32),
        )

        # Cross-attention: Goal/State queries attend directly to Candidate Signature tokens
        self.cross_attn = nn.MultiheadAttention(dim, num_heads=n_heads, batch_first=True)
        self.cross_norm = nn.LayerNorm(dim)

        fused_dim = dim * 5 + 64
        self.trunk = nn.Sequential(
            nn.Linear(fused_dim, dim * 2),
            nn.LayerNorm(dim * 2),
            nn.SiLU(),
            nn.Linear(dim * 2, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
        )

        self.bilinear = nn.Linear(dim, dim, bias=False)
        self.energy_head = nn.Linear(dim, 1)
        self.info_gain_head = nn.Linear(dim, 1)
        self.cost_head = nn.Linear(dim, 1)
        self.uncertainty_head = nn.Linear(dim, 1)
        self.verif_head = nn.Linear(dim, len(VERIF_REQUIREMENT_CLASSES))

        # Multi-step operator composition transition scorer E_trans(state, op_1 -> op_2)
        self.transition_mlp = nn.Sequential(
            nn.Linear(dim * 4, dim),
            nn.SiLU(),
            nn.Linear(dim, 1),
        )

        # Post-hoc dev-set affine energy calibration buffers: E_cal = calib_scale * E_raw + calib_bias
        self.register_buffer("calib_scale", torch.tensor(1.0))
        self.register_buffer("calib_bias", torch.tensor(0.0))
        self.register_buffer("calibrated_threshold", torch.tensor(-0.15))

    def forward_pairs(
        self,
        state_ids: torch.Tensor,         # (B, Ts)
        state_num: torch.Tensor,         # (B, 6)
        card_ids: torch.Tensor,          # (B, Tc)
        card_struct: torch.Tensor,       # (B, 8)
        apply_calibration: bool = True,
    ) -> dict[str, torch.Tensor]:
        s_seq, u, s_kpm = self.state_enc(state_ids)
        c_seq, v, c_kpm = self.card_enc(card_ids)

        cross_seq, _ = self.cross_attn(
            query=s_seq, key=c_seq, value=c_seq, key_padding_mask=c_kpm, need_weights=False
        )
        s_valid = (~s_kpm).float().unsqueeze(-1)
        cross_pooled = (self.cross_norm(cross_seq) * s_valid).sum(dim=1) / s_valid.sum(dim=1).clamp_min(1.0)
        cross_pooled = F.normalize(cross_pooled, p=2, dim=-1, eps=1e-6)

        s_feat = self.state_num_proj(state_num)
        c_feat = self.card_struct_proj(card_struct)

        z_in = torch.cat([u, v, cross_pooled, (u - v).abs(), u * v, s_feat, c_feat], dim=-1)
        h = self.trunk(z_in)

        bilin_logit = (self.bilinear(u) * v).sum(dim=-1) * 4.0
        compat_logit = bilin_logit - self.energy_head(h).squeeze(-1)
        raw_energy = -compat_logit  # Lower energy = higher compatibility!

        if apply_calibration:
            energy = self.calib_scale * raw_energy + self.calib_bias
        else:
            energy = raw_energy

        prob = torch.sigmoid(-energy)
        info_gain = torch.sigmoid(self.info_gain_head(h).squeeze(-1))
        pred_log_cost = F.softplus(self.cost_head(h).squeeze(-1))
        uncertainty = torch.sigmoid(self.uncertainty_head(h).squeeze(-1))
        verif_logits = self.verif_head(h)

        return {
            "raw_energy": raw_energy,
            "energy_compat": energy,
            "calibrated_prob": prob,
            "info_gain": info_gain,
            "pred_log_cost": pred_log_cost,
            "epistemic_uncertainty": uncertainty,
            "verif_logits": verif_logits,
            "u_state": u,
            "v_card": v,
        }

    def transition_energy(
        self, u_state: torch.Tensor, v_op1: torch.Tensor, v_op2: torch.Tensor
    ) -> torch.Tensor:
        # Lower energy = valid sequential composition op1 -> op2 under goal u_state
        feats = torch.cat([u_state, v_op1, v_op2, v_op1 * v_op2], dim=-1)
        return self.transition_mlp(feats).squeeze(-1)

    def estimate_scoring_flops(self, t_state: int, m_cards: int, t_card: int) -> int:
        d = self.dim
        # State encoder once: 2 gated convs (k=3, k=5) + self-attn projections & QK^T
        state_flops = 2 * t_state * (3 * d * (2 * d) + 5 * d * (2 * d) + 4 * d * d + 2 * t_state * d)
        # Card encoder M times
        card_flops = m_cards * 2 * t_card * (3 * d * (2 * d) + 5 * d * (2 * d) + 4 * d * d + 2 * t_card * d)
        # Cross-attn + trunk MLP M times
        cross_and_trunk = m_cards * 2 * (
            4 * t_state * d * d + 2 * t_state * t_card * d + (5 * d + 64) * (2 * d) + (2 * d) * d + d * d
        )
        return int(state_flops + card_flops + cross_and_trunk)


def compute_calibration_metrics(
    probs: list[float], labels: list[int], n_bins: int = 15
) -> dict[str, float]:
    """Computes ECE, Brier score, AUROC, AUPRC, FPR@95TPR, and Selective Risk@80% coverage."""
    import numpy as np

    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    y = np.asarray(labels, dtype=np.int64)
    n = len(y)
    if n == 0:
        return {"ece": 0.0, "brier": 0.0, "auroc": 0.5, "auprc": 0.0, "fpr_at_95_tpr": 1.0}

    brier = float(np.mean((p - y) ** 2))

    # 15-bin Expected Calibration Error (ECE)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        if i == n_bins - 1:
            idx = (p >= bins[i]) & (p <= bins[i + 1])
        else:
            idx = (p >= bins[i]) & (p < bins[i + 1])
        cnt = int(idx.sum())
        if cnt > 0:
            avg_conf = float(p[idx].mean())
            avg_acc = float(y[idx].mean())
            ece += (cnt / n) * abs(avg_acc - avg_conf)

    # Exact AUROC & AUPRC & FPR@95%TPR via sorted thresholds
    order = np.argsort(-p)
    p_sorted = p[order]
    y_sorted = y[order]
    n_pos = int(y_sorted.sum())
    n_neg = n - n_pos

    if n_pos == 0 or n_neg == 0:
        auroc = 0.5
        auprc = float(n_pos / max(1, n))
        fpr95 = 1.0
    else:
        tps = np.cumsum(y_sorted)
        fps = np.cumsum(1 - y_sorted)
        tpr = np.concatenate([[0.0], tps / n_pos])
        fpr = np.concatenate([[0.0], fps / n_neg])
        auroc = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))

        prec = tps / np.maximum(1, tps + fps)
        rec = tps / n_pos
        auprc = float(np.sum((rec - np.concatenate([[0.0], rec[:-1]])) * prec))

        idx95 = np.where(tpr >= 0.95)[0]
        fpr95 = float(fpr[idx95[0]]) if len(idx95) > 0 else 1.0

    # Selective prediction risk (error rate on top-80% most confident predictions max(p, 1-p))
    conf = np.maximum(p, 1.0 - p)
    pred = (p >= 0.5).astype(np.int64)
    err = (pred != y).astype(np.float64)
    c_order = np.argsort(-conf)
    k80 = max(1, int(0.80 * n))
    k90 = max(1, int(0.90 * n))
    sel_risk_80 = float(err[c_order[:k80]].mean())
    sel_risk_90 = float(err[c_order[:k90]].mean())

    return {
        "ece": round(float(ece), 5),
        "brier": round(brier, 5),
        "auroc": round(auroc, 5),
        "auprc": round(auprc, 5),
        "fpr_at_95_tpr": round(fpr95, 5),
        "selective_risk_80pct_cov": round(sel_risk_80, 5),
        "selective_risk_90pct_cov": round(sel_risk_90, 5),
    }


if __name__ == "__main__":
    m = DickCognitiveControllerNet()
    n_params = sum(p.numel() for p in m.parameters())
    print(json.dumps({"model": "DickCognitiveControllerNet", "params": n_params}))
