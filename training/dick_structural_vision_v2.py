#!/usr/bin/env python3
"""
DickStructuralVisionNetV2 (`training/dick_structural_vision_v2.py`)

From-scratch stride-4 Nyquist-preserving 16x16 (256-token) 2D spatial vision network
for zero-shot UI control localization (textbox, submit button, modal dismiss '[X]'),
blocking-modal detection, and field state classification.

Zero external pretrained vision backbones or VLMs.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class DickStructuralVisionNetV2(nn.Module):
    def __init__(self, d_model: int = 256, n_heads: int = 8, n_layers: int = 3):
        super().__init__()
        self.d_model = d_model
        self.grid_size = 16
        # Stride-4 Nyquist-preserving stem: 128x128 -> 64x64 -> 32x32 -> 16x16 = 256 spatial tokens (8px cell)
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.SiLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.SiLU(),
            nn.Conv2d(128, d_model, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(d_model),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((16, 16)),
        )
        gy, gx = torch.meshgrid(
            torch.linspace(0.5 / 16, 15.5 / 16, 16),
            torch.linspace(0.5 / 16, 15.5 / 16, 16),
            indexing="ij",
        )
        coords = torch.stack([gx, gy, torch.sin(math.pi * gx), torch.cos(math.pi * gy)], dim=-1).view(1, 256, 4)
        self.register_buffer("grid_coords", coords, persistent=True)
        self.coord_proj = nn.Linear(d_model + 4, d_model)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 3,
            dropout=0.05,
            activation="gelu",
            batch_first=True,
        )
        self.spatial_transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)

        # Discrete 16x16 spatial cell pointer logits + sub-cell fine offset regression
        self.textbox_attn = nn.Linear(d_model, 1)
        self.textbox_offset = nn.Linear(d_model, 2)

        self.submit_attn = nn.Linear(d_model, 1)
        self.submit_offset = nn.Linear(d_model, 2)

        self.modal_attn = nn.Linear(d_model, 1)
        self.modal_offset = nn.Linear(d_model, 2)

        self.global_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.SiLU(),
        )
        self.has_modal_head = nn.Linear(d_model, 1)
        self.is_filled_head = nn.Linear(d_model, 1)
        self.field_count_head = nn.Linear(d_model, 4)

    def _pointer_xy(
        self, tokens: torch.Tensor, attn_proj: nn.Linear, off_proj: nn.Linear
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = attn_proj(tokens).squeeze(-1)  # (B, 256)
        w = F.softmax(logits, dim=-1)
        if self.training:
            base_xy = torch.sum(w.unsqueeze(-1) * self.grid_coords[..., :2], dim=1)
            pooled = torch.sum(w.unsqueeze(-1) * tokens, dim=1)
        else:
            # At inference, center around peak spatial cell (eliminates bimodal mean-collapse between distractors!)
            peak_idx = logits.argmax(dim=-1)  # (B,)
            b_idx = torch.arange(tokens.size(0), device=tokens.device)
            base_xy = self.grid_coords[0, peak_idx, :2]
            pooled = tokens[b_idx, peak_idx, :]
        delta = torch.tanh(off_proj(pooled)) * (1.0 / 16.0)
        xy = (base_xy + delta).clamp(0.0, 1.0)
        peak_conf = w.amax(dim=-1)
        return xy, logits, peak_conf

    def forward(self, img: torch.Tensor) -> dict[str, torch.Tensor]:
        B = img.size(0)
        feat = self.stem(img).flatten(2).transpose(1, 2)  # (B, 256, D)
        coords = self.grid_coords.expand(B, -1, -1)
        tok = self.coord_proj(torch.cat([feat, coords], dim=-1))
        tok = self.norm(self.spatial_transformer(tok))

        tb_xy, tb_logits, tb_conf = self._pointer_xy(tok, self.textbox_attn, self.textbox_offset)
        sb_xy, sb_logits, sb_conf = self._pointer_xy(tok, self.submit_attn, self.submit_offset)
        md_xy, md_logits, md_conf = self._pointer_xy(tok, self.modal_attn, self.modal_offset)

        g_feat = self.global_head(torch.cat([tok.mean(dim=1), tok.amax(dim=1)], dim=-1))
        return {
            "textbox_xy": tb_xy,
            "textbox_cell_logits": tb_logits,
            "textbox_peak_conf": tb_conf,
            "submit_xy": sb_xy,
            "submit_cell_logits": sb_logits,
            "submit_peak_conf": sb_conf,
            "modal_dismiss_xy": md_xy,
            "modal_cell_logits": md_logits,
            "modal_peak_conf": md_conf,
            "has_modal_logit": self.has_modal_head(g_feat).squeeze(-1),
            "is_filled_logit": self.is_filled_head(g_feat).squeeze(-1),
            "field_count_logits": self.field_count_head(g_feat),
        }


def xy_to_cell_index(xy: torch.Tensor, grid_size: int = 16) -> torch.Tensor:
    """Convert normalized (x, y) in [0, 1] to flat cell index `row * grid_size + col`."""
    col = (xy[:, 0] * grid_size).long().clamp(0, grid_size - 1)
    row = (xy[:, 1] * grid_size).long().clamp(0, grid_size - 1)
    return row * grid_size + col
