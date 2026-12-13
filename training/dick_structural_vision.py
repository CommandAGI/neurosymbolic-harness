#!/usr/bin/env python3
"""
From-Scratch Structural & Relational Vision Architecture (`training/dick_structural_vision.py`).

`DickStructuralVisionNet`:
  - Input: RGB tensor (B, 3, 192, 192) in [0, 1].
  - Backbone: Multi-scale Residual Conv Pyramid -> (B, 256, 6, 6) spatial feature map
              + 2D Sinusoidal Positional Encodings + 2-Layer 4-Head Spatial Self-Attention.
  - Factored Heads:
      1. `scene_attr_logits` (B, 12): calibrated visual medium, lighting, and structural attributes.
      2. `cell_obj_logits`   (B, 36): per-cell object occupancy probability on the 6x6 grid.
      3. `cell_rgb_pred`     (B, 36, 3): per-cell foreground RGB color binding.
      4. `cell_area_pred`    (B, 36): per-cell relative object size cue.
      5. `count_logits`      (B, 8): discrete object count 0..7.
      6. `predict_pair_relation(grid_tokens, cell_idx_a, cell_idx_b)` -> 6-way pairwise spatial
         relation logits (`left_of`, `right_of`, `above`, `below`, `larger_than`, `nearer_or_occludes`).
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

SCENE_ATTRIBUTES = [
    "natural_photo_or_painting",     # 0: real photograph or fine-art painting (continuous natural gradients/noise)
    "painterly_mist_atmosphere",     # 1: atmospheric perspective / mist / soft depth planes
    "software_ui_interface",         # 2: crisp orthographic UI windows, panels, controls
    "rendered_3d_environment",       # 3: 3D shaded solids with ground perspective & cast shadows
    "dark_luminance_theme",          # 4: mean luminance < 0.35
    "light_luminance_theme",         # 5: mean luminance > 0.62
    "central_foreground_subject",    # 6: salient figure/robot/portrait/object in central focal region
    "tabular_or_column_grid",        # 7: structured multi-column / Kanban / table / spreadsheet grid
    "waveform_or_chart_trace",       # 8: continuous plotted signal, ECG, candlestick, or chart curve
    "warm_color_illumination",       # 9: R > B + 0.08
    "cool_color_illumination",       # 10: B > R + 0.08
    "cast_shadow_depth_cue",         # 11: directional ground shadow adjacent to 3D bodies
]

SPATIAL_RELATIONS = [
    "left_of",
    "right_of",
    "above",
    "below",
    "larger_than",
    "nearer_or_occludes",
]


class ResConvStage(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int = 2):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(min(8, c_out), c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, stride=1, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(min(8, c_out), c_out)
        self.skip = (
            nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False)
            if (c_in != c_out or stride != 1)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return F.silu(h + self.skip(x))


def build_2d_sincos_pos_embed(grid_h: int, grid_w: int, dim: int) -> torch.Tensor:
    assert dim % 4 == 0
    quarter = dim // 4
    omega = 1.0 / (10000 ** (torch.arange(quarter, dtype=torch.float32) / quarter))
    ys = torch.arange(grid_h, dtype=torch.float32)
    xs = torch.arange(grid_w, dtype=torch.float32)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    yy = yy.reshape(-1, 1) * omega.reshape(1, -1)
    xx = xx.reshape(-1, 1) * omega.reshape(1, -1)
    emb = torch.cat([torch.sin(yy), torch.cos(yy), torch.sin(xx), torch.cos(xx)], dim=-1)
    return emb.unsqueeze(0)  # (1, H*W, dim)


class DickStructuralVisionNet(nn.Module):
    def __init__(
        self,
        n_scene_attrs: int = len(SCENE_ATTRIBUTES),
        n_relations: int = len(SPATIAL_RELATIONS),
        dim: int = 256,
    ):
        super().__init__()
        self.dim = dim
        self.grid_size = 6  # 192 -> 96 -> 48 -> 24 -> 12 -> 6

        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 5, stride=2, padding=2, bias=False),  # 96x96
            nn.GroupNorm(8, 32),
            nn.SiLU(),
        )
        self.s1 = ResConvStage(32, 64, stride=2)    # 48x48
        self.s2 = ResConvStage(64, 128, stride=2)   # 24x24
        self.s3 = ResConvStage(128, 192, stride=2)  # 12x12
        self.s4 = ResConvStage(192, dim, stride=2)  # 6x6

        self.register_buffer("pos_embed_2d", build_2d_sincos_pos_embed(6, 6, dim))

        enc_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=4,
            dim_feedforward=dim * 2,
            dropout=0.05,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.spatial_transformer = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.norm = nn.LayerNorm(dim)

        # Global multi-zone pooling (global + top + center + bottom) -> scene attributes & count
        self.scene_head = nn.Sequential(
            nn.Linear(dim * 4, dim),
            nn.SiLU(),
            nn.Linear(dim, n_scene_attrs),
        )
        self.count_head = nn.Sequential(
            nn.Linear(dim * 4, 128),
            nn.SiLU(),
            nn.Linear(128, 8),  # counts 0..7
        )

        # Per-cell (36 cells) object occupancy, RGB binding, and relative area
        self.cell_obj_head = nn.Linear(dim, 1)
        self.cell_rgb_head = nn.Linear(dim, 3)
        self.cell_area_head = nn.Linear(dim, 1)

        # Explicit 2D coordinate embedding for pairwise relational reasoning
        self.coord_proj = nn.Linear(4, 32)  # (y_a, x_a, y_b - y_a, x_b - x_a)
        self.relation_head = nn.Sequential(
            nn.Linear(dim * 3 + 32, dim),
            nn.SiLU(),
            nn.Linear(dim, n_relations),
        )

        # Post-hoc dev-fitted temperature calibration buffers
        self.register_buffer("attr_temp", torch.tensor(1.0))
        self.register_buffer("rel_temp", torch.tensor(1.0))

    def forward(self, img: torch.Tensor, calibrate: bool = True) -> dict[str, torch.Tensor]:
        # img: (B, 3, 192, 192)
        h = self.s4(self.s3(self.s2(self.s1(self.stem(img)))))  # (B, D, 6, 6)
        B, C, H, W = h.shape
        toks = h.flatten(2).transpose(1, 2) + self.pos_embed_2d  # (B, 36, D)
        toks = self.norm(self.spatial_transformer(toks))         # (B, 36, D)

        grid = toks.transpose(1, 2).view(B, C, H, W)
        glob = grid.mean(dim=(2, 3))
        top_z = grid[:, :, :2, :].mean(dim=(2, 3))
        mid_z = grid[:, :, 2:4, 1:5].mean(dim=(2, 3))
        bot_z = grid[:, :, 4:, :].mean(dim=(2, 3))
        z_glob = torch.cat([glob, top_z, mid_z, bot_z], dim=-1)

        raw_attr_logits = self.scene_head(z_glob)
        attr_logits = raw_attr_logits / self.attr_temp.clamp_min(0.1) if calibrate else raw_attr_logits
        count_logits = self.count_head(z_glob)

        cell_obj_logits = self.cell_obj_head(toks).squeeze(-1)     # (B, 36)
        cell_rgb = torch.sigmoid(self.cell_rgb_head(toks))         # (B, 36, 3)
        cell_area = torch.sigmoid(self.cell_area_head(toks)).squeeze(-1)  # (B, 36)

        return {
            "tokens": toks,
            "scene_attr_logits": attr_logits,
            "raw_attr_logits": raw_attr_logits,
            "count_logits": count_logits,
            "cell_obj_logits": cell_obj_logits,
            "cell_rgb": cell_rgb,
            "cell_area": cell_area,
            "global_embedding": F.normalize(glob, p=2, dim=-1, eps=1e-6),
        }

    def predict_pair_relations(
        self,
        tokens: torch.Tensor,      # (B, 36, D)
        idx_a: torch.Tensor,       # (B,) long in [0..35]
        idx_b: torch.Tensor,       # (B,) long in [0..35]
        calibrate: bool = True,
    ) -> torch.Tensor:
        B = tokens.shape[0]
        batch_arange = torch.arange(B, device=tokens.device)
        fa = tokens[batch_arange, idx_a]  # (B, D)
        fb = tokens[batch_arange, idx_b]  # (B, D)

        ya = (idx_a // 6).float() / 5.0
        xa = (idx_a % 6).float() / 5.0
        yb = (idx_b // 6).float() / 5.0
        xb = (idx_b % 6).float() / 5.0
        coords = torch.stack([ya, xa, yb - ya, xb - xa], dim=-1)
        c_emb = F.silu(self.coord_proj(coords))

        rel_in = torch.cat([fa, fb, fb - fa, c_emb], dim=-1)
        raw_logits = self.relation_head(rel_in)
        return raw_logits / self.rel_temp.clamp_min(0.1) if calibrate else raw_logits

    def estimate_forward_flops(self) -> int:
        # Exact order analytical Conv2d + 2-layer 36-token D=256 Transformer FLOPs for 192x192 input
        conv_flops = (
            2 * (96 * 96 * 3 * 32 * 25)
            + 2 * (48 * 48 * (32 * 64 * 9 + 64 * 64 * 9))
            + 2 * (24 * 24 * (64 * 128 * 9 + 128 * 128 * 9))
            + 2 * (12 * 12 * (128 * 192 * 9 + 192 * 192 * 9))
            + 2 * (6 * 6 * (192 * 256 * 9 + 256 * 256 * 9))
        )
        attn_flops = 2 * 2 * 36 * (4 * 256 * 256 + 2 * 36 * 256 + 2 * 256 * 512)
        return int(conv_flops + attn_flops)
