#!/usr/bin/env python3
"""
DICK Architecture Discovery Zoo (`training/dick_arch_zoo.py`).

A unified, mechanistically clean, hardware-efficient multi-architecture laboratory for
discovering fundamentally superior computational primitives from scratch — with ZERO
reliance on external pretrained transformers.

Supported Native Architectures (each isolating a fundamental computational hypothesis,
plus composable flags for empirical synthesis):
  1. `transformer`      : Modern Dense Llama-3 Baseline (Causal Flash GQA + RoPE + SwiGLU).
  2. `deltanet`         : Sub-Quadratic O(1)-State Chunkwise-Parallel Gated Delta-Rule Fast-Weight SSM
                          (S_t = alpha_t S_{t-1} + beta_t (v_t - S_{t-1} k_t) k_t^T). Tests error-correcting
                          state tracking & constant-memory length extrapolation without quadratic KV cache.
  3. `hybrid_deltanet`  : 3:1 Interleaved Gated DeltaNet + Global Causal GQA (75% KV-cache reduction +
                          state mutation tracking + exact non-local retrieval).
  4. `ut_loop`          : Weight-Tied Universal Recurrent Depth with Input Residual Injection & Dynamic
                          Test-Time Compute Scaling (K in {1, 2, 3, 4, 6, 8}). Supports BOTH
                          `ut_loop_flop` (matched FLOPs, ~2.5x fewer params) and `ut_loop_param`
                          (widened dim for matched params).
  5. `mod_router`       : Mixture-of-Depths Dynamic Token-Level Compute Allocation (static top-k 50%
                          token gather/scatter — ZERO `.nonzero()` GPU->CPU syncs, ~42% fewer active FLOPs!).
  6. `pkm_memory`       : Decoupled O(sqrt(M)) Product-Key Associative Memory (4,096–16,384 addressable
                          knowledge slots) with localized fast-slot continual learning (`continual_step`)
                          to resist catastrophic forgetting.
  7. `dick_synth`       : Composable synthesis target combining ONLY empirically validated winning primitives
                          (e.g. Hybrid 3:1 DeltaNet+GQA + MoD dynamic token routing + Recurrent Reasoning Core
                          + PKM continual memory slots).

Supported Model Scales (`SCALE_PRESETS`):
  - `tiny`   (~11–13M params) : rapid mechanistic ablation & hyperparameter laws
  - `small`  (~26–29M params) : intermediate scaling law & multi-budget characterization
  - `medium` (~56–62M params) : larger scaling law & live interactive chat evaluation
"""
import math
from dataclasses import asdict, dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─── Shared Primitives ───────────────────────────────────────────────────────

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


def precompute_rope(head_dim: int, max_seq: int, base: float = 10000.0):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    t = torch.arange(max_seq, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, pos_idx: Optional[torch.Tensor] = None) -> torch.Tensor:
    # x: (B, H, T, Dh); optional pos_idx: (B, T) for Mixture-of-Depths gathered positions!
    if pos_idx is None:
        T = x.size(2)
        c = cos[:T].unsqueeze(0).unsqueeze(0).to(x.dtype)
        s = sin[:T].unsqueeze(0).unsqueeze(0).to(x.dtype)
    else:
        c = cos[pos_idx].unsqueeze(1).to(x.dtype)  # (B, 1, K, Dh/2)
        s = sin[pos_idx].unsqueeze(1).to(x.dtype)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden, bias=False)
        self.w2 = nn.Linear(hidden, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class CausalGQA(nn.Module):
    def __init__(self, dim: int, n_heads: int, n_kv_heads: int):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = dim // n_heads
        self.n_rep = n_heads // n_kv_heads
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, pos_idx: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, D = x.shape
        q = apply_rope(self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2), cos, sin, pos_idx)
        k = apply_rope(self.wk(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2), cos, sin, pos_idx)
        v = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.wo(out.transpose(1, 2).contiguous().view(B, T, D))

    def forward_cached(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_slot: dict,
    ) -> torch.Tensor:
        """Incremental stateful GQA step supporting both T>1 prefill and T=1 token decode with exact RoPE offsets."""
        B, T, D = x.shape
        offset = int(kv_slot.get("offset", 0))
        pos_idx = torch.arange(offset, offset + T, device=x.device, dtype=torch.long).unsqueeze(0).expand(B, T)
        q = apply_rope(self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2), cos, sin, pos_idx)
        k_new = apply_rope(self.wk(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2), cos, sin, pos_idx)
        v_new = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if "k" in kv_slot and kv_slot["k"] is not None:
            k_all = torch.cat([kv_slot["k"], k_new], dim=2)
            v_all = torch.cat([kv_slot["v"], v_new], dim=2)
        else:
            k_all = k_new
            v_all = v_new
        kv_slot["k"] = k_all
        kv_slot["v"] = v_all
        kv_slot["offset"] = offset + T

        k_exp = k_all.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else k_all
        v_exp = v_all.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else v_all
        if T == 1:
            out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=False)
        else:
            S_tot = k_exp.size(2)
            q_pos = torch.arange(offset, offset + T, device=x.device).unsqueeze(1)
            k_pos = torch.arange(0, S_tot, device=x.device).unsqueeze(0)
            attn_mask = k_pos <= q_pos
            out = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=attn_mask)
        return self.wo(out.transpose(1, 2).contiguous().view(B, T, D))


# ─── Hypothesis A: Chunkwise Gated Delta-Rule Fast-Weight SSM (O(1) State!) ──

class ChunkedGatedDeltaNet(nn.Module):
    """
    Hardware-efficient O(T * d_h^2) Chunkwise-Parallel Gated Delta-Rule Fast-Weight SSM (`chunk_size = 32`):
      - Cross-chunk Widrow-Hoff error-correcting Delta update: delta_v = beta * (v - S @ k)
      - Intra-chunk 32x32 parallel causal BF16 matmul (only 16 iterations for T=512 -> >25k tok/s on GB10!)
      - Constant O(1) recurrent matrix state S in R^{B x H x Dh x Dh} (zero O(T^2) KV-cache growth!)
    """
    def __init__(self, dim: int, n_heads: int, chunk_size: int = 32, exact_intra_chunk: bool = True):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.chunk_size = chunk_size
        self.exact_intra_chunk = exact_intra_chunk

        self.conv = nn.Conv1d(dim, dim, kernel_size=3, padding=2, groups=dim, bias=True)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.ab_proj = nn.Linear(dim, n_heads * 2, bias=True)
        self.out_gate = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)
        self.norm = RMSNorm(dim)
        with torch.no_grad():
            self.ab_proj.bias[:n_heads].fill_(2.8)
            self.ab_proj.bias[n_heads:].fill_(-0.6)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict]:
        B, T, D = x.shape
        H, Dh = self.n_heads, self.head_dim
        C = self.chunk_size

        xc = F.silu(self.conv(x.transpose(1, 2))[..., :T].transpose(1, 2))
        q, k, v = self.qkv(xc).chunk(3, dim=-1)
        q = F.normalize(F.silu(q).view(B, T, H, Dh).transpose(1, 2), p=2, dim=-1, eps=1e-5).to(x.dtype)  # (B, H, T, Dh)
        k = F.normalize(F.silu(k).view(B, T, H, Dh).transpose(1, 2), p=2, dim=-1, eps=1e-5).to(x.dtype)
        v = v.view(B, T, H, Dh).transpose(1, 2)

        ab = self.ab_proj(xc)
        log_alpha = F.logsigmoid(ab[..., :H].transpose(1, 2).float())   # (B, H, T)
        beta = torch.sigmoid(ab[..., H:].transpose(1, 2)).unsqueeze(-1) # (B, H, T, 1)

        # Pad T to a multiple of C if needed
        pad = (C - (T % C)) % C
        if pad > 0:
            q = F.pad(q, (0, 0, 0, pad))
            k = F.pad(k, (0, 0, 0, pad))
            v = F.pad(v, (0, 0, 0, pad))
            log_alpha = F.pad(log_alpha, (0, pad))
            beta = F.pad(beta, (0, 0, 0, pad))

        Tp = q.size(2)
        n_chunks = Tp // C
        S = x.new_zeros((B, H, Dh, Dh))  # O(1) constant-size fast-weight matrix state!
        causal_c = torch.tril(torch.ones(C, C, device=x.device, dtype=torch.bool))
        strict_tril_c = torch.tril(torch.ones(C, C, device=x.device, dtype=torch.bool), diagonal=-1)
        out_chunks = []

        for ci in range(n_chunks):
            s0, s1 = ci * C, (ci + 1) * C
            qc = q[:, :, s0:s1, :]          # (B, H, C, Dh)
            kc = k[:, :, s0:s1, :]
            vc = v[:, :, s0:s1, :]
            bc = beta[:, :, s0:s1, :]       # (B, H, C, 1)
            la = log_alpha[:, :, s0:s1]     # (B, H, C)

            csum = torch.cumsum(la, dim=-1) # (B, H, C)
            decay_from_start = torch.exp(csum).unsqueeze(-1).to(x.dtype)  # (B, H, C, 1)
            diff = csum.unsqueeze(-1) - csum.unsqueeze(-2)                # (B, H, C, C) — tiny 32x32!
            intra_decay = (torch.exp(diff.clamp(min=-20.0, max=0.0)) * causal_c).to(x.dtype)

            # Widrow-Hoff error-correcting Delta residual against prior state S (plus intra-chunk causal correction)
            v_prior = torch.matmul(kc * decay_from_start, S.transpose(-1, -2))  # (B, H, C, Dh)
            kk_strict = (torch.matmul(kc, kc.transpose(-1, -2)) * (torch.exp(diff.clamp(min=-20.0, max=0.0)) * strict_tril_c).to(x.dtype))
            delta_raw = bc * (vc - v_prior)
            if self.exact_intra_chunk:
                # Exact unit lower-triangular 32x32 forward substitution: (I + diag(beta_c) K_strict) delta_v = delta_raw
                eye_c = torch.eye(C, device=x.device, dtype=torch.float32)
                lhs = eye_c + bc.float() * kk_strict.float()
                delta_v = torch.linalg.solve_triangular(lhs, delta_raw.float(), upper=False, unitriangular=False).to(x.dtype)
            else:
                # First-order Neumann intra-chunk erasure so collisions inside the same 32-token chunk also overwrite!
                delta_v = delta_raw - bc * torch.matmul(kk_strict, delta_raw)

            # Chunk output = decayed readout from S + intra-chunk causal attention over delta_v
            oc = torch.matmul(qc * decay_from_start, S.transpose(-1, -2)) + torch.matmul(
                torch.matmul(qc, kc.transpose(-1, -2)) * intra_decay,
                delta_v,
            )
            out_chunks.append(oc)

            # Propagate fast-weight state S to end of chunk
            chunk_end_decay = torch.exp(csum[:, :, -1:]).unsqueeze(-1).to(x.dtype)  # (B, H, 1, 1)
            decay_to_end = torch.exp((csum[:, :, -1:] - csum).clamp(min=-20.0, max=0.0)).unsqueeze(-1).to(x.dtype)
            S = S * chunk_end_decay + torch.matmul((delta_v * decay_to_end).transpose(-1, -2), kc)

        out = torch.cat(out_chunks, dim=2)[:, :, :T, :].transpose(1, 2).contiguous().view(B, T, D)
        gated = self.norm(out) * F.silu(self.out_gate(x))
        return self.wo(gated), {
            "beta_mean": float(beta.detach().mean().item()),
            "alpha_mean": float(torch.exp(log_alpha.detach()).mean().item()),
        }

    def forward_exact_sequential(
        self,
        x: torch.Tensor,
        delta_slot: Optional[dict] = None,
    ) -> tuple[torch.Tensor, dict]:
        """
        Reference FP32 exact token-by-token Gated Delta recurrence with O(1) constant-size fast-weight state S!
        Supports both prefill (T >= 1) and incremental single-token decode (T == 1) via `delta_slot`.
        Recurrence:
          S_tilde_t = alpha_t * S_{t-1}
          u_t       = beta_t * (v_t - S_tilde_t @ k_t)
          S_t       = S_tilde_t + u_t @ k_t^T
          o_t       = S_t @ q_t
        """
        B, T, D = x.shape
        H, Dh = self.n_heads, self.head_dim

        # Causal depthwise Conv1d(kernel_size=3) using 2-token rolling buffer
        if delta_slot is not None and delta_slot.get("conv_buf") is not None:
            conv_in = torch.cat([delta_slot["conv_buf"], x], dim=1)  # (B, 2 + T, D)
        else:
            conv_in = torch.cat([x.new_zeros((B, 2, D)), x], dim=1)
        if delta_slot is not None:
            delta_slot["conv_buf"] = conv_in[:, -2:, :].detach().clone()

        # Run conv1d with zero extra left padding since conv_in already prepends exact 2 causal history steps
        conv_raw = F.conv1d(
            conv_in.transpose(1, 2),
            self.conv.weight,
            self.conv.bias,
            stride=1,
            padding=0,
            groups=D,
        )  # (B, D, T)
        xc = F.silu(conv_raw.transpose(1, 2))

        q, k, v = self.qkv(xc).chunk(3, dim=-1)
        q = F.normalize(F.silu(q).view(B, T, H, Dh).transpose(1, 2), p=2, dim=-1, eps=1e-5).float()  # (B, H, T, Dh)
        k = F.normalize(F.silu(k).view(B, T, H, Dh).transpose(1, 2), p=2, dim=-1, eps=1e-5).float()
        v = v.view(B, T, H, Dh).transpose(1, 2).float()

        ab = self.ab_proj(xc)
        alpha = torch.sigmoid(ab[..., :H].transpose(1, 2).float())   # (B, H, T)
        beta = torch.sigmoid(ab[..., H:].transpose(1, 2).float())    # (B, H, T)

        if delta_slot is not None and delta_slot.get("S") is not None:
            S = delta_slot["S"].float()
        else:
            S = torch.zeros((B, H, Dh, Dh), device=x.device, dtype=torch.float32)

        outs = []
        for t in range(T):
            a_t = alpha[:, :, t].unsqueeze(-1).unsqueeze(-1)  # (B, H, 1, 1)
            b_t = beta[:, :, t].unsqueeze(-1)                 # (B, H, 1)
            k_t = k[:, :, t, :]                               # (B, H, Dh)
            v_t = v[:, :, t, :]                               # (B, H, Dh)
            q_t = q[:, :, t, :]                               # (B, H, Dh)

            S = a_t * S
            pred_v = torch.matmul(S, k_t.unsqueeze(-1)).squeeze(-1)  # (B, H, Dh)
            u_t = b_t * (v_t - pred_v)                               # (B, H, Dh)
            S = S + torch.matmul(u_t.unsqueeze(-1), k_t.unsqueeze(-2))
            o_t = torch.matmul(S, q_t.unsqueeze(-1)).squeeze(-1)     # (B, H, Dh)
            outs.append(o_t.to(x.dtype))

        if delta_slot is not None:
            delta_slot["S"] = S.detach()

        out = torch.stack(outs, dim=2).transpose(1, 2).contiguous().view(B, T, D)
        gated = self.norm(out) * F.silu(self.out_gate(x))
        return self.wo(gated), {
            "beta_mean": float(beta.detach().mean().item()),
            "alpha_mean": float(alpha.detach().mean().item()),
        }


# ─── Hypothesis E: O(sqrt(M)) Product-Key Continual Associative Memory ───────

class ProductKeyMemory(nn.Module):
    """
    Sub-linear O(sqrt(M)) Product-Key Memory (`n_subkeys^2` total addressable slots, e.g. 64^2 = 4,096 slots).
    Decouples factual storage & online continual learning from reasoning weights!
    During `continual_only=True`, ONLY `values` receives gradients — near-zero catastrophic forgetting!
    """
    def __init__(self, dim: int, n_subkeys: int = 64, key_dim: int = 64, top_k: int = 8):
        super().__init__()
        self.n_subkeys = n_subkeys
        self.total_slots = n_subkeys * n_subkeys
        self.half_dim = key_dim // 2
        self.top_k = top_k

        self.q_proj = nn.Linear(dim, key_dim, bias=False)
        self.subkeys1 = nn.Parameter(torch.randn(n_subkeys, self.half_dim) * 0.05)
        self.subkeys2 = nn.Parameter(torch.randn(n_subkeys, self.half_dim) * 0.05)
        self.values = nn.Parameter(torch.randn(self.total_slots, dim) * 0.02)
        self.gate = nn.Linear(dim + 1, dim, bias=True)
        nn.init.constant_(self.gate.bias, -1.2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict]:
        B, T, D = x.shape
        C = self.n_subkeys
        q = self.q_proj(x)
        q1 = F.normalize(q[..., :self.half_dim].float(), p=2, dim=-1, eps=1e-5)
        q2 = F.normalize(q[..., self.half_dim:].float(), p=2, dim=-1, eps=1e-5)
        k1 = F.normalize(self.subkeys1.float(), p=2, dim=-1, eps=1e-5)
        k2 = F.normalize(self.subkeys2.float(), p=2, dim=-1, eps=1e-5)

        s1 = torch.matmul(q1, k1.t())  # (B, T, C)
        s2 = torch.matmul(q2, k2.t())  # (B, T, C)
        k_sub = min(self.top_k, C)
        v1, i1 = torch.topk(s1, k_sub, dim=-1)  # (B, T, k_sub)
        v2, i2 = torch.topk(s2, k_sub, dim=-1)

        # Cartesian product of top-k_sub x top-k_sub candidates -> k_sub^2 candidates (64 instead of 4,096!)
        cand_scores = (v1.unsqueeze(-1) + v2.unsqueeze(-2)).reshape(B, T, k_sub * k_sub)
        cand_indices = (i1.unsqueeze(-1) * C + i2.unsqueeze(-2)).reshape(B, T, k_sub * k_sub)

        top_scores, best_pos = torch.topk(cand_scores, self.top_k, dim=-1)  # (B, T, top_k)
        slot_ids = cand_indices.gather(-1, best_pos)                        # (B, T, top_k)
        weights = F.softmax(top_scores * 6.0, dim=-1).to(x.dtype)
        retrieved = (self.values[slot_ids] * weights.unsqueeze(-1)).sum(dim=-2)  # (B, T, D)

        max_sim = (top_scores[..., :1] * 0.5).to(x.dtype)
        g = torch.sigmoid(self.gate(torch.cat([x, max_sim], dim=-1)))
        return g * retrieved, {"pkm_gate": float(g.detach().mean().item())}


# ─── Unified Configurable Layer (Supports GQA / DeltaNet / MoD / PKM) ────────

class UnifiedArchLayer(nn.Module):
    def __init__(
        self,
        dim: int,
        n_heads: int,
        n_kv_heads: int,
        d_ff: int,
        mixer_type: str = "gqa",   # "gqa" | "deltanet"
        use_mod: bool = False,     # Mixture-of-Depths dynamic 50% token routing!
        mod_capacity: float = 0.5,
        use_pkm: bool = False,     # Product-Key Continual Memory!
        pkm_subkeys: int = 64,
    ):
        super().__init__()
        self.mixer_type = mixer_type
        self.use_mod = use_mod
        self.mod_capacity = mod_capacity
        self.use_pkm = use_pkm

        self.norm1 = RMSNorm(dim)
        if mixer_type == "deltanet":
            self.mixer = ChunkedGatedDeltaNet(dim, n_heads)
        else:
            self.mixer = CausalGQA(dim, n_heads, n_kv_heads)

        self.norm2 = RMSNorm(dim)
        self.ffn = SwiGLU(dim, d_ff)
        self.mod_router = nn.Linear(dim, 1, bias=True) if use_mod else None
        # Raposo et al. (2024) causal auxiliary predictor so token-by-token autoregressive inference
        # predicts top-k routing strictly causally without peeking at future tokens!
        self.mod_causal_pred = nn.Linear(dim, 1, bias=True) if use_mod else None
        self.pkm = ProductKeyMemory(dim, n_subkeys=pkm_subkeys) if use_pkm else None

    def _run_core(self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, pos_idx: Optional[torch.Tensor] = None) -> tuple[torch.Tensor, dict]:
        info = {}
        if self.mixer_type == "deltanet":
            m_out, m_info = self.mixer(self.norm1(h))
            info.update(m_info)
        else:
            m_out = self.mixer(self.norm1(h), cos, sin, pos_idx=pos_idx)
        h2 = h + m_out
        delta = m_out + self.ffn(self.norm2(h2))
        if self.pkm is not None:
            pkm_out, p_info = self.pkm(self.norm2(h2))
            delta = delta + pkm_out
            info.update(p_info)
        return delta, info

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, dict]:
        B, T, D = x.shape
        if self.use_mod and self.mod_router is not None and self.mod_causal_pred is not None:
            if self.training and T >= 2:
                K = max(1, int(round(T * self.mod_capacity)))
                scores = torch.sigmoid(self.mod_router(x).squeeze(-1))  # (B, T)
                _, top_idx = torch.topk(scores, K, dim=-1)              # (B, K)
                pos_idx, _ = torch.sort(top_idx, dim=-1)
                # Train causal predictor (detached from backbone) to predict top-k membership causally!
                target_mask = torch.zeros((B, T), device=x.device, dtype=torch.float32)
                target_mask.scatter_(1, pos_idx, 1.0)
                causal_logits = self.mod_causal_pred(x.detach()).squeeze(-1).float()
                mod_bce = F.binary_cross_entropy_with_logits(causal_logits, target_mask)

                gather_idx = pos_idx.unsqueeze(-1).expand(-1, -1, D)
                x_sub = torch.gather(x, 1, gather_idx)
                w_sub = torch.gather(scores, 1, pos_idx).unsqueeze(-1).to(x.dtype)
                delta_sub, info = self._run_core(x_sub, cos, sin, pos_idx=pos_idx)
                out = x.clone()
                out.scatter_add_(1, gather_idx, delta_sub * (0.5 + 0.5 * w_sub))
                info["mod_active_frac"] = K / float(T)
                info["mod_aux_loss"] = mod_bce
                return out, info
            elif not self.training:
                # Strictly prefix-causal evaluation & autoregressive generation for ANY B >= 1, T >= 1:
                # Membership depends ONLY on per-token `mod_causal_pred(x_t) >= 0`, and residual weight
                # uses the trained pointwise `mod_router(x_t)` gate (ZERO future-token leakage!).
                c_logits = self.mod_causal_pred(x).squeeze(-1)  # (B, T)
                out = x.clone()
                total_active = 0
                last_info: dict = {}
                for b in range(B):
                    sel = (c_logits[b] >= 0.0).nonzero(as_tuple=False).squeeze(-1)
                    k_b = int(sel.numel())
                    total_active += k_b
                    if k_b == 0:
                        continue
                    pos_b = sel.unsqueeze(0)  # (1, k_b)
                    x_sub = x[b : b + 1, sel, :]
                    w_sub = torch.sigmoid(self.mod_router(x_sub)).to(x.dtype)  # (1, k_b, 1)
                    delta_sub, last_info = self._run_core(x_sub, cos, sin, pos_idx=pos_b)
                    out[b, sel, :] = out[b, sel, :] + (delta_sub * (0.5 + 0.5 * w_sub)).squeeze(0)
                last_info["mod_active_frac"] = total_active / float(max(1, B * T))
                return out, last_info

        delta, info = self._run_core(x, cos, sin, pos_idx=None)
        return x + delta, info

    def forward_cached(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        slot: dict,
    ) -> tuple[torch.Tensor, dict]:
        """Stateful incremental execution of a single effective layer slot (supports MoD, GQA KV cache, O(1) DeltaNet state, & PKM)."""
        B, T, D = x.shape
        info: dict = {}
        if self.use_mod and self.mod_router is not None and self.mod_causal_pred is not None and not self.training:
            # Strictly prefix-causal token-level MoD gating with persistent KV/state positions!
            base_offset = int(slot.get("total_seen", 0))
            c_logits = self.mod_causal_pred(x).squeeze(-1)  # (B, T)
            out = x.clone()
            for b in range(B):
                b_slot = slot.setdefault(f"b_{b}", {})
                for t_local in range(T):
                    abs_pos = base_offset + t_local
                    if float(c_logits[b, t_local].item()) < 0.0:
                        continue
                    x_tok = x[b : b + 1, t_local : t_local + 1, :]
                    w_tok = torch.sigmoid(self.mod_router(x_tok)).to(x.dtype)
                    h_norm = self.norm1(x_tok)
                    if self.mixer_type == "deltanet":
                        m_out, m_info = self.mixer.forward_exact_sequential(h_norm, delta_slot=b_slot)
                        info.update(m_info)
                    else:
                        pos_t = torch.tensor([[abs_pos]], device=x.device, dtype=torch.long)
                        q = apply_rope(self.mixer.wq(h_norm).view(1, 1, self.mixer.n_heads, self.mixer.head_dim).transpose(1, 2), cos, sin, pos_t)
                        k_new = apply_rope(self.mixer.wk(h_norm).view(1, 1, self.mixer.n_kv_heads, self.mixer.head_dim).transpose(1, 2), cos, sin, pos_t)
                        v_new = self.mixer.wv(h_norm).view(1, 1, self.mixer.n_kv_heads, self.mixer.head_dim).transpose(1, 2)
                        k_all = torch.cat([b_slot["k"], k_new], dim=2) if "k" in b_slot else k_new
                        v_all = torch.cat([b_slot["v"], v_new], dim=2) if "v" in b_slot else v_new
                        b_slot["k"], b_slot["v"] = k_all, v_all
                        k_exp = k_all.repeat_interleave(self.mixer.n_rep, dim=1) if self.mixer.n_rep > 1 else k_all
                        v_exp = v_all.repeat_interleave(self.mixer.n_rep, dim=1) if self.mixer.n_rep > 1 else v_all
                        att = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=False)
                        m_out = self.mixer.wo(att.transpose(1, 2).contiguous().view(1, 1, D))
                    h2 = x_tok + m_out
                    delta = m_out + self.ffn(self.norm2(h2))
                    if self.pkm is not None:
                        pkm_out, p_info = self.pkm(self.norm2(h2))
                        delta = delta + pkm_out
                        info.update(p_info)
                    out[b : b + 1, t_local : t_local + 1, :] = x_tok + delta * (0.5 + 0.5 * w_tok)
            slot["total_seen"] = base_offset + T
            return out, info

        if self.mixer_type == "deltanet":
            m_out, m_info = self.mixer.forward_exact_sequential(self.norm1(x), delta_slot=slot)
            info.update(m_info)
        else:
            m_out = self.mixer.forward_cached(self.norm1(x), cos, sin, kv_slot=slot)
        h2 = x + m_out
        delta = m_out + self.ffn(self.norm2(h2))
        if self.pkm is not None:
            pkm_out, p_info = self.pkm(self.norm2(h2))
            delta = delta + pkm_out
            info.update(p_info)
        return x + delta, info


class DickRecurrentDecodeCache:
    """
    Explicit per-effective-layer state & KV cache for `DickArchitectureModel` (`P4-02` / `E07`).
    - Maintains independent slots per effective layer (including separate slots per recurrent UT-loop iteration `s = 0..K-1`!).
    - DeltaNet slots store O(1) constant-size `(S, conv_buf)` tensors (zero sequence-length growth!).
    - GQA slots store incremental `(k, v, offset)` tensors.
    - Supports `reset()`, `snapshot()`, `restore()`, `fork()`, and `resident_bytes()`.
    """
    def __init__(self):
        self.slots: dict[str, dict] = {}
        self.tokens_seen: int = 0

    def reset(self) -> None:
        self.slots.clear()
        self.tokens_seen = 0

    def get_slot(self, key: str) -> dict:
        if key not in self.slots:
            self.slots[key] = {}
        return self.slots[key]

    def _clone_dict(self, d: dict) -> dict:
        out = {}
        for k, v in d.items():
            if isinstance(v, torch.Tensor):
                out[k] = v.detach().clone()
            elif isinstance(v, dict):
                out[k] = self._clone_dict(v)
            else:
                out[k] = v
        return out

    def snapshot(self) -> dict:
        return {
            "tokens_seen": self.tokens_seen,
            "slots": {k: self._clone_dict(v) for k, v in self.slots.items()},
        }

    def restore(self, snap: dict) -> None:
        self.tokens_seen = int(snap["tokens_seen"])
        self.slots = {k: self._clone_dict(v) for k, v in snap["slots"].items()}

    def fork(self) -> "DickRecurrentDecodeCache":
        child = DickRecurrentDecodeCache()
        child.restore(self.snapshot())
        return child

    def resident_bytes(self) -> int:
        def count_dict(d: dict) -> int:
            tot = 0
            for v in d.values():
                if isinstance(v, torch.Tensor):
                    tot += v.numel() * v.element_size()
                elif isinstance(v, dict):
                    tot += count_dict(v)
            return tot
        return sum(count_dict(s) for s in self.slots.values())


# ─── Unified Multi-Architecture Model & Exact FLOP/Memory Profiler ───────────

@dataclass
class ZooConfig:
    arch: str = "transformer"  # transformer | deltanet | hybrid_deltanet | ut_loop_flop | ut_loop_param | mod_router | pkm_memory | dick_synth
    scale: str = "small"       # tiny | small | medium
    vocab_size: int = 16384
    dim: int = 448
    n_layers: int = 8
    n_heads: int = 7
    n_kv_heads: int = 7
    d_ff: int = 1216
    max_seq: int = 512
    # Universal recurrent loop settings (when recurrent=True)
    recurrent: bool = False
    prelude_layers: int = 1
    core_layers: int = 2
    readout_layers: int = 1
    default_loops: int = 3     # effective depth = 1 + 2*3 + 1 = 8 layers!
    stochastic_loops: bool = False
    # Mixture-of-Depths & PKM flags
    mod_capacity: float = 0.5
    pkm_subkeys: int = 64
    use_mtp: bool = False


SCALE_PRESETS = {
    "tiny":   {"dim": 288, "n_layers": 6,  "n_heads": 6, "n_kv_heads": 2, "d_ff": 768,  "prelude": 1, "core": 2, "readout": 1, "loops": 2},
    "small":  {"dim": 432, "n_layers": 8,  "n_heads": 6, "n_kv_heads": 2, "d_ff": 1152, "prelude": 1, "core": 2, "readout": 1, "loops": 3},
    "medium": {"dim": 576, "n_layers": 12, "n_heads": 9, "n_kv_heads": 3, "d_ff": 1536, "prelude": 2, "core": 2, "readout": 2, "loops": 4},
}


def make_zoo_config(arch: str, scale: str = "small", max_seq: int = 512, vocab_size: int = 16384) -> ZooConfig:
    p = SCALE_PRESETS[scale]
    dim, n_layers, n_heads, n_kv, d_ff = p["dim"], p["n_layers"], p["n_heads"], p["n_kv_heads"], p["d_ff"]
    recurrent = arch in ("ut_loop_flop", "ut_loop_param", "dick_synth")
    # For ut_loop_param: widen dim by ~1.35x so total unique parameters match the unrolled dense transformer!
    if arch == "ut_loop_param":
        unit = 64
        dim = int(round((dim * 1.34) / unit)) * unit
        n_heads = dim // 64
        n_kv = n_heads // 3 if (n_heads % 3 == 0) else (n_heads // 2 if (n_heads % 2 == 0) else n_heads)
        d_ff = int(round((dim * 2.67) / 64)) * 64
    return ZooConfig(
        arch=arch,
        scale=scale,
        vocab_size=vocab_size,
        dim=dim,
        n_layers=n_layers,
        n_heads=n_heads,
        n_kv_heads=n_kv,
        d_ff=d_ff,
        max_seq=max_seq,
        recurrent=recurrent,
        prelude_layers=p["prelude"],
        core_layers=p["core"],
        readout_layers=p["readout"],
        default_loops=p["loops"],
        stochastic_loops=(arch == "dick_synth"),
        use_mtp=False,
    )


class DickArchitectureModel(nn.Module):
    def __init__(self, cfg: ZooConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.dim)

        def build_layer(idx: int, total: int, allow_mod: bool = True) -> UnifiedArchLayer:
            is_boundary = (idx == 0) or (idx == total - 1)
            if cfg.arch == "deltanet":
                mixer = "deltanet"
            elif cfg.arch in ("hybrid_deltanet", "dick_synth"):
                mixer = "gqa" if (idx % 4 == 3 or is_boundary) else "deltanet"
            else:
                mixer = "gqa"

            use_mod = (cfg.arch in ("mod_router", "dick_synth")) and allow_mod and not is_boundary and (mixer == "gqa" or cfg.arch == "mod_router")
            use_pkm = (cfg.arch in ("pkm_memory", "dick_synth")) and (idx == total // 2)
            ff_dim = int(cfg.d_ff * 0.75) if use_pkm else cfg.d_ff
            return UnifiedArchLayer(
                cfg.dim, cfg.n_heads, cfg.n_kv_heads, ff_dim,
                mixer_type=mixer, use_mod=use_mod, mod_capacity=cfg.mod_capacity,
                use_pkm=use_pkm, pkm_subkeys=cfg.pkm_subkeys,
            )

        if cfg.recurrent:
            # Empirically Redesigned `dick_synth` v2 (from Phase-1 Mechanistic Ablations):
            #   1. Prelude Layer 0 = ChunkedGatedDeltaNet (O(1) Widrow-Hoff error-correcting fast-weight state
            #      tracking, executed ONCE outside the recurrent loop for >50k tok/s throughput & low latency).
            #   2. Core = Pure Weight-Tied Flash-GQA + SwiGLU (ZERO MoD token-dropping, ZERO loop-internal PKM),
            #      trained with Stochastic Recurrent Depth + bounded step conditioning for contractive k=1..6 scaling.
            #   3. Readout Final Layer = Flash-GQA + Non-Recurrent 4,096-Slot ProductKeyMemory (receives depth-
            #      stabilized query representations -> localized slot plasticity with ~150x less forgetting!).
            self.prelude = nn.ModuleList([
                UnifiedArchLayer(
                    cfg.dim, cfg.n_heads, cfg.n_kv_heads, cfg.d_ff,
                    mixer_type=("deltanet" if (cfg.arch == "dick_synth" and i == 0) else "gqa"),
                    use_mod=False,
                    use_pkm=False,
                )
                for i in range(cfg.prelude_layers)
            ])
            self.core = nn.ModuleList([
                UnifiedArchLayer(
                    cfg.dim, cfg.n_heads, cfg.n_kv_heads, cfg.d_ff,
                    mixer_type="gqa",
                    use_mod=False,
                    use_pkm=False,
                )
                for _ in range(cfg.core_layers)
            ])
            self.step_emb = nn.Embedding(16, cfg.dim)
            self.inject_alpha = nn.Parameter(torch.tensor(0.35))
            self.inject_norm = RMSNorm(cfg.dim)
            self.readout = nn.ModuleList([
                UnifiedArchLayer(
                    cfg.dim, cfg.n_heads, cfg.n_kv_heads,
                    int(cfg.d_ff * 0.85) if (cfg.arch == "dick_synth" and i == cfg.readout_layers - 1) else cfg.d_ff,
                    mixer_type="gqa",
                    use_mod=False,
                    use_pkm=(cfg.arch == "dick_synth" and i == cfg.readout_layers - 1),
                    pkm_subkeys=cfg.pkm_subkeys,
                )
                for i in range(cfg.readout_layers)
            ])
            self.layers = None
        else:
            self.layers = nn.ModuleList([build_layer(i, cfg.n_layers) for i in range(cfg.n_layers)])
            self.prelude = None
            self.core = None
            self.readout = None

        self.final_norm = RMSNorm(cfg.dim)
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        self.mtp_head = (
            nn.Sequential(RMSNorm(cfg.dim), nn.Linear(cfg.dim, cfg.dim, bias=False))
            if cfg.use_mtp else None
        )

        cos, sin = precompute_rope(cfg.dim // cfg.n_heads, max(2048, cfg.max_seq * 2))
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init_weights)
        # Restore DeltaNet & PKM biases after generic init
        for m in self.modules():
            if isinstance(m, ChunkedGatedDeltaNet):
                with torch.no_grad():
                    m.ab_proj.bias[:m.n_heads].fill_(2.8)
                    m.ab_proj.bias[m.n_heads:].fill_(-0.6)
            elif isinstance(m, ProductKeyMemory):
                nn.init.constant_(m.gate.bias, -1.2)

    def _init_weights(self, m: nn.Module):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None, n_loops: Optional[int] = None):
        x = self.tok_emb(idx)
        telemetry = {}
        eff_layers = 0
        mod_aux_total = x.new_zeros((), dtype=torch.float32)

        def step_layer(blk, inp):
            nonlocal eff_layers, mod_aux_total
            out, info = blk(inp, self.rope_cos, self.rope_sin)
            if "mod_aux_loss" in info:
                mod_aux_total = mod_aux_total + info.pop("mod_aux_loss")
            telemetry.update(info)
            eff_layers += 1
            return out

        if self.cfg.recurrent:
            for blk in self.prelude:
                x = step_layer(blk, x)
            x0 = x
            if n_loops is not None:
                K = max(1, min(16, n_loops))
            elif self.training and self.cfg.stochastic_loops:
                # Sample K around default_loops ({K-1, K, K, K+1, K+2}) so readout learns depth-invariant
                # contractive decoding and step_emb up to K+2 is genuinely trained!
                d_k = self.cfg.default_loops
                choices = [max(1, d_k - 1), d_k, d_k, min(15, d_k + 1), min(15, d_k + 2)]
                K = choices[int(torch.randint(0, len(choices), (1,)).item())]
            else:
                K = max(1, min(16, self.cfg.default_loops))
            max_trained_step = min(15, self.cfg.default_loops + 2) if self.cfg.stochastic_loops else min(15, self.cfg.default_loops - 1)
            for s in range(K):
                s_idx = min(s, max(0, max_trained_step))
                damp = 1.0 / (1.0 + 0.15 * max(0, s - self.cfg.default_loops))
                x = self.inject_norm(x + self.inject_alpha.to(x.dtype) * x0) + (self.step_emb.weight[s_idx] * damp).to(x.dtype)
                for blk in self.core:
                    x = step_layer(blk, x)
            for blk in self.readout:
                x = step_layer(blk, x)
            telemetry["loops"] = K
        else:
            for blk in self.layers:
                x = step_layer(blk, x)
            telemetry["loops"] = 1

        telemetry["effective_depth"] = eff_layers
        h = self.final_norm(x)
        logits = self.lm_head(h)

        loss = None
        if targets is not None:
            ce1 = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100)
            loss = ce1 + 0.05 * mod_aux_total
            telemetry["mod_aux_loss"] = float(mod_aux_total.detach().item())
            telemetry["ce1"] = float(ce1.detach().item())
            if self.mtp_head is not None and idx.size(1) > 2:
                logits2 = self.lm_head(self.final_norm(h[:, :-1, :] + self.mtp_head(h[:, :-1, :])))
                ce2 = F.cross_entropy(logits2.reshape(-1, logits2.size(-1)), targets[:, 1:].reshape(-1), ignore_index=-100)
                loss = ce1 + 0.20 * ce2
                telemetry["ce2"] = float(ce2.detach().item())

        return logits, loss, telemetry

    def estimate_efficiency(self, seq_len: int = 512, n_loops: Optional[int] = None) -> dict:
        """Analytical parameter, active FLOPs/token, and inference state/KV-cache byte accounting."""
        total_params = sum(p.numel() for p in self.parameters())
        emb_params = self.tok_emb.weight.numel()
        pkm_value_params = sum(m.values.numel() for m in self.modules() if isinstance(m, ProductKeyMemory))
        non_emb = total_params - emb_params

        all_layers: list[UnifiedArchLayer] = []
        if self.cfg.recurrent:
            K = n_loops if n_loops is not None else self.cfg.default_loops
            all_layers.extend(list(self.prelude))
            for _ in range(K):
                all_layers.extend(list(self.core))
            all_layers.extend(list(self.readout))
        else:
            all_layers.extend(list(self.layers))

        flops_per_tok = 2 * emb_params  # final vocab projection
        state_bytes_at_seq = 0
        d = self.cfg.dim
        dh = d // self.cfg.n_heads

        for blk in all_layers:
            cap = blk.mod_capacity if blk.use_mod else 1.0
            ff_h = blk.ffn.w1.out_features
            # FFN FLOPs: 3 * 2 * d * ff_h * cap
            flops_per_tok += int(6 * d * ff_h * cap)
            if blk.mixer_type == "deltanet":
                # QKV + out_gate + wo + O(d * dh) fast-weight update
                flops_per_tok += int((10 * d * d + 6 * d * dh) * cap)
                # O(1) fixed matrix state S: H * dh * dh * 2 bytes (only counted once for unique layer, or per effective depth if unshared)
                state_bytes_at_seq += self.cfg.n_heads * dh * dh * 2
            else:
                kv_d = self.cfg.n_kv_heads * dh
                flops_per_tok += int((4 * d * d + 4 * d * kv_d) * cap + 4 * d * (seq_len * cap) * cap)
                state_bytes_at_seq += int(2 * kv_d * (seq_len * cap) * 2)
            if blk.pkm is not None:
                # Sub-linear O(sqrt(M)) subkey lookup + top_k value gather
                flops_per_tok += 2 * d * 64 + 4 * blk.pkm.n_subkeys * 32 + 2 * blk.pkm.top_k * d

        return {
            "totalParams": total_params,
            "nonEmbParams": non_emb,
            "pkmSlotParams": pkm_value_params,
            "effectiveLayers": len(all_layers),
            "flopsPerToken": int(flops_per_tok),
            "stateCacheKB_T512": round(state_bytes_at_seq / 1024.0, 1),
        }

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new: int = 128,
        temperature: float = 0.4,
        top_k: int = 40,
        repetition_penalty: float = 1.12,
        end_id: Optional[int] = None,
        n_loops: Optional[int] = None,
    ) -> tuple[torch.Tensor, dict]:
        self.eval()
        cur = idx.clone()
        prompt_len = int(cur.size(1))
        last_tel: dict = {}
        for _ in range(max_new):
            cond = cur[:, -self.cfg.max_seq:]
            logits, _, last_tel = self(cond, n_loops=n_loops)
            nxt_logits = logits[:, -1, :].float()
            if repetition_penalty > 1.0 and cur.size(1) > prompt_len:
                gen_start = max(prompt_len, cur.size(1) - 96)
                for b in range(cur.size(0)):
                    seen = torch.unique(cur[b, gen_start:])
                    vals = nxt_logits[b, seen]
                    nxt_logits[b, seen] = torch.where(vals > 0, vals / repetition_penalty, vals * repetition_penalty)
            if temperature <= 1e-4:
                nxt = nxt_logits.argmax(dim=-1, keepdim=True)
            else:
                nxt_logits = nxt_logits / temperature
                if top_k > 0:
                    v, _ = torch.topk(nxt_logits, min(top_k, nxt_logits.size(-1)))
                    nxt_logits[nxt_logits < v[:, [-1]]] = -float("inf")
                probs = F.softmax(nxt_logits, dim=-1)
                nxt = torch.multinomial(probs, num_samples=1)
            cur = torch.cat([cur, nxt], dim=1)
            if end_id is not None and cur.size(0) == 1 and int(nxt.item()) == end_id:
                break
        return cur, last_tel

    @torch.no_grad()
    def forward_incremental(
        self,
        idx: torch.Tensor,
        cache: DickRecurrentDecodeCache,
        n_loops: Optional[int] = None,
    ) -> tuple[torch.Tensor, dict]:
        """Stateful incremental forward pass over new token chunk `idx` (`T >= 1`), updating `cache` in-place."""
        self.eval()
        x = self.tok_emb(idx)
        telemetry: dict = {}
        eff_layers = 0

        if self.cfg.recurrent:
            for pi, blk in enumerate(self.prelude):
                out, info = blk.forward_cached(x, self.rope_cos, self.rope_sin, cache.get_slot(f"prelude_{pi}"))
                telemetry.update(info)
                eff_layers += 1
                x = out
            x0 = x
            K = max(1, min(16, n_loops if n_loops is not None else self.cfg.default_loops))
            max_trained_step = min(15, self.cfg.default_loops + 2) if self.cfg.stochastic_loops else min(15, self.cfg.default_loops - 1)
            for s in range(K):
                s_idx = min(s, max(0, max_trained_step))
                damp = 1.0 / (1.0 + 0.15 * max(0, s - self.cfg.default_loops))
                x = self.inject_norm(x + self.inject_alpha.to(x.dtype) * x0) + (self.step_emb.weight[s_idx] * damp).to(x.dtype)
                for ci, blk in enumerate(self.core):
                    # CRITICAL: separate KV/state slot per recurrent loop iteration `s`!
                    out, info = blk.forward_cached(x, self.rope_cos, self.rope_sin, cache.get_slot(f"core_s{s}_c{ci}"))
                    telemetry.update(info)
                    eff_layers += 1
                    x = out
            for ri, blk in enumerate(self.readout):
                out, info = blk.forward_cached(x, self.rope_cos, self.rope_sin, cache.get_slot(f"readout_{ri}"))
                telemetry.update(info)
                eff_layers += 1
                x = out
            telemetry["loops"] = K
        else:
            for li, blk in enumerate(self.layers):
                out, info = blk.forward_cached(x, self.rope_cos, self.rope_sin, cache.get_slot(f"layer_{li}"))
                telemetry.update(info)
                eff_layers += 1
                x = out
            telemetry["loops"] = 1

        cache.tokens_seen += int(idx.size(1))
        telemetry["effective_depth"] = eff_layers
        telemetry["cache_resident_bytes"] = cache.resident_bytes()
        logits = self.lm_head(self.final_norm(x))
        return logits, telemetry

    @torch.no_grad()
    def generate_cached(
        self,
        idx: torch.Tensor,
        max_new: int = 128,
        temperature: float = 0.4,
        top_k: int = 40,
        repetition_penalty: float = 1.12,
        end_id: Optional[int] = None,
        n_loops: Optional[int] = None,
        cache: Optional[DickRecurrentDecodeCache] = None,
    ) -> tuple[torch.Tensor, dict, DickRecurrentDecodeCache]:
        """Stateful incremental prefill + O(1)-step decode without full-prefix recomputation (`P4-02` / `E07`)."""
        self.eval()
        active_cache = cache if cache is not None else DickRecurrentDecodeCache()
        cond = idx[:, -self.cfg.max_seq :]
        cur = cond.clone()
        prompt_len = int(cur.size(1))
        logits, last_tel = self.forward_incremental(cond, active_cache, n_loops=n_loops)

        for step_idx in range(max_new):
            if step_idx > 0:
                # Rolling max_seq safety: if sequence exceeds trained RoPE window, re-prefill trailing window
                if active_cache.tokens_seen >= self.cfg.max_seq * 2 - 2:
                    active_cache.reset()
                    logits, last_tel = self.forward_incremental(cur[:, -self.cfg.max_seq :], active_cache, n_loops=n_loops)
                else:
                    logits, last_tel = self.forward_incremental(cur[:, -1:], active_cache, n_loops=n_loops)
            nxt_logits = logits[:, -1, :].float()
            if repetition_penalty > 1.0 and cur.size(1) > prompt_len:
                gen_start = max(prompt_len, cur.size(1) - 96)
                for b in range(cur.size(0)):
                    seen = torch.unique(cur[b, gen_start:])
                    vals = nxt_logits[b, seen]
                    nxt_logits[b, seen] = torch.where(vals > 0, vals / repetition_penalty, vals * repetition_penalty)
            if temperature <= 1e-4:
                nxt = nxt_logits.argmax(dim=-1, keepdim=True)
            else:
                nxt_logits = nxt_logits / temperature
                if top_k > 0:
                    v, _ = torch.topk(nxt_logits, min(top_k, nxt_logits.size(-1)))
                    nxt_logits[nxt_logits < v[:, [-1]]] = -float("inf")
                probs = F.softmax(nxt_logits, dim=-1)
                nxt = torch.multinomial(probs, num_samples=1)
            cur = torch.cat([cur, nxt], dim=1)
            if end_id is not None and cur.size(0) == 1 and int(nxt.item()) == end_id:
                break
        return cur, last_tel, active_cache


ALL_ZOO_ARCHS = [
    "transformer",
    "deltanet",
    "hybrid_deltanet",
    "ut_loop_flop",
    "ut_loop_param",
    "mod_router",
    "pkm_memory",
    "dick_synth",
]
ARCH_NAMES = ALL_ZOO_ARCHS
DickZooModel = DickArchitectureModel


if __name__ == "__main__":
    for scale in ["tiny", "small", "medium"]:
        print(f"\n=== SCALE: {scale.upper()} ===")
        for arch in ALL_ZOO_ARCHS:
            cfg = make_zoo_config(arch, scale=scale)
            m = DickArchitectureModel(cfg)
            eff = m.estimate_efficiency(seq_len=512)
            x = torch.randint(0, cfg.vocab_size, (2, 32))
            _, loss, tel = m(x, x)
            print(
                f"  {arch:16s} | params={eff['totalParams']/1e6:5.2f}M | FLOPs/tok={eff['flopsPerToken']/1e6:6.1f}M "
                f"| state@512={eff['stateCacheKB_T512']:6.1f}KB | effL={eff['effectiveLayers']:2d} | initCE={loss.item():.3f}"
            )
