"""Optional PyTorch Bridge for GPU Training of Low-Rank Graph Association Weights.

Allows researchers to train the exact same low-rank bilinear associator ``(assoc_p, assoc_q)``
and readout head ``readout_w`` using ``torch.autograd`` / AdamW on GPU RL or imitation trajectories,
then export weights directly back into ``LowRankTypedAssociator`` JSON for zero-dependency edge
execution in Cloudflare Workers, Node.js, browsers, or Python.
"""
from __future__ import annotations

from typing import Any

from .neural import LowRankTypedAssociator


def build_torch_associator(associator: LowRankTypedAssociator) -> Any:
    """Wrap a ``LowRankTypedAssociator`` as a trainable ``torch.nn.Module``."""
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
    except ImportError as exc:
        raise ImportError(
            "PyTorch is optional and not installed. Install with: pip install 'neurosymbolic-harness[torch]'"
        ) from exc

    class TorchLowRankAssociator(nn.Module):
        def __init__(self, src: LowRankTypedAssociator) -> None:
            super().__init__()
            self.dim = src.dim
            self.rank = src.rank
            self.readout_dim = src.readout_dim
            self.assoc_p = nn.Parameter(torch.tensor(src.assoc_p, dtype=torch.float32).view(self.rank, self.dim))
            self.assoc_q = nn.Parameter(torch.tensor(src.assoc_q, dtype=torch.float32).view(self.rank, self.dim))
            self.readout_w = nn.Parameter(torch.tensor(src.readout_w, dtype=torch.float32).view(self.readout_dim, self.dim))

        def score_pairs(self, a: Any, b: Any) -> Any:
            """Compute batched low-rank bilinear + cosine affinity for tensors ``(B, dim)``."""
            pa = F.normalize(a @ self.assoc_p.T, dim=-1)
            qb = F.normalize(b @ self.assoc_q.T, dim=-1)
            b_cos = (pa * qb).sum(dim=-1)
            raw_cos = F.cosine_similarity(a, b, dim=-1)
            return 0.55 * raw_cos + 0.45 * b_cos

        def readout(self, pooled: Any) -> Any:
            return torch.tanh(pooled @ self.readout_w.T)

        def export_into(self, target: LowRankTypedAssociator) -> LowRankTypedAssociator:
            target.assoc_p = self.assoc_p.detach().cpu().reshape(-1).tolist()
            target.assoc_q = self.assoc_q.detach().cpu().reshape(-1).tolist()
            target.readout_w = self.readout_w.detach().cpu().reshape(-1).tolist()
            return target

    return TorchLowRankAssociator(associator)
