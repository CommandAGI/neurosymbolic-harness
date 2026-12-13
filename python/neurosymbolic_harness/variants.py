"""Architectural Model-Family Variants (``small`` / ``medium`` / ``large`` — mirror of ``ts/src/variants.ts``)."""
from __future__ import annotations

from typing import Any

from .harness import NeurosymbolicHarness

VARIANT_SPECS: dict[str, dict[str, Any]] = {
    "small": {
        "harness_id": "dick-small-1.0",
        "name": "DICK-small (Symbolic)",
        "dim": 32,
        "rank": 4,
        "hops": 0,
        "neural_weight": 0.0,
        "assoc_threshold": 0.45,
        "confidence_threshold": 0.45,
        "persistent_world": False,
        "default_horizon": 1,
        "auto_induce": False,
    },
    "medium": {
        "harness_id": "dick-medium-1.0",
        "name": "DICK-medium (Neurosymbolic)",
        "dim": 32,
        "rank": 8,
        "hops": 2,
        "neural_weight": 1.0,
        "assoc_threshold": 0.35,
        "confidence_threshold": 0.45,
        "persistent_world": False,
        "default_horizon": 1,
        "auto_induce": True,
    },
    "large": {
        "harness_id": "dick-large-1.0",
        "name": "DICK-large (Recurrent World-Model)",
        "dim": 48,
        "rank": 12,
        "hops": 2,
        "neural_weight": 1.0,
        "assoc_threshold": 0.35,
        "confidence_threshold": 0.45,
        "persistent_world": True,
        "default_horizon": 4,
        "beam_width": 4,
        "auto_induce": True,
    },
}


def create_variant(variant: str, **overrides: Any) -> NeurosymbolicHarness:
    if variant not in VARIANT_SPECS:
        raise ValueError(f"Unknown variant {variant!r}; choose from: {', '.join(VARIANT_SPECS)}")
    cfg = {**VARIANT_SPECS[variant], **overrides}
    return NeurosymbolicHarness(**cfg)
