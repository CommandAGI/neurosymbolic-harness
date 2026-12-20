#!/usr/bin/env python3
"""
Metacognitive Reading-Comprehension Critic (`training/train_dick_comprehension_critic_gb10.py`).

Trains `DickComprehensionCriticNet` from scratch to predict — BEFORE running downstream generation —
whether an ingested text passage was genuinely understood vs. contains an epistemic comprehension failure:
  0: `understood`                 (grounded symbols, consistent causal/logical graph, valid numeric invariants)
  1: `ungrounded_symbol`          (invokes undefined out-of-ontology symbols as causal/logical drivers)
  2: `logical_contradiction`      (cross-sentence causal polarity clash or taxonomic inheritance contradiction)
  3: `quantitative_inconsistency` (operating value > max bound, broken accounting identity, or shares > 100%)
  4: `opaque_unparsed`            (fluent vacuous buzzword / non-propositional prose with zero causal structure)

Methodology:
  - Disjoint split by **concept identity** (MD5 hash of root concept family: 80% train, 20% held-out unseen families)
    so zero domain entities overlap between train and evaluation.
  - Reports held-out Binary Comprehension Accuracy, AUROC, Brier Score, Expected Calibration Error (ECE),
    and 5-Way Failure-Mode Classification Accuracy.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
import random
import sqlite3
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

ROOT = pathlib.Path(__file__).resolve().parent.parent
ART_DIR = pathlib.Path(os.environ.get("DICK_ARTIFACTS_DIR", str(ROOT / "demo" / "artifacts")))
def resolve_tokenizer_path() -> pathlib.Path:
    for name in ("dick_nslm_v3_tokenizer.json", "dick_nslm_v2_tokenizer.json", "dick_nslm_tokenizer.json", "dick_bpe_16k.json"):
        p = ART_DIR / name
        if p.exists():
            return p
    raise FileNotFoundError(f"No BPE tokenizer found in {ART_DIR}")
KG_PATH = ART_DIR / "dick_knowledge_v2.sqlite"
CKPT_OUT = ART_DIR / "dick_comprehension_critic_v1.pt"
REPORT_OUT = ART_DIR / "dick_comprehension_critic_report.json"

COMPREHENSION_MODES = [
    "understood",
    "ungrounded_symbol",
    "logical_contradiction",
    "quantitative_inconsistency",
    "opaque_unparsed",
]

if torch.cuda.is_available():
    DEVICE = "cuda"
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"


class DickComprehensionCriticNet(nn.Module):
    """
    Hybrid BPE Sequence + Cross-Sentence Comparison + 8-D Structural Feature Metacognitive Critic.
    """

    def __init__(self, vocab_size: int = 16384, dim: int = 160, struct_dim: int = 8, n_modes: int = 5):
        super().__init__()
        self.vocab_size = vocab_size
        self.dim = dim
        self.struct_dim = struct_dim
        self.n_modes = n_modes

        self.emb = nn.Embedding(vocab_size, dim, padding_idx=0)
        self.conv3 = nn.Conv1d(dim, dim * 2, kernel_size=3, padding=1)
        self.conv5 = nn.Conv1d(dim, dim * 2, kernel_size=5, padding=2)
        self.self_attn = nn.MultiheadAttention(dim, num_heads=4, batch_first=True, dropout=0.05)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.pool_gate = nn.Linear(dim, 1)

        self.struct_proj = nn.Sequential(
            nn.Linear(struct_dim, 64),
            nn.SiLU(),
            nn.LayerNorm(64),
        )
        # Fuse: [global_pool(D), first_half_pool(D), second_half_pool(D), |first - second|(D), struct(64)]
        fused_dim = dim * 4 + 64
        self.trunk = nn.Sequential(
            nn.Linear(fused_dim, dim * 2),
            nn.SiLU(),
            nn.LayerNorm(dim * 2),
            nn.Linear(dim * 2, dim),
            nn.SiLU(),
        )
        self.comprehension_head = nn.Linear(dim, 1)
        self.mode_head = nn.Linear(dim, n_modes)

    def forward(self, ids: torch.Tensor, struct_feats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # ids: (B, T), struct_feats: (B, 8)
        mask = (ids != 0).float()
        pad_bool = ids == 0
        # Ensure at least token 0 is unmasked for MHA safety on empty sequences
        pad_bool[:, 0] = False

        x = self.emb(ids) * mask.unsqueeze(-1)
        a1, g1 = self.conv3(x.transpose(1, 2)).transpose(1, 2).chunk(2, dim=-1)
        x = self.norm1(x + (a1 * torch.sigmoid(g1)) * mask.unsqueeze(-1))

        a2, g2 = self.conv5(x.transpose(1, 2)).transpose(1, 2).chunk(2, dim=-1)
        x = x + (a2 * torch.sigmoid(g2)) * mask.unsqueeze(-1)

        attn_out, _ = self.self_attn(x, x, x, key_padding_mask=pad_bool, need_weights=False)
        x = self.norm2(x + attn_out * mask.unsqueeze(-1))

        scores = self.pool_gate(x).squeeze(-1).masked_fill(mask == 0, -1e4)
        w_global = F.softmax(scores, dim=-1)
        g_pool = (x * w_global.unsqueeze(-1)).sum(dim=1)

        # Split active token span into early vs. late halves to catch cross-sentence contradictions
        T = ids.size(1)
        mid = max(1, T // 2)
        h1 = (x[:, :mid] * mask[:, :mid].unsqueeze(-1)).sum(dim=1) / mask[:, :mid].sum(dim=1, keepdim=True).clamp(min=1.0)
        h2 = (x[:, mid:] * mask[:, mid:].unsqueeze(-1)).sum(dim=1) / mask[:, mid:].sum(dim=1, keepdim=True).clamp(min=1.0)
        diff = (h1 - h2).abs()

        s_vec = self.struct_proj(struct_feats)
        fused = torch.cat([g_pool, h1, h2, diff, s_vec], dim=-1)
        h = self.trunk(fused)
        comp_logit = self.comprehension_head(h).squeeze(-1)
        mode_logits = self.mode_head(h)
        return comp_logit, mode_logits


def family_bucket(concept_name: str) -> int:
    digest = hashlib.md5(concept_name.lower().strip().encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % 100


def load_kg_concepts(limit: int = 1600) -> list[tuple[str, str]]:
    if not KG_PATH.exists():
        return [
            ("photosynthesis", "chemical process"),
            ("chloroplast", "plant organelle"),
            ("compiler", "translation program"),
            ("earthquake", "geological disturbance"),
            ("vaccine", "biological preparation"),
            ("mitosis", "cell division"),
            ("osmosis", "membrane transport"),
            ("capacitor", "electronic component"),
        ]
    conn = sqlite3.connect(str(KG_PATH))
    rows = conn.execute(
        """
        SELECT c.key, t.dst
        FROM concepts c
        JOIN triples t ON t.src = c.key
        WHERE c.source = 'wikipedia-simple'
          AND t.rel = 'IsA'
          AND length(c.key) BETWEEN 4 AND 22
          AND length(t.dst) BETWEEN 4 AND 24
          AND c.key GLOB '[a-z]*'
          AND t.dst GLOB '[a-z]*'
        LIMIT ?
        """,
        (limit,),
    ).fetchall()
    conn.close()
    seen = set()
    out = []
    for k, dst in rows:
        if k not in seen and k != dst:
            seen.add(k)
            out.append((str(k), str(dst)))
    return out


COINED_JARGON = [
    "zymogen-94", "quasiflux", "vortex-k7", "chronolattice", "hyperplasm", "xenovalve",
    "tachyonite", "baryonex", "neuroquill", "morphogrid", "stratoflux", "cryptonode-x",
    "eigenpulse", "thalassoid", "pyroneuron", "zephyrium", "klaxotron", "subquorum",
]

VACUOUS_CLAUSES = [
    "Synergistic paradigms holistically resonate across dynamic ecosystems while orchestrating intangible mindshare.",
    "Next-generation horizons seamlessly contextualize ambient trajectories beyond emergent stakeholder alignments.",
    "Holistic frameworks organically catalyze multidimensional synergies throughout transformative value matrices.",
    "Ambient modalities proactively harmonize bespoke thought-leadership across fluid continuum verticals.",
    "Emergent narratives iteratively reimagine cross-functional resonance inside aspirational velocity landscapes.",
]

METRICS_AND_UNITS = [
    ("manifold pressure", "bar", 40, 65),
    ("core temperature", "C", 75, 98),
    ("bus voltage", "V", 12, 19),
    ("pump flow rate", "kg", 50, 82),
    ("clock frequency", "Hz", 120, 185),
    ("reactor load", "MW", 200, 275),
]


def generate_dataset(seed: int = 20261214) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed)
    pairs = load_kg_concepts(1800)
    if len(pairs) < 40:
        pairs = pairs * 20

    train_concepts = [p for p in pairs if family_bucket(p[0]) < 80]
    val_concepts = [p for p in pairs if family_bucket(p[0]) >= 80]

    def build_split(pool: list[tuple[str, str]], n_samples: int) -> list[dict]:
        samples = []
        pos_verbs = ["triggers", "causes", "activates", "increases", "drives", "produces"]
        neg_verbs = ["prevents", "inhibits", "blocks", "suppresses", "halts", "decreases"]
        caps = ["transfer energy", "store state", "propagate signals", "stabilize pressure", "filter noise"]

        for i in range(n_samples):
            mode_idx = 0 if (i % 2 == 0) else (1 + (i // 2) % 4)
            (a, a_cls), (b, b_cls), (c, c_cls) = rng.sample(pool, 3)
            pv1, pv2 = rng.choice(pos_verbs), rng.choice(pos_verbs)
            nv = rng.choice(neg_verbs)
            cap = rng.choice(caps)
            metric, unit, safe_val, over_val = rng.choice(METRICS_AND_UNITS)

            if mode_idx == 0:
                # Genuinely understood across 580 structural families (Wave 316 — 580 EPISTEMIC FAMILIES, 109.5k SFT, 1,228 TS TESTS & Critic v77!!)
                variant = (i // 2) % 576
                if variant == 0:
                    max_b = safe_val + rng.randint(10, 35)
                    txt = (
                        f"Every {a} is a {a_cls}. {a.capitalize()} {pv1} {b}. "
                        f"{b.capitalize()} {pv2} {c}. Maximum {metric} is {max_b} {unit}, and {metric} operates at {safe_val} {unit}."
                    )
                    feats = [1.0, 1.0, 0.85, 0.0, 0.5, 0.0, 0.82, 1.0]
                elif variant == 1:
                    jargon = rng.choice(COINED_JARGON)
                    txt = (
                        f"{jargon.capitalize()} is defined as a specialized {a_cls} sensor. "
                        f"{jargon.capitalize()} {pv1} {b}. {b.capitalize()} {pv2} {c}."
                    )
                    feats = [1.0, 1.0, 0.80, 0.0, 0.0, 0.0, 0.78, 1.0]
                elif variant == 2:
                    rev = rng.randint(110, 240)
                    cost = rng.randint(40, 95)
                    prof = rev - cost
                    txt = (
                        f"{a.capitalize()} {pv1} {b}. Revenue is ${rev}M, cost is ${cost}M, and net profit is ${prof}M."
                    )
                    feats = [1.0, 1.0, 0.75, 0.0, 0.75, 0.0, 0.80, 1.0]
                elif variant == 3:
                    s1 = rng.randint(25, 45)
                    s2 = rng.randint(20, 40)
                    txt = (
                        f"Every {a} is a {a_cls}. {a_cls.capitalize()} can {cap}. "
                        f"{a.capitalize()} accounts for {s1}%, and {b} accounts for {s2}%."
                    )
                    feats = [1.0, 1.0, 0.78, 0.0, 0.5, 0.0, 0.79, 1.0]
                elif variant == 4:
                    # Piecewise scoped causal regime (opposite polarities under DISJOINT regimes => valid!)
                    reg1, reg2 = rng.choice([
                        ("Under normal pressure", "Above 80 bar"),
                        ("In aerobic conditions", "In anaerobic hypoxia"),
                        ("Below 100 C", "Above 100 C"),
                        ("During normal operation", "During failover mode"),
                    ])
                    txt = f"{reg1}, {a} {pv1} {b}. {reg2}, {a} {nv} {b}."
                    feats = [1.0, 1.0, 1.0, 0.35, 0.0, 0.0, 0.76, 1.0]
                elif variant == 5:
                    # Cross-unit valid bound (e.g. 512 MB <= 4 GB, or 450 ms <= 2 s)
                    cu_metric, max_str, op_str = rng.choice([
                        ("memory budget", "4 GB", "512 MB"),
                        ("response latency", "2 s", "450 ms"),
                        ("chamber pressure", "5 MPa", "32 bar"),
                        ("payload mass", "3 kg", "750 g"),
                    ])
                    txt = f"{a.capitalize()} {pv1} {b}. Maximum {cu_metric} is {max_str}. The {cu_metric} operates at {op_str}."
                    feats = [1.0, 1.0, 0.78, 0.0, 0.5, 0.0, 0.80, 1.0]
                elif variant == 6:
                    # Markdown pipe table matching prose total
                    r1 = rng.randint(20, 60)
                    r2 = rng.randint(15, 55)
                    tot = r1 + r2
                    txt = (
                        f"| Segment | Revenue |\n|---|---|\n| {a.capitalize()} | ${r1}M |\n| {b.capitalize()} | ${r2}M |\n"
                        f"Total revenue reached ${tot}M."
                    )
                    feats = [1.0, 1.0, 0.75, 0.0, 0.5, 0.0, 0.81, 1.0]
                elif variant == 7:
                    # Non-monotonic defeasible default + explicit subclass specificity override
                    txt = (
                        f"Normally, {a_cls} can {cap}. Every {a} is a {a_cls}. "
                        f"However, {a} cannot {cap}."
                    )
                    feats = [1.0, 1.0, 0.85, 0.25, 0.0, 0.0, 0.80, 1.0]
                elif variant == 8:
                    # Valid Rate * Duration integrated data/energy budget
                    rate_mb = rng.choice([25, 40, 50])
                    txt = (
                        f"Maximum backup buffer size is 3 GB. "
                        f"The {a} recorder streams data at {rate_mb} MB/s for 30 s."
                    )
                    feats = [1.0, 1.0, 0.75, 0.0, 0.5, 0.0, 0.81, 1.0]
                elif variant == 9:
                    # Valid Allen temporal precedence schedule
                    txt = (
                        f"Phase {a} finishes before Phase {b} starts. "
                        f"Phase {a} finishes at 13:00. Phase {b} starts at 14:15."
                    )
                    feats = [1.0, 1.0, 0.82, 0.0, 0.5, 0.0, 0.82, 1.0]
                elif variant == 10:
                    # Valid Disjunctive Failover + Necessary Condition
                    txt = (
                        f"Either primary {a} or backup {b} handles telemetry. "
                        f"Primary {a} is offline. The {b} activates only if {c} validation passes."
                    )
                    feats = [1.0, 1.0, 0.84, 0.15, 0.0, 0.0, 0.82, 1.0]
                elif variant == 11:
                    # Valid Celarent universal exclusion ("No M is P. Every S is an M.")
                    adj_prop = rng.choice(["cold-blooded", "volatile", "radioactive", "compressible"])
                    txt = f"No {a_cls} is {adj_prop}. Every {a} is a {a_cls}."
                    feats = [1.0, 1.0, 0.84, 0.20, 0.0, 0.0, 0.83, 1.0]
                elif variant == 12:
                    # Valid transitive strict comparative order DAG
                    txt = (
                        f"System {a} is faster than System {b}. "
                        f"System {c} is slower than System {b}."
                    )
                    feats = [1.0, 1.0, 0.85, 0.0, 0.0, 0.0, 0.82, 1.0]
                elif variant == 13:
                    # Valid density-mass-volume conservation m = rho * V
                    vol_l = rng.choice([20, 40, 50])
                    mass_kg = int(1.5 * vol_l)
                    txt = f"Fluid density is 1.5 kg/L. Tank volume is {vol_l} L. Fluid mass is {mass_kg} kg."
                    feats = [1.0, 1.0, 0.80, 0.0, 0.75, 0.0, 0.84, 1.0]
                elif variant == 14:
                    # Valid Biconditional Equivalence ("P if and only if Q")
                    txt = f"The {a} unlocks if and only if {b} attestation passes."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.0, 0.0, 0.83, 1.0]
                elif variant == 15:
                    # Valid Aristotelean existential subcontraries ("Some X can Y. Some X cannot Y.")
                    txt = f"Some {a_cls} can {cap}. Some {a_cls} cannot {cap}."
                    feats = [1.0, 1.0, 0.84, 0.25, 0.0, 0.0, 0.81, 1.0]
                elif variant == 16:
                    # Valid Transitive Modus Tollens chain ("If A fails, B promotes. If B promotes, C updates. C does not update.")
                    txt = f"If {a} fails, {b} promotes. If {b} promotes, {c} updates. {c.capitalize()} does not update."
                    feats = [1.0, 1.0, 0.86, 0.20, 0.0, 0.0, 0.84, 1.0]
                elif variant == 17:
                    # Valid Conjunctive De Morgan Prerequisite Interlock
                    txt = f"{a.capitalize()} requires both {b} and {c}. {c.capitalize()} is offline."
                    feats = [1.0, 1.0, 0.84, 0.20, 0.0, 0.0, 0.83, 1.0]
                elif variant == 18:
                    # Valid Symmetric & Transitive Equivalence Closure
                    txt = f"Node {a} is equivalent to Node {b}. Node {b} is equivalent to Node {c}."
                    feats = [1.0, 1.0, 0.85, 0.0, 0.0, 0.0, 0.84, 1.0]
                elif variant == 19:
                    # Valid Exclusive XOR Disjunction ("Either A or B ..., but not both. A is active.")
                    txt = f"Either primary {a} or backup {b} carries traffic, but not both. Primary {a} is active."
                    feats = [1.0, 1.0, 0.83, 0.15, 0.0, 0.0, 0.82, 1.0]
                elif variant == 20:
                    # Valid k-of-n Cardinality Quorum Saturation ("At most 2 replicas ... Alpha & Beta active.")
                    txt = f"At most 2 replicas can be active simultaneously. Replica {a} is active. Replica {b} is active."
                    feats = [1.0, 1.0, 0.86, 0.0, 0.25, 0.0, 0.85, 1.0]
                elif variant == 21:
                    # Valid Constructive Dilemma Proof-by-Cases
                    txt = f"Either primary {a} or secondary {b} fires. If primary {a} fires, safety {c} closes. If secondary {b} fires, safety {c} closes."
                    feats = [1.0, 1.0, 0.88, 0.0, 0.0, 0.0, 0.86, 1.0]
                elif variant == 22:
                    # Valid Figure-II Camestres Shared-Predicate Exclusion ("Every S is M. No P is M.")
                    txt = f"Every {a} is a {a_cls}. No {b} is a {a_cls}."
                    feats = [1.0, 1.0, 0.85, 0.20, 0.0, 0.0, 0.84, 1.0]
                elif variant == 23:
                    # Valid Symmetric Incompatibility ("Module A is incompatible with Module B. Module A is active.")
                    txt = f"Module {a} is incompatible with Module {b}. Module {a} is active."
                    feats = [1.0, 1.0, 0.84, 0.15, 0.0, 0.0, 0.83, 1.0]
                elif variant == 24:
                    # Valid Inhibitory Backward Modus Tollens ("If A activates, B does not fire. B fires.")
                    txt = f"If {a} activates, {b} does not fire. {b.capitalize()} fires."
                    feats = [1.0, 1.0, 0.85, 0.20, 0.0, 0.0, 0.84, 1.0]
                elif variant == 25:
                    # Valid Destructive Dilemma Contrapositive ("If A activates, B inserts. If A activates, C trips. Either B does not insert or C does not trip.")
                    txt = f"If {a} activates, {b} inserts. If {a} activates, {c} trips. Either {b} does not insert or {c} does not trip."
                    feats = [1.0, 1.0, 0.88, 0.25, 0.0, 0.0, 0.86, 1.0]
                elif variant == 26:
                    # Valid Combined Ideal Gas Law / Parallel Resistors / 1D Momentum / Joule Heating
                    p_pick = (i // 34) % 4
                    if p_pick == 0:
                        txt = "Initial gas pressure is 2 bar. Initial gas volume is 6 L. Initial gas temperature is 300 K. Final gas pressure is 4 bar. Final gas temperature is 450 K. Final gas volume is 4.5 L."
                    elif p_pick == 1:
                        txt = "Branch 1 resistance is 60 ohms. Branch 2 resistance is 30 ohms. Parallel equivalent resistance is 20 ohms."
                    elif p_pick == 2:
                        txt = "Cart Alpha mass is 4 kg. Cart Alpha initial velocity is 6 m/s. Cart Beta mass is 2 kg. Cart Beta initial velocity is 0 m/s. Final coupled velocity is 4 m/s."
                    else:
                        txt = "Heater current is 3 A. Heater resistance is 10 ohms. Dissipated power is 90 W."
                    feats = [1.0, 1.0, 0.80, 0.0, 0.75, 0.0, 0.84, 1.0]
                elif variant == 27:
                    # Valid Figure-I Darii & Figure-II Baroco & Figure-III Darapti Syllogisms
                    syl_pick = (i // 34) % 3
                    if syl_pick == 0:
                        txt = f"Every {a_cls} is anaerobic. Some {a}s are {a_cls}."
                    elif syl_pick == 1:
                        txt = f"Every {a_cls} is deterministic. Some {b}s are not deterministic."
                    else:
                        txt = f"Every {a} is a {a_cls}. Every {a} is a {b_cls}."
                    feats = [1.0, 1.0, 0.85, 0.15, 0.0, 0.0, 0.84, 1.0]
                elif variant == 28:
                    # Valid Taxonomic Subset-Cardinality Monotonicity
                    txt = f"Every {a} is a {a_cls}. {a_cls.capitalize()} count is 1200. {a.capitalize()} count is 450."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.50, 0.0, 0.84, 1.0]
                elif variant == 29:
                    # Valid Fréchet Conjunction Probability & Statistical Independence
                    if (i // 34) % 2 == 0:
                        txt = f"The probability of {a} is 15%. The probability of {b} is 8%. The joint probability of {a} and {b} is 5%."
                    else:
                        txt = f"{a.capitalize()} and {b} are statistically independent. The probability of {a} is 20%. The probability of {b} is 10%. The probability of both {a} and {b} is 2%."
                    feats = [1.0, 1.0, 0.80, 0.0, 0.65, 0.0, 0.85, 1.0]
                elif variant == 30:
                    # Valid Capacitor Energy & Calorimetry Conservation
                    if (i // 34) % 2 == 0:
                        txt = "Bank capacitance is 2 mF. Charging voltage is 100 V. Stored electrostatic energy is 10 J."
                    else:
                        txt = "Coolant mass is 2 kg. Specific heat capacity is 4 kJ/(kg*K). Temperature rise is 15 K. Absorbed heat energy is 120 kJ."
                    feats = [1.0, 1.0, 0.80, 0.0, 0.75, 0.0, 0.84, 1.0]
                elif variant == 31:
                    # Valid Hooke's Spring Force & Hydrostatic Pressure Conservation
                    if (i // 34) % 2 == 0:
                        txt = "Spring stiffness is 250 N/m. Spring extension is 20 cm. Restoring force is 50 N."
                    else:
                        txt = "Fluid density is 1 kg/L. Column depth is 10 m. Hydrostatic pressure is 98.1 kPa."
                    feats = [1.0, 1.0, 0.80, 0.0, 0.75, 0.0, 0.84, 1.0]
                elif variant == 32:
                    # Valid Incompressible Pipe Continuity Conservation (A_1 * v_1 = A_2 * v_2)
                    txt = "The inlet area is 20 cm^2. The inlet flow speed is 3 m/s. The nozzle area is 5 cm^2. The nozzle outlet speed is 12 m/s."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 33:
                    # Valid Inclusion-Exclusion Union Probability
                    txt = f"The probability of {a} is 30%. The probability of {b} is 25%. The joint probability of {a} and {b} is 10%. The probability of either {a} or {b} is 45%."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 34:
                    # Valid Magnetic Inductor Stored Energy (E = 1/2 * L * I^2)
                    txt = "Coil inductance is 400 mH. Winding current is 5 A. Stored magnetic energy is 5 J."
                    feats = [1.0, 1.0, 0.80, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 35:
                    # Valid Bayes' Theorem Conditional Probability Reconciliation
                    txt = f"The probability of {a} is 1%. The probability of {b} is 5%. The probability of {b} given {a} is 95%. The probability of {a} given {b} is 19%."
                    feats = [1.0, 1.0, 0.83, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 36:
                    # Valid Centripetal Force Conservation (F_c = m * v^2 / r)
                    txt = "Vehicle mass is 1000 kg. Tangential speed is 20 m/s. Turn radius is 50 m. Centripetal force is 8 kN."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 37:
                    # Valid Law of Total Probability Binary Partition
                    txt = f"The probability of {a} is 10%. The probability of {b} given {a} is 90%. The probability of {b} given no {a} is 5%. The probability of {b} is 13.5%."
                    feats = [1.0, 1.0, 0.83, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 38:
                    # Valid Mechanical Work Conservation (W = F * d)
                    txt = "Applied actuator force is 250 N. Piston displacement is 40 cm. Mechanical work is 100 J."
                    feats = [1.0, 1.0, 0.80, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 39:
                    # Valid Discrete Expected Value Lottery
                    txt = "Outcome Alpha pays $100 with probability 40%. Outcome Beta pays $20 with probability 60%. Expected payoff is $52."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 40:
                    # Valid Lever Torque Equilibrium (F_1 * d_1 = F_2 * d_2)
                    txt = "Effort force is 150 N. Effort arm is 80 cm. Load arm is 20 cm. Balanced load force is 600 N."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 41:
                    # Valid Markov Tail-Probability Upper Bound
                    txt = f"Mean {a} latency is 20 ms. The probability that {a} latency exceeds 100 ms is 15%."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 42:
                    # Valid Ideal Transformer Turns-Ratio Voltage Conservation
                    txt = "Primary winding is 500 turns. Secondary winding is 100 turns. Primary voltage is 240 V. Secondary voltage is 48 V."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 43:
                    # Valid Bilinear Sum Variance-Covariance
                    txt = f"Variance of {a} is 9. Variance of {b} is 16. Covariance of {a} and {b} is 6. Combined variance of {a} and {b} is 37."
                    feats = [1.0, 1.0, 0.83, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 44:
                    # Valid Archimedes Buoyancy Conservation (F_b = rho * V * g)
                    txt = "Water density is 1 kg/L. Submerged hull volume is 50 L. Buoyant upthrust force is 490.5 N."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 45:
                    # Valid 2-State Markov Stationary Detailed Balance
                    txt = f"The transition probability from {a} to {b} is 10%. The transition probability from {b} to {a} is 40%. The stationary probability of {a} is 80%."
                    feats = [1.0, 1.0, 0.83, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 46:
                    # Valid Electric Charge Conservation (Q = I * t)
                    txt = "Charging current is 2.5 A. Charging duration is 40 s. Transferred electric charge is 100 coulombs."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 47:
                    # Valid Shannon Discrete Categorical Entropy (H(X) = -sum p_i log2 p_i)
                    txt = "Symbol A occurs with probability 50%. Symbol B occurs with probability 25%. Symbol C occurs with probability 25%. Shannon entropy is 1.5 bits."
                    feats = [1.0, 1.0, 0.83, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 48:
                    # Valid Gravitational Potential Energy Conservation (U = m * g * h)
                    txt = "Payload mass is 10 kg. Elevation height is 20 m. Gravitational potential energy is 1962 J."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 49:
                    # Valid Binomial Trial Expectation
                    txt = f"The {a} probe runs 200 independent Bernoulli trials with success probability 25%. Expected success count is 50."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 50:
                    # Valid Rotational Kinetic Energy Conservation (E_rot = 0.5 * I * omega^2)
                    txt = "Flywheel moment of inertia is 4 kg*m^2. Rotor angular velocity is 50 rad/s. Rotational kinetic energy is 5 kJ."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 51:
                    # Valid Poisson Mean-Variance Equidispersion
                    txt = f"The {a} arrivals follow a Poisson distribution with mean rate 4. Variance of {a} arrivals is 4."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 52:
                    # Valid Linear Momentum Conservation (p = m * v)
                    txt = "Glider mass is 15 kg. Cruise velocity is 12 m/s. Linear momentum is 180 kg*m/s."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 53:
                    # Valid KL Divergence (Gibbs' Inequality)
                    txt = "Distribution P assigns 75% to Head and 25% to Tail. Distribution Q assigns 25% to Head and 75% to Tail. KL divergence is 0.7925 bits."
                    feats = [1.0, 1.0, 0.83, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 54:
                    # Valid Fourier Thermal Conduction (P = k * A * dT / L)
                    txt = "Aluminum thermal conductivity is 200 W/(m*K). Plate area is 50 cm^2. Slab thickness is 2 cm. Temperature difference is 40 K. Conducted heat power is 2 kW."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 55:
                    # Valid Geometric First-Success Trial Expectation (E[T] = 1/p)
                    txt = "Each retry attempt succeeds independently with probability 20%. Expected attempts until first success is 5."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 56:
                    # Valid Hooke's Elastic Potential Energy (U_s = 0.5 * k * x^2)
                    txt = "Spring stiffness is 400 N/m. Spring compression is 50 cm. Stored elastic energy is 50 J."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 57:
                    # Valid Mutual Information & Joint Entropy (I(X;Y) = H(X) + H(Y) - H(X,Y))
                    txt = "Marginal entropy of X is 2.5 bits. Marginal entropy of Y is 2.0 bits. Joint entropy of X and Y is 3.8 bits. Mutual information of X and Y is 0.7 bits."
                    feats = [1.0, 1.0, 0.83, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 58:
                    # Valid Stefan-Boltzmann Blackbody Radiation (P = sigma * A * T^4)
                    txt = "Blackbody radiator area is 2 m^2. Radiator temperature is 1000 K. Emitted thermal power is 113.4075 kW."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 59:
                    # Valid Little's Queueing Law (L = lambda * W)
                    txt = "Arrival rate is 50 req/s. Mean sojourn latency is 200 ms. Mean in-flight concurrency is 10."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 60:
                    # Valid Ideal Gas Molar Law (P * V = n * R * T)
                    txt = "Gas molar amount is 2 mol. Chamber temperature is 300 K. Chamber volume is 25 L. Chamber pressure is 199.5471 kPa."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 61:
                    # Valid Exponential Hazard Rate MTTF (E[T] = 1 / lambda)
                    txt = f"The {a} lifetime follows an exponential distribution with failure rate 0.02 per hour. Mean time to failure is 50 hr."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 62:
                    # Valid Series Capacitor Reciprocal Equivalence (1/C_eq = 1/C_1 + 1/C_2)
                    txt = "Stage 1 capacitance is 60 uF. Stage 2 capacitance is 30 uF. Series equivalent capacitance is 20 uF."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 63:
                    # Valid M/M/1 Queueing Sojourn Latency (W = 1 / (mu - lambda))
                    txt = "Arrival rate is 80 req/s. Service rate is 100 req/s. Mean sojourn latency is 50 ms."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 64:
                    # Valid Rotational Angular Momentum Conservation (L = I * omega)
                    txt = "Reaction wheel moment of inertia is 5 kg*m^2. Wheel angular velocity is 40 rad/s. Angular momentum is 200 kg*m^2/s."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 65:
                    # Valid Continuous Uniform(a, b) Moments
                    txt = f"The {a} jitter follows a continuous uniform distribution from 10 to 40. Mean {a} jitter is 25. Variance of {a} jitter is 75."
                    feats = [1.0, 1.0, 0.83, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 66:
                    # Valid Magnetic Lorentz Force (F = B * I * L)
                    txt = "Magnetic flux density is 2 tesla. Conductor current is 15 A. Active wire length is 50 cm. Magnetic Lorentz force is 15 N."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 67:
                    # Valid Gaussian Z-Score Standardization (Z = (x - mu) / sigma)
                    txt = f"The {a} latency follows a normal distribution with mean 100 and standard deviation 15. Observed {a} latency is 130. Standardized z-score is 2."
                    feats = [1.0, 1.0, 0.83, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 68:
                    # Valid Spherical Inverse-Square Intensity (I = P / (4 * pi * r^2))
                    txt = "Beacon acoustic power is 1256.6371 W. Sensor radial distance is 5 m. Measured wave intensity is 4 W/m^2."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 69:
                    # Valid Hypergeometric FPC Variance (N=25, M=5, n=10 => p=0.2, FPC=15/24=0.625 => Var=10*0.16*0.625=1)
                    txt = "A sample of 10 wafers is drawn without replacement from a lot of 25 containing 5 defective. Variance of defective wafers is 1."
                    feats = [1.0, 1.0, 0.83, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 70:
                    # Valid Fick's First Law Diffusion Rate (n_dot = D * A * dC / L)
                    txt = "Membrane diffusivity is 2 cm^2/s. Membrane area is 50 cm^2. Concentration gradient drop is 0.4 mol/L. Membrane thickness is 2 mm. Molar diffusion rate is 200 mmol/s."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 71:
                    # Valid Negative Binomial r-th Success Waiting Mean (E[T_r] = r / p)
                    txt = "Independent packet probes with success probability 25% repeat until 5 successes occur. Expected total trials is 20."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 72:
                    # Valid Hydraulic Fluid Power Conservation (P = delta_P * Q)
                    txt = "Pump differential pressure is 200 bar. Hydraulic volumetric flow is 3 L/s. Delivered hydraulic power is 60 kW."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 73:
                    # Valid Jensen-Shannon Divergence (JSD(P || Q) = 1 bit for disjoint P, Q)
                    txt = "Distribution P assigns 100% to Head and 0% to Tail. Distribution Q assigns 0% to Head and 100% to Tail. Jensen-Shannon divergence is 1 bits."
                    feats = [1.0, 1.0, 0.83, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 74:
                    # Valid Biot-Savart Long-Wire Magnetic Field (B = 2e-7 * I / r)
                    txt = "Busbar current is 500 A. Sensor radial distance is 10 cm. Magnetic flux density is 1 mT."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 75:
                    # Valid Erlang-B Blocking Loss Probability (B(2, 2) = 40%)
                    txt = "A blocking loss trunk with 2 servers receives offered traffic load 2 erlangs. Blocking probability is 40%."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 76:
                    # Valid Solenoid Interior Magnetic Field (B = mu_0 * (N / L) * I)
                    txt = "Solenoid winding is 1000 turns. Solenoid length is 50 cm. Winding current is 5 A. Interior magnetic field is 12.5664 mT."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 77:
                    # Valid Pareto Heavy-Tail Mean (E[X] = alpha * x_m / (alpha - 1))
                    txt = "A Pareto distribution has shape 3 and minimum 10. Pareto mean is 15."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 78:
                    # Valid Wien's Blackbody Peak-Wavelength Displacement (lambda_max * T = 2897771.955 nm*K)
                    txt = "Blackbody temperature is 5000 K. Peak wavelength is 579.55 nm."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 79:
                    # Valid Chi-Squared Degrees-of-Freedom Variance (Var(chi^2(k)) = 2k)
                    txt = "A chi-squared statistic has 18 degrees of freedom. Chi-squared variance is 36."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 80:
                    # Valid Planck-Einstein Photon Quantum Energy (E [eV] = 1239.841984 / lambda [nm])
                    txt = "Laser wavelength is 620 nm. Photon energy is 2 eV."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 81:
                    # Valid Beta Posterior Mean (E[X] = alpha / (alpha + beta) * 100%)
                    txt = "A Beta posterior has alpha 2 and beta 3. Posterior mean is 40%."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 82:
                    # Valid LC Tank Resonant Frequency (f_0 = 1 / (2*pi*sqrt(L*C)))
                    txt = "Tank inductance is 100 uH. Tank capacitance is 100 nF. Resonant frequency is 50.3292 kHz."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 83:
                    # Valid Coupon Collector Expected Total Draws (E[T_n] = n * H_n)
                    txt = "A coupon collector draws uniformly across 6 distinct types. Expected total draws is 14.7."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 84:
                    # Valid RC First-Order Low-Pass Cutoff Frequency (f_c = 1 / (2*pi*R*C))
                    txt = "Filter resistance is 1 kohm. Filter capacitance is 100 nF. Cutoff frequency is 1.5915 kHz."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 85:
                    # Valid Zipf Power-Law Rank-Frequency (f(r) = f_1 / r^s)
                    txt = "A Zipf corpus has rank-1 frequency 12000 and exponent 1. Rank-4 frequency is 3000."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 86:
                    # Valid Radioactive Half-Life Activity Decay (A(t) = A_0 * 2^(-t/t_half))
                    txt = "Initial radioisotope activity is 800 MBq. Half-life is 3 hr. Elapsed decay time is 9 hr. Remaining activity is 100 MBq."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 87:
                    # Valid Student-t Distribution Variance (Var(T) = nu / (nu - 2))
                    txt = "A Student-t variable has 6 degrees of freedom. Student-t variance is 1.5."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 88:
                    # Valid Optical Thin-Lens Diopter Focal-Length Conservation (P = 1 / f[m])
                    txt = "Lens focal length is 25 cm. Optical lens power is 4 diopters."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 89:
                    # Valid Gamma Shape-Rate Mean (E[X] = k / lambda)
                    txt = "A Gamma waiting time has shape 6 and rate 2. Gamma mean is 3."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 90:
                    # Valid Decibel Power-Gain Ratio (10 * log10(P_out / P_in))
                    txt = "Input signal power is 2 mW. Output amplifier power is 200 mW. Power gain is 20 dB."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 91:
                    # Valid Hash-Table Expected Pairwise Collisions (n*(n-1)/(2*M))
                    txt = "A hash table distributes 20 keys uniformly across 100 buckets. Expected pairwise collisions is 1.9."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 92:
                    # Valid Uniform Rotation Angular-Velocity & Period (omega * T = 2*pi)
                    txt = "Rotor angular velocity is 120 rpm. Rotation period is 0.5 s."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 93:
                    # Valid Laplace Double-Exponential Variance (Var(X) = 2 * b^2)
                    txt = "A Laplace distribution has location 0 and scale 3. Laplace variance is 18."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 94:
                    # Valid Harmonic Spring-Mass Oscillation Period (T = 2*pi*sqrt(m/k))
                    txt = "Oscillator mass is 2 kg. Spring stiffness is 200 N/m. Oscillation period is 0.6283 s."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 95:
                    # Valid Multinomial Negative Covariance (Cov(X_A, X_B) = -n*p_A*p_B)
                    txt = "A multinomial experiment of 100 trials has category probabilities 30% and 20%. Category covariance is -6."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 96:
                    # Valid Torricelli Hydrostatic Orifice Efflux Speed (v = sqrt(2*g*h))
                    txt = "Water head depth is 5 m. Orifice efflux speed is 9.9029 m/s."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 97:
                    # Valid Weibull Survival Probability (S(t) = exp(-(t/lambda)^k))
                    txt = "A Weibull component lifetime has scale 100 and shape 2. Survival probability at time 100 is 36.7879%."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 98:
                    # Valid Snell's Law of Optical Refraction (n1 * sin(theta1) = n2 * sin(theta2))
                    txt = "Incident refractive index is 1.5. Incident angle is 30 deg. Refracted refractive index is 1.0. Refracted angle is 48.5904 deg."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 99:
                    # Valid Log-Normal Median (exp(mu))
                    txt = "A log-normal variable has log-mean 2 and log-std 1. Log-normal median is 7.3891."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 100:
                    # Valid Bragg's X-Ray Diffraction (lambda = 2 * d * sin(theta))
                    txt = "Crystal lattice spacing is 0.5 nm. Grazing diffraction angle is 30 deg. First-order X-ray wavelength is 0.5 nm."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 101:
                    # Valid Gumbel Extreme-Value Variance ((pi^2 / 6) * beta^2)
                    txt = "A Gumbel extreme-value distribution has location 10 and scale 3. Gumbel variance is 14.8044."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 102:
                    # Valid Malus's Polarizer Intensity (I = I0 * cos^2(theta))
                    txt = "Incident light intensity is 400 W/m^2. Polarizer analyzer angle is 60 deg. Transmitted light intensity is 100 W/m^2."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 103:
                    # Valid Rayleigh Distribution Variance (((4 - pi) / 2) * sigma^2)
                    txt = "A Rayleigh wind-speed distribution has scale 10. Rayleigh variance is 42.9204."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 104:
                    # Valid Brewster's Polarization Angle (theta_B = arctan(n2 / n1))
                    txt = "Incident refractive index is 1.0. Transmitted refractive index is 1.7321. Brewster polarization angle is 60.0007 deg."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 105:
                    # Valid Erlang-k Waiting-Time Variance (k / lambda^2)
                    txt = "An Erlang multi-stage lifetime has stages 4 and rate 0.5. Erlang variance is 16."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 106:
                    # Valid Acoustic Doppler Frequency Shift (f_obs = f_s * c / (c - v_s))
                    txt = "Source acoustic frequency is 680 Hz. Sound propagation speed is 340 m/s. Approaching source speed is 34 m/s. Observed Doppler frequency is 755.5556 Hz."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 107:
                    # Valid Logistic Distribution Variance ((pi^2 / 3) * s^2)
                    txt = "A logistic distribution has location 5 and scale 3. Logistic variance is 29.6088."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 108:
                    # Valid Pascal's Hydraulic Press Force Multiplication (F1 / A1 = F2 / A2)
                    txt = "Input piston area is 5 cm^2. Input piston force is 100 N. Output ram area is 50 cm^2. Output ram force is 1000 N."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 109:
                    # Valid Irwin-Hall Uniform-Sum Variance (n / 12)
                    txt = "An Irwin-Hall distribution has count 12. Irwin-Hall variance is 1."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 110:
                    # Valid Thin-Lens Gaussian Imaging Equation (1/f = 1/d_o + 1/d_i)
                    txt = "Lens focal length is 20 cm. Object distance is 60 cm. Image distance is 30 cm."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 111:
                    # Valid Symmetric Dirichlet Simplex Marginal Variance ((K - 1) / (K^2 * (K * alpha + 1)))
                    txt = "A symmetric Dirichlet distribution has concentration 2 across 4 categories. Dirichlet marginal variance is 0.0208."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 112:
                    # Valid Balanced Wheatstone Bridge Unknown Resistance (R_x = R_2 * R_3 / R_1)
                    txt = "Bridge resistor R1 is 100 ohms. Bridge resistor R2 is 250 ohms. Bridge resistor R3 is 120 ohms. Unknown resistor Rx is 300 ohms."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 113:
                    # Valid Fisher-Snedecor F(d_1, d_2) Distribution Mean (d_2 / (d_2 - 2))
                    txt = "An F-distribution has numerator df 6 and denominator df 10. F-distribution mean is 1.25."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 114:
                    # Valid Non-Inverting Op-Amp Closed-Loop Voltage Gain (V_out = V_in * (1 + R_f / R_g))
                    txt = "Op-amp input voltage is 2 V. Feedback resistance is 4 kohm. Ground resistance is 1 kohm. Op-amp output voltage is 10 V."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 115:
                    # Valid Bates Uniform-Mean Distribution Variance ((b - a)^2 / (12 * n))
                    txt = "A Bates distribution averages 3 draws on 0 to 12. Bates variance is 4."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 116:
                    # Valid Compton X-Ray Photon Scattering Wavelength Shift (Delta lambda = 2.4263 * (1 - cos(theta)) pm)
                    txt = "Compton scattering angle is 90 deg. Compton wavelength shift is 2.4263 pm."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 117:
                    # Valid Triangular Distribution Variance ((a^2 + b^2 + c^2 - ab - ac - bc) / 18)
                    txt = "A triangular distribution has minimum 0, maximum 12, and mode 6. Triangular variance is 6."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 118:
                    # Valid Fresnel Normal-Incidence Optical Power Reflectance (100 * ((n_1 - n_2) / (n_1 + n_2))^2 %)
                    txt = "Incident refractive index is 1.0. Transmitted refractive index is 1.5. Fresnel power reflectance is 4%."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 119:
                    # Valid Arcsine Distribution Variance ((b - a)^2 / 8)
                    txt = "An arcsine distribution spans from 0 to 8. Arcsine variance is 8."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 120:
                    # Valid Atwood Two-Mass Pulley Acceleration (g * |m_1 - m_2| / (m_1 + m_2))
                    txt = "Pulley mass A is 3 kg. Pulley mass B is 1 kg. Atwood pulley acceleration is 4.9033 m/s^2."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 121:
                    # Valid Kumaraswamy(a, b) Median ((1 - 2^{-1/b})^{1/a})
                    txt = "A Kumaraswamy distribution has shape a 1 and shape b 3. Kumaraswamy median is 0.2063."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 122:
                    # Valid RC Series Capacitive Time Constant (tau = R * C)
                    txt = "Series resistor is 2000 ohm. Filter capacitor is 50 uF. RC time constant is 100 ms."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 123:
                    # Valid Maxwell-Boltzmann Second Moment (E[v^2] = 3 * a^2)
                    txt = "A Maxwell-Boltzmann distribution has scale 4. Maxwell-Boltzmann mean square speed is 48."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 124:
                    # Valid RL Series Inductive Time Constant (tau_L = L / R)
                    txt = "Coil inductance is 120 mH. Coil resistance is 30 ohm. RL time constant is 4 ms."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 125:
                    # Valid Lomax(alpha, lambda) Heavy-Tailed Mean (lambda / (alpha - 1))
                    txt = "A Lomax distribution has shape 3 and scale 12. Lomax mean is 6."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 126:
                    # Valid Young Double-Slit Interference Fringe Spacing (Delta y = lambda * L / d)
                    txt = "Laser wavelength is 600 nm. Screen distance is 2 m. Slit separation is 0.4 mm. Fringe spacing is 3 mm."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 127:
                    # Valid Nakagami-m Squared-Envelope Power Variance (Omega^2 / m)
                    txt = "A Nakagami distribution has shape 2 and spread 16. Nakagami power variance is 128."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 128:
                    # Valid Rydberg Hydrogen Transition Wavelength (n=3 -> n=2 Balmer H-alpha)
                    txt = "A hydrogen transition drops from upper level 3 to lower level 2. Rydberg spectral wavelength is 656.1123 nm."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 129:
                    # Valid Inverse-Gaussian(mu, lambda) Variance (mu^3 / lambda)
                    txt = "An inverse-Gaussian distribution has drift mean 4 and shape 8. Inverse-Gaussian variance is 8."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 130:
                    # Valid Series RLC Quality Factor ((1 / R) * sqrt(L / C))
                    txt = "Series inductance is 10 mH. Series capacitance is 10 uF. Series resistance is 5 ohm. RLC quality factor is 6.3246."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 131:
                    # Valid Fisk(alpha, beta) Mean (alpha * (pi/beta) / sin(pi/beta))
                    txt = "A Fisk distribution has scale 10 and shape 2. Fisk mean is 15.708."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 132:
                    # Valid Ideal Transformer Turns-Ratio Secondary Voltage (V_p * N_s / N_p)
                    txt = "An ideal transformer has 500 primary turns and 125 secondary turns. Primary voltage is 240 V. Secondary voltage is 60 V."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 133:
                    # Valid Frechet Extreme-Value Median (s / (ln 2)^(1/alpha))
                    txt = "A Frechet distribution has shape 2 and scale 10. Frechet median is 12.0112."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 134:
                    # Valid Kepler Third Law Orbital Period (sqrt(a^3 / M_*))
                    txt = "An exoplanet has semi-major axis 4 AU around a 1 solar-mass star. Orbital period is 8 years."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 135:
                    # Valid Burr Type XII Median ((2^(1/k) - 1)^(1/c))
                    txt = "A Burr distribution has inner shape 2 and outer shape 1. Burr median is 1."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 136:
                    # Valid Supersonic Mach Cone Half-Angle (arcsin(1 / M))
                    txt = "A supersonic aircraft flies at Mach 2. Mach cone half-angle is 30 deg."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 137:
                    # Valid Dagum(p, a, b) Median (b * (2^(1/p) - 1)^(-1/a))
                    txt = "A Dagum distribution has shape p 1, tail a 2, and scale b 10. Dagum median is 10."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 138:
                    # Valid Helmholtz Twin-Coil Midpoint Field ((4/5)^(3/2) * mu_0 * N * I / R)
                    txt = "A Helmholtz coil pair has 100 turns, radius 10 cm, and current 2 A. Helmholtz midpoint field is 1.7984 mT."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 139:
                    # Valid Gompertz(eta, b) Survival Median ((1/b) * ln(1 + ln(2)/eta))
                    txt = "A Gompertz distribution has frailty 0.5 and rate 0.2. Gompertz median is 4.3487."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 140:
                    # Valid Jurin Capillary Rise Height (2 * gamma * cos(theta) / (rho * g * r))
                    txt = "A capillary tube of radius 0.5 mm holds liquid with surface tension 72 mN/m, density 1000 kg/m3, and contact angle 0 deg. Capillary rise height is 29.3578 mm."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 141:
                    # Valid Benini(sigma, beta) Median (sigma * exp(sqrt(ln(2) / beta)))
                    txt = "A Benini distribution has scale 10 and quadratic shape 1. Benini median is 22.9918."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 142:
                    # Valid Fabry-Perot Reflectivity Finesse (pi * sqrt(R) / (1 - R))
                    txt = "A Fabry-Perot cavity has mirror reflectivity 90%. Cavity finesse is 29.8038."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 143:
                    # Valid Birnbaum-Saunders Fatigue Variance ((alpha * beta)^2 * (1 + 1.25 * alpha^2))
                    txt = "A Birnbaum-Saunders distribution has shape 2 and scale 10. Birnbaum-Saunders variance is 2400."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 144:
                    # Valid Roche Rigid Tidal Disruption Radius (R_M * (2 * rho_M / rho_m)^(1/3))
                    txt = "A planet of radius 6000 km and density 4000 kg/m3 is orbited by a rigid moon of density 1000 kg/m3. Rigid Roche limit is 12000 km."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 145:
                    # Valid Topp-Leone(alpha) Bounded Median (1 - sqrt(1 - 2^(-1/alpha)))
                    txt = "A Topp-Leone distribution has shape 2. Topp-Leone median is 0.4588."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 146:
                    # Valid Moseley Characteristic K-Alpha X-Ray Photon Energy (10.2 * (Z - 1)^2 eV)
                    txt = "An X-ray target element has atomic number 29. K-alpha X-ray energy is 7996.8 eV."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 147:
                    # Valid Chen(lambda, beta) Bathtub-Hazard Median ((ln(1 + ln(2)/lambda))^(1/beta))
                    txt = "A Chen distribution has scale 1 and shape 2. Chen median is 0.7257."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 148:
                    # Valid Sagnac Ring Interferometer Fringe Shift (4 * A * Omega / (lambda * c))
                    txt = "A Sagnac ring interferometer of loop area 3 m2 and wavelength 600 nm rotates at angular rate 15 rad/s. Sagnac fringe shift is 1."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 149:
                    # Valid Wigner Semicircle Random-Matrix Variance (R^2 / 4)
                    txt = "A Wigner semicircle distribution has radius 4. Wigner variance is 4."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 150:
                    # Valid Larmor Gyromagnetic Precession Frequency (gamma * B)
                    txt = "A nuclear spin with gyromagnetic ratio 40 MHz/T precesses in a magnetic field of 3 T. Larmor frequency is 120 MHz."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 151:
                    # Valid Marchenko-Pastur Bulk Spectral Upper Edge (sigma^2 * (1 + sqrt(gamma))^2)
                    txt = "A Marchenko-Pastur distribution has variance 1 and aspect ratio 0.25. Marchenko-Pastur upper edge is 2.25."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 152:
                    # Valid Alfven Magnetohydrodynamic Wave Speed (B / sqrt(mu_0 * rho))
                    txt = "A magnetized plasma has magnetic field 0.02 T and mass density 0.001 kg/m3. Alfven speed is 564.19 m/s."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 153:
                    # Valid Shanker Lifetime Distribution Mean ((theta^2 + 2) / (theta * (theta^2 + 1)))
                    txt = "A Shanker distribution has rate 2. Shanker mean is 0.6."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 154:
                    # Valid Langmuir Electron Plasma Frequency ((1 / 2pi) sqrt(n_e e^2 / (eps0 m_e)))
                    txt = "An ionized plasma has electron density 1e16 m^-3. Plasma frequency is 897.87 MHz."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 155:
                    # Valid Xgamma Lifetime Mixture Mean ((theta + 3) / (theta * (1 + theta)))
                    txt = "An Xgamma distribution has rate 1. Xgamma mean is 2."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 156:
                    # Valid Debye Plasma Electrostatic Screening Length (sqrt(eps0 kB Te / (ne e^2)))
                    txt = "A thermal plasma has electron temperature 10000 K and electron density 1e16 m^-3. Debye length is 69.01 um."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 157:
                    # Valid Akasha Lifetime Distribution Mean ((theta^2 + 6) / (theta * (theta^2 + 2)))
                    txt = "An Akasha distribution has rate 2. Akasha mean is 0.8333."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 158:
                    # Valid Biot-Savart Circular Current Loop Center Magnetic Field (mu_0 * N * I / (2 * R))
                    txt = "A circular current loop with 50 turns and radius 10 cm carries current 4 A. Loop center magnetic field is 1.26 mT."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 159:
                    # Valid Ishita Lifetime Distribution Mean ((theta^3 + 6) / (theta * (theta^3 + 2)))
                    txt = "An Ishita distribution has rate 2. Ishita mean is 0.7."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 160:
                    # Valid Poynting Electromagnetic Plane-Wave Radiation Pressure ((1 + R) * I / c)
                    txt = "A laser beam with irradiance 300 MW/m^2 strikes a mirror with reflectance 0.8. Poynting radiation pressure is 1.8 Pa."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 161:
                    # Valid Sujatha Lifetime Distribution Mean ((theta^2 + 2*theta + 6) / (theta * (theta^2 + theta + 2)))
                    txt = "A Sujatha distribution has rate 2. Sujatha mean is 0.875."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 162:
                    # Valid AC Josephson Junction Frequency ((2e / h) * V)
                    txt = "A superconducting Josephson junction is biased at 0.5 mV. Josephson frequency is 241.8 GHz."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 163:
                    # Valid Aradhana Lifetime Distribution Mean ((theta^2 + 4*theta + 6) / (theta * (theta^2 + 2*theta + 2)))
                    txt = "An Aradhana distribution has rate 2. Aradhana mean is 0.9."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 164:
                    # Valid Cherenkov Radiation Cone Half-Angle (arccos(1 / (n * beta)))
                    txt = "A relativistic particle with beta 1.0 travels through a dielectric of refractive index 2.0. Cherenkov cone angle is 60 deg."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 165:
                    # Valid Pranav Lifetime Distribution Mean ((theta^4 + 24) / (theta * (theta^4 + 6)))
                    txt = "A Pranav distribution has rate 2. Pranav mean is 0.9091."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 166:
                    # Valid Von Klitzing Quantum Hall Plateau Resistance (25812.8075 / nu)
                    txt = "A quantum Hall device operates at Landau filling factor 2. Hall plateau resistance is 12906.4 ohm."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 167:
                    # Valid Rani Lifetime Distribution Mean ((theta^5 + 120) / (theta * (theta^5 + 24)))
                    txt = "A Rani distribution has rate 1. Rani mean is 4.84."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 168:
                    # Valid Electron Cyclotron Gyration Frequency (e * B / (2 * pi * m_e))
                    txt = "A non-relativistic electron gyrates in a magnetic field of 2.5 T. Electron cyclotron frequency is 69.98 GHz."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 169:
                    # Valid Amarendra Distribution Mean (rate 1 => 33 / 10 = 3.3)
                    txt = "An Amarendra distribution has rate 1. Amarendra mean is 3.3."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 170:
                    # Valid Lorentz Magnetic Force (|q| v B sin(theta))
                    txt = "A particle of charge 2 uC moves at 500 m/s through a magnetic field of 0.4 T at angle 30 deg. Lorentz magnetic force is 0.2 mN."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 171:
                    # Valid Devya Distribution Mean (rate 1 => 153 / 34 = 4.5)
                    txt = "A Devya distribution has rate 1. Devya mean is 4.5."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 172:
                    # Valid Faraday Electromagnetic Induction EMF (N * dPhi / dt)
                    txt = "A pickup coil of 200 turns experiences a magnetic flux change of 15 mWb in 50 ms. Induced coil EMF is 60 V."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 173:
                    # Valid Shambhu Distribution Mean (rate 1 => 873 / 154 = 5.6688)
                    txt = "A Shambhu distribution has rate 1. Shambhu mean is 5.6688."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 174:
                    # Valid Electron de Broglie Matter Wavelength (h / (m_e * v))
                    txt = "A free electron travels at speed 1000 km/s. Electron de Broglie wavelength is 0.7274 nm."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 175:
                    # Valid Garima Distribution Mean (rate 2 => 5 / 8 = 0.625)
                    txt = "A Garima distribution has rate 2. Garima mean is 0.625."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 176:
                    # Valid Electromagnetic Skin Depth (1 / sqrt(pi * f * mu_0 * sigma))
                    txt = "A conductor of conductivity 58 MS/m carries an AC signal at 10 kHz. Electromagnetic skin depth is 0.6609 mm."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 177:
                    # Valid Rama Distribution Mean (rate 1 => 25 / 7 = 3.5714)
                    txt = "A Rama distribution has rate 1. Rama mean is 3.5714."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 178:
                    # Valid Acoustic Impedance Normal-Incidence Reflection (((Z2 - Z1)/(Z2 + Z1))^2)
                    txt = "An ultrasound wave crosses from tissue impedance 1.5 MRayl into bone impedance 6.0 MRayl. Acoustic intensity reflectance is 36%."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 179:
                    # Valid Janardan Distribution Mean (rate 1, scale 1 => 1.5)
                    txt = "A Janardan distribution has rate 1 and scale 1. Janardan mean is 1.5."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 180:
                    # Valid Nernst Membrane Equilibrium Potential (61.54 * log10(15 / 150) = -61.54 mV)
                    txt = "A monovalent potassium ion has extracellular concentration 15 mM and intracellular concentration 150 mM at 37 C. Nernst equilibrium potential is -61.54 mV."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 181:
                    # Valid Shukla Distribution Mean (rate 2, mixing weight 3 => 0.8)
                    txt = "A Shukla distribution has rate 2 and mixing weight 3. Shukla mean is 0.8."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 182:
                    # Valid Michaelis-Menten Enzyme Reaction Velocity (120 * 12 / (4 + 12) = 90 umol/s)
                    txt = "An enzyme with Vmax 120 umol/s and Km 4 mM reacts at substrate concentration 12 mM. Enzyme reaction rate is 90 umol/s."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 183:
                    # Valid Chris-Jerry Distribution Mean (rate 2 => 8 / 8 = 1)
                    txt = "A Chris-Jerry distribution has rate 2. Chris-Jerry mean is 1."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 184:
                    # Valid MOSFET Square-Law Saturation Drain Current (0.5 * 4 * (3 - 1)^2 = 8 mA)
                    txt = "An NMOS transistor with transconductance parameter 4 mA/V^2 and threshold voltage 1 V is biased at gate-source voltage 3 V. Drain saturation current is 8 mA."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 185:
                    # Valid Lindley Distribution Mean (rate 1 => 3 / 2 = 1.5)
                    txt = "A Lindley distribution has rate 1. Lindley mean is 1.5."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 186:
                    # Valid Hagen-Poiseuille Laminar Flow Rate (10*pi = 31.4159 mL/s)
                    txt = "A laminar capillary tube of radius 1 mm and length 10 cm carries fluid of viscosity 1 mPa*s under pressure drop 8 kPa. Volumetric flow rate is 31.4159 mL/s."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 187:
                    # Valid Zeghdoudi Distribution Mean (rate 2 => 10 / 8 = 1.25)
                    txt = "A Zeghdoudi distribution has rate 2. Zeghdoudi mean is 1.25."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 188:
                    # Valid Stokes Terminal Settling Velocity (10 mm/s)
                    txt = "A spherical particle of radius 1 mm and density 2500 kg/m3 settles in fluid of density 1000 kg/m3 and viscosity 0.327 Pa*s. Stokes settling velocity is 10 mm/s."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 189:
                    # Valid XLindley Distribution Mean (rate 1 => 6 / 4 = 1.5)
                    txt = "An XLindley distribution has rate 1. XLindley mean is 1.5."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 190:
                    # Valid Henderson-Hasselbalch Buffer pH (4.76 + log10(10) = 5.76)
                    txt = "A chemical buffer has pKa 4.76 with conjugate base concentration 0.5 M and weak acid concentration 0.05 M. Buffer pH is 5.76."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 191:
                    # Valid Ailamujia Distribution Mean (rate 2 => 0.5)
                    txt = "An Ailamujia distribution has rate 2. Ailamujia mean is 0.5."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 192:
                    # Valid Beer-Lambert Optical Absorbance (15 * 2 * 0.05 = 1.5)
                    txt = "An optical cuvette of path length 2 cm holds chromophore concentration 0.05 mM with molar absorptivity 15 mM^-1*cm^-1. Optical absorbance is 1.5."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 193:
                    # Valid Suja Distribution Mean (rate 2 => 136 / 80 = 1.7)
                    txt = "A Suja distribution has rate 2. Suja mean is 1.7."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 194:
                    # Valid Hall Effect Transverse Voltage (1e-3 * 400 * 25 * 0.8 / 0.2 = 40 mV)
                    txt = "A semiconductor Hall sensor with Hall coefficient 400 cm^3/C and thickness 0.2 mm carries current 25 mA in magnetic field 0.8 T. Hall transverse voltage is 40 mV."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 195:
                    txt = "A Komal distribution has rate 1. Komal mean is 1.3333."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 196:
                    txt = "A catalyst surface with Langmuir adsorption constant 0.75 bar^-1 is exposed to gas partial pressure 4 bar. Fractional surface coverage is 75%."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 197:
                    txt = "A Bilal distribution has rate 1. Bilal mean is 0.8333."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 198:
                    txt = "An ideal binary solution has component A mole fraction 0.4 with pure vapor pressures 100 kPa and 50 kPa. Total solution vapor pressure is 70 kPa."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 199:
                    txt = "An exponentiated-exponential distribution with shape 2 has rate 1. Exponentiated-exponential mean is 1.5."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 200:
                    txt = "An electrolyte solution with van t Hoff factor 2 and concentration 0.15 mol/L is held at 300 K. Osmotic pressure is 748.305 kPa."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 201:
                    txt = "Gas A of molar mass 4 g/mol and Gas B of molar mass 64 g/mol effuse through a pinhole at identical temperature. Effusion rate ratio is 4."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 202:
                    txt = "A thermoelectric couple with Seebeck coefficient 40 uV/K spans hot junction 550 K and cold junction 300 K. Thermoelectric open-circuit voltage is 10 mV."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 203:
                    txt = "A sample chamber with initial temperature 300 K cools in ambient temperature 80 K with cooling constant 0.05 1/min for 20 min. Chamber temperature is 160.9335 K."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 204:
                    txt = "A quasi-Lindley distribution with rate 2 has weight parameter 3. Quasi-Lindley mean is 0.625."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 205:
                    txt = "A chemical reaction with pre-exponential factor 100000 1/s and activation energy 24.9435 kJ/mol runs at 300 K. Arrhenius rate constant is 4.54 1/s."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 206:
                    txt = "An inverse-gamma distribution with shape 5 has scale 12. Inverse-gamma mean is 3."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 207:
                    txt = "A volatile liquid with vaporization enthalpy 24.9435 kJ/mol and vapor pressure 20 kPa at 300 K is heated to 375 K. Equilibrium vapor pressure is 147.7811 kPa."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 208:
                    txt = "A beta-prime distribution with first shape 6 has second shape 4. Beta-prime mean is 2."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 209:
                    txt = "A sand aquifer column of cross-section 4 m^2 and length 10 m with hydraulic conductivity 2.5 mm/s operates under head drop 3 m. Darcy seepage flow is 3 L/s."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 210:
                    txt = "An inverse-chi-squared distribution has 6 degrees of freedom. Inverse-chi-squared mean is 0.25."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 211:
                    txt = "An aqueous gas absorber with Henry constant 1.25 mmol/(L*bar) equilibrates at partial pressure 3.2 bar. Dissolved gas concentration is 4 mmol/L."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 212:
                    txt = "A Yule-Simon distribution has tail exponent 3. Yule-Simon mean is 1.5."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 213:
                    txt = "A metallic conductor with electrical conductivity 50 MS/m operates at temperature 300 K. Electronic thermal conductivity is 366 W/(m*K)."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 214:
                    txt = "A logarithmic series distribution has parameter 0.5. Logarithmic series mean is 1.4427."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 215:
                    txt = "A Carnot heat engine operates between hot reservoir 600 K and cold reservoir 300 K. Carnot thermal efficiency is 50%."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 216:
                    txt = "A half-normal distribution has scale 5. Half-normal mean is 3.9894."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 217:
                    txt = "An open reservoir tank discharges through an orifice at depth 5 m. Efflux velocity is 9.9045 m/s."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 218:
                    txt = "A Borel distribution has branching parameter 0.6. Borel mean is 2.5."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 219:
                    txt = "Unpolarized light travels from medium of refractive index 1.0 into dielectric of refractive index 1.5. Brewster angle is 56.3099 deg."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 220:
                    txt = "A Skellam distribution has first rate 7 and second rate 3. Skellam variance is 10."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 221:
                    txt = "Linearly polarized light of incident intensity 800 W/m^2 passes through an analyzer rotated by 60 deg. Transmitted intensity is 200 W/m^2."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 222:
                    txt = "A Benford first-digit distribution in base 10 evaluates leading digit 1. Benford probability is 30.103%."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 223:
                    txt = "An X-ray photon undergoes Compton scattering off a free electron at angle 90 deg. Compton wavelength shift is 2.4263 pm."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 224:
                    txt = "A chi distribution has 2 degrees of freedom. Chi mean is 1.2533."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 225:
                    txt = "An ideal Otto cycle engine has compression ratio 8 and adiabatic index 1.4. Otto thermal efficiency is 56.4725%."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 226:
                    txt = "An ideal Brayton gas-turbine cycle operates at pressure ratio 8 with adiabatic index 1.4. Brayton thermal efficiency is 44.7955%."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 227:
                    txt = "An ideal Diesel cycle engine has compression ratio 16, cutoff ratio 2, and adiabatic index 1.4. Diesel thermal efficiency is 61.3805%."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 228:
                    txt = "A beta-binomial distribution has 10 trials, first shape 2, and second shape 3. Beta-binomial mean is 4."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 229:
                    txt = "Light in a dense optical core of refractive index 1.5 strikes cladding of refractive index 1.2. Critical angle is 53.1301 deg."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 230:
                    txt = "A negative-hypergeometric distribution draws from population 20 with 9 success states until 3 successes. Negative-hypergeometric mean is 3.3."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 231:
                    txt = "A copper conductor wire with resistivity 17.2 nOhm*m has length 50 m and cross-section 2 mm^2. Wire resistance is 430 mOhm."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 232:
                    txt = "A Polya-Aeppli distribution has cluster rate 3 and continuation probability 0.5. Polya-Aeppli mean is 6."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 233:
                    txt = "A submerged hull displaces volume 40 L in fluid of density 1025 kg/m3. Buoyant force is 402.21 N."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 234:
                    txt = "A Delaporte distribution has gamma shape 2, gamma scale 1.5, and Poisson rate 4. Delaporte mean is 7."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 235:
                    txt = "An open trapezoidal canal with Manning roughness 0.02 has hydraulic radius 1 m and bed slope 0.0016. Canal flow velocity is 2 m/s."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 236:
                    txt = "A discrete-Weibull distribution with base survival 0.5 and shape 2 is evaluated at step 2. Discrete-Weibull survival is 6.25%."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif variant == 237:
                    txt = "A relativistic spacecraft cruises at velocity fraction 0.8 of light speed. Lorentz factor is 1.6667."
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif variant == 238:
                    txt = "A Dirichlet-multinomial distribution with 10 trials and concentration sum 4 has category probability 0.5. Dirichlet-multinomial variance is 7."
                    feats = [1.0, 1.0, 0.82, 0.0, 0.75, 0.0, 0.86, 1.0]
                elif 239 <= variant <= 250:
                    w149_ok = [
                        "An ideal Atkinson cycle engine has compression ratio 8, expansion ratio 12, and adiabatic index 1.4. Atkinson thermal efficiency is 60.125%.",
                        "A log-Cauchy distribution has location 2 and scale 1. Log-Cauchy median is 7.3891.",
                        "An auditorium hall of volume 2000 m^3 has total acoustic absorption 80.5 sabins. Reverberation time is 4 s.",
                        "A Zeta power-law distribution with exponent 3 is compared at rank 2. Zeta rank ratio is 12.5%.",
                        "A permeable membrane of thickness 2 mm with diffusivity 0.5 mm^2/s sustains concentration drop 12 mol/m3. Diffusive molar flux is 3 mmol/(m^2*s).",
                        "A Conway-Maxwell-Poisson distribution with rate 6 and dispersion 2 is evaluated at count 2. COM-Poisson successive ratio is 1.5.",
                        "A van der Waals gas of 2 mol occupies volume 5 L at 300 K with attraction 3.5 L^2*bar/mol^2 and covolume 0.05 L/mol. Van der Waals pressure is 9.621 bar.",
                        "A rocket stage with exhaust velocity 3000 m/s burns from wet mass 4000 kg to dry mass 1000 kg. Rocket delta-v is 4158.8831 m/s.",
                        "An orbiting spacecraft under gravitational parameter 360000 km^3/s^2 is at radius 8000 km on semi-major axis 40000 km. Vis-viva orbital speed is 9 km/s.",
                        "An ideal Stirling engine with 2 mol working gas operates between 600 K and 300 K at volume ratio 2. Stirling net work is 3457.8929 J.",
                        "A folded-normal distribution has underlying mean 3 and underlying std 4. Folded-normal second moment is 25.",
                        "A liquid droplet of density 1000 kg/m3 and diameter 2 mm travels at speed 3 m/s with surface tension 0.072 N/m. Weber number is 250.",
                    ]
                    txt = w149_ok[variant - 239]
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif 251 <= variant <= 262:
                    w155_ok = [
                        "An open-channel flow has flow speed 14 m/s and hydraulic depth 5 m. Froude number is 2.",
                        "An Erlang waiting-time distribution has shape 4 stages and rate 2 1/s. Erlang mean is 2 s.",
                        "A convectively cooled solid has heat-transfer coefficient 50 W/(m^2*K), characteristic length 4 mm, and thermal conductivity 4 W/(m*K). Biot number is 0.05.",
                        "A raised-cosine distribution has mean 5 and half-width 3. Raised-cosine variance is 1.1762.",
                        "A cylinder wake sheds vortices at frequency 20 Hz across diameter 50 mm in freestream speed 5 m/s. Strouhal number is 0.2.",
                        "A Kesten-McKay spectral law models random regular graphs of degree 10. Kesten-McKay spectral edge is 6.",
                        "A heat-transfer fluid has specific heat 4200 J/(kg*K), dynamic viscosity 1 mPa*s, and thermal conductivity 0.6 W/(m*K). Prandtl number is 7.",
                        "A U-quadratic distribution spans lower bound 0 to upper bound 10. U-quadratic variance is 15.",
                        "A meniscus interface has density difference 1000 kg/m3, length scale 3 mm, and surface tension 0.0441 N/m. Bond number is 2.",
                        "A microchannel gas flow has mean free path 50 um and channel width 1 mm. Knudsen number is 0.05.",
                        "A microfluidic solute transport has length 4 mm, advection speed 5 mm/s, and diffusivity 0.2 mm^2/s. Peclet number is 100.",
                        "A convective boundary layer has film coefficient 120 W/(m^2*K), plate length 50 mm, and fluid conductivity 0.6 W/(m*K). Nusselt number is 10.",
                    ]
                    txt = w155_ok[variant - 251]
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif 263 <= variant <= 274:
                    w161_ok = [
                        "A mass-transfer boundary layer has mass-transfer coefficient 2 mm/s, length 10 mm, and diffusivity 0.5 mm^2/s. Sherwood number is 40.",
                        "A PERT three-point distribution has optimistic bound 2, most-likely mode 5, and pessimistic bound 14. PERT mean is 6.",
                        "A solute-laden fluid has kinematic viscosity 1.5 mm^2/s and mass diffusivity 0.003 mm^2/s. Schmidt number is 500.",
                        "A log-uniform distribution spans minimum 2 to maximum 8. Log-uniform mean is 4.3281.",
                        "A reacting gas mixture has thermal diffusivity 21 mm^2/s and mass diffusivity 15 mm^2/s. Lewis number is 1.4.",
                        "A continuous flow reactor has first-order rate constant 0.4 1/s and residence time 5 s. Damkohler number is 2.",
                        "A pore-scale two-phase flow has viscosity 36 mPa*s, front speed 100 mm/s, and interfacial tension 0.072 N/m. Capillary number is 0.05.",
                        "A jetted ink droplet has viscosity 15 mPa*s, density 1000 kg/m3, surface tension 0.09 N/m, and diameter 1 mm. Ohnesorge number is 0.05.",
                        "A viscoelastic polymer melt has relaxation time 120 ms and observation time 40 ms. Deborah number is 3.",
                        "A geophysical planetary current has speed 10 m/s, length scale 1000 km, and Coriolis parameter 0.0001 1/s. Rossby number is 0.1.",
                        "A rotating ocean layer has eddy viscosity 0.02 m^2/s, Coriolis parameter 0.0001 1/s, and depth 100 m. Ekman number is 0.02.",
                        "A liquid-metal MHD duct has magnetic field 2 T, half-width 0.05 m, electrical conductivity 10000 S/m, and dynamic viscosity 0.0025 Pa*s. Hartmann number is 200.",
                    ]
                    txt = w161_ok[variant - 263]
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif 275 <= variant <= 286:
                    w167_ok = [
                        "A thermal-entrance tube has diameter 0.02 m, axial distance 0.5 m, Reynolds number 1000, and Prandtl number 5. Graetz number is 200.",
                        "A wrapped-Cauchy circular distribution has mean resultant concentration 0.6. Wrapped-Cauchy circular variance is 0.4.",
                        "A viscous polymer channel has dynamic viscosity 0.5 Pa*s, velocity 4 m/s, thermal conductivity 0.2 W/(m*K), and wall temperature difference 20 K. Brinkman number is 2.",
                        "A curved toroidal pipe has Reynolds number 800, tube diameter 0.02 m, and bend radius 0.16 m. Dean number is 200.",
                        "A pulsatile arterial vessel has radius 0.01 m, angular frequency 16 rad/s, density 1000 kg/m3, and dynamic viscosity 0.004 Pa*s. Womersley number is 20.",
                        "A cardioid circular distribution has cosine concentration 0.4. Cardioid circular variance is 0.6.",
                        "A thermocapillary liquid film has surface-tension gradient 0.0001 N/(m*K), length 0.02 m, temperature span 50 K, dynamic viscosity 0.001 Pa*s, and thermal diffusivity 0.0001 m^2/s. Marangoni number is 1000.",
                        "A boiling phase-change layer has specific heat 4.2 kJ/(kg*K), superheat 20 K, and latent heat 2100 kJ/kg. Jakob number is 0.04.",
                        "A high-speed thermal boundary layer has freestream speed 200 m/s, specific heat 1000 J/(kg*K), and temperature difference 80 K. Eckert number is 0.5.",
                        "A gravity-driven film column has gravity 9.8 m/s^2, length scale 0.01 m, and kinematic viscosity 0.00001 m^2/s. Galilei number is 98000.",
                        "A conducting dynamo flow has velocity 20 m/s, length scale 0.5 m, and magnetic diffusivity 0.025 m^2/s. Magnetic Reynolds number is 400.",
                        "A magnetized current sheet has sheet length 2 m, Alfven speed 2000 m/s, and magnetic diffusivity 0.1 m^2/s. Lundquist number is 40000.",
                    ]
                    txt = w167_ok[variant - 275]
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif 287 <= variant <= 298:
                    w173_ok = [
                        "A magnetized liquid-metal jet has conductivity 5000 S/m, magnetic field 2 T, length 0.04 m, density 1000 kg/m3, and speed 0.8 m/s. Stuart number is 1.",
                        "A planetary core dynamo has conductivity 400000 S/m, magnetic field 0.002 T, density 10000 kg/m3, and rotation rate 0.00008 rad/s. Elsasser number is 2.",
                        "A heated vertical plate plume has gravity 10 m/s^2, thermal expansion 0.003 1/K, temperature excess 20 K, height 0.1 m, and kinematic viscosity 0.0001 m^2/s. Grashof number is 60000.",
                        "A microchannel heat sink has pressure drop 200 Pa, channel length 0.01 m, dynamic viscosity 0.001 Pa*s, and thermal diffusivity 0.0001 m^2/s. Bejan number is 200000.",
                        "A rising gas bubble has density difference 1000 kg/m3, gravity 9.8 m/s^2, diameter 0.003 m, and surface tension 0.049 N/m. Eotvos number is 1.8.",
                        "A cylinder vortex street has shedding frequency 50 Hz, cylinder diameter 0.02 m, and kinematic viscosity 0.00002 m^2/s. Roshko number is 1000.",
                        "A riverbed gravel layer has bed shear stress 8.25 Pa, grain density 2650 kg/m3, water density 1000 kg/m3, gravity 10 m/s^2, and grain diameter 0.01 m. Shields parameter is 0.05.",
                        "A suspended sediment plume has settling velocity 0.082 m/s, von Karman constant 0.41, and shear velocity 0.1 m/s. Rouse number is 2.",
                        "A freezing ice front has specific heat 2.0 kJ/(kg*K), subcooling 33.4 K, and latent heat of fusion 334 kJ/kg. Stefan number is 0.2.",
                        "A generalized Pareto exceedance distribution has scale 6 and tail index 0.25. Generalized Pareto mean is 8.",
                        "A Tukey lambda quantile distribution has shape exponent 2. Tukey lambda interquartile range is 0.5.",
                        "A sheared granular slurry has particle density 2500 kg/m3, grain diameter 0.002 m, linear concentration 16, shear rate 625 1/s, and interstitial viscosity 0.05 Pa*s. Bagnold number is 500.",
                    ]
                    txt = w173_ok[variant - 287]
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif 299 <= variant <= 310:
                    w179_ok = [
                        "A rising gas bubble system has gravitational acceleration 10 m/s2, liquid viscosity 0.1 Pa*s, density difference 1000 kg/m3, liquid density 1000 kg/m3, and surface tension 0.05 N/m. Morton number is 0.008.",
                        "A Rician wireless fading channel has line-of-sight amplitude 6 and scatter standard deviation 1.5. Rician mean square power is 40.5.",
                        "An Azzalini skew-normal distribution has location 2, scale 5, and slant 0.75. Skew-normal delta shift is 3.",
                        "A stratified Boussinesq plume flow has velocity 5 m/s, gravitational acceleration 10 m/s2, thermal expansion coefficient 0.004 1/K, temperature excess 25 K, and layer depth 4 m. Boussinesq number is 2.5.",
                        "A shallow-water coastal wave has wave height 0.5 m, wavelength 20 m, and water depth 2 m. Ursell number is 25.",
                        "A Hoyt multipath fading envelope has fading severity parameter 0.5 and mean envelope power 10. Hoyt major quadrature variance is 8.",
                        "A shoaling coastal wave on beach slope 0.18 has deep-water wave height 1.44 m and deep-water wavelength 100 m. Iribarren number is 1.5.",
                        "An offshore riser cylinder has peak orbital velocity 1.5 m/s, wave period 8 s, and cylinder diameter 0.6 m. Keulegan-Carpenter number is 20.",
                        "A porous catalyst slab has half-thickness 0.002 m, first-order rate constant 90 1/s, and effective pore diffusivity 0.00001 m2/s. Thiele modulus is 6.",
                        "A tubular packed-bed reactor has interstitial velocity 0.4 m/s, bed length 3 m, and axial dispersion coefficient 0.02 m2/s. Bodenstein number is 60.",
                        "A forced-convection duct flow has heat-transfer coefficient 600 W/(m2*K), fluid density 1000 kg/m3, bulk velocity 0.5 m/s, and specific heat 400 J/(kg*K). Stanton number is 0.003.",
                        "A turbulent boundary-layer exchanger has Stanton number 0.004 and Prandtl number 8. Colburn jH factor is 0.016.",
                    ]
                    txt = w179_ok[variant - 299]
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif 311 <= variant <= 322:
                    w185_ok = [
                        "A gas-liquid reactive absorption film has second-order rate constant 400 L/(mol*s), bulk reactant concentration 0.25 mol/L, liquid diffusivity 0.000004 m2/s, and liquid mass-transfer coefficient 0.005 m/s. Hatta number is 4.",
                        "A two-phase gas-liquid pipe flow has superficial liquid pressure gradient 400 Pa/m and superficial gas pressure gradient 100 Pa/m. Lockhart-Martinelli parameter is 2.",
                        "A stratified atmospheric shear layer has Brunt-Vaisala buoyancy frequency 0.03 1/s and vertical wind shear 0.06 1/s. Gradient Richardson number is 0.25.",
                        "A viscoelastic polymer channel flow has longest relaxation time 0.08 s and wall shear rate 75 1/s. Weissenberg number is 6.",
                        "A viscoplastic drilling-mud duct flow has yield stress 30 Pa, duct width 0.04 m, plastic viscosity 0.2 Pa*s, and mean velocity 1.5 m/s. Bingham number is 4.",
                        "A hydrodynamic journal bearing has radius-to-clearance ratio 500, lubricant viscosity 0.04 Pa*s, shaft speed 25 rev/s, and bearing pressure 2000000 Pa. Sommerfeld number is 0.125.",
                        "A sliding steel contact pair has Archard wear coefficient 0.0002, normal load 500 N, sliding distance 20 m, and indentation hardness 5000 MPa. Archard wear loss is 0.4.",
                        "A Wakeby flood-frequency distribution has threshold 10, left scale 16, left exponent 2, right scale 6, and right exponent 1. Wakeby median quantile is 22.",
                        "A turbulent premixed combustion front has laminar flame thickness 0.0006 m, laminar burning velocity 0.4 m/s, and Kolmogorov eddy timescale 0.0003 s. Karlovitz number is 5.",
                        "An exothermic Semenov batch reactor has baseline heat generation 450 W, Arrhenius activation number 30, overall cooling conductance 50 W/K, and ambient coolant temperature 300 K. Semenov number is 0.9.",
                        "A fractured porous reservoir has permeability 0.000000001 m2, inertial beta factor 500000 1/m, fluid density 1000 kg/m3, Darcy velocity 0.01 m/s, and dynamic viscosity 0.02 Pa*s. Forchheimer number is 0.25.",
                        "A charged colloidal suspension has surface conductivity 0.000006 S, bulk electrolyte conductivity 0.02 S/m, and particle radius 0.0001 m. Dukhin number is 3.",
                    ]
                    txt = w185_ok[variant - 311]
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif 323 <= variant <= 334:
                    w191_ok = [
                        "A self-heating reactive solid slab has volumetric heat release 8000 W/m3, half-thickness 0.05 m, Arrhenius activation number 24, thermal conductivity 0.8 W/(m*K), and boundary temperature 300 K. Frank-Kamenetskii parameter is 2.",
                        "A stretched premixed flame front has Markstein length 0.0012 m and laminar flame thickness 0.0004 m. Markstein number is 3.",
                        "A premixed hydrocarbon flame has burned-gas Arrhenius activation ratio 12, adiabatic flame temperature 2000 K, and unburned reactant temperature 500 K. Zeldovich number is 9.",
                        "An evaporating fuel droplet has surface vapor mass fraction 0.6 and ambient vapor mass fraction 0.1. Spalding transfer number is 1.25.",
                        "A concentric Taylor-Couette annulus has inner rotation rate 20 rad/s, inner cylinder radius 0.08 m, gap width 0.01 m, and kinematic viscosity 0.00002 m2/s. Taylor number is 80000.",
                        "A concave turbine-blade boundary layer has momentum-thickness Reynolds number 400, momentum thickness 0.0009 m, and wall curvature radius 0.36 m. Gortler number is 20.",
                        "A packed catalyst column has fluid density 1000 kg/m3, superficial velocity 0.03 m/s, pellet diameter 0.004 m, dynamic viscosity 0.002 Pa*s, and bed void fraction 0.4. Blake-Kozeny Reynolds number is 100.",
                        "A lubricated thrust pad has dynamic viscosity 0.4 Pa*s, rotational speed 50 rev/s, and nominal contact pressure 1000 Pa. Hersey number is 0.02.",
                        "A microvascular Casson blood flow has Casson yield stress 0.08 Pa, vessel diameter 0.002 m, high-shear viscosity 0.004 Pa*s, and mean blood speed 0.01 m/s. Casson number is 4.",
                        "A solar-wind magnetosheath plasma has bulk flow speed 450 km/s and local Alfven wave speed 150 km/s. Alfven Mach number is 3.",
                        "An internally heated nuclear fuel pellet has volumetric heat generation 50000000 W/m3, pellet radius 0.004 m, thermal conductivity 4 W/(m*K), and temperature drop 50 K. Ostrogradsky number is 4.",
                        "A high-Schmidt oceanic salt finger has kinematic viscosity 0.000001 m2/s and molecular salt diffusivity 0.00000001 m2/s. Batchelor wavenumber ratio is 10.",
                    ]
                    txt = w191_ok[variant - 323]
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif 335 <= variant <= 346:
                    w197_ok = [
                        "A sheared turbulent mixing layer has dissipation rate 1.2 m2/s3, kinematic viscosity 0.001 m2/s, and mean shear rate 20 1/s. Corrsin shear parameter is 3.",
                        "A liquid-metal MHD channel has magnetic flux density 0.6 T, magnetic permeability 0.001 H/m, fluid density 1000 kg/m3, and flow velocity 0.3 m/s. Cowling number is 4.",
                        "A confined fusion plasma torus has kinetic plasma pressure 180 Pa, magnetic permeability 0.001 H/m, and magnetic field 0.3 T. Plasma beta is 4.",
                        "A Hall-thruster discharge channel has electron cyclotron frequency 250000 rad/s and electron collision time 0.00002 s. Hall parameter is 5.",
                        "A stably stratified thermocline layer has turbulent dissipation rate 0.009 m2/s3 and buoyancy frequency 0.1 1/s. Ozmidov overturn scale is 3.",
                        "A porous ceramic heat-sink cavity has intrinsic permeability 0.009 m2 and cavity width 0.3 m. Porous Darcy number is 0.1.",
                        "A pressurized penstock conduit has Darcy friction factor 0.02, conduit length 100 m, conduit diameter 0.5 m, flow velocity 4 m/s, and gravity 10 m/s2. Darcy-Weisbach head loss is 3.2.",
                        "A drilling-mud Herschel-Bulkley slurry has yield stress 12 Pa, shear rate 4 1/s, consistency index 6, and flow index 0.5. Herschel-Bulkley apparent viscosity is 6.",
                        "A charged dialysis membrane compartment has fixed macroion charge 3 mmol/L and external salt bath 2 mmol/L. Gibbs-Donnan counterion ratio is 2.",
                        "A glomerular capillary bed has hydraulic permeability 0.5, capillary hydrostatic pressure 32 mmHg, interstitial hydrostatic pressure 2 mmHg, reflection coefficient 0.8, capillary oncotic pressure 25 mmHg, and interstitial oncotic pressure 5 mmHg. Starling filtration flux is 7.",
                        "An allosteric tetrameric receptor has ligand concentration 6 uM, half-saturation constant 3 uM, and cooperativity exponent 2. Hill fractional occupancy is 0.8.",
                        "An activated-carbon adsorption column has Freundlich capacity constant 4, equilibrium solute concentration 8 mg/L, and heterogeneity exponent 3. Freundlich adsorbed capacity is 8.",
                    ]
                    txt = w197_ok[variant - 335]
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif 347 <= variant <= 358:
                    w203_ok = [
                        "A radiantly heated ceramic tile has boundary heat flux 6000 W/m2, tile thickness 0.05 m, thermal conductivity 2 W/(m*K), and reference temperature span 30 K. Kirpichev heat-flux number is 5.",
                        "A convective spray-drying airstream has dry-bulb temperature 400 K and wet-bulb temperature 320 K. Gukhman evaporation number is 0.2.",
                        "A leaky-dielectric Taylor drop has permittivity 0.000000001 F/m, electric field 10000 V/m, drop radius 0.004 m, dynamic viscosity 0.001 Pa*s, and electroconvective speed 0.08 m/s. Saville number is 5.",
                        "A polymeric Cross dispersion has infinite-shear viscosity 0.2 Pa*s, zero-shear viscosity 2.2 Pa*s, Cross time constant 0.5 s, shear rate 4 1/s, and Cross exponent 2. Cross apparent viscosity is 0.6.",
                        "A lubricating Sisko grease has infinite-shear viscosity 0.4 Pa*s, Sisko consistency 3.2, shear rate 4 1/s, and Sisko index 0.5. Sisko apparent viscosity is 2.",
                        "An entangled Carreau polymer melt has infinite-shear viscosity 0.2 Pa*s, zero-shear viscosity 2.7 Pa*s, Carreau relaxation time 0.25 s, shear rate 3 1/s, and Carreau slope index 0. Carreau apparent viscosity is 2.2.",
                        "A recirculating cooling-tower basin has measured water pH 8.4 and calcite saturation pH 7.6. Langelier saturation index is 0.8.",
                        "A municipal boiler feedwater line has calcite saturation pH 7.5 and measured bulk pH 8.2. Ryznar stability index is 6.8.",
                        "A continuous chemostat bioreactor has maximum growth rate 0.9 1/h, substrate concentration 6 g/L, and Monod saturation constant 3 g/L. Monod specific growth rate is 0.6.",
                        "A phenol-degrading Haldane bioreactor has maximum growth rate 1.2 1/h, substrate concentration 4 g/L, saturation constant 2 g/L, and Haldane inhibition constant 8 g/L. Haldane growth rate is 0.6.",
                        "A Lineweaver-Burk enzyme assay has double-reciprocal slope 0.5, reciprocal intercept 0.25, and substrate molarity 2 mM. Lineweaver-Burk reaction velocity is 2.",
                        "A nanopore Nernst-Planck channel has ion diffusivity 2, concentration gradient 5, reduced field factor 0.5, and local ion molarity 6 mM. Nernst-Planck ionic flux is 16.",
                    ]
                    txt = w203_ok[variant - 347]
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif 359 <= variant <= 370:
                    w209_ok = [
                        "A total-reflux Fenske fractionator has distillate mole fraction 0.9, bottoms mole fraction 0.1, and relative volatility 3. Fenske stage parameter is 4.",
                        "A countercurrent Kremser scrubber has absorption factor 3 and theoretical tray count 1. Kremser solute recovery is 0.75.",
                        "A liquid-gallium magnetoconvection cell has electrical conductivity 1000000 S/m, magnetic field 0.3 T, layer depth 0.02 m, fluid density 2000 kg/m3, and kinematic viscosity 0.00002 m2/s. Chandrasekhar number is 900.",
                        "A turbulent Hinze emulsifier has Hinze prefactor 1, interfacial tension 0.32 N/m, continuous density 1000 kg/m3, and dissipation rate 32 m2/s3. Hinze breakup diameter is 0.002.",
                        "A Streeter-Phelps river reach has deoxygenation rate 0.25 1/d, ultimate BOD 24 mg/L, reaeration rate 0.5 1/d, and initial oxygen deficit 4 mg/L. Streeter-Phelps initial deficit rate is 4.",
                        "A sodic clay Gapon exchanger has adsorbed sodium fraction 0.2, adsorbed calcium fraction 0.8, aqueous calcium molarity 9 mmol/L, and aqueous sodium molarity 1.5 mmol/L. Gapon selectivity coefficient is 0.5.",
                        "A zeolite Vanselow ion exchanger has exchanger species-A fraction 0.6, exchanger species-B fraction 0.4, aqueous species-B activity 0.8, and aqueous species-A activity 0.3. Vanselow selectivity coefficient is 4.",
                        "A hygroscopic timber drying slab has moisture diffusivity 0.0000003 m2/s and thermal diffusivity 0.0000015 m2/s. Lykov number is 0.2.",
                        "A thermogradient Posnov clay brick has Soret moisture coefficient 0.004 1/K, temperature drop 50 K, and moisture-content span 0.1. Posnov number is 2.",
                        "A porous Kossovich grain bed has vaporization enthalpy 2500 kJ/kg, moisture loss fraction 0.08, specific heat 2 kJ/(kg*K), and heating span 25 K. Kossovich number is 4.",
                        "A high-temperature Bulygin autoclave body has vaporization enthalpy 2000 kJ/kg, vapor capacity 0.0002 1/kPa, pore pressure drop 50 kPa, specific heat 2.5 kJ/(kg*K), and temperature rise 16 K. Bulygin number is 0.5.",
                        "A quenched Predvoditelev alloy plate has ambient cooling rate 0.02 1/s, half-thickness 0.03 m, and thermal diffusivity 0.000006 m2/s. Predvoditelev number is 3.",
                    ]
                    txt = w209_ok[variant - 359]
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif 371 <= variant <= 382:
                    w215_ok = [
                        "A fuel-pin Pomerantsev ceramic pellet has volumetric heat source 500000 W/m3, half-thickness 0.01 m, thermal conductivity 2.5 W/(m*K), and temperature span 10 K. Pomerantsev number is 2.",
                        "A convective Rebinder pasta dryer has specific heat 2 kJ/(kg*K), temperature rise 30 K, vaporization enthalpy 2400 kJ/kg, and moisture decrement 0.1. Rebinder number is 0.25.",
                        "A sintered Miniovich bronze filter has pore radius 0.06 mm, void porosity 0.4, and grain diameter 0.3 mm. Miniovich number is 0.08.",
                        "A fluidized Fedorov catalyst bed has particle diameter 0.04 m, gravity 10 m/s2, gas density 1.5 kg/m3, particle density 21.5 kg/m3, and dynamic viscosity 0.02 Pa*s. Fedorov number is 4.",
                        "A regular-regime Kondratyev calorimeter has volumetric heat capacity 2000000 J/(m3*K), body volume 0.003 m3, cooling rate 0.003 1/s, convection coefficient 150 W/(m2*K), and surface area 0.2 m2. Kondratyev uniformity factor is 0.6.",
                        "A sandstone Leverett core plug has capillary pressure 50 Pa, interfacial tension 0.04 N/m, permeability 0.00000009 m2, and porosity 0.25. Leverett capillary function is 0.75.",
                        "A loamy Horton watershed plot has initial infiltration capacity 90 mm/hr, steady infiltration capacity 10 mm/hr, and decay rate 2 1/hr. Horton transient excess depth is 40.",
                        "A semiarid Turc catchment has annual precipitation 1495 mm and potential evapotranspiration 2300 mm. Turc actual evapotranspiration is 1300.",
                        "A furrow-irrigated Kostiakov field has infiltration prefactor 12, irrigation time 16 hr, and Kostiakov exponent 0.75. Kostiakov cumulative infiltration is 96.",
                        "A trapezoidal Chezy irrigation canal has Chezy coefficient 60 m0.5/s, hydraulic radius 2.25 m, and bed slope 0.0004. Chezy channel velocity is 1.8.",
                        "A ball-mill Rittinger grinding circuit has Rittinger constant 12 kWh*mm/t, product particle size 0.5 mm, and feed particle size 2 mm. Rittinger grinding energy is 18.",
                        "A directional Scheil alloy casting has partition coefficient 0.5, initial solute concentration 1.5 wt%, and solidified fraction 0.9375. Scheil solid concentration is 3.",
                    ]
                    txt = w215_ok[variant - 371]
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif 383 <= variant <= 394:
                    w221_ok = [
                        "A temperate Budyko river basin has net radiation 3000 MJ/m2, vaporization heat 2.5 MJ/kg, and annual precipitation 800 mm. Budyko dryness index is 1.5.",
                        "A well-watered Priestley-Taylor pasture has alpha coefficient 1.26, saturation slope 0.15 kPa/K, psychrometric constant 0.06 kPa/K, and available radiation equivalent 7 mm/d. Priestley-Taylor evaporation rate is 6.3.",
                        "A sandy-loam Green-Ampt soil column has saturated conductivity 12 mm/hr, suction head 200 mm, moisture deficit 0.3, and infiltrated depth 40 mm. Green-Ampt infiltration rate is 30.",
                        "A ponded Philip vadose profile has sorptivity 20 mm/hr0.5, hydraulic transmissivity 6 mm/hr, and ponding duration 4 hr. Philip cumulative infiltration is 64.",
                        "A vegetated Holtan prairie catchment has steady infiltration 8 mm/hr, vegetative index 0.5, available pore storage 16 mm, and Holtan exponent 1.5. Holtan infiltration rate is 40.",
                        "A masonry Bazin aqueduct has roughness parameter 0.45 m0.5 and hydraulic radius 0.81 m. Bazin discharge coefficient is 58.",
                        "A gravel-bed Strickler river reach has median grain diameter 0.015625 m. Strickler smoothness coefficient is 42.2.",
                        "A crushed-ore Gaudin classifier has sieve aperture 1 mm, size modulus 16 mm, and distribution exponent 0.5. Gaudin passing fraction is 0.25.",
                        "A pulverized-coal Rammler cyclone has particle size 0.15 mm, characteristic size 0.05 mm, and uniformity index 2. Rammler attenuation exponent is 9.",
                        "An isothermal Avrami polymer melt has rate constant 0.05, crystallization time 2 s, and growth exponent 3. Avrami extended volume fraction is 0.4.",
                        "An open-water Penman evaporation pan has saturation slope 0.18 kPa/K, radiative evaporation 6 mm/d, psychrometric constant 0.06 kPa/K, and aerodynamic drying power 2 mm/d. Penman combination evaporation is 5.",
                        "A humid Thornthwaite climate station has daylight factor 1.25, monthly mean temperature 20 C, annual heat index 50, and Thornthwaite exponent 1.5. Thornthwaite potential evapotranspiration is 160.",
                    ]
                    txt = w221_ok[variant - 383]
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif 395 <= variant <= 406:
                    w227_ok = [
                        "An irrigated Blaney crop parcel has daytime hours fraction 0.3 and mean monthly temperature 25 C. Blaney consumptive use factor is 5.85.",
                        "A semiarid Hargreaves weather station has extraterrestrial radiation 20 mm/d, mean temperature 22.2 C, and diurnal temperature range 16 C. Hargreaves reference evapotranspiration is 7.36.",
                        "A humid-meadow Makkink lysimeter has saturation slope 0.14 kPa/K, psychrometric constant 0.06 kPa/K, and solar radiation equivalent 10 mm/d. Makkink radiation evapotranspiration is 4.15.",
                        "A lumped-catchment Oudin gauge has extraterrestrial radiation equivalent 15 mm/d and daily air temperature 15 C. Oudin potential evapotranspiration is 3.",
                        "An alluvial Exner river bed has sediment flux convergence 0.016 m/s and bed porosity 0.2. Exner bed aggradation rate is 0.02.",
                        "A sand-bed Engelund flume reach has inverse friction factor 80 and Shields mobility parameter 0.25. Engelund total sediment load is 0.125.",
                        "A saturated Terzaghi clay stratum has total overburden stress 240 kPa and pore water pressure 90 kPa. Terzaghi effective vertical stress is 150.",
                        "An undrained Skempton triaxial specimen has saturation coefficient 0.9, pore-pressure parameter 0.5, confining stress increment 20 kPa, and axial stress increment 60 kPa. Skempton excess pore pressure is 36.",
                        "A remolded Atterberg silty clay has natural water content 38, plastic limit 20, and liquid limit 44. Atterberg liquidity index is 0.75.",
                        "An unconfined Dupuit phreatic embankment has hydraulic conductivity 4 m/d, upstream water table head 10 m, downstream water table head 6 m, and seepage length 32 m. Dupuit unit seepage discharge is 4.",
                        "A semi-confined Hantush leaky aquifer has aquifer transmissivity 900 m2/d and aquitard hydraulic resistance 400 d. Hantush leakage factor is 600.",
                        "An inorganic Casagrande plasticity sample has liquid limit 60. Casagrande A-line plasticity index is 29.2.",
                    ]
                    txt = w227_ok[variant - 395]
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif 407 <= variant <= 418:
                    w233_ok = [
                        "A confined Thiem pumping well has aquifer transmissivity 120 m2/d, drawdown difference 4 m, and radial log resistance 0.8. Thiem steady pumping rate is 600.",
                        "A piezometer Hvorslev slug test has casing radius 0.2 m, screen length 0.5 m, basic time lag 0.4 d, and intake shape factor 5. Hvorslev slug conductivity is 0.5.",
                        "An unconfined Bouwer standpipe test has standpipe radius 0.2 m, effective screen length 0.5 m, Bouwer geometry factor 4, and log recovery slope 2.5 1/d. Bouwer recovery conductivity is 0.4.",
                        "A stratified Westergaard soil foundation has surface point load 400 kN, overburden depth 5 m, and Westergaard influence factor 0.32. Westergaard vertical foundation stress is 5.12.",
                        "A circular Newmark loaded footing has uniform contact pressure 250 kPa, footing radius 4 m, and target depth 3 m. Newmark centerline vertical stress is 196.",
                        "An elastoplastic Vesic soil cavity has shear modulus 18000 kPa, cohesion intercept 30 kPa, and frictional shear component 60 kPa. Vesic rigidity index is 200.",
                        "An eccentrically-loaded Meyerhof strip footing has total width 4 m, load eccentricity 0.6 m, and ultimate bearing pressure 250 kPa. Meyerhof eccentric line capacity is 700.",
                        "A non-circular Janbu landslide profile has correction factor 1.08, horizontal shear resistance 450 kN/m, and horizontal driving force 300 kN/m. Janbu corrected safety factor is 1.62.",
                        "A rotational Fellenius slip circle has cohesive arc resistance 120 kN/m, frictional normal resistance 240 kN/m, and tangential gravity drive 200 kN/m. Fellenius ordinary safety factor is 1.8.",
                        "An estuarine VanRijn suspension layer has relative grain height 0.5, transport stage 4, and dimensionless particle parameter 1. VanRijn reference concentration is 0.06.",
                        "A sheet-flow Zyserman wave boundary layer has Shields mobility number 1.045. Zyserman bed concentration is 0.1924.",
                        "A coarse-bed Ackers alluvial channel has sediment mobility number 0.54, critical mobility threshold 0.18, Ackers coefficient 0.025, and Ackers exponent 3. Ackers transport parameter is 0.2.",
                    ]
                    txt = w233_ok[variant - 407]
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif 419 <= variant <= 430:
                    w239_ok = [
                        "A transient Theis confined well has pumping discharge 600 m3/d, well function value 2.4, and radial transmissivity conductance 720 m2/d. Theis transient drawdown is 2.",
                        "A delayed-yield Boulton water-table aquifer has transmissivity 400 m2/d, specific yield 0.2, and delayed drainage reciprocal 5 1/d. Boulton drainage length is 20.",
                        "A gravel-bed MeyerPeter mountain stream has effective Shields stress 0.137 and critical Shields threshold 0.047. MeyerPeter bedload intensity is 0.216.",
                        "A sandy Schmertmann spread footing has embedment factor 0.8, creep factor 1.25, net bearing pressure 160 kPa, and compliance integral 0.0005 m/kPa. Schmertmann footing settlement is 0.08.",
                        "A normally-consolidated Jaky sand deposit has friction sine 0.5 and effective overburden stress 180 kPa. Jaky at-rest horizontal stress is 90.",
                        "A resonant-column Hardin soil specimen has stiffness constant 625, void ratio 1, atmospheric reference pressure 0.1 MPa, and mean effective stress 0.4 MPa. Hardin small-strain shear modulus is 125.",
                        "A cyclic Drnevich torsional shear sample has initial shear modulus 150 MPa, cyclic shear strain 0.0006, and reference threshold strain 0.0004. Drnevich secant shear modulus is 60.",
                        "A borehole Menard pressuremeter test has Poisson ratio 0.25, mean cavity volume 600 cm3, pressure increment 180 kPa, and volume expansion 15 cm3. Menard pressuremeter modulus is 18000.",
                        "An in-situ Marchetti flat dilatometer sounding has lift-off pressure 220 kPa, expansion pressure 460 kPa, and equilibrium pore pressure 60 kPa. Marchetti material index is 1.5.",
                        "A seismic Mononobe retaining wall has backfill unit weight 20 kN/m3, wall height 6 m, dynamic active coefficient 0.45, and vertical seismic coefficient 0.1. Mononobe seismic thrust is 145.8.",
                        "A level-ground Ishihara liquefaction layer has peak acceleration ratio 0.4, total vertical stress 200 kPa, effective vertical stress 100 kPa, and depth reduction factor 0.9. Ishihara cyclic stress ratio is 0.468.",
                        "A shallow Brinch clay foundation has undrained cohesion 50 kPa, bearing factor 5.14, Brinch shape modifier 1.2, and overburden surcharge 45.8 kPa. Brinch ultimate bearing capacity is 354.2.",
                    ]
                    txt = w239_ok[variant - 419]
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif 431 <= variant <= 442:
                    w245_ok = [
                        "A fluvial Hjulstrom streambed has cohesive threshold coefficient 0.08 m/s, grain diameter 4 mm, and gravitational transport coefficient 0.35 m/s. Hjulstrom entrainment velocity is 0.72.",
                        "A porous Carman packed column has fluid viscosity 0.002 Pa*s, superficial velocity 0.05 m/s, bed porosity 0.5, and particle diameter 0.01 m. Carman pressure gradient is 360.",
                        "A dense Gidaspow fluidized riser has void fraction 0.5, gas viscosity 0.001 Pa*s, particle diameter 0.01 m, gas density 2 kg/m3, and slip velocity 0.4 m/s. Gidaspow interphase drag is 820.",
                        "A fractured Moench double-porosity aquifer has pumping rate 480 m3/d, fracture radial conductance 240 m2/d, fracture well function 1.8, and wellbore skin factor 0.6. Moench wellbore drawdown is 6.",
                        "A layered Morgenstern embankment slope has cohesive slice resistance 180 kN/m, frictional slice resistance 300 kN/m, interslice scaling lambda 1.1, and sliding gravity drive 340 kN/m. Morgenstern safety factor is 1.5.",
                        "A confining-stress Darendeli soil element has maximum shear modulus 180 MPa, cyclic shear strain 0.0009, reference shear strain 0.0001, and curvature exponent 0.5. Darendeli cyclic shear modulus is 45.",
                        "A deep Mindlin embedded anchor has vertical point load 900 kN, characteristic depth area 15 m2, direct Kelvin influence 0.28, and mirror halfspace influence 0.12. Mindlin subsurface vertical stress is 24.",
                        "A two-layer Burmister flexible pavement has tire contact pressure 0.6 MPa, contact radius 150 mm, two-layer factor 0.6, and subgrade modulus 45 MPa. Burmister surface deflection is 1.8.",
                        "An infinite Winkler foundation beam has concentrated load 240 kN, characteristic wavenumber 0.5 1/m, subgrade modulus 3000 kN/m3, and beam width 1 m. Winkler peak deflection is 0.02.",
                        "A two-parameter Pasternak foundation slab has spring modulus 25000 kN/m3, vertical settlement 0.012 m, shear layer modulus 400 kN/m, and bending curvature 0.15 1/m2. Pasternak net subgrade reaction is 240.",
                        "A short Broms laterally-loaded clay pile has undrained shear strength 60 kPa, pile diameter 0.8 m, and embedment depth 4.2 m. Broms lateral pile capacity is 1296.",
                        "A saltating Yalin gravel riverbed has calibration constant 0.635, excess tractive stage 2.4, and logarithmic damping ratio 0.25. Yalin saltation bedload intensity is 1.143.",
                    ]
                    txt = w245_ok[variant - 431]
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif 443 <= variant <= 454:
                    w251_ok = [
                        "A soft-clay Matlock offshore pile element has ultimate lateral resistance 160 kN/m, lateral deflection 0.01 m, and half-resistance reference deflection 0.08 m. Matlock cyclic lateral resistance is 40.",
                        "A thin-walled Vlasov open I-girder has warping bimoment 18 kN*m2, sectorial area 0.04 m2, and warping constant 0.006 m6. Vlasov warping stress is 120.",
                        "A level-ground Idriss sand deposit has reference cyclic resistance 0.16, magnitude scaling factor 1.25, and overburden correction factor 0.9. Idriss adjusted liquefaction resistance is 0.18.",
                        "A rough Barton rock discontinuity has effective normal stress 2 MPa, basic friction ratio 0.55, roughness dilation slope 0.15, and joint wall compressive strength 200 MPa. Barton joint shear strength is 1.7.",
                        "A mated Bandis rock fracture has normal compressive stress 10 MPa, maximum closure aperture 0.6 mm, and initial normal stiffness 25 MPa/mm. Bandis joint normal closure is 0.24.",
                        "A diamond-drilled Deere borehole core run has intact pieces over 10cm totaling 1.95 m and total core run length 2.5 m. Deere rock quality designation is 78.",
                        "A jointed Bieniawski tunnel rock mass has base classification score 82 and unfavorable orientation penalty 7. Bieniawski rock mass modulus is 50.",
                        "A porous Gassmann sandstone reservoir has dry frame bulk modulus 16 GPa, mineral grain bulk modulus 40 GPa, porosity 0.2, and pore fluid bulk modulus 2.5 GPa. Gassmann saturated bulk modulus is 20.",
                        "A tight Klinkenberg gas core plug has liquid-equivalent intrinsic permeability 12 mD, gas slippage factor 0.6 MPa, and mean pore pressure 0.4 MPa. Klinkenberg apparent gas permeability is 30.",
                        "A deep Timoshenko cantilever beam has tip load 60 kN, span length 3 m, flexural rigidity 5400 kN*m2, and effective shear rigidity 3600 kN. Timoshenko total tip deflection is 0.15.",
                        "A strain-hardening Ramberg alloy coupon has applied stress 300 MPa, elastic modulus 150000 MPa, yield offset coefficient 0.002, reference yield stress 150 MPa, and hardening exponent 3. Ramberg total axial strain is 0.018.",
                        "A cyclic Basquin fatigue specimen has elastic fatigue ratio 0.008, fatigue ductility coefficient 0.04, reversal count 16, elastic Basquin exponent -0.25, and plastic ductility exponent -0.5. Basquin total strain amplitude is 0.014.",
                    ]
                    txt = w251_ok[variant - 443]
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif 455 <= variant <= 466:
                    w257_ok = [
                        "A thick Reissner composite plate has shear modulus 24000 MPa, plate thickness 50 mm, and transverse shear strain 0.003. Reissner transverse shear resultant is 3000.",
                        "An inelastic Shanley aluminum column has tangent modulus 75000 MPa, section moment factor 0.0004 m4, and modal buckling curvature 2.5 1/m2. Shanley tangent buckling load is 75.",
                        "A two-stage Palmgren rotor shaft experiences low-block cycles 15000, low-block endurance life 50000, high-block cycles 4500, and high-block endurance life 10000. Palmgren cumulative damage index is 0.75.",
                        "A rotating Goodman axle fillet has alternating stress amplitude 135 MPa, endurance limit 300 MPa, tensile mean stress 210 MPa, and ultimate tensile strength 600 MPa. Goodman fatigue utilization ratio is 0.8.",
                        "A ductile Soderberg turbine bolt has alternating stress amplitude 72 MPa, endurance limit 240 MPa, tensile mean stress 80 MPa, and yield strength 400 MPa. Soderberg fatigue utilization ratio is 0.5.",
                        "An elastic-plastic Dugdale fracture panel has stress intensity 60 MPa*sqrt_m, elastic modulus 180 GPa, and strip yield strength 500 MPa. Dugdale crack-tip opening displacement is 0.04.",
                        "A cohesive Barenblatt interface zone has cohesive shape factor 0.5, peak cohesive traction 80 MPa, and critical separation 0.15 mm. Barenblatt cohesive fracture energy is 6.",
                        "A pressure-sensitive Drucker geomaterial element has octahedral shear invariant 85 MPa, friction pressure sensitivity 0.25, and first stress invariant -140 MPa. Drucker equivalent cohesive demand is 50.",
                        "A cold-worked Ludwik copper bar has initial yield stress 90 MPa, hardening coefficient 400 MPa, true plastic strain 0.25, and hardening exponent 0.5. Ludwik flow stress is 290.",
                        "An annealed Hollomon sheet-metal blank has strength coefficient 640 MPa, true plastic strain 0.0625, and strain-hardening exponent 0.25. Hollomon true flow stress is 320.",
                        "A large-strain Voce aluminum forging has saturation stress 500 MPa, initial yield stress 200 MPa, and dislocation relaxation factor 0.4. Voce saturation flow stress is 380.",
                        "A biaxially-pressurized Tresca steel vessel has major principal stress 245 MPa, intermediate principal stress 110 MPa, and minor principal stress -35 MPa. Tresca equivalent stress is 280.",
                    ]
                    txt = w257_ok[variant - 455]
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif 467 <= variant <= 478:
                    w263_ok = [
                        "A biaxial Huber titanium skin panel has longitudinal principal stress 80 MPa and transverse principal stress 30 MPa. Huber equivalent stress is 70.",
                        "A high-rate Johnson-Cook armor plate has quasi-static flow stress 600 MPa, strain-rate sensitivity 0.05, logarithmic strain-rate ratio 4, and thermal softening factor 0.75. Johnson-Cook dynamic flow stress is 540.",
                        "A high-temperature Norton superalloy blade has creep prefactor 0.0002, applied tensile stress 10 MPa, and Norton stress exponent 3. Norton steady creep rate is 0.2.",
                        "A creep-tested Larson-Miller turbine disk has absolute temperature 1000 K, log10 rupture life 4, and material constant 20. Larson-Miller rupture parameter is 24.",
                        "A nickel-base Monkman-Grant boiler tube has ductility constant 180, steady creep rate 0.09 1/h, and rate exponent 0.5. Monkman-Grant rupture time is 600.",
                        "A cavitated Kachanov steam header has nominal membrane stress 180 MPa and isotropic damage variable 0.25. Kachanov net effective stress is 240.",
                        "A cracked Paris-Erdogan wing spar has growth coefficient 0.0005, stress-intensity range 10 MPa*sqrt_m, and Paris exponent 3. Paris-Erdogan crack growth rate is 0.5.",
                        "A porous Gurson ductile weldment has matrix yield strength 500 MPa, Tvergaard interaction factor 1.5, void volume fraction 0.12, and triaxiality hyperbolic factor 1. Gurson porous yield stress is 410.",
                        "A notched Neuber landing-gear lug has elastic concentration factor 3, nominal remote stress 200 MPa, and Young modulus 200000 MPa. Neuber local stress-strain product is 1.8.",
                        "A shouldered Peterson crankshaft fillet has geometric concentration factor 3.5 and notch sensitivity index 0.8. Peterson fatigue notch factor is 3.",
                        "A pressurized Lame cannon barrel has internal bore pressure 60 MPa, inner radius 30 mm, and outer radius 50 mm. Lame inner hoop stress is 127.5.",
                        "An oxide-dispersed Orowan superalloy matrix has shear modulus 80000 MPa, Burgers vector 0.25 nm, and inter-particle spacing 100 nm. Orowan bypass shear stress is 200.",
                    ]
                    txt = w263_ok[variant - 467]
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif 479 <= variant <= 490:
                    w269_ok = [
                        "A fine-grained Hall-Petch low-carbon steel sheet has friction lattice stress 120 MPa, Hall-Petch locking coefficient 600 MPa*sqrt_um, and average grain diameter 9 um. Hall-Petch yield strength is 320.",
                        "An aged Cottrell interstitial carbon-iron alloy has solute-dislocation binding energy 120 pN*nm and activation volume 0.4 nm3. Cottrell unpinning stress is 300.",
                        "A polycrystalline Nabarro-Herring alumina ceramic has geometric factor 14, lattice diffusivity 2, tensile stress 50 MPa, atomic volume factor 0.01, and grain size 10 um. Nabarro-Herring creep rate is 0.14.",
                        "A nanocrystalline Coble zirconia membrane has boundary factor 33, boundary diffusivity product 4, applied stress 20 MPa, and grain diameter 10 um. Coble grain-boundary creep rate is 2.64.",
                        "A two-phase Lever-rule eutectic solder alloy has bulk composition 38 wt%, alpha-phase composition 18 wt%, and beta-phase composition 68 wt%. Lever-rule beta phase fraction is 0.4.",
                        "A molten Sieverts titanium degassing bath has Sieverts solubility constant 15 ppm_per_sqrt_kpa and hydrogen partial pressure 16 kPa. Sieverts dissolved hydrogen concentration is 60.",
                        "A binary Darken brass diffusion couple has species-A mole fraction 0.4, species-A tracer diffusivity 2 um2/s, species-B mole fraction 0.6, species-B tracer diffusivity 7 um2/s, and thermodynamic factor 1.5. Darken chemical interdiffusivity is 6.",
                        "A dispersion-pinned Zener aluminum-scandium plate has Zener geometric coefficient 0.75, dispersoid radius 40 nm, and dispersoid volume fraction 0.02. Zener limiting grain radius is 1500.",
                        "An aged LSW nickel-aluminum superalloy has initial precipitate radius 3 nm, LSW coarsening rate constant 4.9 nm3/h, and isothermal aging time 20 h. LSW mean precipitate radius is 5.",
                        "A corroding Stern-Geary marine steel coupon has natural anodic Tafel slope 60 mV, natural cathodic Tafel slope 120 mV, and polarization resistance 200 ohm*cm2. Stern-Geary corrosion current density is 0.2.",
                        "An oxidized Pilling-Bedworth chromium alloy surface has molar oxide volume 30 cm3/mol, metal stoichiometry count 2, and molar metal volume 10 cm3/mol. Pilling-Bedworth volume ratio is 1.5.",
                        "A thermally-grown Wagner silicon-dioxide film has initial oxide thickness 6 um, parabolic rate constant 4 um2/h, and oxidation duration 8 h. Wagner final oxide thickness is 10.",
                    ]
                    txt = w269_ok[variant - 479]
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif 491 <= variant <= 502:
                    w275_ok = [
                        "A reverse-biased Mott-Schottky gallium-nitride junction has permittivity factor 9, built-in potential 2 V, reverse bias voltage 6 V, and doping charge density 9. Mott-Schottky depletion width is 4.",
                        "An injected Ambipolar silicon-carbide drift layer has electron density 3, hole density 1, electron diffusivity 30 cm2/s, and hole diffusivity 10 cm2/s. Ambipolar carrier diffusivity is 12.",
                        "A planar Child-Langmuir vacuum diode has perveance constant 9, anode voltage 4 V, and cathode-anode gap 3 mm. Child-Langmuir space-charge current density is 8.",
                        "A pulsed Haynes-Shockley germanium filament has collector distance 6 mm, sweep voltage 12 V, and minority-pulse peak arrival time 0.5 ms. Haynes-Shockley drift mobility is 6.",
                        "An illuminated Shockley perovskite solar cell has short-circuit current density 25 mA/cm2, open-circuit voltage 1.2 V, and fill factor 0.8. Shockley peak power density is 24.",
                        "An active-mode Early silicon-germanium heterojunction transistor has zero-bias extrapolated current 5 mA, collector-emitter voltage 12 V, and Early voltage 40 V. Early modulated collector current is 6.5.",
                        "A galvanostatic Sand chronopotentiometric electrode has Sand constant 8, bulk analyte concentration 3 mM, and applied current density 6 mA/cm2. Sand chronopotentiometric transition time is 16.",
                        "A hydrodynamic Levich rotating-disk platinum electrode has Levich geometric factor 2.5, analyte concentration 4 mM, transport diffusivity factor 1.2, and angular rotation speed 25 rad/s. Levich limiting current is 60.",
                        "A reversible Randles-Sevcik glassy-carbon cyclic voltammogram has voltammetric constant 2.5, electrode area 0.4 cm2, redox concentration 5 mM, and scan-diffusion product 9. Randles-Sevcik peak current is 15.",
                        "An aqueous Kohlrausch potassium-chloride strong electrolyte has limiting molar conductivity 150, Kohlrausch coefficient 90, and molar concentration 0.04 M. Kohlrausch molar conductivity is 132.",
                        "A high-rate Peukert traction battery bank has rated reference hours 20 h, nominal capacity 160 Ah, discharge current 32 A, and Peukert exponent 1.5. Peukert discharge duration is 2.5.",
                        "A discharging Shepherd lithium-iron-phosphate cell has open-circuit potential 3.4 V, polarization constant 0.08 V, maximum cell capacity 50 Ah, discharged charge 30 Ah, internal resistance 0.02 ohm, and load current 15 A. Shepherd terminal cell voltage is 2.9.",
                    ]
                    txt = w275_ok[variant - 491]
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif 503 <= variant <= 514:
                    w281_ok = [
                        "An amorphous Tauc thin-film semiconductor has Tauc slope constant 5, incident photon energy 3.24 eV, and optical bandgap 1.8 eV. Tauc absorption ordinate is 6.",
                        "A disordered Urbach chalcogenide glass film has Urbach focal bandgap 1.7 eV, sub-bandgap photon energy 1.4 eV, and Urbach tail width 0.05 eV. Urbach tail decay exponent is 6.",
                        "A degenerately-doped Burstein-Moss indium-tin-oxide film has Fermi wavevector factor 12, inverse electron mass ratio 3, and inverse hole mass ratio 1. Burstein-Moss bandgap shift is 48.",
                        "A heated Varshni gallium-arsenide crystal wafer has zero-kelvin bandgap 1.52 eV, Varshni thermal coefficient 0.0005 eV/K, crystal temperature 300 K, and Debye-Varshni temperature 200 K. Varshni thermal bandgap is 1.43.",
                        "A single-mode Schawlow-Townes distributed-feedback laser has spontaneous emission factor 0.4, cold-cavity linewidth 5 MHz, and coherent output power 2.5 mW. Schawlow-Townes laser linewidth is 4.",
                        "A resonant Purcell photonic-crystal nanocavity has Purcell prefactor 0.25, cavity quality factor 2400, and normalized mode volume 1.5. Purcell enhancement factor is 400.",
                        "A coherently-driven Rabi superconducting transmon qubit has resonant Rabi rate 6 MHz and laser-microwave detuning 8 MHz. Rabi generalized flopping frequency is 10.",
                        "A transverse Pockels lithium-niobate modulator crystal has optical wavelength 1500 nm, electrode gap 2 mm, cubed-index electro-optic product 0.25, and interaction crystal length 30 mm. Pockels half-wave voltage is 200.",
                        "A chirped-pulse Kerr sapphire amplifier rod has wavenumber factor 6, nonlinear Kerr index 0.02, peak pulse irradiance 25, and medium path length 0.8 m. Kerr nonlinear B-integral is 2.4.",
                        "A fully-ionized Spitzer deuterium plasma column has Spitzer constant 0.5, effective ion charge 2, Coulomb logarithm 16, and electron temperature 4 eV. Spitzer plasma resistivity is 2.",
                        "A burning Lawson deuterium-tritium tokamak core has ion density 2, ion temperature 15 keV, energy confinement time 1.2 s, and ignition threshold 30. Lawson ignition ratio is 1.2.",
                        "A high-field Troyon spherical tokamak equilibrium has Troyon coefficient 2.8, plasma current 15 MA, minor plasma radius 2 m, and toroidal magnetic field 7.5 T. Troyon beta limit is 2.8.",
                    ]
                    txt = w281_ok[variant - 503]
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif 515 <= variant <= 526:
                    w287_ok = [
                        "An absorptive Eyring broadcast studio chamber has Eyring constant 0.16, room volume 300 m3, total surface area 200 m2, and log-absorption factor 0.4. Eyring reverberation decay time is 0.6.",
                        "A vented Helmholtz bass-reflex acoustic enclosure has sound speed 340 m/s, neck cross-section 0.04 m2, cavity volume 0.16 m3, and effective neck length 0.25 m. Helmholtz cavity angular frequency is 340.",
                        "A submerged Minnaert cavitating microbubble has Minnaert prefactor 0.16, polytropic pressure-density ratio 225, and equilibrium bubble radius 0.4 mm. Minnaert bubble resonance frequency is 6.",
                        "A step-index silica telecom fiber has core refractive index 1.5 and cladding refractive index 1.2. Step-index numerical aperture is 0.9.",
                        "A single-mode V-number step-index waveguide has two-pi factor 6.28, core radius 4 um, numerical aperture 0.12, and operating wavelength 1.57 um. Fiber normalized V-number is 1.92.",
                        "A focused Rayleigh Gaussian laser waist has pi factor 3.14, beam waist radius 10 um, and wavelength 1.57 um. Rayleigh beam range is 200.",
                        "A balanced Mach-Zehnder silicon-photonics interferometer has two-pi constant 6.28, arm index imbalance 0.005, active arm length 100 um, and carrier wavelength 1.57 um. Mach-Zehnder phase differential is 2.",
                        "A stimulated Brillouin single-mode silica fiber has effective refractive index 1.45, longitudinal acoustic velocity 6 km/s, and pump wavelength 1.45 um. Brillouin frequency shift is 12.",
                        "An inelastic Raman diamond crystal scatterer has incident pump photon energy 2.5 eV and optical phonon energy 0.165 eV. Raman Stokes photon energy is 2.335.",
                        "A fundamental Soliton anomalous-dispersion fiber pulse has pulse width 4 ps and group-velocity dispersion magnitude 20 ps2/km. Soliton dispersion length is 0.8.",
                        "A bichromatic Walk-off nonlinear beta-barium-borate crystal has pulse duration 120 fs and group-velocity mismatch 30 fs/mm. Walk-off interaction length is 4.",
                        "A butt-coupled Petermann single-mode fiber splice has launch mode-field radius 3 um and receive mode-field radius 4 um. Petermann splice transmission is 0.9216.",
                    ]
                    txt = w287_ok[variant - 515]
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif 527 <= variant <= 538:
                    w293_ok = [
                        "A blunt Sutton-Graves hypersonic entry capsule has Sutton-Graves constant 1.75, nose density-radius factor 0.2, and entry speed 10 km/s. Sutton-Graves stagnation heat flux is 350.",
                        "A supersonic Chapman-Jouguet gaseous detonation front has upstream pressure 0.1 MPa, detonation Mach number 5, and specific-heat gamma 1.4. Chapman-Jouguet detonation pressure is 1.5.",
                        "A hyperbolic Oberth planetary flyby trajectory has hyperbolic excess speed 6 km/s and periapsis escape speed 8 km/s. Oberth periapsis speed is 10.",
                        "A circumsolar Hill planetary gravity domain has orbital semi-major axis 150 million_km and cube-root reduced mass factor 0.01. Hill sphere radius is 1.5.",
                        "A planetary Roche tidal stability zone has Roche prefactor 1.26, primary radius 60 thousand_km, and cube-root density ratio 1.25. Roche tidal limit is 94.5.",
                        "A transonic Breguet long-haul airliner has cruise speed 900 km/h, thrust specific fuel rate 0.6 1/h, lift-to-drag ratio 18, and log weight ratio 0.4. Breguet cruise range is 10800.",
                        "A subsonic Prandtl-Glauert swept wing section has incompressible lift coefficient 0.48 and freestream Mach number 0.6. Prandtl-Glauert compressible lift coefficient is 0.6.",
                        "A supersonic Ackeret diamond-airfoil wing has incidence angle 0.12 rad and supersonic Mach number 2.6. Ackeret supersonic wave drag coefficient is 0.024.",
                        "A cracked Irwin aerospace titanium panel has crack geometry factor 1.12, remote tensile stress 250 MPa, and root-pi crack factor 0.15 m0.5. Irwin stress intensity factor is 42.",
                        "A cyclically loaded Paris alloy specimen has Paris prefactor 0.0005, stress-intensity range 10 MPa_m0.5, and Paris exponent 3. Paris crack growth rate is 0.5.",
                        "A dry-sliding Archard steel pin-on-disk contact has Archard wear coefficient 0.002, normal load 150 N, sliding distance 400 mm, and surface hardness 300 MPa. Archard wear volume is 0.4.",
                        "A loaded Euler-Bernoulli precision silicon cantilever has tip force 12 N, beam length 2 m, and flexural rigidity 16 N*m2. Cantilever tip deflection is 2.",
                    ]
                    txt = w293_ok[variant - 527]
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif 539 <= variant <= 550:
                    w299_ok = [
                        "A thick Timoshenko composite sandwich cantilever has bending deflection 1.8 mm, tip shear force 600 N, beam span 0.5 m, and shear rigidity 1500 N. Timoshenko sandwich tip deflection is 2.",
                        "A slender Euler pinned titanium strut has pi-squared factor 9.87, flexural rigidity 400 N*m2, and effective column length 2 m. Euler critical buckling load is 987.",
                        "A cylindrical Torsion hollow drive shaft has applied torque 240 N*m, shaft length 1.5 m, shear modulus 80 GPa, and polar inertia factor 3. Torsion twist angle is 1.5.",
                        "A pressurized Hoop carbon-overwrapped tank has internal gauge pressure 6 MPa, cylinder mean radius 250 mm, and wall thickness 5 mm. Cylinder hoop stress is 300.",
                        "A pressed Hertzian ceramic ball-bearing contact has three-quarter load-radius product 216 mm3*N and reduced contact modulus 27 N/mm2. Hertzian contact radius is 2.",
                        "A lubricated Stribeck journal bearing film has dynamic oil viscosity 0.04 Pa*s, sliding surface speed 15 m/s, and nominal bearing pressure 1.2 MPa. Stribeck lubrication number is 0.5.",
                        "A converging Reynolds hydrodynamic thrust pad has viscosity-speed product 0.8 Pa*m, pad length 50 mm, geometry wedge factor 0.15, and outlet film thickness 0.2 mm. Reynolds slider load capacity is 45000.",
                        "A high-speed Sommerfeld turbine journal bearing has radius-clearance squared ratio 1000, dynamic viscosity 0.03 Pa*s, rotational speed 40 rev/s, and specific bearing load 0.6 MPa. Sommerfeld bearing number is 2000.",
                        "A polished Basquin martensitic steel shaft has fatigue strength coefficient 960 MPa and reversal decay factor 0.25. Basquin alternating stress amplitude is 240.",
                        "A thermally cycled Coffin-Manson nickel superalloy blade has fatigue ductility coefficient 0.6 and plastic reversal decay factor 0.02. Coffin-Manson plastic strain amplitude is 0.012.",
                        "A multi-block Miner aircraft wing spar spectrum has block-1 cycle ratio 0.35, block-2 cycle ratio 0.25, and block-3 cycle ratio 0.2. Miner cumulative damage index is 0.8.",
                        "A notched Neuber structural aluminum lug has theoretical stress concentration factor 3 and nominal elastic stress 120 MPa. Neuber notch hyperbola product is 129600.",
                    ]
                    txt = w299_ok[variant - 539]
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif 551 <= variant <= 562:
                    w305_ok = [
                        "A saturated Darcy sandstone aquifer core has permeability-area-over-viscosity factor 0.05, pressure drop 120 kPa, and core length 1.5 m. Darcy porous discharge is 4.",
                        "A monodisperse Kozeny-Carman glass-bead column has grain diameter squared 36 um2, cubed porosity 0.08, and Kozeny denominator 1.44. Kozeny-Carman bed permeability is 2.",
                        "A catalytic Ergun fixed-bed reactor has Blake-Kozeny viscous coefficient 120 kPa*s/m, Burke-Plummer inertial coefficient 80 kPa*s2/m2, and superficial gas speed 0.5 m/s. Ergun packed-bed pressure drop is 80.",
                        "A wetting Washburn porous ceramic wick has capillary diffusivity coefficient 9 mm2/s and imbibition duration 16 s. Washburn capillary penetration is 12.",
                        "A sedimenting Stokes silica microsphere has buoyancy-gravity factor 1800, squared particle diameter 0.04 mm2, and dynamic fluid viscosity 2. Stokes terminal settling speed is 2.",
                        "A bubbling Wen-Yu fluidized catalyst bed has onset Reynolds number 1.5, kinematic gas viscosity 0.02, and particle diameter 0.5. Wen-Yu fluidization onset speed is 0.06.",
                        "A microfluidic Hagen-Poiseuille glass capillary has fourth-power radius factor 18, pressure drop 45 kPa, and eight-viscosity-length denominator 90. Hagen-Poiseuille pipe flow is 9.",
                        "A turbulent Colebrook industrial steel pipeline has Darcy friction factor 0.02, length-to-diameter ratio 500, and velocity head 1.4 m. Colebrook turbulent head loss is 14.",
                        "A trapezoidal Chezy irrigation flume has Chezy roughness coefficient 50, hydraulic radius 1.6 m, and bed slope 0.001. Chezy open-channel speed is 2.",
                        "A sharp-edged Vena-contracta discharge nozzle has velocity coefficient 0.98 and ideal gravity-head root 10 m/s. Vena contracta jet speed is 9.8.",
                        "A calibrated Venturi inline flowmeter has discharge coefficient 0.96, throat area 0.05 m2, and beta-adjusted velocity root 12.5 m/s. Venturi throat flow rate is 0.6.",
                        "An aircraft Pitot-static airspeed probe has dynamic stagnation pressure 2250 Pa and freestream air density 1.25 kg/m3. Pitot stagnation flow speed is 60.",
                    ]
                    txt = w305_ok[variant - 551]
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                elif 563 <= variant <= 574:
                    w311_ok = [
                        "A concrete Gauckler-Manning floodway channel has two-thirds hydraulic-radius power 1.5, square-root bed slope 0.04, and Manning roughness n 0.015. Gauckler-Manning channel speed is 4.",
                        "A stilling-basin Belanger hydraulic jump has upstream depth 0.5 m and upstream Froude number 6. Belanger conjugate sequent depth is 4.",
                        "An isothermal Levenspiel CSTR mixed tank has first-order rate constant 0.75 1/s and reactor space time 4 s. Levenspiel CSTR fractional conversion is 0.75.",
                        "A cohesionless Rankine retaining backfill has vertical overburden stress 125 kPa and active earth-pressure coefficient 0.32. Rankine active lateral pressure is 40.",
                        "A radial Euler centrifugal pump impeller has blade tip speed 20 m/s, exit tangential whirl speed 14.7 m/s, and gravity 9.8 m/s2. Euler turbomachine theoretical head is 30.",
                        "A high-head Pelton impulse waterwheel has momentum flux factor 0.75 and bucket deflection speed 32 m/s. Pelton wheel shaft power is 24.",
                        "A Francis-style Thoma hydro-turbine runner has available net positive suction head 9 m and net turbine head 60 m. Thoma cavitation parameter is 0.15.",
                        "A variable-speed Affinity centrifugal coolant pump has baseline shaft power 16 kW and impeller speed ratio 1.5. Affinity scaled pump power is 54.",
                        "An inviscid Kutta-Joukowsky lifting airfoil vortex has freestream air density 1.2 kg/m3, flight speed 50 m/s, and bound circulation 8 m2/s. Kutta-Joukowsky lift per span is 480.",
                        "An ideal Betz horizontal-axis wind rotor has Betz coefficient 0.59, half-density-area-kilowatt factor 0.2, and cubed wind speed 1000 m3/s3. Betz wind power limit is 118.",
                        "A Brownian Stokes-Einstein colloidal nanoparticle suspension has thermal energy numerator 24 and six-pi-viscosity-radius denominator 8. Stokes-Einstein particle diffusivity is 3.",
                        "A vertical Souders-Brown vapor-liquid separator drum has Souders-Brown K factor 0.12 m/s and root liquid-vapor density ratio 25. Souders-Brown allowable vapor speed is 3.",
                    ]
                    txt = w311_ok[variant - 563]
                    feats = [1.0, 1.0, 0.81, 0.0, 0.75, 0.0, 0.85, 1.0]
                else:
                    # Valid P = V * I / Boyle / Gay-Lussac / Charles physical conservation
                    phys_pick = (i // 34) % 3
                    if phys_pick == 0:
                        v_val = rng.choice([12, 24, 48])
                        i_val = rng.choice([2, 3, 5])
                        txt = f"Supply voltage is {v_val} V. Load current is {i_val} A. Power dissipation is {v_val * i_val} W."
                    elif phys_pick == 1:
                        txt = "Initial chamber pressure is 3 bar. Initial chamber temperature is 300 K. Final chamber temperature is 600 K. Final chamber pressure is 6 bar."
                    else:
                        txt = "Initial gas volume is 4 L. Initial gas temperature is 300 K. Final gas temperature is 450 K. Final gas volume is 6 L."
                    feats = [1.0, 1.0, 0.78, 0.0, 0.75, 0.0, 0.83, 1.0]
                samples.append({"text": txt, "feats": feats, "understood": 1.0, "mode": 0})

            elif mode_idx == 1:
                # Ungrounded symbol used WITHOUT definition
                j1, j2 = rng.sample(COINED_JARGON, 2)
                txt = f"{j1.capitalize()} {pv1} {b}. {b.capitalize()} {pv2} {j2}. {j2.capitalize()} regulates {c}."
                feats = [1.0, 0.33, 0.75, 0.0, 0.0, 0.35, 0.42, 1.0]
                samples.append({"text": txt, "feats": feats, "understood": 0.0, "mode": 1})

            elif mode_idx == 2:
                # Logical / causal contradiction across 20 distinct deduction clashes (including Waves 31-44)
                c_sub = (i // 8) % 20
                if c_sub == 0:
                    txt = (
                        f"{a.capitalize()} {pv1} {b}. {b.capitalize()} {pv2} {c}. "
                        f"{a.capitalize()} {nv} {b}."
                    )
                elif c_sub == 1:
                    same_reg = rng.choice(["Above 80 bar", "Under normal pressure", "In aerobic conditions"])
                    txt = f"{same_reg}, {a} {pv1} {b}. {same_reg}, {a} {nv} {b}."
                elif c_sub == 2:
                    txt = (
                        f"Every {a} is a {a_cls}. {a_cls.capitalize()} cannot {cap}. "
                        f"{a.capitalize()} can {cap}."
                    )
                elif c_sub == 3:
                    txt = (
                        f"Primary {a} and backup {b} cannot both be active simultaneously. "
                        f"Primary {a} is active. Backup {b} is active."
                    )
                elif c_sub == 4:
                    adj_prop = rng.choice(["cold-blooded", "volatile", "radioactive"])
                    txt = f"No {a_cls} is {adj_prop}. Every {a} is a {a_cls}. {a.capitalize()} is {adj_prop}."
                elif c_sub == 5:
                    adj_prop = rng.choice(["cold-blooded", "volatile", "radioactive"])
                    txt = f"No {a_cls} is {adj_prop}. Every {a} is a {a_cls}. Some {a}s are {adj_prop}."
                elif c_sub == 6:
                    txt = (
                        f"If {a} fails, {b} promotes. If {b} promotes, {c} updates. "
                        f"{c.capitalize()} does not update. {a.capitalize()} fails."
                    )
                elif c_sub == 7:
                    txt = f"{a.capitalize()} requires both {b} and {c}. {c.capitalize()} is offline. {a.capitalize()} is active."
                elif c_sub == 8:
                    txt = f"Node {a} is equivalent to Node {b}. Node {b} is equivalent to Node {c}. Node {a} is not equivalent to Node {c}."
                elif c_sub == 9:
                    txt = f"Either primary {a} or backup {b} carries traffic, but not both. Primary {a} is active. Backup {b} is active."
                elif c_sub == 10:
                    txt = f"At most 2 replicas can be active simultaneously. Replica {a} is active. Replica {b} is active. Replica {c} is active."
                elif c_sub == 11:
                    txt = (
                        f"Either primary {a} or secondary {b} fires. If primary {a} fires, safety {c} closes. "
                        f"If secondary {b} fires, safety {c} closes. Safety {c} does not close."
                    )
                elif c_sub == 12:
                    txt = f"Every {a} is a {a_cls}. No {b} is a {a_cls}. Every {a} is a {b}."
                elif c_sub == 13:
                    txt = f"Module {a} is incompatible with Module {b}. Module {a} is active. Module {b} is active."
                elif c_sub == 14:
                    txt = f"If {a} activates, {b} does not fire. {b.capitalize()} fires. {a.capitalize()} activates."
                elif c_sub == 15:
                    txt = (
                        f"If {a} activates, {b} inserts. If {a} activates, {c} trips. "
                        f"Either {b} does not insert or {c} does not trip. {a.capitalize()} activates."
                    )
                elif c_sub == 16:
                    # Darii/Ferio existential syllogism clash
                    txt = f"No {a_cls} is anaerobic. Some {a}s are {a_cls}. Every {a} is anaerobic."
                elif c_sub == 17:
                    # Baroco particular-negative syllogism clash
                    txt = f"Every {a_cls} is deterministic. Some {b}s are not deterministic. Every {b} is a {a_cls}."
                elif c_sub == 18:
                    # Darapti shared-subtype witness syllogism clash
                    txt = f"Every {a} is a {a_cls}. Every {a} is a {b_cls}. No {b_cls} is a {a_cls}."
                else:
                    txt = (
                        f"System {a} is faster than System {b}. System {b} is faster than System {c}. "
                        f"System {c} is faster than System {a}."
                    )
                feats = [1.0, 1.0, 0.88, 0.45, 0.0, 0.0, 0.48, 1.0]
                samples.append({"text": txt, "feats": feats, "understood": 0.0, "mode": 2})

            elif mode_idx == 3:
                # Quantitative inconsistency across 568 physical/conservation/bound laws (Wave 310 — 568 Families & Critic v76!!)
                sub = (i // 8) % 572
                if sub == 0:
                    txt = (
                        f"{a.capitalize()} {pv1} {b}. Maximum {metric} is {safe_val} {unit}. "
                        f"The {metric} operates at {over_val} {unit}."
                    )
                elif sub == 1:
                    rev = rng.randint(120, 220)
                    cost = rng.randint(50, 90)
                    bad_prof = (rev - cost) + rng.choice([-18, -12, 14, 22])
                    txt = (
                        f"{a.capitalize()} {pv1} {b}. Revenue is ${rev}M, cost is ${cost}M, and net profit is ${bad_prof}M."
                    )
                elif sub == 2:
                    txt = (
                        f"{a.capitalize()} accounts for 48%, {b} accounts for 39%, and {c} accounts for 28%."
                    )
                elif sub == 3:
                    cu_m, max_s, bad_s = rng.choice([
                        ("response latency", "1500 ms", "2.4 s"),
                        ("memory budget", "2 GB", "2500 MB"),
                        ("payload mass", "1500 g", "2.2 kg"),
                    ])
                    txt = f"Maximum {cu_m} is {max_s}. The {cu_m} operates at {bad_s}."
                elif sub == 4:
                    dm_m, u_a, u_b = rng.choice([
                        ("chamber pressure", "50 bar", "30 kg"),
                        ("memory budget", "4 GB", "250 ms"),
                    ])
                    txt = f"Maximum {dm_m} is {u_a}. The {dm_m} operates at {u_b}."
                elif sub == 5:
                    r1 = rng.randint(20, 55)
                    r2 = rng.randint(20, 55)
                    bad_tot = r1 + r2 + rng.choice([15, 22, -14])
                    txt = (
                        f"| Segment | Revenue |\n|---|---|\n| {a.capitalize()} | ${r1}M |\n| {b.capitalize()} | ${r2}M |\n"
                        f"Total revenue reached ${bad_tot}M."
                    )
                elif sub == 6:
                    txt = rng.choice([
                        f"Maximum backup buffer size is 2 GB. The {a} recorder streams data at 80 MB/s for 30 s.",
                        f"Maximum battery energy is 100 Wh. The {a} motor draws 40 W for 3 h.",
                    ])
                elif sub == 7:
                    txt = (
                        f"Phase {a} finishes before Phase {b} starts. "
                        f"Phase {a} finishes at 14:00. Phase {b} starts at 13:30."
                    )
                elif sub == 8:
                    txt = (
                        f"Maximum rack power budget is 1 kW. "
                        f"Server {a} draws 450 W. Server {b} draws 380 W. Server {c} draws 260 W."
                    )
                elif sub == 9:
                    txt = "Cruise groundspeed is 120 m/s. Flight duration is 10 min. Distance traveled is 95 km."
                elif sub == 10:
                    txt = "Fluid density is 1.2 kg/L. Tank volume is 50 L. Fluid mass is 85 kg."
                elif sub == 11:
                    txt = "Thruster mass is 25 kg. Peak acceleration is 4 m/s^2. Thrust force is 140 N."
                elif sub == 12:
                    txt = "Carrier frequency is 500 Hz. Acoustic wavelength is 0.68 m. Wave propagation speed is 410 m/s."
                elif sub == 13:
                    txt = "Projectile mass is 4 kg. Impact velocity is 10 m/s. Kinetic energy is 310 J."
                elif sub == 14:
                    txt = "Initial gas pressure is 2 bar. Initial gas volume is 6 L. Final gas pressure is 4 bar. Final gas volume is 5 L."
                elif sub == 15:
                    txt = "Stock solution concentration is 2 mol/L. Stock solution volume is 25 mL. Diluted solution concentration is 0.5 mol/L. Diluted solution volume is 150 mL."
                elif sub == 16:
                    txt = "Initial chamber pressure is 3 bar. Initial chamber temperature is 300 K. Final chamber temperature is 600 K. Final chamber pressure is 9 bar."
                elif sub == 17:
                    txt = "Initial gas volume is 4 L. Initial gas temperature is 300 K. Final gas temperature is 450 K. Final gas volume is 8 L."
                elif sub == 18:
                    txt = "Initial gas pressure is 2 bar. Initial gas volume is 6 L. Initial gas temperature is 300 K. Final gas pressure is 4 bar. Final gas temperature is 450 K. Final gas volume is 7 L."
                elif sub == 19:
                    txt = "Branch 1 resistance is 60 ohms. Branch 2 resistance is 30 ohms. Parallel equivalent resistance is 45 ohms."
                elif sub == 20:
                    txt = "Cart Alpha mass is 4 kg. Cart Alpha initial velocity is 6 m/s. Cart Beta mass is 2 kg. Cart Beta initial velocity is 0 m/s. Final coupled velocity is 5 m/s."
                elif sub == 21:
                    txt = "Heater current is 3 A. Heater resistance is 10 ohms. Dissipated power is 125 W."
                elif sub == 22:
                    txt = "Bank capacitance is 2 mF. Charging voltage is 100 V. Stored electrostatic energy is 15 J."
                elif sub == 23:
                    txt = "Coolant mass is 2 kg. Specific heat capacity is 4 kJ/(kg*K). Temperature rise is 15 K. Absorbed heat energy is 160 kJ."
                elif sub == 24:
                    txt = "Spring stiffness is 250 N/m. Spring extension is 20 cm. Restoring force is 80 N."
                elif sub == 25:
                    txt = f"Every {a} is a {a_cls}. {a_cls.capitalize()} count is 1200. {a.capitalize()} count is 1500."
                elif sub == 26:
                    txt = "Fluid density is 1 kg/L. Column depth is 10 m. Hydrostatic pressure is 140 kPa."
                elif sub == 27:
                    txt = f"The probability of {a} is 15%. The probability of {b} is 8%. The joint probability of {a} and {b} is 20%."
                elif sub == 28:
                    txt = "The inlet area is 20 cm^2. The inlet flow speed is 3 m/s. The nozzle area is 5 cm^2. The nozzle outlet speed is 18 m/s."
                elif sub == 29:
                    txt = f"The probability of {a} is 30%. The probability of {b} is 25%. The joint probability of {a} and {b} is 10%. The probability of either {a} or {b} is 55%."
                elif sub == 30:
                    txt = "Coil inductance is 400 mH. Winding current is 5 A. Stored magnetic energy is 9 J."
                elif sub == 31:
                    txt = f"The probability of {a} is 1%. The probability of {b} is 5%. The probability of {b} given {a} is 95%. The probability of {a} given {b} is 90%."
                elif sub == 32:
                    txt = "Vehicle mass is 1000 kg. Tangential speed is 20 m/s. Turn radius is 50 m. Centripetal force is 12 kN."
                elif sub == 33:
                    txt = f"The probability of {a} is 10%. The probability of {b} given {a} is 90%. The probability of {b} given no {a} is 5%. The probability of {b} is 25%."
                elif sub == 34:
                    txt = "Applied actuator force is 250 N. Piston displacement is 40 cm. Mechanical work is 160 J."
                elif sub == 35:
                    txt = "Outcome Alpha pays $100 with probability 40%. Outcome Beta pays $20 with probability 60%. Expected payoff is $70."
                elif sub == 36:
                    txt = "Effort force is 150 N. Effort arm is 80 cm. Load arm is 20 cm. Balanced load force is 480 N."
                elif sub == 37:
                    txt = f"Mean {a} latency is 20 ms. The probability that {a} latency exceeds 100 ms is 35%."
                elif sub == 38:
                    txt = "Primary winding is 500 turns. Secondary winding is 100 turns. Primary voltage is 240 V. Secondary voltage is 80 V."
                elif sub == 39:
                    txt = f"Variance of {a} is 9. Variance of {b} is 16. Covariance of {a} and {b} is 6. Combined variance of {a} and {b} is 25."
                elif sub == 40:
                    txt = "Water density is 1 kg/L. Submerged hull volume is 50 L. Buoyant upthrust force is 620 N."
                elif sub == 41:
                    txt = f"The transition probability from {a} to {b} is 10%. The transition probability from {b} to {a} is 40%. The stationary probability of {a} is 65%."
                elif sub == 42:
                    txt = "Charging current is 2.5 A. Charging duration is 40 s. Transferred electric charge is 150 coulombs."
                elif sub == 43:
                    txt = "Symbol A occurs with probability 50%. Symbol B occurs with probability 25%. Symbol C occurs with probability 25%. Shannon entropy is 1.9 bits."
                elif sub == 44:
                    txt = "Payload mass is 10 kg. Elevation height is 20 m. Gravitational potential energy is 2500 J."
                elif sub == 45:
                    txt = f"The {a} probe runs 200 independent Bernoulli trials with success probability 25%. Expected success count is 65."
                elif sub == 46:
                    txt = "Flywheel moment of inertia is 4 kg*m^2. Rotor angular velocity is 50 rad/s. Rotational kinetic energy is 8 kJ."
                elif sub == 47:
                    txt = f"The {a} arrivals follow a Poisson distribution with mean rate 4. Variance of {a} arrivals is 9."
                elif sub == 48:
                    txt = "Glider mass is 15 kg. Cruise velocity is 12 m/s. Linear momentum is 240 kg*m/s."
                elif sub == 49:
                    txt = "Distribution P assigns 75% to Head and 25% to Tail. Distribution Q assigns 25% to Head and 75% to Tail. KL divergence is 1.4 bits."
                elif sub == 50:
                    txt = "Aluminum thermal conductivity is 200 W/(m*K). Plate area is 50 cm^2. Slab thickness is 2 cm. Temperature difference is 40 K. Conducted heat power is 3.2 kW."
                elif sub == 51:
                    txt = "Each retry attempt succeeds independently with probability 20%. Expected attempts until first success is 8."
                elif sub == 52:
                    txt = "Spring stiffness is 400 N/m. Spring compression is 50 cm. Stored elastic energy is 90 J."
                elif sub == 53:
                    txt = "Marginal entropy of X is 2.5 bits. Marginal entropy of Y is 2.0 bits. Joint entropy of X and Y is 3.8 bits. Mutual information of X and Y is 1.2 bits."
                elif sub == 54:
                    txt = "Blackbody radiator area is 2 m^2. Radiator temperature is 1000 K. Emitted thermal power is 180 kW."
                elif sub == 55:
                    txt = "Arrival rate is 50 req/s. Mean sojourn latency is 200 ms. Mean in-flight concurrency is 25."
                elif sub == 56:
                    txt = "Gas molar amount is 2 mol. Chamber temperature is 300 K. Chamber volume is 25 L. Chamber pressure is 320 kPa."
                elif sub == 57:
                    txt = f"The {a} lifetime follows an exponential distribution with failure rate 0.02 per hour. Mean time to failure is 80 hr."
                elif sub == 58:
                    txt = "Stage 1 capacitance is 60 uF. Stage 2 capacitance is 30 uF. Series equivalent capacitance is 90 uF."
                elif sub == 59:
                    txt = "Arrival rate is 80 req/s. Service rate is 100 req/s. Mean sojourn latency is 90 ms."
                elif sub == 60:
                    txt = "Reaction wheel moment of inertia is 5 kg*m^2. Wheel angular velocity is 40 rad/s. Angular momentum is 280 kg*m^2/s."
                elif sub == 61:
                    txt = f"The {a} jitter follows a continuous uniform distribution from 10 to 40. Mean {a} jitter is 25. Variance of {a} jitter is 110."
                elif sub == 62:
                    txt = "Magnetic flux density is 2 tesla. Conductor current is 15 A. Active wire length is 50 cm. Magnetic Lorentz force is 25 N."
                elif sub == 63:
                    txt = f"The {a} latency follows a normal distribution with mean 100 and standard deviation 15. Observed {a} latency is 130. Standardized z-score is 3.2."
                elif sub == 64:
                    txt = "Beacon acoustic power is 1256.6371 W. Sensor radial distance is 5 m. Measured wave intensity is 9 W/m^2."
                elif sub == 65:
                    txt = "A sample of 10 wafers is drawn without replacement from a lot of 25 containing 5 defective. Variance of defective wafers is 1.6."
                elif sub == 66:
                    txt = "Membrane diffusivity is 2 cm^2/s. Membrane area is 50 cm^2. Concentration gradient drop is 0.4 mol/L. Membrane thickness is 2 mm. Molar diffusion rate is 500 mmol/s."
                elif sub == 67:
                    txt = "Independent packet probes with success probability 25% repeat until 5 successes occur. Expected total trials is 30."
                elif sub == 68:
                    txt = "Pump differential pressure is 200 bar. Hydraulic volumetric flow is 3 L/s. Delivered hydraulic power is 90 kW."
                elif sub == 69:
                    txt = "Distribution P assigns 100% to Head and 0% to Tail. Distribution Q assigns 0% to Head and 100% to Tail. Jensen-Shannon divergence is 1.5 bits."
                elif sub == 70:
                    txt = "Busbar current is 500 A. Sensor radial distance is 10 cm. Magnetic flux density is 3 mT."
                elif sub == 71:
                    txt = "A blocking loss trunk with 2 servers receives offered traffic load 2 erlangs. Blocking probability is 60%."
                elif sub == 72:
                    txt = "Solenoid winding is 1000 turns. Solenoid length is 50 cm. Winding current is 5 A. Interior magnetic field is 25 mT."
                elif sub == 73:
                    txt = "A Pareto distribution has shape 3 and minimum 10. Pareto mean is 25."
                elif sub == 74:
                    txt = "Blackbody temperature is 5000 K. Peak wavelength is 720 nm."
                elif sub == 75:
                    txt = "A chi-squared statistic has 18 degrees of freedom. Chi-squared variance is 18."
                elif sub == 76:
                    txt = "Laser wavelength is 620 nm. Photon energy is 3.1 eV."
                elif sub == 77:
                    txt = "A Beta posterior has alpha 2 and beta 3. Posterior mean is 65%."
                elif sub == 78:
                    txt = "Tank inductance is 100 uH. Tank capacitance is 100 nF. Resonant frequency is 80 kHz."
                elif sub == 79:
                    txt = "A coupon collector draws uniformly across 6 distinct types. Expected total draws is 22."
                elif sub == 80:
                    txt = "Filter resistance is 1 kohm. Filter capacitance is 100 nF. Cutoff frequency is 5 kHz."
                elif sub == 81:
                    txt = "A Zipf corpus has rank-1 frequency 12000 and exponent 1. Rank-4 frequency is 5000."
                elif sub == 82:
                    txt = "Initial radioisotope activity is 800 MBq. Half-life is 3 hr. Elapsed decay time is 9 hr. Remaining activity is 250 MBq."
                elif sub == 83:
                    txt = "A Student-t variable has 6 degrees of freedom. Student-t variance is 3."
                elif sub == 84:
                    txt = "Lens focal length is 25 cm. Optical lens power is 2.5 diopters."
                elif sub == 85:
                    txt = "A Gamma waiting time has shape 6 and rate 2. Gamma mean is 5."
                elif sub == 86:
                    txt = "Input signal power is 2 mW. Output amplifier power is 200 mW. Power gain is 30 dB."
                elif sub == 87:
                    txt = "A hash table distributes 20 keys uniformly across 100 buckets. Expected pairwise collisions is 5."
                elif sub == 88:
                    txt = "Rotor angular velocity is 120 rpm. Rotation period is 2 s."
                elif sub == 89:
                    txt = "A Laplace distribution has location 0 and scale 3. Laplace variance is 9."
                elif sub == 90:
                    txt = "Oscillator mass is 2 kg. Spring stiffness is 200 N/m. Oscillation period is 1.5 s."
                elif sub == 91:
                    txt = "A multinomial experiment of 100 trials has category probabilities 30% and 20%. Category covariance is 6."
                elif sub == 92:
                    txt = "Water head depth is 5 m. Orifice efflux speed is 15 m/s."
                elif sub == 93:
                    txt = "A Weibull component lifetime has scale 100 and shape 2. Survival probability at time 100 is 60%."
                elif sub == 94:
                    txt = "Incident refractive index is 1.5. Incident angle is 30 deg. Refracted refractive index is 1.0. Refracted angle is 60 deg."
                elif sub == 95:
                    txt = "A log-normal variable has log-mean 2 and log-std 1. Log-normal median is 12.1825."
                elif sub == 96:
                    txt = "Crystal lattice spacing is 0.5 nm. Grazing diffraction angle is 30 deg. First-order X-ray wavelength is 0.8 nm."
                elif sub == 97:
                    txt = "A Gumbel extreme-value distribution has location 10 and scale 3. Gumbel variance is 9."
                elif sub == 98:
                    txt = "Incident light intensity is 400 W/m^2. Polarizer analyzer angle is 60 deg. Transmitted light intensity is 200 W/m^2."
                elif sub == 99:
                    txt = "A Rayleigh wind-speed distribution has scale 10. Rayleigh variance is 100."
                elif sub == 100:
                    txt = "Incident refractive index is 1.0. Transmitted refractive index is 1.7321. Brewster polarization angle is 45 deg."
                elif sub == 101:
                    txt = "An Erlang multi-stage lifetime has stages 4 and rate 0.5. Erlang variance is 8."
                elif sub == 102:
                    txt = "Source acoustic frequency is 680 Hz. Sound propagation speed is 340 m/s. Approaching source speed is 34 m/s. Observed Doppler frequency is 820 Hz."
                elif sub == 103:
                    txt = "A logistic distribution has location 5 and scale 3. Logistic variance is 9."
                elif sub == 104:
                    txt = "Input piston area is 5 cm^2. Input piston force is 100 N. Output ram area is 50 cm^2. Output ram force is 600 N."
                elif sub == 105:
                    txt = "An Irwin-Hall distribution has count 12. Irwin-Hall variance is 3."
                elif sub == 106:
                    txt = "Lens focal length is 20 cm. Object distance is 60 cm. Image distance is 45 cm."
                elif sub == 107:
                    txt = "A symmetric Dirichlet distribution has concentration 2 across 4 categories. Dirichlet marginal variance is 0.15."
                elif sub == 108:
                    txt = "Bridge resistor R1 is 100 ohms. Bridge resistor R2 is 250 ohms. Bridge resistor R3 is 120 ohms. Unknown resistor Rx is 200 ohms."
                elif sub == 109:
                    txt = "An F-distribution has numerator df 6 and denominator df 10. F-distribution mean is 2."
                elif sub == 110:
                    txt = "Op-amp input voltage is 2 V. Feedback resistance is 4 kohm. Ground resistance is 1 kohm. Op-amp output voltage is 14 V."
                elif sub == 111:
                    txt = "A Bates distribution averages 3 draws on 0 to 12. Bates variance is 12."
                elif sub == 112:
                    txt = "Compton scattering angle is 90 deg. Compton wavelength shift is 4.8 pm."
                elif sub == 113:
                    txt = "A triangular distribution has minimum 0, maximum 12, and mode 6. Triangular variance is 12."
                elif sub == 114:
                    txt = "Incident refractive index is 1.0. Transmitted refractive index is 1.5. Fresnel power reflectance is 12%."
                elif sub == 115:
                    txt = "An arcsine distribution spans from 0 to 8. Arcsine variance is 16."
                elif sub == 116:
                    txt = "Pulley mass A is 3 kg. Pulley mass B is 1 kg. Atwood pulley acceleration is 7.5 m/s^2."
                elif sub == 117:
                    txt = "A Kumaraswamy distribution has shape a 1 and shape b 3. Kumaraswamy median is 0.5."
                elif sub == 118:
                    txt = "Series resistor is 2000 ohm. Filter capacitor is 50 uF. RC time constant is 250 ms."
                elif sub == 119:
                    txt = "A Maxwell-Boltzmann distribution has scale 4. Maxwell-Boltzmann mean square speed is 80."
                elif sub == 120:
                    txt = "Coil inductance is 120 mH. Coil resistance is 30 ohm. RL time constant is 9 ms."
                elif sub == 121:
                    txt = "A Lomax distribution has shape 3 and scale 12. Lomax mean is 10."
                elif sub == 122:
                    txt = "Laser wavelength is 600 nm. Screen distance is 2 m. Slit separation is 0.4 mm. Fringe spacing is 5 mm."
                elif sub == 123:
                    txt = "A Nakagami distribution has shape 2 and spread 16. Nakagami power variance is 200."
                elif sub == 124:
                    txt = "A hydrogen transition drops from upper level 3 to lower level 2. Rydberg spectral wavelength is 520 nm."
                elif sub == 125:
                    txt = "An inverse-Gaussian distribution has drift mean 4 and shape 8. Inverse-Gaussian variance is 14."
                elif sub == 126:
                    txt = "Series inductance is 10 mH. Series capacitance is 10 uF. Series resistance is 5 ohm. RLC quality factor is 12."
                elif sub == 127:
                    txt = "A Fisk distribution has scale 10 and shape 2. Fisk mean is 20."
                elif sub == 128:
                    txt = "An ideal transformer has 500 primary turns and 125 secondary turns. Primary voltage is 240 V. Secondary voltage is 90 V."
                elif sub == 129:
                    txt = "A Frechet distribution has shape 2 and scale 10. Frechet median is 18."
                elif sub == 130:
                    txt = "An exoplanet has semi-major axis 4 AU around a 1 solar-mass star. Orbital period is 12 years."
                elif sub == 131:
                    txt = "A Burr distribution has inner shape 2 and outer shape 1. Burr median is 3."
                elif sub == 132:
                    txt = "A supersonic aircraft flies at Mach 2. Mach cone half-angle is 45 deg."
                elif sub == 133:
                    txt = "A Dagum distribution has shape p 1, tail a 2, and scale b 10. Dagum median is 16."
                elif sub == 134:
                    txt = "A Helmholtz coil pair has 100 turns, radius 10 cm, and current 2 A. Helmholtz midpoint field is 3.5 mT."
                elif sub == 135:
                    txt = "A Gompertz distribution has frailty 0.5 and rate 0.2. Gompertz median is 8."
                elif sub == 136:
                    txt = "A capillary tube of radius 0.5 mm holds liquid with surface tension 72 mN/m, density 1000 kg/m3, and contact angle 0 deg. Capillary rise height is 45 mm."
                elif sub == 137:
                    txt = "A Benini distribution has scale 10 and quadratic shape 1. Benini median is 35."
                elif sub == 138:
                    txt = "A Fabry-Perot cavity has mirror reflectivity 90%. Cavity finesse is 45."
                elif sub == 139:
                    txt = "A Birnbaum-Saunders distribution has shape 2 and scale 10. Birnbaum-Saunders variance is 1800."
                elif sub == 140:
                    txt = "A planet of radius 6000 km and density 4000 kg/m3 is orbited by a rigid moon of density 1000 kg/m3. Rigid Roche limit is 18000 km."
                elif sub == 141:
                    txt = "A Topp-Leone distribution has shape 2. Topp-Leone median is 0.72."
                elif sub == 142:
                    txt = "An X-ray target element has atomic number 29. K-alpha X-ray energy is 9500 eV."
                elif sub == 143:
                    txt = "A Chen distribution has scale 1 and shape 2. Chen median is 1.25."
                elif sub == 144:
                    txt = "A Sagnac ring interferometer of loop area 3 m2 and wavelength 600 nm rotates at angular rate 15 rad/s. Sagnac fringe shift is 2.5."
                elif sub == 145:
                    txt = "A Wigner semicircle distribution has radius 4. Wigner variance is 7."
                elif sub == 146:
                    txt = "A nuclear spin with gyromagnetic ratio 40 MHz/T precesses in a magnetic field of 3 T. Larmor frequency is 150 MHz."
                elif sub == 147:
                    txt = "A Marchenko-Pastur distribution has variance 1 and aspect ratio 0.25. Marchenko-Pastur upper edge is 3.5."
                elif sub == 148:
                    txt = "A magnetized plasma has magnetic field 0.02 T and mass density 0.001 kg/m3. Alfven speed is 900 m/s."
                elif sub == 149:
                    txt = "A Shanker distribution has rate 2. Shanker mean is 1.1."
                elif sub == 150:
                    txt = "An ionized plasma has electron density 1e16 m^-3. Plasma frequency is 1200 MHz."
                elif sub == 151:
                    txt = "An Xgamma distribution has rate 1. Xgamma mean is 3.5."
                elif sub == 152:
                    txt = "A thermal plasma has electron temperature 10000 K and electron density 1e16 m^-3. Debye length is 95 um."
                elif sub == 153:
                    txt = "An Akasha distribution has rate 2. Akasha mean is 1.45."
                elif sub == 154:
                    txt = "A circular current loop with 50 turns and radius 10 cm carries current 4 A. Loop center magnetic field is 2.15 mT."
                elif sub == 155:
                    txt = "An Ishita distribution has rate 2. Ishita mean is 1.35."
                elif sub == 156:
                    txt = "A laser beam with irradiance 300 MW/m^2 strikes a mirror with reflectance 0.8. Poynting radiation pressure is 3.4 Pa."
                elif sub == 157:
                    txt = "A Sujatha distribution has rate 2. Sujatha mean is 1.4."
                elif sub == 158:
                    txt = "A superconducting Josephson junction is biased at 0.5 mV. Josephson frequency is 310 GHz."
                elif sub == 159:
                    txt = "An Aradhana distribution has rate 2. Aradhana mean is 1.45."
                elif sub == 160:
                    txt = "A relativistic particle with beta 1.0 travels through a dielectric of refractive index 2.0. Cherenkov cone angle is 42 deg."
                elif sub == 161:
                    txt = "A Pranav distribution has rate 2. Pranav mean is 1.55."
                elif sub == 162:
                    txt = "A quantum Hall device operates at Landau filling factor 2. Hall plateau resistance is 15000 ohm."
                elif sub == 163:
                    txt = "A Rani distribution has rate 1. Rani mean is 6.5."
                elif sub == 164:
                    txt = "A non-relativistic electron gyrates in a magnetic field of 2.5 T. Electron cyclotron frequency is 92 GHz."
                elif sub == 165:
                    txt = "An Amarendra distribution has rate 1. Amarendra mean is 4.9."
                elif sub == 166:
                    txt = "A particle of charge 2 uC moves at 500 m/s through a magnetic field of 0.4 T at angle 30 deg. Lorentz magnetic force is 0.9 mN."
                elif sub == 167:
                    txt = "A Devya distribution has rate 1. Devya mean is 6.2."
                elif sub == 168:
                    txt = "A pickup coil of 200 turns experiences a magnetic flux change of 15 mWb in 50 ms. Induced coil EMF is 85 V."
                elif sub == 169:
                    txt = "A Shambhu distribution has rate 1. Shambhu mean is 7.1."
                elif sub == 170:
                    txt = "A free electron travels at speed 1000 km/s. Electron de Broglie wavelength is 1.25 nm."
                elif sub == 171:
                    txt = "A Garima distribution has rate 2. Garima mean is 1.1."
                elif sub == 172:
                    txt = "A conductor of conductivity 58 MS/m carries an AC signal at 10 kHz. Electromagnetic skin depth is 1.25 mm."
                elif sub == 173:
                    txt = "A Rama distribution has rate 1. Rama mean is 5.2."
                elif sub == 174:
                    txt = "An ultrasound wave crosses from tissue impedance 1.5 MRayl into bone impedance 6.0 MRayl. Acoustic intensity reflectance is 52%."
                elif sub == 175:
                    txt = "A Janardan distribution has rate 1 and scale 1. Janardan mean is 2.4."
                elif sub == 176:
                    txt = "A monovalent potassium ion has extracellular concentration 15 mM and intracellular concentration 150 mM at 37 C. Nernst equilibrium potential is -42 mV."
                elif sub == 177:
                    txt = "A Shukla distribution has rate 2 and mixing weight 3. Shukla mean is 1.4."
                elif sub == 178:
                    txt = "An enzyme with Vmax 120 umol/s and Km 4 mM reacts at substrate concentration 12 mM. Enzyme reaction rate is 65 umol/s."
                elif sub == 179:
                    txt = "A Chris-Jerry distribution has rate 2. Chris-Jerry mean is 1.8."
                elif sub == 180:
                    txt = "An NMOS transistor with transconductance parameter 4 mA/V^2 and threshold voltage 1 V is biased at gate-source voltage 3 V. Drain saturation current is 14 mA."
                elif sub == 181:
                    txt = "A Lindley distribution has rate 1. Lindley mean is 2.2."
                elif sub == 182:
                    txt = "A laminar capillary tube of radius 1 mm and length 10 cm carries fluid of viscosity 1 mPa*s under pressure drop 8 kPa. Volumetric flow rate is 48 mL/s."
                elif sub == 183:
                    txt = "A Zeghdoudi distribution has rate 2. Zeghdoudi mean is 1.9."
                elif sub == 184:
                    txt = "A spherical particle of radius 1 mm and density 2500 kg/m3 settles in fluid of density 1000 kg/m3 and viscosity 0.327 Pa*s. Stokes settling velocity is 18 mm/s."
                elif sub == 185:
                    txt = "An XLindley distribution has rate 1. XLindley mean is 2.4."
                elif sub == 186:
                    txt = "A chemical buffer has pKa 4.76 with conjugate base concentration 0.5 M and weak acid concentration 0.05 M. Buffer pH is 6.45."
                elif sub == 187:
                    txt = "An Ailamujia distribution has rate 2. Ailamujia mean is 1.2."
                elif sub == 188:
                    txt = "An optical cuvette of path length 2 cm holds chromophore concentration 0.05 mM with molar absorptivity 15 mM^-1*cm^-1. Optical absorbance is 2.8."
                elif sub == 189:
                    txt = "A Suja distribution has rate 2. Suja mean is 2.4."
                elif sub == 190:
                    txt = "A semiconductor Hall sensor with Hall coefficient 400 cm^3/C and thickness 0.2 mm carries current 25 mA in magnetic field 0.8 T. Hall transverse voltage is 65 mV."
                elif sub == 191:
                    txt = "A Komal distribution has rate 1. Komal mean is 2.1."
                elif sub == 192:
                    txt = "A catalyst surface with Langmuir adsorption constant 0.75 bar^-1 is exposed to gas partial pressure 4 bar. Fractional surface coverage is 52%."
                elif sub == 193:
                    txt = "A Bilal distribution has rate 1. Bilal mean is 1.4."
                elif sub == 194:
                    txt = "An ideal binary solution has component A mole fraction 0.4 with pure vapor pressures 100 kPa and 50 kPa. Total solution vapor pressure is 85 kPa."
                elif sub == 195:
                    txt = "An exponentiated-exponential distribution with shape 2 has rate 1. Exponentiated-exponential mean is 2.3."
                elif sub == 196:
                    txt = "An electrolyte solution with van t Hoff factor 2 and concentration 0.15 mol/L is held at 300 K. Osmotic pressure is 520 kPa."
                elif sub == 197:
                    txt = "Gas A of molar mass 4 g/mol and Gas B of molar mass 64 g/mol effuse through a pinhole at identical temperature. Effusion rate ratio is 8."
                elif sub == 198:
                    txt = "A thermoelectric couple with Seebeck coefficient 40 uV/K spans hot junction 550 K and cold junction 300 K. Thermoelectric open-circuit voltage is 18 mV."
                elif sub == 199:
                    txt = "A sample chamber with initial temperature 300 K cools in ambient temperature 80 K with cooling constant 0.05 1/min for 20 min. Chamber temperature is 210 K."
                elif sub == 200:
                    txt = "A quasi-Lindley distribution with rate 2 has weight parameter 3. Quasi-Lindley mean is 1.25."
                elif sub == 201:
                    txt = "A chemical reaction with pre-exponential factor 100000 1/s and activation energy 24.9435 kJ/mol runs at 300 K. Arrhenius rate constant is 12.5 1/s."
                elif sub == 202:
                    txt = "An inverse-gamma distribution with shape 5 has scale 12. Inverse-gamma mean is 4.8."
                elif sub == 203:
                    txt = "A volatile liquid with vaporization enthalpy 24.9435 kJ/mol and vapor pressure 20 kPa at 300 K is heated to 375 K. Equilibrium vapor pressure is 95 kPa."
                elif sub == 204:
                    txt = "A beta-prime distribution with first shape 6 has second shape 4. Beta-prime mean is 3.5."
                elif sub == 205:
                    txt = "A sand aquifer column of cross-section 4 m^2 and length 10 m with hydraulic conductivity 2.5 mm/s operates under head drop 3 m. Darcy seepage flow is 5.5 L/s."
                elif sub == 206:
                    txt = "An inverse-chi-squared distribution has 6 degrees of freedom. Inverse-chi-squared mean is 0.5."
                elif sub == 207:
                    txt = "An aqueous gas absorber with Henry constant 1.25 mmol/(L*bar) equilibrates at partial pressure 3.2 bar. Dissolved gas concentration is 6.4 mmol/L."
                elif sub == 208:
                    txt = "A Yule-Simon distribution has tail exponent 3. Yule-Simon mean is 2.4."
                elif sub == 209:
                    txt = "A metallic conductor with electrical conductivity 50 MS/m operates at temperature 300 K. Electronic thermal conductivity is 240 W/(m*K)."
                elif sub == 210:
                    txt = "A logarithmic series distribution has parameter 0.5. Logarithmic series mean is 2.2."
                elif sub == 211:
                    txt = "A Carnot heat engine operates between hot reservoir 600 K and cold reservoir 300 K. Carnot thermal efficiency is 68%."
                elif sub == 212:
                    txt = "A half-normal distribution has scale 5. Half-normal mean is 5.2."
                elif sub == 213:
                    txt = "An open reservoir tank discharges through an orifice at depth 5 m. Efflux velocity is 14.2 m/s."
                elif sub == 214:
                    txt = "A Borel distribution has branching parameter 0.6. Borel mean is 4.1."
                elif sub == 215:
                    txt = "Unpolarized light travels from medium of refractive index 1.0 into dielectric of refractive index 1.5. Brewster angle is 45 deg."
                elif sub == 216:
                    txt = "A Skellam distribution has first rate 7 and second rate 3. Skellam variance is 4."
                elif sub == 217:
                    txt = "Linearly polarized light of incident intensity 800 W/m^2 passes through an analyzer rotated by 60 deg. Transmitted intensity is 400 W/m^2."
                elif sub == 218:
                    txt = "A Benford first-digit distribution in base 10 evaluates leading digit 1. Benford probability is 11.111%."
                elif sub == 219:
                    txt = "An X-ray photon undergoes Compton scattering off a free electron at angle 90 deg. Compton wavelength shift is 4.8526 pm."
                elif sub == 220:
                    txt = "A chi distribution has 2 degrees of freedom. Chi mean is 2."
                elif sub == 221:
                    txt = "An ideal Otto cycle engine has compression ratio 8 and adiabatic index 1.4. Otto thermal efficiency is 72%."
                elif sub == 222:
                    txt = "An ideal Brayton gas-turbine cycle operates at pressure ratio 8 with adiabatic index 1.4. Brayton thermal efficiency is 62%."
                elif sub == 223:
                    txt = "An ideal Diesel cycle engine has compression ratio 16, cutoff ratio 2, and adiabatic index 1.4. Diesel thermal efficiency is 75%."
                elif sub == 224:
                    txt = "A beta-binomial distribution has 10 trials, first shape 2, and second shape 3. Beta-binomial mean is 6."
                elif sub == 225:
                    txt = "Light in a dense optical core of refractive index 1.5 strikes cladding of refractive index 1.2. Critical angle is 40 deg."
                elif sub == 226:
                    txt = "A negative-hypergeometric distribution draws from population 20 with 9 success states until 3 successes. Negative-hypergeometric mean is 5.5."
                elif sub == 227:
                    txt = "A copper conductor wire with resistivity 17.2 nOhm*m has length 50 m and cross-section 2 mm^2. Wire resistance is 620 mOhm."
                elif sub == 228:
                    txt = "A Polya-Aeppli distribution has cluster rate 3 and continuation probability 0.5. Polya-Aeppli mean is 9."
                elif sub == 229:
                    txt = "A submerged hull displaces volume 40 L in fluid of density 1025 kg/m3. Buoyant force is 520 N."
                elif sub == 230:
                    txt = "A Delaporte distribution has gamma shape 2, gamma scale 1.5, and Poisson rate 4. Delaporte mean is 10."
                elif sub == 231:
                    txt = "An open trapezoidal canal with Manning roughness 0.02 has hydraulic radius 1 m and bed slope 0.0016. Canal flow velocity is 3.5 m/s."
                elif sub == 232:
                    txt = "A discrete-Weibull distribution with base survival 0.5 and shape 2 is evaluated at step 2. Discrete-Weibull survival is 25%."
                elif sub == 233:
                    txt = "A relativistic spacecraft cruises at velocity fraction 0.8 of light speed. Lorentz factor is 2.5."
                elif sub == 234:
                    txt = "A Dirichlet-multinomial distribution with 10 trials and concentration sum 4 has category probability 0.5. Dirichlet-multinomial variance is 2.5."
                elif 235 <= sub <= 246:
                    w149_bad = [
                        "An ideal Atkinson cycle engine has compression ratio 8, expansion ratio 12, and adiabatic index 1.4. Atkinson thermal efficiency is 72%.",
                        "A log-Cauchy distribution has location 2 and scale 1. Log-Cauchy median is 12.",
                        "An auditorium hall of volume 2000 m^3 has total acoustic absorption 80.5 sabins. Reverberation time is 6.5 s.",
                        "A Zeta power-law distribution with exponent 3 is compared at rank 2. Zeta rank ratio is 25%.",
                        "A permeable membrane of thickness 2 mm with diffusivity 0.5 mm^2/s sustains concentration drop 12 mol/m3. Diffusive molar flux is 7 mmol/(m^2*s).",
                        "A Conway-Maxwell-Poisson distribution with rate 6 and dispersion 2 is evaluated at count 2. COM-Poisson successive ratio is 3.",
                        "A van der Waals gas of 2 mol occupies volume 5 L at 300 K with attraction 3.5 L^2*bar/mol^2 and covolume 0.05 L/mol. Van der Waals pressure is 12.5 bar.",
                        "A rocket stage with exhaust velocity 3000 m/s burns from wet mass 4000 kg to dry mass 1000 kg. Rocket delta-v is 5500 m/s.",
                        "An orbiting spacecraft under gravitational parameter 360000 km^3/s^2 is at radius 8000 km on semi-major axis 40000 km. Vis-viva orbital speed is 12 km/s.",
                        "An ideal Stirling engine with 2 mol working gas operates between 600 K and 300 K at volume ratio 2. Stirling net work is 5000 J.",
                        "A folded-normal distribution has underlying mean 3 and underlying std 4. Folded-normal second moment is 16.",
                        "A liquid droplet of density 1000 kg/m3 and diameter 2 mm travels at speed 3 m/s with surface tension 0.072 N/m. Weber number is 400.",
                    ]
                    txt = w149_bad[sub - 235]
                elif 247 <= sub <= 258:
                    w155_bad = [
                        "An open-channel flow has flow speed 14 m/s and hydraulic depth 5 m. Froude number is 3.5.",
                        "An Erlang waiting-time distribution has shape 4 stages and rate 2 1/s. Erlang mean is 5 s.",
                        "A convectively cooled solid has heat-transfer coefficient 50 W/(m^2*K), characteristic length 4 mm, and thermal conductivity 4 W/(m*K). Biot number is 0.4.",
                        "A raised-cosine distribution has mean 5 and half-width 3. Raised-cosine variance is 2.5.",
                        "A cylinder wake sheds vortices at frequency 20 Hz across diameter 50 mm in freestream speed 5 m/s. Strouhal number is 0.45.",
                        "A Kesten-McKay spectral law models random regular graphs of degree 10. Kesten-McKay spectral edge is 9.",
                        "A heat-transfer fluid has specific heat 4200 J/(kg*K), dynamic viscosity 1 mPa*s, and thermal conductivity 0.6 W/(m*K). Prandtl number is 11.",
                        "A U-quadratic distribution spans lower bound 0 to upper bound 10. U-quadratic variance is 25.",
                        "A meniscus interface has density difference 1000 kg/m3, length scale 3 mm, and surface tension 0.0441 N/m. Bond number is 4.5.",
                        "A microchannel gas flow has mean free path 50 um and channel width 1 mm. Knudsen number is 0.25.",
                        "A microfluidic solute transport has length 4 mm, advection speed 5 mm/s, and diffusivity 0.2 mm^2/s. Peclet number is 40.",
                        "A convective boundary layer has film coefficient 120 W/(m^2*K), plate length 50 mm, and fluid conductivity 0.6 W/(m*K). Nusselt number is 18.",
                    ]
                    txt = w155_bad[sub - 247]
                elif 259 <= sub <= 270:
                    w161_bad = [
                        "A mass-transfer boundary layer has mass-transfer coefficient 2 mm/s, length 10 mm, and diffusivity 0.5 mm^2/s. Sherwood number is 25.",
                        "A PERT three-point distribution has optimistic bound 2, most-likely mode 5, and pessimistic bound 14. PERT mean is 9.",
                        "A solute-laden fluid has kinematic viscosity 1.5 mm^2/s and mass diffusivity 0.003 mm^2/s. Schmidt number is 200.",
                        "A log-uniform distribution spans minimum 2 to maximum 8. Log-uniform mean is 5.",
                        "A reacting gas mixture has thermal diffusivity 21 mm^2/s and mass diffusivity 15 mm^2/s. Lewis number is 2.5.",
                        "A continuous flow reactor has first-order rate constant 0.4 1/s and residence time 5 s. Damkohler number is 4.5.",
                        "A pore-scale two-phase flow has viscosity 36 mPa*s, front speed 100 mm/s, and interfacial tension 0.072 N/m. Capillary number is 0.2.",
                        "A jetted ink droplet has viscosity 15 mPa*s, density 1000 kg/m3, surface tension 0.09 N/m, and diameter 1 mm. Ohnesorge number is 0.25.",
                        "A viscoelastic polymer melt has relaxation time 120 ms and observation time 40 ms. Deborah number is 1.5.",
                        "A geophysical planetary current has speed 10 m/s, length scale 1000 km, and Coriolis parameter 0.0001 1/s. Rossby number is 0.4.",
                        "A rotating ocean layer has eddy viscosity 0.02 m^2/s, Coriolis parameter 0.0001 1/s, and depth 100 m. Ekman number is 0.1.",
                        "A liquid-metal MHD duct has magnetic field 2 T, half-width 0.05 m, electrical conductivity 10000 S/m, and dynamic viscosity 0.0025 Pa*s. Hartmann number is 80.",
                    ]
                    txt = w161_bad[sub - 259]
                elif 271 <= sub <= 282:
                    w167_bad = [
                        "A thermal-entrance tube has diameter 0.02 m, axial distance 0.5 m, Reynolds number 1000, and Prandtl number 5. Graetz number is 50.",
                        "A wrapped-Cauchy circular distribution has mean resultant concentration 0.6. Wrapped-Cauchy circular variance is 0.7.",
                        "A viscous polymer channel has dynamic viscosity 0.5 Pa*s, velocity 4 m/s, thermal conductivity 0.2 W/(m*K), and wall temperature difference 20 K. Brinkman number is 5.",
                        "A curved toroidal pipe has Reynolds number 800, tube diameter 0.02 m, and bend radius 0.16 m. Dean number is 400.",
                        "A pulsatile arterial vessel has radius 0.01 m, angular frequency 16 rad/s, density 1000 kg/m3, and dynamic viscosity 0.004 Pa*s. Womersley number is 8.",
                        "A cardioid circular distribution has cosine concentration 0.4. Cardioid circular variance is 0.3.",
                        "A thermocapillary liquid film has surface-tension gradient 0.0001 N/(m*K), length 0.02 m, temperature span 50 K, dynamic viscosity 0.001 Pa*s, and thermal diffusivity 0.0001 m^2/s. Marangoni number is 400.",
                        "A boiling phase-change layer has specific heat 4.2 kJ/(kg*K), superheat 20 K, and latent heat 2100 kJ/kg. Jakob number is 0.2.",
                        "A high-speed thermal boundary layer has freestream speed 200 m/s, specific heat 1000 J/(kg*K), and temperature difference 80 K. Eckert number is 1.5.",
                        "A gravity-driven film column has gravity 9.8 m/s^2, length scale 0.01 m, and kinematic viscosity 0.00001 m^2/s. Galilei number is 25000.",
                        "A conducting dynamo flow has velocity 20 m/s, length scale 0.5 m, and magnetic diffusivity 0.025 m^2/s. Magnetic Reynolds number is 150.",
                        "A magnetized current sheet has sheet length 2 m, Alfven speed 2000 m/s, and magnetic diffusivity 0.1 m^2/s. Lundquist number is 10000.",
                    ]
                    txt = w167_bad[sub - 271]
                elif 283 <= sub <= 294:
                    w173_bad = [
                        "A magnetized liquid-metal jet has conductivity 5000 S/m, magnetic field 2 T, length 0.04 m, density 1000 kg/m3, and speed 0.8 m/s. Stuart number is 4.",
                        "A planetary core dynamo has conductivity 400000 S/m, magnetic field 0.002 T, density 10000 kg/m3, and rotation rate 0.00008 rad/s. Elsasser number is 0.5.",
                        "A heated vertical plate plume has gravity 10 m/s^2, thermal expansion 0.003 1/K, temperature excess 20 K, height 0.1 m, and kinematic viscosity 0.0001 m^2/s. Grashof number is 15000.",
                        "A microchannel heat sink has pressure drop 200 Pa, channel length 0.01 m, dynamic viscosity 0.001 Pa*s, and thermal diffusivity 0.0001 m^2/s. Bejan number is 50000.",
                        "A rising gas bubble has density difference 1000 kg/m3, gravity 9.8 m/s^2, diameter 0.003 m, and surface tension 0.049 N/m. Eotvos number is 4.5.",
                        "A cylinder vortex street has shedding frequency 50 Hz, cylinder diameter 0.02 m, and kinematic viscosity 0.00002 m^2/s. Roshko number is 250.",
                        "A riverbed gravel layer has bed shear stress 8.25 Pa, grain density 2650 kg/m3, water density 1000 kg/m3, gravity 10 m/s^2, and grain diameter 0.01 m. Shields parameter is 0.2.",
                        "A suspended sediment plume has settling velocity 0.082 m/s, von Karman constant 0.41, and shear velocity 0.1 m/s. Rouse number is 0.5.",
                        "A freezing ice front has specific heat 2.0 kJ/(kg*K), subcooling 33.4 K, and latent heat of fusion 334 kJ/kg. Stefan number is 0.8.",
                        "A generalized Pareto exceedance distribution has scale 6 and tail index 0.25. Generalized Pareto mean is 12.",
                        "A Tukey lambda quantile distribution has shape exponent 2. Tukey lambda interquartile range is 1.5.",
                        "A sheared granular slurry has particle density 2500 kg/m3, grain diameter 0.002 m, linear concentration 16, shear rate 625 1/s, and interstitial viscosity 0.05 Pa*s. Bagnold number is 120.",
                    ]
                    txt = w173_bad[sub - 283]
                elif 295 <= sub <= 306:
                    w179_bad = [
                        "A rising gas bubble system has gravitational acceleration 10 m/s2, liquid viscosity 0.1 Pa*s, density difference 1000 kg/m3, liquid density 1000 kg/m3, and surface tension 0.05 N/m. Morton number is 0.04.",
                        "A Rician wireless fading channel has line-of-sight amplitude 6 and scatter standard deviation 1.5. Rician mean square power is 30.",
                        "An Azzalini skew-normal distribution has location 2, scale 5, and slant 0.75. Skew-normal delta shift is 4.5.",
                        "A stratified Boussinesq plume flow has velocity 5 m/s, gravitational acceleration 10 m/s2, thermal expansion coefficient 0.004 1/K, temperature excess 25 K, and layer depth 4 m. Boussinesq number is 1.2.",
                        "A shallow-water coastal wave has wave height 0.5 m, wavelength 20 m, and water depth 2 m. Ursell number is 12.",
                        "A Hoyt multipath fading envelope has fading severity parameter 0.5 and mean envelope power 10. Hoyt major quadrature variance is 5.",
                        "A shoaling coastal wave on beach slope 0.18 has deep-water wave height 1.44 m and deep-water wavelength 100 m. Iribarren number is 0.6.",
                        "An offshore riser cylinder has peak orbital velocity 1.5 m/s, wave period 8 s, and cylinder diameter 0.6 m. Keulegan-Carpenter number is 9.",
                        "A porous catalyst slab has half-thickness 0.002 m, first-order rate constant 90 1/s, and effective pore diffusivity 0.00001 m2/s. Thiele modulus is 2.5.",
                        "A tubular packed-bed reactor has interstitial velocity 0.4 m/s, bed length 3 m, and axial dispersion coefficient 0.02 m2/s. Bodenstein number is 24.",
                        "A forced-convection duct flow has heat-transfer coefficient 600 W/(m2*K), fluid density 1000 kg/m3, bulk velocity 0.5 m/s, and specific heat 400 J/(kg*K). Stanton number is 0.012.",
                        "A turbulent boundary-layer exchanger has Stanton number 0.004 and Prandtl number 8. Colburn jH factor is 0.04.",
                    ]
                    txt = w179_bad[sub - 295]
                elif 307 <= sub <= 318:
                    w185_bad = [
                        "A gas-liquid reactive absorption film has second-order rate constant 400 L/(mol*s), bulk reactant concentration 0.25 mol/L, liquid diffusivity 0.000004 m2/s, and liquid mass-transfer coefficient 0.005 m/s. Hatta number is 1.5.",
                        "A two-phase gas-liquid pipe flow has superficial liquid pressure gradient 400 Pa/m and superficial gas pressure gradient 100 Pa/m. Lockhart-Martinelli parameter is 5.",
                        "A stratified atmospheric shear layer has Brunt-Vaisala buoyancy frequency 0.03 1/s and vertical wind shear 0.06 1/s. Gradient Richardson number is 0.8.",
                        "A viscoelastic polymer channel flow has longest relaxation time 0.08 s and wall shear rate 75 1/s. Weissenberg number is 2.5.",
                        "A viscoplastic drilling-mud duct flow has yield stress 30 Pa, duct width 0.04 m, plastic viscosity 0.2 Pa*s, and mean velocity 1.5 m/s. Bingham number is 9.",
                        "A hydrodynamic journal bearing has radius-to-clearance ratio 500, lubricant viscosity 0.04 Pa*s, shaft speed 25 rev/s, and bearing pressure 2000000 Pa. Sommerfeld number is 0.4.",
                        "A sliding steel contact pair has Archard wear coefficient 0.0002, normal load 500 N, sliding distance 20 m, and indentation hardness 5000 MPa. Archard wear loss is 1.5.",
                        "A Wakeby flood-frequency distribution has threshold 10, left scale 16, left exponent 2, right scale 6, and right exponent 1. Wakeby median quantile is 14.",
                        "A turbulent premixed combustion front has laminar flame thickness 0.0006 m, laminar burning velocity 0.4 m/s, and Kolmogorov eddy timescale 0.0003 s. Karlovitz number is 1.5.",
                        "An exothermic Semenov batch reactor has baseline heat generation 450 W, Arrhenius activation number 30, overall cooling conductance 50 W/K, and ambient coolant temperature 300 K. Semenov number is 0.25.",
                        "A fractured porous reservoir has permeability 0.000000001 m2, inertial beta factor 500000 1/m, fluid density 1000 kg/m3, Darcy velocity 0.01 m/s, and dynamic viscosity 0.02 Pa*s. Forchheimer number is 0.75.",
                        "A charged colloidal suspension has surface conductivity 0.000006 S, bulk electrolyte conductivity 0.02 S/m, and particle radius 0.0001 m. Dukhin number is 8.",
                    ]
                    txt = w185_bad[sub - 307]
                elif 319 <= sub <= 330:
                    w191_bad = [
                        "A self-heating reactive solid slab has volumetric heat release 8000 W/m3, half-thickness 0.05 m, Arrhenius activation number 24, thermal conductivity 0.8 W/(m*K), and boundary temperature 300 K. Frank-Kamenetskii parameter is 0.6.",
                        "A stretched premixed flame front has Markstein length 0.0012 m and laminar flame thickness 0.0004 m. Markstein number is 1.2.",
                        "A premixed hydrocarbon flame has burned-gas Arrhenius activation ratio 12, adiabatic flame temperature 2000 K, and unburned reactant temperature 500 K. Zeldovich number is 4.",
                        "An evaporating fuel droplet has surface vapor mass fraction 0.6 and ambient vapor mass fraction 0.1. Spalding transfer number is 0.5.",
                        "A concentric Taylor-Couette annulus has inner rotation rate 20 rad/s, inner cylinder radius 0.08 m, gap width 0.01 m, and kinematic viscosity 0.00002 m2/s. Taylor number is 25000.",
                        "A concave turbine-blade boundary layer has momentum-thickness Reynolds number 400, momentum thickness 0.0009 m, and wall curvature radius 0.36 m. Gortler number is 8.",
                        "A packed catalyst column has fluid density 1000 kg/m3, superficial velocity 0.03 m/s, pellet diameter 0.004 m, dynamic viscosity 0.002 Pa*s, and bed void fraction 0.4. Blake-Kozeny Reynolds number is 40.",
                        "A lubricated thrust pad has dynamic viscosity 0.4 Pa*s, rotational speed 50 rev/s, and nominal contact pressure 1000 Pa. Hersey number is 0.08.",
                        "A microvascular Casson blood flow has Casson yield stress 0.08 Pa, vessel diameter 0.002 m, high-shear viscosity 0.004 Pa*s, and mean blood speed 0.01 m/s. Casson number is 1.5.",
                        "A solar-wind magnetosheath plasma has bulk flow speed 450 km/s and local Alfven wave speed 150 km/s. Alfven Mach number is 1.2.",
                        "An internally heated nuclear fuel pellet has volumetric heat generation 50000000 W/m3, pellet radius 0.004 m, thermal conductivity 4 W/(m*K), and temperature drop 50 K. Ostrogradsky number is 1.5.",
                        "A high-Schmidt oceanic salt finger has kinematic viscosity 0.000001 m2/s and molecular salt diffusivity 0.00000001 m2/s. Batchelor wavenumber ratio is 4.",
                    ]
                    txt = w191_bad[sub - 319]
                elif 331 <= sub <= 342:
                    w197_bad = [
                        "A sheared turbulent mixing layer has dissipation rate 1.2 m2/s3, kinematic viscosity 0.001 m2/s, and mean shear rate 20 1/s. Corrsin shear parameter is 0.8.",
                        "A liquid-metal MHD channel has magnetic flux density 0.6 T, magnetic permeability 0.001 H/m, fluid density 1000 kg/m3, and flow velocity 0.3 m/s. Cowling number is 1.5.",
                        "A confined fusion plasma torus has kinetic plasma pressure 180 Pa, magnetic permeability 0.001 H/m, and magnetic field 0.3 T. Plasma beta is 1.2.",
                        "A Hall-thruster discharge channel has electron cyclotron frequency 250000 rad/s and electron collision time 0.00002 s. Hall parameter is 1.5.",
                        "A stably stratified thermocline layer has turbulent dissipation rate 0.009 m2/s3 and buoyancy frequency 0.1 1/s. Ozmidov overturn scale is 1.2.",
                        "A porous ceramic heat-sink cavity has intrinsic permeability 0.009 m2 and cavity width 0.3 m. Porous Darcy number is 0.4.",
                        "A pressurized penstock conduit has Darcy friction factor 0.02, conduit length 100 m, conduit diameter 0.5 m, flow velocity 4 m/s, and gravity 10 m/s2. Darcy-Weisbach head loss is 1.2.",
                        "A drilling-mud Herschel-Bulkley slurry has yield stress 12 Pa, shear rate 4 1/s, consistency index 6, and flow index 0.5. Herschel-Bulkley apparent viscosity is 2.5.",
                        "A charged dialysis membrane compartment has fixed macroion charge 3 mmol/L and external salt bath 2 mmol/L. Gibbs-Donnan counterion ratio is 0.8.",
                        "A glomerular capillary bed has hydraulic permeability 0.5, capillary hydrostatic pressure 32 mmHg, interstitial hydrostatic pressure 2 mmHg, reflection coefficient 0.8, capillary oncotic pressure 25 mmHg, and interstitial oncotic pressure 5 mmHg. Starling filtration flux is 2.5.",
                        "An allosteric tetrameric receptor has ligand concentration 6 uM, half-saturation constant 3 uM, and cooperativity exponent 2. Hill fractional occupancy is 0.35.",
                        "An activated-carbon adsorption column has Freundlich capacity constant 4, equilibrium solute concentration 8 mg/L, and heterogeneity exponent 3. Freundlich adsorbed capacity is 3.",
                    ]
                    txt = w197_bad[sub - 331]
                elif 343 <= sub <= 354:
                    w203_bad = [
                        "A radiantly heated ceramic tile has boundary heat flux 6000 W/m2, tile thickness 0.05 m, thermal conductivity 2 W/(m*K), and reference temperature span 30 K. Kirpichev heat-flux number is 1.5.",
                        "A convective spray-drying airstream has dry-bulb temperature 400 K and wet-bulb temperature 320 K. Gukhman evaporation number is 0.5.",
                        "A leaky-dielectric Taylor drop has permittivity 0.000000001 F/m, electric field 10000 V/m, drop radius 0.004 m, dynamic viscosity 0.001 Pa*s, and electroconvective speed 0.08 m/s. Saville number is 1.5.",
                        "A polymeric Cross dispersion has infinite-shear viscosity 0.2 Pa*s, zero-shear viscosity 2.2 Pa*s, Cross time constant 0.5 s, shear rate 4 1/s, and Cross exponent 2. Cross apparent viscosity is 1.5.",
                        "A lubricating Sisko grease has infinite-shear viscosity 0.4 Pa*s, Sisko consistency 3.2, shear rate 4 1/s, and Sisko index 0.5. Sisko apparent viscosity is 0.9.",
                        "An entangled Carreau polymer melt has infinite-shear viscosity 0.2 Pa*s, zero-shear viscosity 2.7 Pa*s, Carreau relaxation time 0.25 s, shear rate 3 1/s, and Carreau slope index 0. Carreau apparent viscosity is 0.9.",
                        "A recirculating cooling-tower basin has measured water pH 8.4 and calcite saturation pH 7.6. Langelier saturation index is 0.2.",
                        "A municipal boiler feedwater line has calcite saturation pH 7.5 and measured bulk pH 8.2. Ryznar stability index is 5.1.",
                        "A continuous chemostat bioreactor has maximum growth rate 0.9 1/h, substrate concentration 6 g/L, and Monod saturation constant 3 g/L. Monod specific growth rate is 0.25.",
                        "A phenol-degrading Haldane bioreactor has maximum growth rate 1.2 1/h, substrate concentration 4 g/L, saturation constant 2 g/L, and Haldane inhibition constant 8 g/L. Haldane growth rate is 0.2.",
                        "A Lineweaver-Burk enzyme assay has double-reciprocal slope 0.5, reciprocal intercept 0.25, and substrate molarity 2 mM. Lineweaver-Burk reaction velocity is 0.8.",
                        "A nanopore Nernst-Planck channel has ion diffusivity 2, concentration gradient 5, reduced field factor 0.5, and local ion molarity 6 mM. Nernst-Planck ionic flux is 7.",
                    ]
                    txt = w203_bad[sub - 343]
                elif 355 <= sub <= 366:
                    w209_bad = [
                        "A total-reflux Fenske fractionator has distillate mole fraction 0.9, bottoms mole fraction 0.1, and relative volatility 3. Fenske stage parameter is 1.5.",
                        "A countercurrent Kremser scrubber has absorption factor 3 and theoretical tray count 1. Kremser solute recovery is 0.35.",
                        "A liquid-gallium magnetoconvection cell has electrical conductivity 1000000 S/m, magnetic field 0.3 T, layer depth 0.02 m, fluid density 2000 kg/m3, and kinematic viscosity 0.00002 m2/s. Chandrasekhar number is 350.",
                        "A turbulent Hinze emulsifier has Hinze prefactor 1, interfacial tension 0.32 N/m, continuous density 1000 kg/m3, and dissipation rate 32 m2/s3. Hinze breakup diameter is 0.007.",
                        "A Streeter-Phelps river reach has deoxygenation rate 0.25 1/d, ultimate BOD 24 mg/L, reaeration rate 0.5 1/d, and initial oxygen deficit 4 mg/L. Streeter-Phelps initial deficit rate is 1.5.",
                        "A sodic clay Gapon exchanger has adsorbed sodium fraction 0.2, adsorbed calcium fraction 0.8, aqueous calcium molarity 9 mmol/L, and aqueous sodium molarity 1.5 mmol/L. Gapon selectivity coefficient is 1.4.",
                        "A zeolite Vanselow ion exchanger has exchanger species-A fraction 0.6, exchanger species-B fraction 0.4, aqueous species-B activity 0.8, and aqueous species-A activity 0.3. Vanselow selectivity coefficient is 1.5.",
                        "A hygroscopic timber drying slab has moisture diffusivity 0.0000003 m2/s and thermal diffusivity 0.0000015 m2/s. Lykov number is 0.7.",
                        "A thermogradient Posnov clay brick has Soret moisture coefficient 0.004 1/K, temperature drop 50 K, and moisture-content span 0.1. Posnov number is 0.7.",
                        "A porous Kossovich grain bed has vaporization enthalpy 2500 kJ/kg, moisture loss fraction 0.08, specific heat 2 kJ/(kg*K), and heating span 25 K. Kossovich number is 1.5.",
                        "A high-temperature Bulygin autoclave body has vaporization enthalpy 2000 kJ/kg, vapor capacity 0.0002 1/kPa, pore pressure drop 50 kPa, specific heat 2.5 kJ/(kg*K), and temperature rise 16 K. Bulygin number is 1.4.",
                        "A quenched Predvoditelev alloy plate has ambient cooling rate 0.02 1/s, half-thickness 0.03 m, and thermal diffusivity 0.000006 m2/s. Predvoditelev number is 1.1.",
                    ]
                    txt = w209_bad[sub - 355]
                elif 367 <= sub <= 378:
                    w215_bad = [
                        "A fuel-pin Pomerantsev ceramic pellet has volumetric heat source 500000 W/m3, half-thickness 0.01 m, thermal conductivity 2.5 W/(m*K), and temperature span 10 K. Pomerantsev number is 0.8.",
                        "A convective Rebinder pasta dryer has specific heat 2 kJ/(kg*K), temperature rise 30 K, vaporization enthalpy 2400 kJ/kg, and moisture decrement 0.1. Rebinder number is 0.9.",
                        "A sintered Miniovich bronze filter has pore radius 0.06 mm, void porosity 0.4, and grain diameter 0.3 mm. Miniovich number is 0.35.",
                        "A fluidized Fedorov catalyst bed has particle diameter 0.04 m, gravity 10 m/s2, gas density 1.5 kg/m3, particle density 21.5 kg/m3, and dynamic viscosity 0.02 Pa*s. Fedorov number is 1.5.",
                        "A regular-regime Kondratyev calorimeter has volumetric heat capacity 2000000 J/(m3*K), body volume 0.003 m3, cooling rate 0.003 1/s, convection coefficient 150 W/(m2*K), and surface area 0.2 m2. Kondratyev uniformity factor is 0.2.",
                        "A sandstone Leverett core plug has capillary pressure 50 Pa, interfacial tension 0.04 N/m, permeability 0.00000009 m2, and porosity 0.25. Leverett capillary function is 2.1.",
                        "A loamy Horton watershed plot has initial infiltration capacity 90 mm/hr, steady infiltration capacity 10 mm/hr, and decay rate 2 1/hr. Horton transient excess depth is 15.",
                        "A semiarid Turc catchment has annual precipitation 1495 mm and potential evapotranspiration 2300 mm. Turc actual evapotranspiration is 950.",
                        "A furrow-irrigated Kostiakov field has infiltration prefactor 12, irrigation time 16 hr, and Kostiakov exponent 0.75. Kostiakov cumulative infiltration is 54.",
                        "A trapezoidal Chezy irrigation canal has Chezy coefficient 60 m0.5/s, hydraulic radius 2.25 m, and bed slope 0.0004. Chezy channel velocity is 3.4.",
                        "A ball-mill Rittinger grinding circuit has Rittinger constant 12 kWh*mm/t, product particle size 0.5 mm, and feed particle size 2 mm. Rittinger grinding energy is 7.",
                        "A directional Scheil alloy casting has partition coefficient 0.5, initial solute concentration 1.5 wt%, and solidified fraction 0.9375. Scheil solid concentration is 1.2.",
                    ]
                    txt = w215_bad[sub - 367]
                elif 379 <= sub <= 390:
                    w221_bad = [
                        "A temperate Budyko river basin has net radiation 3000 MJ/m2, vaporization heat 2.5 MJ/kg, and annual precipitation 800 mm. Budyko dryness index is 0.6.",
                        "A well-watered Priestley-Taylor pasture has alpha coefficient 1.26, saturation slope 0.15 kPa/K, psychrometric constant 0.06 kPa/K, and available radiation equivalent 7 mm/d. Priestley-Taylor evaporation rate is 3.8.",
                        "A sandy-loam Green-Ampt soil column has saturated conductivity 12 mm/hr, suction head 200 mm, moisture deficit 0.3, and infiltrated depth 40 mm. Green-Ampt infiltration rate is 18.",
                        "A ponded Philip vadose profile has sorptivity 20 mm/hr0.5, hydraulic transmissivity 6 mm/hr, and ponding duration 4 hr. Philip cumulative infiltration is 38.",
                        "A vegetated Holtan prairie catchment has steady infiltration 8 mm/hr, vegetative index 0.5, available pore storage 16 mm, and Holtan exponent 1.5. Holtan infiltration rate is 22.",
                        "A masonry Bazin aqueduct has roughness parameter 0.45 m0.5 and hydraulic radius 0.81 m. Bazin discharge coefficient is 74.",
                        "A gravel-bed Strickler river reach has median grain diameter 0.015625 m. Strickler smoothness coefficient is 65.",
                        "A crushed-ore Gaudin classifier has sieve aperture 1 mm, size modulus 16 mm, and distribution exponent 0.5. Gaudin passing fraction is 0.6.",
                        "A pulverized-coal Rammler cyclone has particle size 0.15 mm, characteristic size 0.05 mm, and uniformity index 2. Rammler attenuation exponent is 3.5.",
                        "An isothermal Avrami polymer melt has rate constant 0.05, crystallization time 2 s, and growth exponent 3. Avrami extended volume fraction is 1.2.",
                        "An open-water Penman evaporation pan has saturation slope 0.18 kPa/K, radiative evaporation 6 mm/d, psychrometric constant 0.06 kPa/K, and aerodynamic drying power 2 mm/d. Penman combination evaporation is 2.4.",
                        "A humid Thornthwaite climate station has daylight factor 1.25, monthly mean temperature 20 C, annual heat index 50, and Thornthwaite exponent 1.5. Thornthwaite potential evapotranspiration is 85.",
                    ]
                    txt = w221_bad[sub - 379]
                elif 391 <= sub <= 402:
                    w227_bad = [
                        "An irrigated Blaney crop parcel has daytime hours fraction 0.3 and mean monthly temperature 25 C. Blaney consumptive use factor is 2.4.",
                        "A semiarid Hargreaves weather station has extraterrestrial radiation 20 mm/d, mean temperature 22.2 C, and diurnal temperature range 16 C. Hargreaves reference evapotranspiration is 3.5.",
                        "A humid-meadow Makkink lysimeter has saturation slope 0.14 kPa/K, psychrometric constant 0.06 kPa/K, and solar radiation equivalent 10 mm/d. Makkink radiation evapotranspiration is 2.1.",
                        "A lumped-catchment Oudin gauge has extraterrestrial radiation equivalent 15 mm/d and daily air temperature 15 C. Oudin potential evapotranspiration is 6.5.",
                        "An alluvial Exner river bed has sediment flux convergence 0.016 m/s and bed porosity 0.2. Exner bed aggradation rate is 0.065.",
                        "A sand-bed Engelund flume reach has inverse friction factor 80 and Shields mobility parameter 0.25. Engelund total sediment load is 0.45.",
                        "A saturated Terzaghi clay stratum has total overburden stress 240 kPa and pore water pressure 90 kPa. Terzaghi effective vertical stress is 210.",
                        "An undrained Skempton triaxial specimen has saturation coefficient 0.9, pore-pressure parameter 0.5, confining stress increment 20 kPa, and axial stress increment 60 kPa. Skempton excess pore pressure is 62.",
                        "A remolded Atterberg silty clay has natural water content 38, plastic limit 20, and liquid limit 44. Atterberg liquidity index is 0.25.",
                        "An unconfined Dupuit phreatic embankment has hydraulic conductivity 4 m/d, upstream water table head 10 m, downstream water table head 6 m, and seepage length 32 m. Dupuit unit seepage discharge is 9.5.",
                        "A semi-confined Hantush leaky aquifer has aquifer transmissivity 900 m2/d and aquitard hydraulic resistance 400 d. Hantush leakage factor is 250.",
                        "An inorganic Casagrande plasticity sample has liquid limit 60. Casagrande A-line plasticity index is 14.5.",
                    ]
                    txt = w227_bad[sub - 391]
                elif 403 <= sub <= 414:
                    w233_bad = [
                        "A confined Thiem pumping well has aquifer transmissivity 120 m2/d, drawdown difference 4 m, and radial log resistance 0.8. Thiem steady pumping rate is 240.",
                        "A piezometer Hvorslev slug test has casing radius 0.2 m, screen length 0.5 m, basic time lag 0.4 d, and intake shape factor 5. Hvorslev slug conductivity is 1.8.",
                        "An unconfined Bouwer standpipe test has standpipe radius 0.2 m, effective screen length 0.5 m, Bouwer geometry factor 4, and log recovery slope 2.5 1/d. Bouwer recovery conductivity is 1.5.",
                        "A stratified Westergaard soil foundation has surface point load 400 kN, overburden depth 5 m, and Westergaard influence factor 0.32. Westergaard vertical foundation stress is 12.4.",
                        "A circular Newmark loaded footing has uniform contact pressure 250 kPa, footing radius 4 m, and target depth 3 m. Newmark centerline vertical stress is 95.",
                        "An elastoplastic Vesic soil cavity has shear modulus 18000 kPa, cohesion intercept 30 kPa, and frictional shear component 60 kPa. Vesic rigidity index is 85.",
                        "An eccentrically-loaded Meyerhof strip footing has total width 4 m, load eccentricity 0.6 m, and ultimate bearing pressure 250 kPa. Meyerhof eccentric line capacity is 950.",
                        "A non-circular Janbu landslide profile has correction factor 1.08, horizontal shear resistance 450 kN/m, and horizontal driving force 300 kN/m. Janbu corrected safety factor is 0.95.",
                        "A rotational Fellenius slip circle has cohesive arc resistance 120 kN/m, frictional normal resistance 240 kN/m, and tangential gravity drive 200 kN/m. Fellenius ordinary safety factor is 1.1.",
                        "An estuarine VanRijn suspension layer has relative grain height 0.5, transport stage 4, and dimensionless particle parameter 1. VanRijn reference concentration is 0.22.",
                        "A sheet-flow Zyserman wave boundary layer has Shields mobility number 1.045. Zyserman bed concentration is 0.42.",
                        "A coarse-bed Ackers alluvial channel has sediment mobility number 0.54, critical mobility threshold 0.18, Ackers coefficient 0.025, and Ackers exponent 3. Ackers transport parameter is 0.75.",
                    ]
                    txt = w233_bad[sub - 403]
                elif 415 <= sub <= 426:
                    w239_bad = [
                        "A transient Theis confined well has pumping discharge 600 m3/d, well function value 2.4, and radial transmissivity conductance 720 m2/d. Theis transient drawdown is 5.5.",
                        "A delayed-yield Boulton water-table aquifer has transmissivity 400 m2/d, specific yield 0.2, and delayed drainage reciprocal 5 1/d. Boulton drainage length is 48.",
                        "A gravel-bed MeyerPeter mountain stream has effective Shields stress 0.137 and critical Shields threshold 0.047. MeyerPeter bedload intensity is 0.75.",
                        "A sandy Schmertmann spread footing has embedment factor 0.8, creep factor 1.25, net bearing pressure 160 kPa, and compliance integral 0.0005 m/kPa. Schmertmann footing settlement is 0.28.",
                        "A normally-consolidated Jaky sand deposit has friction sine 0.5 and effective overburden stress 180 kPa. Jaky at-rest horizontal stress is 135.",
                        "A resonant-column Hardin soil specimen has stiffness constant 625, void ratio 1, atmospheric reference pressure 0.1 MPa, and mean effective stress 0.4 MPa. Hardin small-strain shear modulus is 260.",
                        "A cyclic Drnevich torsional shear sample has initial shear modulus 150 MPa, cyclic shear strain 0.0006, and reference threshold strain 0.0004. Drnevich secant shear modulus is 115.",
                        "A borehole Menard pressuremeter test has Poisson ratio 0.25, mean cavity volume 600 cm3, pressure increment 180 kPa, and volume expansion 15 cm3. Menard pressuremeter modulus is 9500.",
                        "An in-situ Marchetti flat dilatometer sounding has lift-off pressure 220 kPa, expansion pressure 460 kPa, and equilibrium pore pressure 60 kPa. Marchetti material index is 0.45.",
                        "A seismic Mononobe retaining wall has backfill unit weight 20 kN/m3, wall height 6 m, dynamic active coefficient 0.45, and vertical seismic coefficient 0.1. Mononobe seismic thrust is 82.5.",
                        "A level-ground Ishihara liquefaction layer has peak acceleration ratio 0.4, total vertical stress 200 kPa, effective vertical stress 100 kPa, and depth reduction factor 0.9. Ishihara cyclic stress ratio is 0.19.",
                        "A shallow Brinch clay foundation has undrained cohesion 50 kPa, bearing factor 5.14, Brinch shape modifier 1.2, and overburden surcharge 45.8 kPa. Brinch ultimate bearing capacity is 195.",
                    ]
                    txt = w239_bad[sub - 415]
                elif 427 <= sub <= 438:
                    w245_bad = [
                        "A fluvial Hjulstrom streambed has cohesive threshold coefficient 0.08 m/s, grain diameter 4 mm, and gravitational transport coefficient 0.35 m/s. Hjulstrom entrainment velocity is 0.28.",
                        "A porous Carman packed column has fluid viscosity 0.002 Pa*s, superficial velocity 0.05 m/s, bed porosity 0.5, and particle diameter 0.01 m. Carman pressure gradient is 145.",
                        "A dense Gidaspow fluidized riser has void fraction 0.5, gas viscosity 0.001 Pa*s, particle diameter 0.01 m, gas density 2 kg/m3, and slip velocity 0.4 m/s. Gidaspow interphase drag is 410.",
                        "A fractured Moench double-porosity aquifer has pumping rate 480 m3/d, fracture radial conductance 240 m2/d, fracture well function 1.8, and wellbore skin factor 0.6. Moench wellbore drawdown is 14.5.",
                        "A layered Morgenstern embankment slope has cohesive slice resistance 180 kN/m, frictional slice resistance 300 kN/m, interslice scaling lambda 1.1, and sliding gravity drive 340 kN/m. Morgenstern safety factor is 0.92.",
                        "A confining-stress Darendeli soil element has maximum shear modulus 180 MPa, cyclic shear strain 0.0009, reference shear strain 0.0001, and curvature exponent 0.5. Darendeli cyclic shear modulus is 105.",
                        "A deep Mindlin embedded anchor has vertical point load 900 kN, characteristic depth area 15 m2, direct Kelvin influence 0.28, and mirror halfspace influence 0.12. Mindlin subsurface vertical stress is 52.",
                        "A two-layer Burmister flexible pavement has tire contact pressure 0.6 MPa, contact radius 150 mm, two-layer factor 0.6, and subgrade modulus 45 MPa. Burmister surface deflection is 4.2.",
                        "An infinite Winkler foundation beam has concentrated load 240 kN, characteristic wavenumber 0.5 1/m, subgrade modulus 3000 kN/m3, and beam width 1 m. Winkler peak deflection is 0.085.",
                        "A two-parameter Pasternak foundation slab has spring modulus 25000 kN/m3, vertical settlement 0.012 m, shear layer modulus 400 kN/m, and bending curvature 0.15 1/m2. Pasternak net subgrade reaction is 355.",
                        "A short Broms laterally-loaded clay pile has undrained shear strength 60 kPa, pile diameter 0.8 m, and embedment depth 4.2 m. Broms lateral pile capacity is 780.",
                        "A saltating Yalin gravel riverbed has calibration constant 0.635, excess tractive stage 2.4, and logarithmic damping ratio 0.25. Yalin saltation bedload intensity is 0.48.",
                    ]
                    txt = w245_bad[sub - 427]
                elif 439 <= sub <= 450:
                    w251_bad = [
                        "A soft-clay Matlock offshore pile element has ultimate lateral resistance 160 kN/m, lateral deflection 0.01 m, and half-resistance reference deflection 0.08 m. Matlock cyclic lateral resistance is 95.",
                        "A thin-walled Vlasov open I-girder has warping bimoment 18 kN*m2, sectorial area 0.04 m2, and warping constant 0.006 m6. Vlasov warping stress is 54.",
                        "A level-ground Idriss sand deposit has reference cyclic resistance 0.16, magnitude scaling factor 1.25, and overburden correction factor 0.9. Idriss adjusted liquefaction resistance is 0.34.",
                        "A rough Barton rock discontinuity has effective normal stress 2 MPa, basic friction ratio 0.55, roughness dilation slope 0.15, and joint wall compressive strength 200 MPa. Barton joint shear strength is 3.4.",
                        "A mated Bandis rock fracture has normal compressive stress 10 MPa, maximum closure aperture 0.6 mm, and initial normal stiffness 25 MPa/mm. Bandis joint normal closure is 0.51.",
                        "A diamond-drilled Deere borehole core run has intact pieces over 10cm totaling 1.95 m and total core run length 2.5 m. Deere rock quality designation is 46.",
                        "A jointed Bieniawski tunnel rock mass has base classification score 82 and unfavorable orientation penalty 7. Bieniawski rock mass modulus is 92.",
                        "A porous Gassmann sandstone reservoir has dry frame bulk modulus 16 GPa, mineral grain bulk modulus 40 GPa, porosity 0.2, and pore fluid bulk modulus 2.5 GPa. Gassmann saturated bulk modulus is 31.",
                        "A tight Klinkenberg gas core plug has liquid-equivalent intrinsic permeability 12 mD, gas slippage factor 0.6 MPa, and mean pore pressure 0.4 MPa. Klinkenberg apparent gas permeability is 16.",
                        "A deep Timoshenko cantilever beam has tip load 60 kN, span length 3 m, flexural rigidity 5400 kN*m2, and effective shear rigidity 3600 kN. Timoshenko total tip deflection is 0.35.",
                        "A strain-hardening Ramberg alloy coupon has applied stress 300 MPa, elastic modulus 150000 MPa, yield offset coefficient 0.002, reference yield stress 150 MPa, and hardening exponent 3. Ramberg total axial strain is 0.006.",
                        "A cyclic Basquin fatigue specimen has elastic fatigue ratio 0.008, fatigue ductility coefficient 0.04, reversal count 16, elastic Basquin exponent -0.25, and plastic ductility exponent -0.5. Basquin total strain amplitude is 0.032.",
                    ]
                    txt = w251_bad[sub - 439]
                elif 451 <= sub <= 462:
                    w257_bad = [
                        "A thick Reissner composite plate has shear modulus 24000 MPa, plate thickness 50 mm, and transverse shear strain 0.003. Reissner transverse shear resultant is 3600.",
                        "An inelastic Shanley aluminum column has tangent modulus 75000 MPa, section moment factor 0.0004 m4, and modal buckling curvature 2.5 1/m2. Shanley tangent buckling load is 135.",
                        "A two-stage Palmgren rotor shaft experiences low-block cycles 15000, low-block endurance life 50000, high-block cycles 4500, and high-block endurance life 10000. Palmgren cumulative damage index is 0.42.",
                        "A rotating Goodman axle fillet has alternating stress amplitude 135 MPa, endurance limit 300 MPa, tensile mean stress 210 MPa, and ultimate tensile strength 600 MPa. Goodman fatigue utilization ratio is 0.45.",
                        "A ductile Soderberg turbine bolt has alternating stress amplitude 72 MPa, endurance limit 240 MPa, tensile mean stress 80 MPa, and yield strength 400 MPa. Soderberg fatigue utilization ratio is 0.88.",
                        "An elastic-plastic Dugdale fracture panel has stress intensity 60 MPa*sqrt_m, elastic modulus 180 GPa, and strip yield strength 500 MPa. Dugdale crack-tip opening displacement is 0.15.",
                        "A cohesive Barenblatt interface zone has cohesive shape factor 0.5, peak cohesive traction 80 MPa, and critical separation 0.15 mm. Barenblatt cohesive fracture energy is 14.",
                        "A pressure-sensitive Drucker geomaterial element has octahedral shear invariant 85 MPa, friction pressure sensitivity 0.25, and first stress invariant -140 MPa. Drucker equivalent cohesive demand is 120.",
                        "A cold-worked Ludwik copper bar has initial yield stress 90 MPa, hardening coefficient 400 MPa, true plastic strain 0.25, and hardening exponent 0.5. Ludwik flow stress is 185.",
                        "An annealed Hollomon sheet-metal blank has strength coefficient 640 MPa, true plastic strain 0.0625, and strain-hardening exponent 0.25. Hollomon true flow stress is 495.",
                        "A large-strain Voce aluminum forging has saturation stress 500 MPa, initial yield stress 200 MPa, and dislocation relaxation factor 0.4. Voce saturation flow stress is 260.",
                        "A biaxially-pressurized Tresca steel vessel has major principal stress 245 MPa, intermediate principal stress 110 MPa, and minor principal stress -35 MPa. Tresca equivalent stress is 135.",
                    ]
                    txt = w257_bad[sub - 451]
                elif 463 <= sub <= 474:
                    w263_bad = [
                        "A biaxial Huber titanium skin panel has longitudinal principal stress 80 MPa and transverse principal stress 30 MPa. Huber equivalent stress is 95.",
                        "A high-rate Johnson-Cook armor plate has quasi-static flow stress 600 MPa, strain-rate sensitivity 0.05, logarithmic strain-rate ratio 4, and thermal softening factor 0.75. Johnson-Cook dynamic flow stress is 410.",
                        "A high-temperature Norton superalloy blade has creep prefactor 0.0002, applied tensile stress 10 MPa, and Norton stress exponent 3. Norton steady creep rate is 0.45.",
                        "A creep-tested Larson-Miller turbine disk has absolute temperature 1000 K, log10 rupture life 4, and material constant 20. Larson-Miller rupture parameter is 31.",
                        "A nickel-base Monkman-Grant boiler tube has ductility constant 180, steady creep rate 0.09 1/h, and rate exponent 0.5. Monkman-Grant rupture time is 320.",
                        "A cavitated Kachanov steam header has nominal membrane stress 180 MPa and isotropic damage variable 0.25. Kachanov net effective stress is 195.",
                        "A cracked Paris-Erdogan wing spar has growth coefficient 0.0005, stress-intensity range 10 MPa*sqrt_m, and Paris exponent 3. Paris-Erdogan crack growth rate is 0.85.",
                        "A porous Gurson ductile weldment has matrix yield strength 500 MPa, Tvergaard interaction factor 1.5, void volume fraction 0.12, and triaxiality hyperbolic factor 1. Gurson porous yield stress is 470.",
                        "A notched Neuber landing-gear lug has elastic concentration factor 3, nominal remote stress 200 MPa, and Young modulus 200000 MPa. Neuber local stress-strain product is 3.2.",
                        "A shouldered Peterson crankshaft fillet has geometric concentration factor 3.5 and notch sensitivity index 0.8. Peterson fatigue notch factor is 2.2.",
                        "A pressurized Lame cannon barrel has internal bore pressure 60 MPa, inner radius 30 mm, and outer radius 50 mm. Lame inner hoop stress is 95.",
                        "An oxide-dispersed Orowan superalloy matrix has shear modulus 80000 MPa, Burgers vector 0.25 nm, and inter-particle spacing 100 nm. Orowan bypass shear stress is 125.",
                    ]
                    txt = w263_bad[sub - 463]
                elif 475 <= sub <= 486:
                    w269_bad = [
                        "A fine-grained Hall-Petch low-carbon steel sheet has friction lattice stress 120 MPa, Hall-Petch locking coefficient 600 MPa*sqrt_um, and average grain diameter 9 um. Hall-Petch yield strength is 240.",
                        "An aged Cottrell interstitial carbon-iron alloy has solute-dislocation binding energy 120 pN*nm and activation volume 0.4 nm3. Cottrell unpinning stress is 190.",
                        "A polycrystalline Nabarro-Herring alumina ceramic has geometric factor 14, lattice diffusivity 2, tensile stress 50 MPa, atomic volume factor 0.01, and grain size 10 um. Nabarro-Herring creep rate is 0.42.",
                        "A nanocrystalline Coble zirconia membrane has boundary factor 33, boundary diffusivity product 4, applied stress 20 MPa, and grain diameter 10 um. Coble grain-boundary creep rate is 1.15.",
                        "A two-phase Lever-rule eutectic solder alloy has bulk composition 38 wt%, alpha-phase composition 18 wt%, and beta-phase composition 68 wt%. Lever-rule beta phase fraction is 0.65.",
                        "A molten Sieverts titanium degassing bath has Sieverts solubility constant 15 ppm_per_sqrt_kpa and hydrogen partial pressure 16 kPa. Sieverts dissolved hydrogen concentration is 95.",
                        "A binary Darken brass diffusion couple has species-A mole fraction 0.4, species-A tracer diffusivity 2 um2/s, species-B mole fraction 0.6, species-B tracer diffusivity 7 um2/s, and thermodynamic factor 1.5. Darken chemical interdiffusivity is 9.2.",
                        "A dispersion-pinned Zener aluminum-scandium plate has Zener geometric coefficient 0.75, dispersoid radius 40 nm, and dispersoid volume fraction 0.02. Zener limiting grain radius is 920.",
                        "An aged LSW nickel-aluminum superalloy has initial precipitate radius 3 nm, LSW coarsening rate constant 4.9 nm3/h, and isothermal aging time 20 h. LSW mean precipitate radius is 8.5.",
                        "A corroding Stern-Geary marine steel coupon has natural anodic Tafel slope 60 mV, natural cathodic Tafel slope 120 mV, and polarization resistance 200 ohm*cm2. Stern-Geary corrosion current density is 0.48.",
                        "An oxidized Pilling-Bedworth chromium alloy surface has molar oxide volume 30 cm3/mol, metal stoichiometry count 2, and molar metal volume 10 cm3/mol. Pilling-Bedworth volume ratio is 2.4.",
                        "A thermally-grown Wagner silicon-dioxide film has initial oxide thickness 6 um, parabolic rate constant 4 um2/h, and oxidation duration 8 h. Wagner final oxide thickness is 14.",
                    ]
                    txt = w269_bad[sub - 475]
                elif 487 <= sub <= 498:
                    w275_bad = [
                        "A reverse-biased Mott-Schottky gallium-nitride junction has permittivity factor 9, built-in potential 2 V, reverse bias voltage 6 V, and doping charge density 9. Mott-Schottky depletion width is 6.5.",
                        "An injected Ambipolar silicon-carbide drift layer has electron density 3, hole density 1, electron diffusivity 30 cm2/s, and hole diffusivity 10 cm2/s. Ambipolar carrier diffusivity is 18.",
                        "A planar Child-Langmuir vacuum diode has perveance constant 9, anode voltage 4 V, and cathode-anode gap 3 mm. Child-Langmuir space-charge current density is 13.",
                        "A pulsed Haynes-Shockley germanium filament has collector distance 6 mm, sweep voltage 12 V, and minority-pulse peak arrival time 0.5 ms. Haynes-Shockley drift mobility is 9.5.",
                        "An illuminated Shockley perovskite solar cell has short-circuit current density 25 mA/cm2, open-circuit voltage 1.2 V, and fill factor 0.8. Shockley peak power density is 29.",
                        "An active-mode Early silicon-germanium heterojunction transistor has zero-bias extrapolated current 5 mA, collector-emitter voltage 12 V, and Early voltage 40 V. Early modulated collector current is 8.4.",
                        "A galvanostatic Sand chronopotentiometric electrode has Sand constant 8, bulk analyte concentration 3 mM, and applied current density 6 mA/cm2. Sand chronopotentiometric transition time is 25.",
                        "A hydrodynamic Levich rotating-disk platinum electrode has Levich geometric factor 2.5, analyte concentration 4 mM, transport diffusivity factor 1.2, and angular rotation speed 25 rad/s. Levich limiting current is 82.",
                        "A reversible Randles-Sevcik glassy-carbon cyclic voltammogram has voltammetric constant 2.5, electrode area 0.4 cm2, redox concentration 5 mM, and scan-diffusion product 9. Randles-Sevcik peak current is 22.",
                        "An aqueous Kohlrausch potassium-chloride strong electrolyte has limiting molar conductivity 150, Kohlrausch coefficient 90, and molar concentration 0.04 M. Kohlrausch molar conductivity is 115.",
                        "A high-rate Peukert traction battery bank has rated reference hours 20 h, nominal capacity 160 Ah, discharge current 32 A, and Peukert exponent 1.5. Peukert discharge duration is 4.8.",
                        "A discharging Shepherd lithium-iron-phosphate cell has open-circuit potential 3.4 V, polarization constant 0.08 V, maximum cell capacity 50 Ah, discharged charge 30 Ah, internal resistance 0.02 ohm, and load current 15 A. Shepherd terminal cell voltage is 3.25.",
                    ]
                    txt = w275_bad[sub - 487]
                elif 499 <= sub <= 510:
                    w281_bad = [
                        "An amorphous Tauc thin-film semiconductor has Tauc slope constant 5, incident photon energy 3.24 eV, and optical bandgap 1.8 eV. Tauc absorption ordinate is 9.2.",
                        "A disordered Urbach chalcogenide glass film has Urbach focal bandgap 1.7 eV, sub-bandgap photon energy 1.4 eV, and Urbach tail width 0.05 eV. Urbach tail decay exponent is 9.5.",
                        "A degenerately-doped Burstein-Moss indium-tin-oxide film has Fermi wavevector factor 12, inverse electron mass ratio 3, and inverse hole mass ratio 1. Burstein-Moss bandgap shift is 64.",
                        "A heated Varshni gallium-arsenide crystal wafer has zero-kelvin bandgap 1.52 eV, Varshni thermal coefficient 0.0005 eV/K, crystal temperature 300 K, and Debye-Varshni temperature 200 K. Varshni thermal bandgap is 1.28.",
                        "A single-mode Schawlow-Townes distributed-feedback laser has spontaneous emission factor 0.4, cold-cavity linewidth 5 MHz, and coherent output power 2.5 mW. Schawlow-Townes laser linewidth is 7.5.",
                        "A resonant Purcell photonic-crystal nanocavity has Purcell prefactor 0.25, cavity quality factor 2400, and normalized mode volume 1.5. Purcell enhancement factor is 560.",
                        "A coherently-driven Rabi superconducting transmon qubit has resonant Rabi rate 6 MHz and laser-microwave detuning 8 MHz. Rabi generalized flopping frequency is 13.5.",
                        "A transverse Pockels lithium-niobate modulator crystal has optical wavelength 1500 nm, electrode gap 2 mm, cubed-index electro-optic product 0.25, and interaction crystal length 30 mm. Pockels half-wave voltage is 275.",
                        "A chirped-pulse Kerr sapphire amplifier rod has wavenumber factor 6, nonlinear Kerr index 0.02, peak pulse irradiance 25, and medium path length 0.8 m. Kerr nonlinear B-integral is 3.9.",
                        "A fully-ionized Spitzer deuterium plasma column has Spitzer constant 0.5, effective ion charge 2, Coulomb logarithm 16, and electron temperature 4 eV. Spitzer plasma resistivity is 4.5.",
                        "A burning Lawson deuterium-tritium tokamak core has ion density 2, ion temperature 15 keV, energy confinement time 1.2 s, and ignition threshold 30. Lawson ignition ratio is 1.85.",
                        "A high-field Troyon spherical tokamak equilibrium has Troyon coefficient 2.8, plasma current 15 MA, minor plasma radius 2 m, and toroidal magnetic field 7.5 T. Troyon beta limit is 4.2.",
                    ]
                    txt = w281_bad[sub - 499]
                elif 511 <= sub <= 522:
                    w287_bad = [
                        "An absorptive Eyring broadcast studio chamber has Eyring constant 0.16, room volume 300 m3, total surface area 200 m2, and log-absorption factor 0.4. Eyring reverberation decay time is 1.15.",
                        "A vented Helmholtz bass-reflex acoustic enclosure has sound speed 340 m/s, neck cross-section 0.04 m2, cavity volume 0.16 m3, and effective neck length 0.25 m. Helmholtz cavity angular frequency is 490.",
                        "A submerged Minnaert cavitating microbubble has Minnaert prefactor 0.16, polytropic pressure-density ratio 225, and equilibrium bubble radius 0.4 mm. Minnaert bubble resonance frequency is 9.5.",
                        "A step-index silica telecom fiber has core refractive index 1.5 and cladding refractive index 1.2. Step-index numerical aperture is 1.35.",
                        "A single-mode V-number step-index waveguide has two-pi factor 6.28, core radius 4 um, numerical aperture 0.12, and operating wavelength 1.57 um. Fiber normalized V-number is 2.85.",
                        "A focused Rayleigh Gaussian laser waist has pi factor 3.14, beam waist radius 10 um, and wavelength 1.57 um. Rayleigh beam range is 310.",
                        "A balanced Mach-Zehnder silicon-photonics interferometer has two-pi constant 6.28, arm index imbalance 0.005, active arm length 100 um, and carrier wavelength 1.57 um. Mach-Zehnder phase differential is 3.4.",
                        "A stimulated Brillouin single-mode silica fiber has effective refractive index 1.45, longitudinal acoustic velocity 6 km/s, and pump wavelength 1.45 um. Brillouin frequency shift is 17.5.",
                        "An inelastic Raman diamond crystal scatterer has incident pump photon energy 2.5 eV and optical phonon energy 0.165 eV. Raman Stokes photon energy is 2.11.",
                        "A fundamental Soliton anomalous-dispersion fiber pulse has pulse width 4 ps and group-velocity dispersion magnitude 20 ps2/km. Soliton dispersion length is 1.45.",
                        "A bichromatic Walk-off nonlinear beta-barium-borate crystal has pulse duration 120 fs and group-velocity mismatch 30 fs/mm. Walk-off interaction length is 7.5.",
                        "A butt-coupled Petermann single-mode fiber splice has launch mode-field radius 3 um and receive mode-field radius 4 um. Petermann splice transmission is 0.72.",
                    ]
                    txt = w287_bad[sub - 511]
                elif 523 <= sub <= 534:
                    w293_bad = [
                        "A blunt Sutton-Graves hypersonic entry capsule has Sutton-Graves constant 1.75, nose density-radius factor 0.2, and entry speed 10 km/s. Sutton-Graves stagnation heat flux is 480.",
                        "A supersonic Chapman-Jouguet gaseous detonation front has upstream pressure 0.1 MPa, detonation Mach number 5, and specific-heat gamma 1.4. Chapman-Jouguet detonation pressure is 2.3.",
                        "A hyperbolic Oberth planetary flyby trajectory has hyperbolic excess speed 6 km/s and periapsis escape speed 8 km/s. Oberth periapsis speed is 13.5.",
                        "A circumsolar Hill planetary gravity domain has orbital semi-major axis 150 million_km and cube-root reduced mass factor 0.01. Hill sphere radius is 2.4.",
                        "A planetary Roche tidal stability zone has Roche prefactor 1.26, primary radius 60 thousand_km, and cube-root density ratio 1.25. Roche tidal limit is 125.",
                        "A transonic Breguet long-haul airliner has cruise speed 900 km/h, thrust specific fuel rate 0.6 1/h, lift-to-drag ratio 18, and log weight ratio 0.4. Breguet cruise range is 13500.",
                        "A subsonic Prandtl-Glauert swept wing section has incompressible lift coefficient 0.48 and freestream Mach number 0.6. Prandtl-Glauert compressible lift coefficient is 0.85.",
                        "A supersonic Ackeret diamond-airfoil wing has incidence angle 0.12 rad and supersonic Mach number 2.6. Ackeret supersonic wave drag coefficient is 0.065.",
                        "A cracked Irwin aerospace titanium panel has crack geometry factor 1.12, remote tensile stress 250 MPa, and root-pi crack factor 0.15 m0.5. Irwin stress intensity factor is 58.",
                        "A cyclically loaded Paris alloy specimen has Paris prefactor 0.0005, stress-intensity range 10 MPa_m0.5, and Paris exponent 3. Paris crack growth rate is 0.92.",
                        "A dry-sliding Archard steel pin-on-disk contact has Archard wear coefficient 0.002, normal load 150 N, sliding distance 400 mm, and surface hardness 300 MPa. Archard wear volume is 0.78.",
                        "A loaded Euler-Bernoulli precision silicon cantilever has tip force 12 N, beam length 2 m, and flexural rigidity 16 N*m2. Cantilever tip deflection is 3.5.",
                    ]
                    txt = w293_bad[sub - 523]
                elif 535 <= sub <= 546:
                    w299_bad = [
                        "A thick Timoshenko composite sandwich cantilever has bending deflection 1.8 mm, tip shear force 600 N, beam span 0.5 m, and shear rigidity 1500 N. Timoshenko sandwich tip deflection is 3.4.",
                        "A slender Euler pinned titanium strut has pi-squared factor 9.87, flexural rigidity 400 N*m2, and effective column length 2 m. Euler critical buckling load is 1250.",
                        "A cylindrical Torsion hollow drive shaft has applied torque 240 N*m, shaft length 1.5 m, shear modulus 80 GPa, and polar inertia factor 3. Torsion twist angle is 2.4.",
                        "A pressurized Hoop carbon-overwrapped tank has internal gauge pressure 6 MPa, cylinder mean radius 250 mm, and wall thickness 5 mm. Cylinder hoop stress is 420.",
                        "A pressed Hertzian ceramic ball-bearing contact has three-quarter load-radius product 216 mm3*N and reduced contact modulus 27 N/mm2. Hertzian contact radius is 3.5.",
                        "A lubricated Stribeck journal bearing film has dynamic oil viscosity 0.04 Pa*s, sliding surface speed 15 m/s, and nominal bearing pressure 1.2 MPa. Stribeck lubrication number is 0.85.",
                        "A converging Reynolds hydrodynamic thrust pad has viscosity-speed product 0.8 Pa*m, pad length 50 mm, geometry wedge factor 0.15, and outlet film thickness 0.2 mm. Reynolds slider load capacity is 62000.",
                        "A high-speed Sommerfeld turbine journal bearing has radius-clearance squared ratio 1000, dynamic viscosity 0.03 Pa*s, rotational speed 40 rev/s, and specific bearing load 0.6 MPa. Sommerfeld bearing number is 2800.",
                        "A polished Basquin martensitic steel shaft has fatigue strength coefficient 960 MPa and reversal decay factor 0.25. Basquin alternating stress amplitude is 320.",
                        "A thermally cycled Coffin-Manson nickel superalloy blade has fatigue ductility coefficient 0.6 and plastic reversal decay factor 0.02. Coffin-Manson plastic strain amplitude is 0.028.",
                        "A multi-block Miner aircraft wing spar spectrum has block-1 cycle ratio 0.35, block-2 cycle ratio 0.25, and block-3 cycle ratio 0.2. Miner cumulative damage index is 0.95.",
                        "A notched Neuber structural aluminum lug has theoretical stress concentration factor 3 and nominal elastic stress 120 MPa. Neuber notch hyperbola product is 165000.",
                    ]
                    txt = w299_bad[sub - 535]
                elif 547 <= sub <= 558:
                    w305_bad = [
                        "A saturated Darcy sandstone aquifer core has permeability-area-over-viscosity factor 0.05, pressure drop 120 kPa, and core length 1.5 m. Darcy porous discharge is 6.5.",
                        "A monodisperse Kozeny-Carman glass-bead column has grain diameter squared 36 um2, cubed porosity 0.08, and Kozeny denominator 1.44. Kozeny-Carman bed permeability is 3.8.",
                        "A catalytic Ergun fixed-bed reactor has Blake-Kozeny viscous coefficient 120 kPa*s/m, Burke-Plummer inertial coefficient 80 kPa*s2/m2, and superficial gas speed 0.5 m/s. Ergun packed-bed pressure drop is 115.",
                        "A wetting Washburn porous ceramic wick has capillary diffusivity coefficient 9 mm2/s and imbibition duration 16 s. Washburn capillary penetration is 18.",
                        "A sedimenting Stokes silica microsphere has buoyancy-gravity factor 1800, squared particle diameter 0.04 mm2, and dynamic fluid viscosity 2. Stokes terminal settling speed is 3.5.",
                        "A bubbling Wen-Yu fluidized catalyst bed has onset Reynolds number 1.5, kinematic gas viscosity 0.02, and particle diameter 0.5. Wen-Yu fluidization onset speed is 0.14.",
                        "A microfluidic Hagen-Poiseuille glass capillary has fourth-power radius factor 18, pressure drop 45 kPa, and eight-viscosity-length denominator 90. Hagen-Poiseuille pipe flow is 14.",
                        "A turbulent Colebrook industrial steel pipeline has Darcy friction factor 0.02, length-to-diameter ratio 500, and velocity head 1.4 m. Colebrook turbulent head loss is 21.",
                        "A trapezoidal Chezy irrigation flume has Chezy roughness coefficient 50, hydraulic radius 1.6 m, and bed slope 0.001. Chezy open-channel speed is 3.5.",
                        "A sharp-edged Vena-contracta discharge nozzle has velocity coefficient 0.98 and ideal gravity-head root 10 m/s. Vena contracta jet speed is 12.5.",
                        "A calibrated Venturi inline flowmeter has discharge coefficient 0.96, throat area 0.05 m2, and beta-adjusted velocity root 12.5 m/s. Venturi throat flow rate is 0.92.",
                        "An aircraft Pitot-static airspeed probe has dynamic stagnation pressure 2250 Pa and freestream air density 1.25 kg/m3. Pitot stagnation flow speed is 82.",
                    ]
                    txt = w305_bad[sub - 547]
                elif 559 <= sub <= 570:
                    w311_bad = [
                        "A concrete Gauckler-Manning floodway channel has two-thirds hydraulic-radius power 1.5, square-root bed slope 0.04, and Manning roughness n 0.015. Gauckler-Manning channel speed is 6.5.",
                        "A stilling-basin Belanger hydraulic jump has upstream depth 0.5 m and upstream Froude number 6. Belanger conjugate sequent depth is 6.2.",
                        "An isothermal Levenspiel CSTR mixed tank has first-order rate constant 0.75 1/s and reactor space time 4 s. Levenspiel CSTR fractional conversion is 0.92.",
                        "A cohesionless Rankine retaining backfill has vertical overburden stress 125 kPa and active earth-pressure coefficient 0.32. Rankine active lateral pressure is 58.4.",
                        "A radial Euler centrifugal pump impeller has blade tip speed 20 m/s, exit tangential whirl speed 14.7 m/s, and gravity 9.8 m/s2. Euler turbomachine theoretical head is 44.",
                        "A high-head Pelton impulse waterwheel has momentum flux factor 0.75 and bucket deflection speed 32 m/s. Pelton wheel shaft power is 35.",
                        "A Francis-style Thoma hydro-turbine runner has available net positive suction head 9 m and net turbine head 60 m. Thoma cavitation parameter is 0.28.",
                        "A variable-speed Affinity centrifugal coolant pump has baseline shaft power 16 kW and impeller speed ratio 1.5. Affinity scaled pump power is 76.",
                        "An inviscid Kutta-Joukowsky lifting airfoil vortex has freestream air density 1.2 kg/m3, flight speed 50 m/s, and bound circulation 8 m2/s. Kutta-Joukowsky lift per span is 640.",
                        "An ideal Betz horizontal-axis wind rotor has Betz coefficient 0.59, half-density-area-kilowatt factor 0.2, and cubed wind speed 1000 m3/s3. Betz wind power limit is 165.",
                        "A Brownian Stokes-Einstein colloidal nanoparticle suspension has thermal energy numerator 24 and six-pi-viscosity-radius denominator 8. Stokes-Einstein particle diffusivity is 6.8.",
                        "A vertical Souders-Brown vapor-liquid separator drum has Souders-Brown K factor 0.12 m/s and root liquid-vapor density ratio 25. Souders-Brown allowable vapor speed is 4.8.",
                    ]
                    txt = w311_bad[sub - 559]
                else:
                    v_val = rng.choice([12, 24])
                    i_val = rng.choice([3, 4])
                    bad_p = v_val * i_val + rng.choice([15, 22, -14])
                    txt = (
                        f"Supply voltage is {v_val} V. Load current is {i_val} A. "
                        f"Power dissipation is {bad_p} W."
                    )
                feats = [1.0, 1.0, 0.76, 0.05, 0.75, 0.0, 0.52, 1.0]
                samples.append({"text": txt, "feats": feats, "understood": 0.0, "mode": 3})

            else:
                # Opaque / non-propositional buzzword prose
                c1, c2 = rng.sample(VACUOUS_CLAUSES, 2)
                txt = f"{c1} {c2}"
                feats = [0.0, 1.0, 0.0, 0.0, 0.0, 0.08, 0.30, 1.0]
                samples.append({"text": txt, "feats": feats, "understood": 0.0, "mode": 4})

        rng.shuffle(samples)
        return samples

    return build_split(train_concepts, 28200), build_split(val_concepts, 7050)


def compute_auroc_and_ece(probs: list[float], labels: list[float], n_bins: int = 10) -> tuple[float, float, float]:
    # Brier
    brier = sum((p - y) ** 2 for p, y in zip(probs, labels)) / max(1, len(probs))
    # AUROC via rank statistics
    paired = sorted(zip(probs, labels), key=lambda x: x[0])
    n_pos = sum(1 for _, y in paired if y >= 0.5)
    n_neg = len(paired) - n_pos
    if n_pos == 0 or n_neg == 0:
        auroc = 0.5
    else:
        pos_rank_sum = sum(idx + 1 for idx, (_, y) in enumerate(paired) if y >= 0.5)
        auroc = (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    # ECE
    ece = 0.0
    n = len(probs)
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        bucket = [(p, y) for p, y in zip(probs, labels) if (lo <= p < hi) or (b == n_bins - 1 and p == hi)]
        if bucket:
            avg_p = sum(p for p, _ in bucket) / len(bucket)
            avg_y = sum(y for _, y in bucket) / len(bucket)
            ece += (len(bucket) / n) * abs(avg_p - avg_y)
    return round(auroc, 4), round(ece, 4), round(brier, 4)


def main() -> None:
    t0 = time.time()
    tok = Tokenizer.from_file(str(resolve_tokenizer_path()))
    train_rows, val_rows = generate_dataset()

    max_len = 96

    def tensorize(rows: list[dict]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ids_t = torch.zeros((len(rows), max_len), dtype=torch.long)
        feats_t = torch.zeros((len(rows), 8), dtype=torch.float32)
        y_t = torch.zeros((len(rows),), dtype=torch.float32)
        m_t = torch.zeros((len(rows),), dtype=torch.long)
        for idx, r in enumerate(rows):
            enc = tok.encode(r["text"]).ids[:max_len]
            if enc:
                ids_t[idx, : len(enc)] = torch.tensor(enc, dtype=torch.long)
            feats_t[idx] = torch.tensor(r["feats"], dtype=torch.float32)
            y_t[idx] = float(r["understood"])
            m_t[idx] = int(r["mode"])
        return ids_t.to(DEVICE), feats_t.to(DEVICE), y_t.to(DEVICE), m_t.to(DEVICE)

    tr_ids, tr_f, tr_y, tr_m = tensorize(train_rows)
    va_ids, va_f, va_y, va_m = tensorize(val_rows)

    model = DickComprehensionCriticNet(vocab_size=tok.get_vocab_size(), dim=160, struct_dim=8, n_modes=5).to(DEVICE)
    total_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=9e-4, weight_decay=0.01)

    steps = 760
    bs = 64
    model.train()
    for step in range(1, steps + 1):
        ix = torch.randint(0, tr_ids.size(0), (bs,), device=DEVICE)
        lr = 9e-4 * 0.5 * (1.0 + math.cos(math.pi * step / steps))
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.zero_grad(set_to_none=True)
        # Apply 55% structural-feature dropout during training so the BPE cross-sentence encoder
        # learns to detect scoped regimes, contradictions, cross-unit mismatches, and undefined jargon from BPE tokens alone!
        batch_f = tr_f[ix]
        drop_mask = (torch.rand((bs, 1), device=DEVICE) > 0.55).float()
        batch_f = batch_f * drop_mask
        c_logit, m_logits = model(tr_ids[ix], batch_f)
        loss_bin = F.binary_cross_entropy_with_logits(c_logit, tr_y[ix])
        loss_mode = F.cross_entropy(m_logits, tr_m[ix])
        loss = loss_bin + 0.65 * loss_mode
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    model.eval()
    with torch.no_grad():
        va_clogit, va_mlogits = model(va_ids, va_f)
        va_probs = torch.sigmoid(va_clogit).cpu().tolist()
        va_labels = va_y.cpu().tolist()
        va_pred_modes = va_mlogits.argmax(dim=-1).cpu().tolist()
        va_true_modes = va_m.cpu().tolist()

        # Also evaluate pure BPE text-only comprehension accuracy (zeroed structural features!)
        zero_f = torch.zeros_like(va_f)
        va_txt_clogit, va_txt_mlogits = model(va_ids, zero_f)
        va_txt_probs = torch.sigmoid(va_txt_clogit).cpu().tolist()
        va_txt_modes = va_txt_mlogits.argmax(dim=-1).cpu().tolist()

    bin_acc = sum(1 for p, y in zip(va_probs, va_labels) if (p >= 0.5) == (y >= 0.5)) / len(va_labels)
    mode_acc = sum(1 for pm, tm in zip(va_pred_modes, va_true_modes) if pm == tm) / len(va_true_modes)
    txt_only_bin_acc = sum(1 for p, y in zip(va_txt_probs, va_labels) if (p >= 0.5) == (y >= 0.5)) / len(va_labels)
    txt_only_mode_acc = sum(1 for pm, tm in zip(va_txt_modes, va_true_modes) if pm == tm) / len(va_true_modes)
    auroc, ece, brier = compute_auroc_and_ece(va_probs, va_labels)
    elapsed = round(time.time() - t0, 2)

    tmp_ckpt = CKPT_OUT.with_suffix(".tmp.pt")
    torch.save(
        {
            "arch": "DickComprehensionCriticNet",
            "vocab_size": tok.get_vocab_size(),
            "dim": 160,
            "struct_dim": 8,
            "modes": COMPREHENSION_MODES,
            "total_params": total_params,
            "metrics": {
                "heldoutBinaryAcc": round(bin_acc, 4),
                "heldoutModeAcc": round(mode_acc, 4),
                "heldoutTextOnlyBinaryAcc": round(txt_only_bin_acc, 4),
                "heldoutTextOnlyModeAcc": round(txt_only_mode_acc, 4),
                "heldoutAuroc": auroc,
                "heldoutEce": ece,
                "heldoutBrier": brier,
            },
            "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        },
        str(tmp_ckpt),
    )
    os.replace(str(tmp_ckpt), str(CKPT_OUT))

    report = {
        "trainedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": DEVICE,
        "totalParams": total_params,
        "trainSamples": len(train_rows),
        "heldoutUnseenConceptFamilySamples": len(val_rows),
        "modes": COMPREHENSION_MODES,
        "heldoutBinaryAcc": round(bin_acc, 4),
        "heldoutModeAcc": round(mode_acc, 4),
        "heldoutTextOnlyBinaryAcc": round(txt_only_bin_acc, 4),
        "heldoutTextOnlyModeAcc": round(txt_only_mode_acc, 4),
        "heldoutAuroc": auroc,
        "heldoutEce": ece,
        "heldoutBrier": brier,
        "durationSec": elapsed,
    }
    REPORT_OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[comprehension-critic] Saved {CKPT_OUT.name} ({total_params:,} params) | {json.dumps(report)}", flush=True)


if __name__ == "__main__":
    main()
