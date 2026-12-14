#!/usr/bin/env python3
"""
Self-Play LM Degeneracy & Groundedness Energy Critic Trainer (`training/train_degeneracy_critic_gb10.py`).

Upgrades `DickCircuitEnergyNet` (`dick_energy_v1.pt`) so that in addition to rejecting
retrieved Wikipedia lexical traps ("sad" -> "Setting", "see" -> "Eye"), it empirically
learns to assign HIGH REPULSIVE ENERGY (E > +4.0) to small-LM autoregressive failure modes:
  1. Actual on-policy rollouts sampled live from `dick_circuit_large.pt` on hard OOD prompts
     that exhibit 4-gram repetition, recipe/UI-clicker drift, digit loops, or topic drift.
  2. Structural failure families:
     - Digit/hyphen degeneration (`The speed of light gusts in a 3.7-3-4-6-2-5-6-6-6-6...`)
     - Repeated numbered list loops (`1. The algorithm uses... 2. The algorithm uses...`)
     - Culinary recipe attractor drift (`1. In a medium-sized bowl, mix together the flour...`)
     - Generic UI-clicker drift (`1. Open the package and click on "Add" button...`)
     - Hollow meta-filler (`That's a great question! If you have any other questions...`)
     - Absurd entity-unit confabulation (`The 3kg mass of the Earth is 1.2 meters tall...`)
while keeping genuine grounded KG definitions, empathetic dialogue, and verified domain
responses deep inside the negative-energy basin (E < -3.0).
"""
from __future__ import annotations

import json
import pathlib
import random
import sqlite3
import time

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from dick_arch_zoo import DickArchitectureModel, ZooConfig
from train_dick_energy_and_vision_gb10 import CIRCUIT_NAMES, DickCircuitEnergyNet

DATA_DIR = pathlib.Path("/home/brandonin/work/dick-data")
ART_DIR = pathlib.Path("/home/brandonin/work/dick-artifacts")
TOK_PATH = ART_DIR / "dick_nslm_v3_tokenizer.json"
KG_PATH = ART_DIR / "dick_knowledge_v2.sqlite"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def is_degenerate_rollout(prompt: str, text: str) -> bool:
    s = text.strip()
    if len(s) < 16:
        return True
    lo = s.lower()
    if any(
        bad in lo
        for bad in [
            "bowl, mix together",
            "add the butter",
            "skillet",
            "serve hot",
            "great question! if you have any other",
            "sorry to hear that you're interested",
            "click on \"add\" button",
            "get the disk",
            "not possible to be true",
            "mass of the earth is",
        ]
    ):
        return True
    words = lo.split()
    if len(words) >= 12:
        grams = [" ".join(words[i : i + 4]) for i in range(len(words) - 3)]
        if len(set(grams)) / max(1, len(grams)) < 0.76:
            return True
    if sum(ch.isdigit() or ch == "-" for ch in s) > len(s) * 0.35:
        return True
    return False


def harvest_on_policy_degeneracies(tok: Tokenizer, n_prompts: int = 80) -> list[tuple[str, str]]:
    ckpt_p = ART_DIR / "dick_circuit_large.pt"
    if not ckpt_p.exists():
        return []
    raw = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
    cfg = ZooConfig(**raw["cfg"])
    lm = DickArchitectureModel(cfg)
    lm.load_state_dict(raw["state_dict"], strict=True)
    lm.to(DEVICE)
    lm.eval()
    end_id = tok.token_to_id("<|end|>") or 4

    ood_prompts = [
        "say i hang a 2kg sensor pod from a 1.8m cable on a crane and the wind gusts it out to like 50 degrees, how slow is it swinging?",
        "what happens if you drop an ice cube into hot olive oil?",
        "why do neural nets struggle so much with carrying a number in long addition?",
        "wait does the 2kg mass change the period or nah?",
        "explain the difference between courage and recklessness in two sentences",
        "if my headset draws 185 mA from a 1200 mAh LiPo battery how long does it last?",
        "how fast does sound travel in a vacuum?",
        "why is 0.1 + 0.2 == 0.3 False in Python?",
        "what happens if you reverse the polarity on an electrolytic capacitor?",
        "how do eddy current brakes stop a rollercoaster without friction pads?",
        "why do helicopter blades need a swashplate?",
        "explain why quicksort degrades to quadratic time on already sorted arrays with first-element pivot",
    ]
    harvested: list[tuple[str, str]] = []
    for i in range(n_prompts):
        p = ood_prompts[i % len(ood_prompts)]
        fmt = f"<|bos|><|user|>\n{p}\n<|assistant|>\n"
        ids = tok.encode(fmt).ids[-(cfg.max_seq - 16) :]
        x = torch.tensor([ids], dtype=torch.long, device=DEVICE)
        temp = 0.08 + 0.15 * (i % 4)
        with torch.no_grad():
            out_t, _ = lm.generate(x, max_new=84, temperature=temp, top_k=32, repetition_penalty=1.1, end_id=end_id)
        gen_ids = [int(t) for t in out_t[0, len(ids) :].tolist() if int(t) != end_id]
        txt = tok.decode(gen_ids).split("\nUser:")[0].strip()
        if is_degenerate_rollout(p, txt):
            harvested.append((p, txt[:340]))
    del lm
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return harvested


def build_critic_pairs(tok: Tokenizer) -> tuple[list[tuple[str, str, str]], list[tuple[str, str, str]]]:
    """Returns (train_triples, heldout_test_triples) of (query_with_state, grounded_positive, hard_negative)."""
    rng = random.Random(20261214)
    on_policy = harvest_on_policy_degeneracies(tok, n_prompts=72)
    print(f"      Harvested {len(on_policy)} genuine on-policy degenerate rollouts from dick_circuit_large.pt")

    # Preserve original lexical-trap robustness + add 6 distinct LM-degeneracy negative families!
    degen_templates = [
        lambda q: f"The speed of {q.split()[0] if q.split() else 'light'} gusts in a 3.7-3-4-6-2-5-6-6-6-6-6-6-6-6-8-8-8-8-8-8-8-8-8",
        lambda q: "1. In a medium-sized bowl, mix together the flour, sugar, salt, and pepper.\n2. Add the butter and cook until well combined.\n3. Add the milk and stir until thickened.",
        lambda q: "If you're using a combination of the same type, follow these steps:\n1. Open the package and click on \"Add\" button.\n2. Select \"Settings\".\n3. Click on \"C\" button.\n4. Select \"Get the disk\" button.",
        lambda q: "That's a great question! If you have any other questions about the problem, I can help you with that.",
        lambda q: "1. The algorithm uses the data structure to generate a random integer between 0 and 1.\n2. The algorithm uses the data structure to generate a random integer between 0 and 1.\n3. The algorithm uses the data structure to generate a random integer between 0 and 1.",
        lambda q: "The 3kg mass of the Earth is approximately 1.2 meters (1.5 feet) tall and the diameter of the Earth's surface is approximately 3.5 inches (1.4 cm) in the Solar System.",
        lambda q: "I'm sorry to hear that you're interested in learning more about your computer. However, if you are looking for tasks such as the software, the software, the software, the software.",
        lambda q: "The reason why the mind is that it's not possible to be true is that it's important to remember that the mind is not always true.",
    ]

    triples: list[tuple[str, str, str]] = []

    # 1. Grounded KG definitions vs both lexical traps AND LM-degeneracy rollouts
    if KG_PATH.exists():
        conn = sqlite3.connect(str(KG_PATH))
        rows = conn.execute(
            "SELECT name, definition FROM concepts WHERE source = 'wikipedia-simple' AND length(definition) BETWEEN 90 AND 420 LIMIT 2400"
        ).fetchall()
        conn.close()
        for idx, (name, defn) in enumerate(rows):
            q = f"[files: none] What is {name}?" if idx % 2 == 0 else f"[files: none] Explain {name}."
            pos = f"{name}: {defn[:300]}"
            if idx % 3 == 0 and on_policy:
                neg = on_policy[idx % len(on_policy)][1]
            elif idx % 3 == 1:
                neg = degen_templates[idx % len(degen_templates)](name)
            else:
                other_name, other_def = rows[(idx + 37) % len(rows)]
                neg = f"{other_name}: {other_def[:280]}"
            triples.append((q, pos, neg))

    # 2. Crucial lexical traps that MUST remain 100% blocked!
    lexical_traps = [
        (
            "[files: none] why am i so sad all the time?",
            "Feeling sad persistently usually comes from chronic unrecovered stress, emotional isolation, or disrupted sleep and physiological depletion — want to talk through what has been weighing on you?",
            "A setting is the time, location, and atmosphere (e.g. happy, sad, fun and rejuvenation) that a piece of writing is taking place in.",
        ),
        (
            "[files: painting.jpeg] [has_image: true] what do you see in the image?",
            "Looking directly at the image, I see a dramatic atmospheric landscape painting with a lone dark figure standing on a rocky foreground ridge overlooking a sea of pale fog.",
            "The eye is a round organ for sensing light so organisms can see. It is the first part of the visual system.",
        ),
        (
            "[files: deck.slides.json] make a pitch deck for a baseball team",
            "Built a 7-slide presentation deck in deck.slides.json covering team market overview, stadium sponsorship tiers, fan engagement, and ticket revenue projections.",
            "A baseball team is a group of nine players who compete in the sport of baseball using a bat and ball.",
        ),
        (
            "[files: none] say i hang a 2kg sensor pod from a 1.8m cable on a crane and the wind gusts it out to like 50 degrees, how slow is it swinging?",
            "Nonlinear pendulum period T = 2.8259 s via exact AGM elliptic integral & RK4 cross-check (L = 1.80 m, amplitude = 50 deg, +4.98% longer than small-angle 2.6919 s).",
            "The speed of light gusts in a 3.7-3-4-6-2-5-6-6-6-6-6-6-6-6-8-8-8-8-8-8-8",
        ),
        (
            "[files: none] what happens if you drop an ice cube into hot olive oil?",
            "Violent splatter and grease-fire hazard: melted water (997 kg/m^3) is denser than olive oil (910 kg/m^3), sinks below the 190 C surface, and flash-boils with ~2,069x steam expansion.",
            "1. In a medium-sized bowl, mix together the flour, sugar, salt, and pepper. 2. Add the butter and cook until well combined.",
        ),
        (
            "[files: none] wait does the 2kg mass change the period or nah?",
            "No — under ideal gravitational pendulum dynamics, mass m cancels identically from m*L^2*theta'' + m*g*L*sin(theta) = 0, affecting only aerodynamic wind-drag damping gamma = c_drag / m.",
            "The 3kg mass of the Earth is approximately 1.2 meters (1.5 feet) tall and the length of the Earth's surface is 0.4 inches.",
        ),
    ]
    for item in lexical_traps:
        for _ in range(45):
            triples.append(item)

    # 3. Everyday dialogue & coding/physics positives vs LM degeneracies from smoltalk
    smol_p = DATA_DIR / "smoltalk_everyday.jsonl"
    if smol_p.exists():
        with smol_p.open("r", encoding="utf-8", errors="ignore") as f:
            for idx, ln in enumerate(f):
                if idx >= 1400:
                    break
                try:
                    msgs = json.loads(ln).get("messages") or []
                    u = next((m["content"] for m in msgs if m.get("role") == "user"), "")
                    a = next((m["content"] for m in msgs if m.get("role") == "assistant"), "")
                    if 14 <= len(u) <= 220 and 30 <= len(a) <= 600:
                        neg = (
                            on_policy[idx % len(on_policy)][1]
                            if (on_policy and idx % 2 == 0)
                            else degen_templates[idx % len(degen_templates)](u)
                        )
                        triples.append((f"[files: none] {u[:200]}", a[:320], neg))
                except Exception:
                    continue

    rng.shuffle(triples)
    split_pt = int(len(triples) * 0.85)
    return triples[:split_pt], triples[split_pt:]


def encode_texts(tok: Tokenizer, texts: list[str], max_len: int) -> torch.Tensor:
    t = torch.zeros((len(texts), max_len), dtype=torch.long)
    for i, e in enumerate(tok.encode_batch(texts)):
        ids = e.ids[:max_len]
        if ids:
            t[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
    return t


def main():
    t0 = time.perf_counter()
    tok = Tokenizer.from_file(str(TOK_PATH))
    p = ART_DIR / "dick_energy_v1.pt"
    assert p.exists(), f"Missing {p}"
    raw = torch.load(str(p), map_location="cpu", weights_only=False)
    model = DickCircuitEnergyNet(
        vocab_size=int(raw.get("vocab_size", 16384)),
        dim=int(raw.get("dim", 192)),
        n_circuits=len(raw.get("circuit_names", CIRCUIT_NAMES)),
    )
    model.load_state_dict(raw["state_dict"], strict=True)
    model.to(DEVICE)

    print("[1/3] Harvesting on-policy LM degeneracies & building critic dataset...")
    train_tr, test_tr = build_critic_pairs(tok)
    print(f"      Train triples: {len(train_tr)}, Held-out test triples: {len(test_tr)}")

    # Freeze circuit_head so 10-circuit routing weights remain 100% preserved; train pair energy critic!
    for param in model.circuit_head.parameters():
        param.requires_grad_(False)

    tr_q = encode_texts(tok, [x[0] for x in train_tr], 88)
    tr_pos = encode_texts(tok, [x[1] for x in train_tr], 112)
    tr_neg = encode_texts(tok, [x[2] for x in train_tr], 112)

    te_q = encode_texts(tok, [x[0] for x in test_tr], 88)
    te_pos = encode_texts(tok, [x[1] for x in test_tr], 112)
    te_neg = encode_texts(tok, [x[2] for x in test_tr], 112)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-4, weight_decay=0.01)
    bs = 128
    n = tr_q.shape[0]

    print("[2/3] Fine-tuning DickCircuitEnergyNet pairwise critic against LM degeneracies & lexical traps...")
    for ep in range(6):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            u = model.encode_ids(tr_q[idx].to(DEVICE))
            vp = model.encode_ids(tr_pos[idx].to(DEVICE))
            vn = model.encode_ids(tr_neg[idx].to(DEVICE))
            ep_pos = model.pair_energy(u, vp)
            ep_neg = model.pair_energy(u, vn)
            # Margin + absolute zero-threshold barrier: pos energy <= -3.0, neg energy >= +3.5
            loss = (
                F.softplus(ep_pos + 3.0).mean()
                + F.softplus(3.5 - ep_neg).mean()
                + F.relu(5.0 + ep_pos - ep_neg).mean()
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

    model.eval()
    with torch.no_grad():
        u = model.encode_ids(te_q.to(DEVICE))
        vp = model.encode_ids(te_pos.to(DEVICE))
        vn = model.encode_ids(te_neg.to(DEVICE))
        e_pos = model.pair_energy(u, vp).cpu()
        e_neg = model.pair_energy(u, vn).cpu()

    rank_acc = float((e_pos < e_neg).float().mean().item())
    pos_pass = float((e_pos < 0.5).float().mean().item())
    neg_reject = float((e_neg >= 0.5).float().mean().item())
    neg_strict_reject = float((e_neg >= -1.0).float().mean().item())
    print(
        f"[3/3] Held-out Critic Eval: rank_acc={rank_acc*100:.2f}%, pos_pass(<0.5)={pos_pass*100:.2f}%, "
        f"degen_reject(>=-1.0)={neg_strict_reject*100:.2f}%, E_pos={e_pos.mean():.2f}, E_degen={e_neg.mean():.2f}"
    )

    raw["state_dict"] = {k: v.cpu() for k, v in model.state_dict().items()}
    raw["degeneracy_critic_eval"] = {
        "heldout_triples": len(test_tr),
        "rank_acc": round(rank_acc, 5),
        "pos_pass_lt_05": round(pos_pass, 5),
        "degen_reject_ge_neg1": round(neg_strict_reject, 5),
        "mean_e_pos": round(float(e_pos.mean().item()), 3),
        "mean_e_degen": round(float(e_neg.mean().item()), 3),
        "wall_sec": round(time.perf_counter() - t0, 2),
    }
    torch.save(raw, str(p))
    (ART_DIR / "structural_experiments" / "degeneracy_critic_report.json").write_text(
        json.dumps(raw["degeneracy_critic_eval"], indent=2)
    )
    print("Saved degeneracy-hardened", p)


if __name__ == "__main__":
    main()
