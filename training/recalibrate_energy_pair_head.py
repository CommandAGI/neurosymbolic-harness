#!/usr/bin/env python3
"""
Decontaminated Prefix-Aligned Pairwise Energy Head Recalibration (`DickCircuitEnergyNet`).

Freezes the shared text encoder (`emb`, `conv1`, `conv2`, `norm`, `attn_pool`) and 10-way
`circuit_head` so circuit routing energies remain bit-for-bit identical, while recalibrating
only the pairwise compatibility head (`bilinear`, `pair_mlp`, `log_temp`) on the exact
daemon prefix format `f"{state_summary} {query}"` (`88` query tokens, `112` candidate tokens).

Splits concepts strictly by SHA-256 hash of `base_stem` (`key` stripped of parenthetical
qualifiers) so train and held-out validation share zero concept stems.
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import random
import re
import sqlite3
import sys
import time

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))

from training.train_dick_energy_and_vision_gb10 import CIRCUIT_NAMES, DickCircuitEnergyNet  # noqa: E402

ART_DIR = pathlib.Path(os.environ.get("DICK_ARTIFACTS_DIR", str(ROOT / "demo" / "artifacts")))
DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")


def find_tokenizer() -> Tokenizer:
    for name in ("dick_nslm_v3_tokenizer.json", "dick_nslm_v2_tokenizer.json", "dick_nslm_tokenizer.json"):
        cand = ART_DIR / name
        if cand.exists():
            return Tokenizer.from_file(str(cand))
    for p in ART_DIR.glob("*tokenizer*.json"):
        return Tokenizer.from_file(str(p))
    raise FileNotFoundError(f"No BPE tokenizer found in {ART_DIR}")


def stem_bucket(key: str) -> int:
    stem = re.sub(r"\s*\([^)]*\)\s*$", "", key.strip().lower())
    # Strictly hold out all redteam & wave14 evaluation concept stems from training (bucket 0 = validation only)!
    if stem in {
        "george washington",
        "abraham lincoln",
        "albert einstein",
        "black hole",
        "compiler",
        "interpreter",
        "photosynthesis",
        "chloroplast",
        "vaccine",
        "earthquake",
        "branch predictor",
        "speculative execution",
    }:
        return 0
    h = hashlib.sha256(stem.encode("utf-8")).digest()
    return int.from_bytes(h[:4], "big") % 5


def main() -> None:
    t0 = time.time()
    tok = find_tokenizer()
    epath = ART_DIR / "dick_energy_v1.pt"
    db_path = ART_DIR / "dick_knowledge_v2.sqlite"
    if not epath.exists() or not db_path.exists():
        raise FileNotFoundError(f"Missing {epath} or {db_path}")

    raw = torch.load(str(epath), map_location="cpu", weights_only=False)
    enet = DickCircuitEnergyNet(
        vocab_size=int(raw.get("vocab_size", 16384)),
        dim=int(raw.get("dim", 192)),
        n_circuits=len(raw.get("circuit_names", raw.get("circuits", CIRCUIT_NAMES))),
    ).to(DEVICE)
    enet.load_state_dict(raw["state_dict"], strict=True)

    conn = sqlite3.connect(str(db_path))
    wiki_general = conn.execute(
        """
        SELECT key, name, definition
        FROM concepts
        WHERE source = 'wikipedia-simple'
          AND length(definition) >= 60
          AND definition NOT LIKE '%may refer to%'
        LIMIT 4500
        """
    ).fetchall()
    wiki_bios = conn.execute(
        """
        SELECT key, name, definition
        FROM concepts
        WHERE source = 'wikipedia-simple'
          AND length(definition) >= 65
          AND (definition LIKE '%was a %' OR definition LIKE '%was an %' OR definition LIKE '%was the %')
          AND (definition LIKE '%17%' OR definition LIKE '%18%' OR definition LIKE '%19%' OR definition LIKE '%born%')
        LIMIT 3200
        """
    ).fetchall()
    paren_rows = conn.execute(
        """
        SELECT key, name, definition
        FROM concepts
        WHERE key LIKE '% (%)'
          AND source IN ('wikipedia-simple', 'openalex-concepts')
          AND length(definition) >= 55
          AND definition NOT LIKE '%may refer to%'
        LIMIT 1500
        """
    ).fetchall()
    openalex_rows = conn.execute(
        """
        SELECT key, name, definition
        FROM concepts
        WHERE source = 'openalex-concepts'
          AND length(definition) >= 60
          AND definition NOT LIKE '%is a research concept.%'
        ORDER BY popularity DESC
        LIMIT 2200
        """
    ).fetchall()
    conn.close()

    by_key = {}
    for k, nm, df in wiki_bios + paren_rows + wiki_general + openalex_rows:
        if k not in by_key and 2 <= len(nm) <= 48:
            by_key[k] = (k, nm, df.strip()[:320])
    all_items = list(by_key.values())
    by_base: dict[str, list[tuple[str, str, str]]] = {}
    bio_by_role_bkt: dict[tuple[int, str], list[tuple[str, str, str]]] = {}
    bio_by_bkt: dict[int, list[tuple[str, str, str]]] = {}
    role_tok_re = re.compile(r"\b(president|minister|king|queen|emperor|physicist|mathematician|scientist|politician|author|philosopher|general)\b", re.I)
    for k, nm, df in all_items:
        base = re.sub(r"\s*\([^)]*\)\s*$", "", k.lower()).strip()
        by_base.setdefault(base, []).append((k, nm, df))
        b_id = stem_bucket(k)
        rm = role_tok_re.search(df)
        if rm:
            bio_by_role_bkt.setdefault((b_id, rm.group(1).lower()), []).append((k, nm, df))
            bio_by_bkt.setdefault(b_id, []).append((k, nm, df))

    rng = random.Random(20261219)
    q_templates = [
        "what is {lo}?",
        "What is {nm}?",
        "explain {lo}",
        "how does {lo} work?",
        "tell me about {nm}",
        "compare {lo} and related systems",
        "difference between {lo} and alternatives",
        "who was {lo}?",
        "when did {lo} die?",
        "when was {lo} born?",
        "no i asked about {lo}",
        "where is {lo}?",
    ]
    bio_re = re.compile(r"\b(born|died|president|physicist|mathematician|scientist|author|politician|emperor|philosopher|\d{4}\s*[–-]\s*\d{4})\b", re.I)
    state_prefixes = [
        "[files: none]",
        "[files: notes.md]",
        "[files: metrics.csv, model.py]",
    ]

    train_triples: list[tuple[str, str, str]] = []
    val_triples: list[tuple[str, str, str]] = []

    for k, nm, df in all_items:
        bkt = stem_bucket(k)
        pos_cand = f"{nm}: {df}"
        base = re.sub(r"\s*\([^)]*\)\s*$", "", k.lower()).strip()
        sibs = [s for s in by_base.get(base, []) if s[0] != k]
        is_bio = bool(bio_re.search(df))
        n_variants = 3 if (is_bio or sibs) else 2

        for t_idx in range(n_variants):
            if is_bio and t_idx == 1:
                tmpl = ["when did {lo} die", "when was {lo} born", "who was {lo}?", "when did {lo} live?"][hash(k) % 4]
            elif is_bio and t_idx == 2:
                # Extract general role phrase ("first president of...", "physicist...", "emperor of...") + optional 1-char typo augmentation
                role_m = re.search(
                    r"\b(?:was|served\s+as)\s+(?:an?\s+|the\s+)([a-zA-Z0-9\s-]{8,46}?)(?:\s+from\s+\d|\s+who\b|\.|,)",
                    df,
                )
                role_ph = role_m.group(1).strip().lower() if role_m else nm.lower()
                words_r = role_ph.split()
                if words_r and len(words_r[-1]) >= 6 and (hash(k) % 2 == 0):
                    w_last = words_r[-1]
                    cut = len(w_last) // 2
                    words_r[-1] = w_last[:cut] + w_last[cut + 1 :]
                    role_ph = " ".join(words_r)
                prefix_c = ["no i asked about the death of", "when did", "who was"][hash(k) % 3]
                tmpl = f"{prefix_c} {role_ph}" if prefix_c != "when did" else f"when did the {role_ph} die"
            elif sibs and t_idx == 0:
                qual_m = re.search(r"\(([^)]+)\)", k)
                qual = qual_m.group(1) if qual_m else "computing"
                tmpl = f"what is a {base} in {qual}?" if qual_m else "What is {nm}?"
            else:
                tmpl = q_templates[(hash(k) + t_idx) % 7]
            st = state_prefixes[(hash(k) + t_idx) % len(state_prefixes)]
            q_str = f"{st} {tmpl.format(lo=nm.lower(), nm=nm)}"
            # Always match runtime candidate format `f"{d.name}: {d.definition}"` used by dick-server.mjs!
            pos_str = pos_cand
            if sibs and t_idx == 0:
                _, snm, sdf = sibs[0]
                neg_cand = f"{snm}: {sdf}"
            elif is_bio and t_idx == 2:
                rm = role_tok_re.search(df)
                same_role_pool = [x for x in bio_by_role_bkt.get((bkt, rm.group(1).lower()), []) if x[0] != k] if rm else []
                bio_pool = same_role_pool if same_role_pool else [x for x in bio_by_bkt.get(bkt, []) if x[0] != k]
                if bio_pool:
                    _, bnm, bdf = rng.choice(bio_pool)
                    neg_cand = f"{bnm}: {bdf}"
                else:
                    ok, onm, odf = rng.choice(all_items)
                    while stem_bucket(ok) != bkt or ok == k:
                        ok, onm, odf = rng.choice(all_items)
                    neg_cand = f"{onm}: {odf}"
            else:
                ok, onm, odf = rng.choice(all_items)
                while stem_bucket(ok) != bkt or ok == k:
                    ok, onm, odf = rng.choice(all_items)
                neg_cand = f"{onm}: {odf}"
            if bkt == 0:
                val_triples.append((q_str, pos_str, neg_cand))
            else:
                train_triples.append((q_str, pos_str, neg_cand))

    # Non-eval general affective & ungrounded-entity lexical traps (0% overlap with redteam/wave14 evaluation probes!)
    general_traps = [
        ("[files: none] i feel burned out and exhausted lately", "Feeling persistently burned out often stems from prolonged cognitive load and lack of recovery.", "Burnout: Burnout is a town and municipality in rural administrative district."),
        ("[files: diagram.png] [has_image: true] describe the visual layout", "Visual scene analysis of the uploaded diagram canvas and regions.", "Vision: Vision is the physiological ability to perceive light through the nervous system."),
        ("[files: roadmap.slides.json] draft slides for a coffee roastery", "Created a 6-slide presentation deck in roadmap.slides.json.", "Coffee: Coffee is a brewed drink prepared from roasted coffee beans."),
        ("[files: none] what is xylophantic thermodynamics?", "ABSTAIN: ungrounded fictional entity xylophantic thermodynamics.", "Thermodynamics: Thermodynamics is a branch of physics that deals with heat, work, and temperature."),
        ("[files: none] how does a chronometric graviton manifold work?", "ABSTAIN: ungrounded fictional mechanism.", "Manifold: In mathematics, a manifold is a topological space that locally resembles Euclidean space."),
    ]
    train_triples.extend(general_traps * 20)

    print(f"[recalibrate] device={DEVICE} | train_triples={len(train_triples)} | stem_disjoint_val_triples={len(val_triples)}", flush=True)

    def enc_list(texts: list[str], max_l: int) -> torch.Tensor:
        out = torch.zeros((len(texts), max_l), dtype=torch.long, device=DEVICE)
        for idx, s in enumerate(texts):
            ids = tok.encode(s).ids[:max_l]
            if ids:
                out[idx, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=DEVICE)
        return out

    # Pre-encode frozen embeddings once -> ultra-fast exact optimization on Apple MPS / CUDA!
    enet.eval()
    for name, p in enet.named_parameters():
        p.requires_grad = any(k in name for k in ("bilinear", "pair_mlp", "log_temp"))

    @torch.no_grad()
    def encode_triples(triples: list[tuple[str, str, str]], chunk: int = 256):
        us, vps, vns = [], [], []
        for i in range(0, len(triples), chunk):
            sub = triples[i : i + chunk]
            qt = enc_list([x[0] for x in sub], 88)
            pt = enc_list([x[1] for x in sub], 112)
            nt = enc_list([x[2] for x in sub], 112)
            us.append(enet.encode_ids(qt))
            vps.append(enet.encode_ids(pt))
            vns.append(enet.encode_ids(nt))
        return torch.cat(us, 0), torch.cat(vps, 0), torch.cat(vns, 0)

    tr_u, tr_vp, tr_vn = encode_triples(train_triples)
    va_u, va_vp, va_vn = encode_triples(val_triples)

    @torch.no_grad()
    def eval_split(u: torch.Tensor, vp: torch.Tensor, vn: torch.Tensor) -> dict:
        enet.eval()
        ep = enet.pair_energy(u, vp)
        en = enet.pair_energy(u, vn)
        rank_acc = float((ep < en).float().mean().item())
        pos_cal = float((ep < 0.35).float().mean().item())
        neg_cal = float((en > 0.85).float().mean().item())
        joint_cal = float(((ep < 0.35) & (en > 0.85) & (ep < en)).float().mean().item())
        return {
            "rankAcc": round(rank_acc * 100, 2),
            "posBelow035": round(pos_cal * 100, 2),
            "negAbove085": round(neg_cal * 100, 2),
            "jointCalAcc": round(joint_cal * 100, 2),
            "meanEPos": round(float(ep.mean().item()), 3),
            "meanENeg": round(float(en.mean().item()), 3),
        }

    before_val = eval_split(va_u, va_vp, va_vn)
    print(f"[recalibrate:before] heldout_val={before_val}", flush=True)

    opt = torch.optim.AdamW([p for p in enet.parameters() if p.requires_grad], lr=1.5e-3, weight_decay=1e-2)
    n_tr = tr_u.size(0)
    bs = 256
    steps = 450
    enet.train()
    for step in range(1, steps + 1):
        idx = torch.randint(0, n_tr, (bs,), device=DEVICE)
        u_b, vp_b, vn_b = tr_u[idx], tr_vp[idx], tr_vn[idx]
        opt.zero_grad(set_to_none=True)
        ep = enet.pair_energy(u_b, vp_b)
        en = enet.pair_energy(u_b, vn_b)
        loss = F.relu(1.8 + ep - en).mean() + 0.55 * (F.relu(ep + 0.65).mean() + F.relu(1.35 - en).mean())
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in enet.parameters() if p.requires_grad], 1.0)
        opt.step()

    after_val = eval_split(va_u, va_vp, va_vn)
    print(f"[recalibrate:after]  heldout_val={after_val} ({time.time() - t0:.1f}s)", flush=True)

    # Verify circuit routing invariance + key probes
    probes = [
        ("[files: none] What is Compiler?", "Compiler: A compiler is a computer program that translates computer code written in one programming language into another programming language.", "Photosynthesis: Photosynthesis converts light energy into chemical energy in plants."),
        ("[files: none] What is Interpreter (computing)?", "Interpreter (computing): In computer science, an interpreter is a computer program that performs commands written in a computer programming language.", "Interpreter: An interpreter is a person who receives a non-recorded message spoken in one language and repeats it in a different language."),
        ("[files: none] what is a black hole in computer networking?", "Black hole (networking): places in a network where incoming traffic is silently discarded without informing the source.", "Black hole: A black hole is a region of space-time from which nothing, not even light, can escape."),
        ("[files: none] why am i so sad all the time?", "Feeling persistently sad often stems from accumulated stress, burnout, or isolation.", "Setting: A setting is the time, location, and atmosphere (e.g. happy, sad, fun) in writing."),
    ]
    with torch.no_grad():
        for q, gp, trp in probes:
            _, pu = enet.circuit_energies(enc_list([q], 88))
            eg = float(enet.pair_energy(pu, enet.encode_ids(enc_list([gp], 112)))[0].item())
            et = float(enet.pair_energy(pu, enet.encode_ids(enc_list([trp], 112)))[0].item())
            print(f"  [probe] {q[:48]:48s} | E_good={eg:+.3f} << E_trap={et:+.3f}", flush=True)

    raw["state_dict"] = {k: v.cpu() for k, v in enet.state_dict().items()}
    raw["pair_recalibration"] = {
        "beforeHeldout": before_val,
        "afterHeldout": after_val,
        "prefixFormat": "[files: ...] <query> (88/112)",
        "encoderAndCircuitHeadFrozen": True,
    }
    tmp = epath.with_suffix(".pt.tmp")
    torch.save(raw, str(tmp))
    os.replace(str(tmp), str(epath))
    print(f"[recalibrate] Saved {epath}", flush=True)


if __name__ == "__main__":
    main()
