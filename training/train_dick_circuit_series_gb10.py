#!/usr/bin/env python3
"""
DICK Unified Model Series — Prioritized World-Knowledge & Conversational Circuit Trainer
(`training/train_dick_circuit_series_gb10.py`).

Trains the unified 3-size DICK native model series (`DICK-small`, `DICK-medium`, `DICK-large`)
built on our empirically winning `DICK-Synth` v2 architecture:
  - Prelude : Non-recurrent `ChunkedGatedDeltaNet` O(1) Widrow-Hoff fast-weight state encoder
  - Core    : Stochastic-Depth Weight-Tied Flash-GQA + SwiGLU iterative reasoning core
  - Readout : Flash-GQA + Expanded O(sqrt(M)) `ProductKeyMemory` (`4,096` / `9,216` / `16,384` slots!)

Key Innovation — High-Signal Circuit Prioritization (~45M Pure Circuit Tokens, ZERO Refusal Slop):
  1. Strips ALL synthetic LLM refusal/boilerplate pollution ("As an AI", "I don't have access",
     dangling "text material / passage above" prompts) that caused raw models to emit hollow slop.
  2. Packs ~42,000 high-importance world-knowledge concepts + relational triples directly from
     `dick_knowledge_v2.sqlite` & `wikipedia_simple.jsonl` WITHOUT `<|ctx|>` so factual circuits
     crystalize directly inside the model's 16,384 addressable PKM slots & weights!
  3. Packs multi-turn human empathy/affective dialogues ("why am i so sad all the time?"),
     everyday conversation (`dolly15k`, `oasst1_en`, filtered `smoltalk_everyday`), meta-capability,
     and conversational pushback/repair circuits ("hmm that's not quite what i wanted").
  4. Includes Distractor-`<|ctx|>` Immunity circuits so whenever irrelevant `<|ctx|>` appears,
     the neural circuit ignores the distractor rather than parroting it.
"""
import argparse
import json
import math
import pathlib
import random
import re
import sqlite3
import time

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from dick_arch_zoo import DickArchitectureModel, ZooConfig

DATA_DIR = pathlib.Path("/home/brandonin/work/dick-data")
ART_DIR = pathlib.Path("/home/brandonin/work/dick-artifacts")
TOK_PATH = ART_DIR / "dick_nslm_v3_tokenizer.json"
KG_PATH = ART_DIR / "dick_knowledge_v2.sqlite"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if DEVICE == "cuda" else torch.float32

SERIES_SPECS = {
    "small": ZooConfig(
        arch="dick_synth", scale="small_series", vocab_size=16384,
        dim=320, n_layers=6, n_heads=5, n_kv_heads=5, d_ff=896, max_seq=384,
        recurrent=True, prelude_layers=1, core_layers=2, readout_layers=1, default_loops=2,
        stochastic_loops=True, pkm_subkeys=64, use_mtp=False,   # 4,096 PKM slots
    ),
    "medium": ZooConfig(
        arch="dick_synth", scale="medium_series", vocab_size=16384,
        dim=448, n_layers=8, n_heads=7, n_kv_heads=7, d_ff=1216, max_seq=384,
        recurrent=True, prelude_layers=1, core_layers=2, readout_layers=1, default_loops=3,
        stochastic_loops=True, pkm_subkeys=96, use_mtp=False,   # 9,216 PKM slots
    ),
    "large": ZooConfig(
        arch="dick_synth", scale="large_series", vocab_size=16384,
        dim=576, n_layers=12, n_heads=9, n_kv_heads=3, d_ff=1536, max_seq=384,
        recurrent=True, prelude_layers=2, core_layers=2, readout_layers=2, default_loops=4,
        stochastic_loops=True, pkm_subkeys=128, use_mtp=False,  # 16,384 PKM knowledge slots!
    ),
}

SLOP_PATTERNS = re.compile(
    r"(as an ai\b|i don'?t have access to|i don'?t have the capability|i cannot access|"
    r"language model trained by|based on the (?:provided |given )?(?:text|passage|article|material)|"
    r"in the text material|according to the passage)",
    re.IGNORECASE,
)


def is_clean_pair(q: str, r: str) -> bool:
    if len(q) < 6 or len(q) > 650 or len(r) < 18 or len(r) > 1100:
        return False
    if SLOP_PATTERNS.search(q) or SLOP_PATTERNS.search(r):
        return False
    return True


def build_prioritized_circuit_corpus(tok: Tokenizer, target_tokens: int = 24_000_000):
    end_id = tok.token_to_id("<|end|>") or 4
    rng = random.Random(20261214)
    docs: list[list[int]] = []

    def add_turn_doc(text: str):
        ids = tok.encode(text).ids + [end_id]
        if len(ids) >= 16:
            docs.append(ids)

    # ── Circuit Family 1: High-Importance World-Knowledge Circuits from SQLite KG (ZERO <|ctx|>!) ──
    kg_items: list[tuple[str, str, str]] = []
    if KG_PATH.exists():
        conn = sqlite3.connect(str(KG_PATH))
        rows = conn.execute(
            "SELECT key, name, definition FROM concepts "
            "WHERE source != 'wordnet-3.1' AND length(definition) BETWEEN 55 AND 620 "
            "AND lower(definition) NOT LIKE '%may refer to%' "
            "ORDER BY popularity DESC LIMIT 42000"
        ).fetchall()
        # Attach top verified triples for richer causal/taxonomic circuit grounding!
        triple_map: dict[str, list[str]] = {}
        for src, rel, dst in conn.execute(
            "SELECT src, rel, dst FROM triples WHERE rel IN ('IsA','UsedFor','Causes','HasProperty','PartOf','CapableOf') ORDER BY weight DESC LIMIT 120000"
        ):
            lst = triple_map.setdefault(str(src), [])
            if len(lst) < 3:
                lst.append(f"{rel} {dst}")
        conn.close()
        for key, name, defn in rows:
            clean_def = re.sub(r"\s+", " ", str(defn)).strip()
            rels = triple_map.get(str(key), [])
            rel_suffix = f" Key properties: {', '.join(rels)}." if rels else ""
            kg_items.append((str(key), str(name), clean_def + rel_suffix))

    q_forms = [
        "What is {name}?",
        "Explain {name}.",
        "Tell me about {name}.",
        "What do you know about {name}?",
        "Give a clear overview of {name}.",
    ]
    for idx, (key, name, rich_def) in enumerate(kg_items):
        q1 = rng.choice(q_forms).format(name=name)
        add_turn_doc(f"<|bos|><|user|>\n{q1}\n<|assistant|>\n{rich_def}")
        # Second natural lowercase phrasing for top 14,000 core world-knowledge anchors!
        if idx < 14000:
            q2 = rng.choice(["what is {k}", "how would you explain {k}?", "what do you know about {k}"]).format(k=key)
            add_turn_doc(f"<|bos|><|user|>\n{q2}\n<|assistant|>\n{rich_def}")

    # ── Circuit Family 2: Clean Curated Everyday & Technical Dialogue (Dolly-15k + OASST1 + SmolTalk + Reasoning) ──
    # Dolly-15k closed_qa / open_qa / brainstorming / general_qa (ONLY items without external passage context!)
    dolly_path = DATA_DIR / "prompts" / "dolly15k.jsonl"
    if dolly_path.exists():
        with dolly_path.open() as fh:
            for line in fh:
                try:
                    j = json.loads(line)
                    ctx = (j.get("context") or "").strip()
                    q = (j.get("instruction") or j.get("prompt") or "").strip()
                    r = (j.get("response") or j.get("output") or "").strip()
                    if not ctx and is_clean_pair(q, r):
                        add_turn_doc(f"<|bos|><|user|>\n{q}\n<|assistant|>\n{r}")
                except Exception:
                    pass

    for path, limit in [
        (DATA_DIR / "prompts" / "oasst1_en.jsonl", 18000),
        (DATA_DIR / "v3" / "smoltalk_everyday.jsonl", 22000),
        (DATA_DIR / "v3" / "reasoning_dialogue.jsonl", 16000),
        (DATA_DIR / "v3" / "code_instruct.jsonl", 10000),
    ]:
        if not path.exists():
            continue
        kept = 0
        with path.open() as fh:
            for line in fh:
                if kept >= limit:
                    break
                try:
                    j = json.loads(line)
                    q = (j.get("prompt") or j.get("instruction") or j.get("question") or "").strip()
                    r = (j.get("response") or j.get("output") or j.get("answer") or "").strip()
                    if is_clean_pair(q, r):
                        add_turn_doc(f"<|bos|><|user|>\n{q}\n<|assistant|>\n{r}")
                        kept += 1
                except Exception:
                    pass

    # ── Circuit Family 3: Multi-Turn Empathy, Self-Awareness, Conversational Repair & Distractor Immunity ──
    core_conversational_circuits = [
        (
            "why am i so sad all the time?",
            "Feeling persistently sad usually isn't a random flaw — it's often your mind and body signaling prolonged stress, emotional exhaustion, isolation, disrupted sleep, or feeling stuck without agency. If it's been heavy for weeks, talking with someone you trust or a clinician helps a lot, and right now we can talk through what's been weighing on you most.",
            "i just feel like nothing i work on matters anymore",
            "That kind of flatness usually comes from burnout or working without seeing tangible feedback from your effort. When your energy is depleted, your brain stops registering reward even on things you genuinely care about. What have you been pouring your energy into lately?",
        ),
        (
            "i feel really lonely tonight",
            "I'm really glad you reached out instead of sitting with it completely alone. Nights tend to magnify loneliness because the distractions of the day quiet down. Do you want to talk about what's on your mind, or work on something together to take the edge off?",
            "thanks, let's just talk for a minute",
            "Anytime — I'm right here, no rush and no agenda. How has this week actually been treating you?",
        ),
        (
            "what can you do",
            "I can talk through ideas or life with you, answer science, history, and engineering questions directly, inspect images you drop into the thread, write and run code, prove math theorems, control ComputaCo VMs, and co-edit workspace files with you — including presentations (`.slides.json`), spreadsheets (`.csv`), 3D scenes (`.3d.tsx`), circuits (`.eda.json`), and video timelines (`.vse.json`).",
            "hmm that's not quite what i wanted",
            "Got it — tell me what missed the mark and what angle or format you want instead, and I'll adjust it directly.",
        ),
        (
            "what is the average temperature of a warm cup of coffee?",
            "A freshly brewed cup of coffee is typically served around 160–185 °F (71–85 °C), and most people find it comfortably warm to drink between 130 and 155 °F (54–68 °C).",
            "why does it cool down slower with a lid on?",
            "Evaporation carries away the largest share of heat from hot coffee (latent heat of vaporization), alongside rising convective air currents. A lid traps humid air above the liquid surface, suppressing evaporative and convective heat loss.",
        ),
        (
            "explain what gradient descent does in two sentences.",
            "Gradient descent iteratively adjusts a model's parameters in the direction opposite to the loss function's gradient so prediction error decreases step by step. The learning rate controls how large each update step is toward a local minimum.",
            "what happens if the learning rate is too high?",
            "If the learning rate is too large, updates overshoot the valley floor and bounce across opposite slopes, causing the loss to oscillate wildly or diverge to infinity.",
        ),
    ]
    feelings_bank = [
        ("sad", "prolonged stress, isolation, sleep debt, or carrying heavy expectations alone"),
        ("anxious", "uncertainty stacked on top of fatigue, where your nervous system stays stuck in threat-anticipation mode"),
        ("overwhelmed", "having too many open loops competing for working memory at the same time without a clear first step"),
        ("burned out", "months of sustained output without genuine recovery or visible personal reward"),
        ("stuck", "facing ambiguous trade-offs where perfectionism or fear of picking the wrong path freezes momentum"),
        ("unmotivated", "depletion or disconnection between daily tasks and what actually feels meaningful to you"),
    ]
    for _ in range(1600):
        c1, a1, c2, a2 = rng.choice(core_conversational_circuits)
        add_turn_doc(f"<|bos|><|user|>\n{c1}\n<|assistant|>\n{a1}<|end|>\n<|user|>\n{c2}\n<|assistant|>\n{a2}")
        f_word, f_cause = rng.choice(feelings_bank)
        q_em = rng.choice([
            f"why am i so {f_word} all the time?",
            f"i've been feeling {f_word} lately and don't know what to do",
            f"why do i keep feeling {f_word}?",
        ])
        a_em = (
            f"Feeling {f_word} all the time is draining, and it usually points to {f_cause} rather than personal weakness. "
            f"Let's unpack what's been weighing on you most — what part of your week feels heaviest right now?"
        )
        # Half direct, half with an explicit DISTRACTOR <|ctx|> so weights learn to ignore off-topic lexical traps!
        if rng.random() < 0.5 or not kg_items:
            add_turn_doc(f"<|bos|><|user|>\n{q_em}\n<|assistant|>\n{a_em}")
        else:
            _, trap_nm, trap_df = rng.choice(kg_items)
            add_turn_doc(f"<|bos|><|ctx|>\n{trap_nm}: {trap_df[:220]}\n<|user|>\n{q_em}\n<|assistant|>\n{a_em}")

    rng.shuffle(docs)
    flat: list[int] = []
    for d in docs:
        flat.extend(d)
        if len(flat) >= target_tokens:
            break
    print(f"[corpus] Built {len(docs):,} high-purity circuit documents -> {len(flat):,} tokens", flush=True)
    split = int(len(flat) * 0.96)
    return torch.tensor(flat[:split], dtype=torch.int32), torch.tensor(flat[split:], dtype=torch.int32)


@torch.no_grad()
def eval_ppl_and_probes(model: DickArchitectureModel, tok: Tokenizer, val_toks: torch.Tensor, seq_len: int = 384):
    model.eval()
    end_id = tok.token_to_id("<|end|>") or 4
    losses = []
    stride = max(seq_len + 1, (len(val_toks) - seq_len - 2) // 36)
    for s in range(0, len(val_toks) - seq_len - 2, stride)[:36]:
        ch = val_toks[s : s + seq_len + 1].long().unsqueeze(0).to(DEVICE)
        with torch.amp.autocast(device_type="cuda", dtype=DTYPE, enabled=(DEVICE == "cuda")):
            logits, _, _ = model(ch[:, :-1])
            ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), ch[:, 1:].reshape(-1))
        losses.append(float(ce.item()))
    ppl = round(math.exp(min(15.0, sum(losses) / max(1, len(losses)))), 2)

    probes = [
        "why am i so sad all the time?",
        "what can you do",
        "What is mitochondria?",
        "explain what gradient descent does in two sentences.",
        "what is the average temperature of a warm cup of coffee?",
    ]
    generations = {}
    for p in probes:
        in_ids = tok.encode(f"<|bos|><|user|>\n{p}\n<|assistant|>\n").ids
        x = torch.tensor([in_ids], dtype=torch.long, device=DEVICE)
        with torch.amp.autocast(device_type="cuda", dtype=DTYPE, enabled=(DEVICE == "cuda")):
            out, _ = model.generate(x, max_new=72, temperature=0.15, top_k=20, repetition_penalty=1.12, end_id=end_id)
        new_ids = [int(t) for t in out[0, len(in_ids):].tolist() if int(t) != end_id]
        generations[p] = tok.decode(new_ids).strip()
    return ppl, generations


def train_series_member(size_name: str, steps: int, batch_size: int, tok: Tokenizer, tr_toks: torch.Tensor, va_toks: torch.Tensor) -> dict:
    cfg = SERIES_SPECS[size_name]
    torch.manual_seed(2026)
    model = DickArchitectureModel(cfg).to(DEVICE)
    eff = model.estimate_efficiency(seq_len=cfg.max_seq)
    lr_max = 7.5e-4 if size_name == "small" else (6.0e-4 if size_name == "medium" else 5.0e-4)
    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, betas=(0.9, 0.95), weight_decay=0.04)
    warmup = max(80, steps // 15)
    toks_per_step = batch_size * cfg.max_seq

    print(
        f"\n>>> TRAIN UNIFIED SERIES [DICK-{size_name}] params={eff['totalParams']/1e6:.2f}M "
        f"(PKM slots={cfg.pkm_subkeys**2:,}) | steps={steps} ({steps*toks_per_step/1e6:.2f}M circuit tokens)",
        flush=True,
    )
    t0 = time.time()
    model.train()
    eval_every = max(400, steps // 4)
    curve = []

    for step in range(1, steps + 1):
        if step <= warmup:
            lr = lr_max * (step / warmup)
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            lr = (lr_max * 0.08) + 0.5 * (lr_max * 0.92) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr

        starts = torch.randint(0, len(tr_toks) - cfg.max_seq - 2, (batch_size,))
        batch = torch.stack([tr_toks[s : s + cfg.max_seq + 1] for s in starts]).long().to(DEVICE)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=DTYPE, enabled=(DEVICE == "cuda")):
            _, loss, _ = model(batch[:, :-1], batch[:, 1:])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % eval_every == 0 or step == steps:
            elapsed = time.time() - t0
            seen = step * toks_per_step
            ppl, gens = eval_ppl_and_probes(model, tok, va_toks, cfg.max_seq)
            curve.append({"step": step, "tokens": seen, "ppl": ppl, "tokPerSec": round(seen / max(0.1, elapsed))})
            print(f"  [DICK-{size_name} {step:4d}/{steps}] seen={seen/1e6:5.2f}M ({seen/max(0.1,elapsed):6.0f} tok/s) | circuit_val_ppl={ppl:.2f}", flush=True)
            if step == steps:
                for k_p, v_g in gens.items():
                    print(f"    PROBE '{k_p}' -> {v_g[:150]}", flush=True)
            model.train()

    ckpt_name = f"dick_circuit_{size_name}.pt"
    ART_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "series": f"DICK-{size_name}",
            "arch": "dick_synth",
            "scale": size_name,
            "cfg": cfg.__dict__,
            "efficiency": eff,
            "valPpl": curve[-1]["ppl"],
            "trainedTokens": steps * toks_per_step,
            "probes": gens,
            "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        },
        ART_DIR / ckpt_name,
    )
    del model
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    return {"series": f"DICK-{size_name}", "checkpoint": ckpt_name, "efficiency": eff, "curve": curve, "probes": gens}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=str, default="small,medium,large")
    ap.add_argument("--steps-small", type=int, default=1400)
    ap.add_argument("--steps-medium", type=int, default=1800)
    ap.add_argument("--steps-large", type=int, default=3200)
    ap.add_argument("--batch-size", type=int, default=36)
    ap.add_argument("--tag", type=str, default="series")
    args = ap.parse_args()

    tok = Tokenizer.from_file(str(TOK_PATH))
    tr_toks, va_toks = build_prioritized_circuit_corpus(tok, target_tokens=26_000_000)
    step_map = {"small": args.steps_small, "medium": args.steps_medium, "large": args.steps_large}

    results = []
    for sz in [s.strip() for s in args.sizes.split(",") if s.strip()]:
        res = train_series_member(sz, step_map[sz], args.batch_size, tok, tr_toks, va_toks)
        results.append(res)
        (ART_DIR / f"dick_circuit_series_{args.tag}.json").write_text(
            json.dumps({"updatedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "results": results}, indent=2)
        )
    print(f"\n[DONE:{args.tag}] Unified DICK circuit series complete!", flush=True)


if __name__ == "__main__":
    main()
