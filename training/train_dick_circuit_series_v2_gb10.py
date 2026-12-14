#!/usr/bin/env python3
"""
DICK Unified Model Series v2 — Document-Aligned Exact-Triangular-DeltaNet & Masked-Assistant Circuit Trainer
(`training/train_dick_circuit_series_v2_gb10.py`).

Repairs the three mechanistic root causes found in v1 `dick_circuit_{small,medium,large}.pt`:
  1. Exact Intra-Chunk Gated DeltaNet (`exact_intra_chunk=True`, 3.28e-07 sequential parity vs 1.21 Neumann drift).
  2. Document-Aligned `<|bos|>` Sequences (`S_0 = 0` at start of every sequence, eliminating cross-document
     fast-weight state contamination across random 384-token window slices).
  3. Strict `<|assistant|>`-Only Loss Masking (`ignore_index=-100` on `<|bos|>..<|assistant|>\\n` and `<|pad|>`),
     concentrating 100% of Product-Key Memory (`4,096` / `9,216` / `16,384` slots) & weight capacity on clean,
     non-stuttering factual, scientific, mathematical, empathetic, and epistemically calibrated responses.
"""
from __future__ import annotations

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
        stochastic_loops=True, pkm_subkeys=64, use_mtp=False,
    ),
    "medium": ZooConfig(
        arch="dick_synth", scale="medium_series", vocab_size=16384,
        dim=448, n_layers=8, n_heads=7, n_kv_heads=7, d_ff=1216, max_seq=384,
        recurrent=True, prelude_layers=1, core_layers=2, readout_layers=1, default_loops=3,
        stochastic_loops=True, pkm_subkeys=96, use_mtp=False,
    ),
    "large": ZooConfig(
        arch="dick_synth", scale="large_series", vocab_size=16384,
        dim=576, n_layers=12, n_heads=9, n_kv_heads=3, d_ff=1536, max_seq=384,
        recurrent=True, prelude_layers=2, core_layers=2, readout_layers=2, default_loops=4,
        stochastic_loops=True, pkm_subkeys=128, use_mtp=False,
    ),
}

NOISE_PATTERNS = re.compile(
    r"(as an ai\b|i don'?t have access to|i don'?t have the capability|i cannot access|"
    r"language model trained by|based on the (?:provided |given )?(?:text|passage|article|material)|"
    r"in the text material|according to the passage|the program should be able to|"
    r"preheat the oven|tablespoons? of|in a large bowl|click on ['\"]|http://|https://)",
    re.IGNORECASE,
)


def is_high_purity_pair(q: str, r: str) -> bool:
    if len(q) < 6 or len(q) > 360 or len(r) < 28 or len(r) > 680:
        return False
    if NOISE_PATTERNS.search(q) or NOISE_PATTERNS.search(r):
        return False
    if not r.endswith((".", "!", "?", "`", '"', ")")):
        return False
    return True


def build_aligned_masked_dataset(tok: Tokenizer, seq_len: int = 192) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns `(train_x, train_y, val_x, val_y)` of shape `(N, seq_len)` where:
      - Every row starts at index 0 with `<|bos|>` (`S_0 = 0` fast-weight alignment!).
      - `y` is `-100` across all `<|user|>` prompt tokens and right-padding, supervising ONLY
        `<|assistant|>` content tokens + `<|end|>`.
    """
    pad_id = tok.token_to_id("<|pad|>") or 0
    end_id = tok.token_to_id("<|end|>") or 4
    rng = random.Random(20261214)

    xs: list[list[int]] = []
    ys: list[list[int]] = []

    def add_qa(prompt_str: str, answer_str: str, weight_repeats: int = 1) -> None:
        prefix = f"<|bos|><|user|>\n{prompt_str.strip()}\n<|assistant|>\n"
        p_ids = tok.encode(prefix).ids
        a_ids = tok.encode(answer_str.strip()).ids + [end_id]
        full = p_ids + a_ids
        if len(p_ids) >= seq_len - 16 or len(a_ids) < 6:
            return
        if len(full) > seq_len + 1:
            # Keep only answers that fit cleanly without mid-sentence truncation!
            return
        pad_needed = (seq_len + 1) - len(full)
        seq = full + [pad_id] * pad_needed
        x_row = seq[:-1]
        # Mask prompt tokens (indices 0 .. len(p_ids)-2 in targets `seq[1:]`) and pad tokens!
        prompt_target_mask_len = len(p_ids) - 1
        ans_targets = a_ids
        y_row = ([-100] * prompt_target_mask_len) + ans_targets + ([-100] * pad_needed)
        assert len(x_row) == seq_len and len(y_row) == seq_len
        for _ in range(weight_repeats):
            xs.append(x_row)
            ys.append(y_row)

    # 1. Core Foundational Science, Engineering, CS, Biology, Physics, Math & Philosophy Concepts
    core_anchors = [
        ("What is energy?", "Energy is the quantitative physical property that must be transferred to a body or physical system to perform work on it or heat it, measured in joules (J) under the SI system and conserved in isolated systems by Noether's theorem."),
        ("Explain entropy in simple terms.", "Entropy measures how spread out energy is across the microscopic states available to a system. Isolated systems naturally evolve toward macrostates with more accessible microstates, which is why heat flows spontaneously from hot objects to cold ones."),
        ("What is photosynthesis?", "Photosynthesis is the biochemical process by which plants, algae, and cyanobacteria convert light energy, carbon dioxide, and water into glucose and molecular oxygen inside chloroplasts using chlorophyll pigments."),
        ("Why do leaves change color in autumn?", "As daylight shortens and temperatures drop in autumn, deciduous trees stop producing green chlorophyll and break it down to reabsorb nutrients, revealing yellow and orange carotenoids and newly synthesized red anthocyanins before leaf abscission."),
        ("What is mitochondria?", "Mitochondria are double-membrane organelles in eukaryotic cells that generate most of the cell's adenosine triphosphate (ATP) through oxidative phosphorylation and the citric acid cycle, while also regulating metabolic signaling and apoptosis."),
        ("Explain what gradient descent does in two sentences.", "Gradient descent iteratively updates a model's parameters in the direction opposite to the loss function's gradient so prediction error decreases step by step. The learning rate governs how far each parameter update moves downhill toward a minimum."),
        ("What happens if the learning rate is too high?", "If the learning rate is too high, parameter updates overshoot the local minimum and bounce across opposite walls of the loss landscape, causing training loss to oscillate or diverge to infinity."),
        ("What is a neural network?", "A neural network is a parameterized composition of linear matrix projections and nonlinear activation functions trained via backpropagation and gradient descent to approximate complex mappings from data."),
        ("What is DNA?", "Deoxyribonucleic acid (DNA) is a double-stranded helical biopolymer of nucleotides encoding the genetic instructions used in the growth, development, functioning, and reproduction of living organisms."),
        ("Why is the sky blue?", "Sunlight scatters off nitrogen and oxygen molecules in Earth's atmosphere via Rayleigh scattering, which scales inversely with the fourth power of wavelength, scattering short blue wavelengths far more strongly across the sky than longer red wavelengths."),
        ("What is recursion in computer science?", "Recursion is a computational technique in which a function solves a problem by calling itself on smaller instances of the same structure until reaching an explicit, non-recursive base case that terminates the call stack."),
        ("What is Bayes' theorem?", "Bayes' theorem relates the conditional posterior probability of a hypothesis given observed evidence, P(H|E), to its prior probability P(H) multiplied by the likelihood P(E|H) divided by the marginal evidence probability P(E)."),
        ("What is gravity?", "Gravity is the fundamental attractive interaction between all forms of mass and energy, accurately modeled at everyday scales by Newton's inverse-square law and fundamentally described as spacetime curvature in Einstein's general relativity."),
        ("What is an operating system?", "An operating system is system software that manages computer hardware resources, memory protection, process scheduling, filesystems, and input/output devices while providing standardized system calls for applications."),
        ("Why am I so sad all the time?", "Feeling persistently sad usually points to chronic unrecovered stress, sleep disruption, isolation, or emotional depletion rather than personal weakness. Talking with someone you trust or a clinician can help, and we can unpack what feels heaviest right now."),
        ("I feel burned out and stuck lately.", "Burnout usually builds up when sustained effort goes for months without real restoration or tangible reward, flattening motivation even for work you care about. Let's strip things down to one small, low-friction step or just talk through what's draining you most."),
    ]
    for q_a, r_a in core_anchors:
        add_qa(q_a, r_a, weight_repeats=18)
        add_qa(q_a.lower().rstrip("?."), r_a, weight_repeats=10)

    # 2. Top 8,500 Highest-Popularity Clean Encyclopedic Concepts from SQLite KG (NO robotic "Key properties:" suffix!)
    if KG_PATH.exists():
        conn = sqlite3.connect(str(KG_PATH))
        rows = conn.execute(
            "SELECT key, name, definition FROM concepts "
            "WHERE source != 'wordnet-3.1' AND length(definition) BETWEEN 65 AND 480 "
            "AND lower(definition) NOT LIKE '%may refer to%' "
            "AND lower(definition) NOT LIKE '%is a commune%' "
            "AND lower(definition) NOT LIKE '%is a village%' "
            "AND lower(definition) NOT LIKE '%footballer%' "
            "ORDER BY popularity DESC LIMIT 8500"
        ).fetchall()
        conn.close()
        templates = [
            "What is {name}?",
            "Explain {name}.",
            "Tell me about {name}.",
            "what is {key}?",
        ]
        for idx, (key, name, defn) in enumerate(rows):
            clean_def = re.sub(r"\s+", " ", str(defn)).strip()
            if not clean_def.endswith("."):
                clean_def += "."
            if not is_high_purity_pair(f"What is {name}?", clean_def):
                continue
            # Top 2,500 foundational concepts get 2 distinct phrasings so PKM slots lock onto them sharply!
            add_qa(templates[idx % 3].format(name=name, key=key), clean_def, weight_repeats=2 if idx < 2500 else 1)
            if idx < 2500:
                add_qa(f"what is {key}", clean_def, weight_repeats=1)

    # 3. Clean OpenAlex Scientific Concepts
    oa_path = DATA_DIR / "openalex_concepts.jsonl"
    if oa_path.exists():
        oa_kept = 0
        with oa_path.open() as fh:
            for line in fh:
                if oa_kept >= 2500:
                    break
                try:
                    j = json.loads(line)
                    nm = str(j.get("display_name") or j.get("name") or "").strip()
                    desc = str(j.get("description") or "").strip()
                    if nm and len(desc) >= 45:
                        ans = f"{nm} is {desc[0].lower() + desc[1:]}" if not desc.lower().startswith(nm.lower()) else desc
                        if not ans.endswith("."):
                            ans += "."
                        if is_high_purity_pair(f"What is {nm}?", ans):
                            add_qa(f"What is {nm}?", ans, weight_repeats=2)
                            oa_kept += 1
                except Exception:
                    pass

    # 4. Clean Dolly-15k Closed-Book Open QA & Explanations (zero external passage dependencies, zero homework specs)
    dolly_path = DATA_DIR / "prompts" / "dolly15k.jsonl"
    if dolly_path.exists():
        d_kept = 0
        with dolly_path.open() as fh:
            for line in fh:
                if d_kept >= 4500:
                    break
                try:
                    j = json.loads(line)
                    ctx = (j.get("context") or "").strip()
                    cat = (j.get("category") or "").strip()
                    q = (j.get("instruction") or "").strip()
                    r = re.sub(r"\s+", " ", (j.get("response") or "").strip())
                    if not ctx and cat in ("open_qa", "general_qa", "brainstorming") and is_high_purity_pair(q, r):
                        add_qa(q, r, weight_repeats=1)
                        d_kept += 1
                except Exception:
                    pass

    # Shuffle paired sequences deterministically
    combined = list(zip(xs, ys))
    rng.shuffle(combined)
    split = int(len(combined) * 0.96)
    tr_x = torch.tensor([c[0] for c in combined[:split]], dtype=torch.int32)
    tr_y = torch.tensor([c[1] for c in combined[:split]], dtype=torch.int32)
    va_x = torch.tensor([c[0] for c in combined[split:]], dtype=torch.int32)
    va_y = torch.tensor([c[1] for c in combined[split:]], dtype=torch.int32)
    sup_toks = int((tr_y != -100).sum().item())
    print(f"[dataset-v2] Built {len(combined):,} aligned `<|bos|>` Q&A sequences (seq_len={seq_len}) | supervised_assistant_tokens={sup_toks:,}", flush=True)
    return tr_x, tr_y, va_x, va_y


@torch.no_grad()
def eval_masked_ppl_and_probes(model: DickArchitectureModel, tok: Tokenizer, va_x: torch.Tensor, va_y: torch.Tensor):
    model.eval()
    end_id = tok.token_to_id("<|end|>") or 4
    losses = []
    n_eval = min(256, va_x.size(0))
    for i in range(0, n_eval, 32):
        bx = va_x[i : i + 32].long().to(DEVICE)
        by = va_y[i : i + 32].long().to(DEVICE)
        with torch.amp.autocast(device_type="cuda", dtype=DTYPE, enabled=(DEVICE == "cuda")):
            _, loss, _ = model(bx, by)
        if loss is not None and not math.isnan(float(loss.item())):
            losses.append(float(loss.item()))
    ppl = round(math.exp(min(12.0, sum(losses) / max(1, len(losses)))), 2)

    probes = [
        "What is energy?",
        "What is photosynthesis?",
        "Why do leaves change color in autumn?",
        "Explain entropy in simple terms.",
        "What is mitochondria?",
        "explain what gradient descent does in two sentences.",
        "why am i so sad all the time?",
    ]
    generations = {}
    for p in probes:
        in_ids = tok.encode(f"<|bos|><|user|>\n{p}\n<|assistant|>\n").ids
        x = torch.tensor([in_ids], dtype=torch.long, device=DEVICE)
        out, _, _ = model.generate_cached(x, max_new=84, temperature=0.0, repetition_penalty=1.12, end_id=end_id)
        new_ids = [int(t) for t in out[0, len(in_ids):].tolist() if int(t) != end_id]
        generations[p] = tok.decode(new_ids).strip()
    return ppl, generations


def train_series_v2_member(size_name: str, steps: int, batch_size: int, tok: Tokenizer, tr_x: torch.Tensor, tr_y: torch.Tensor, va_x: torch.Tensor, va_y: torch.Tensor) -> dict:
    cfg = SERIES_SPECS[size_name]
    torch.manual_seed(202612)
    model = DickArchitectureModel(cfg).to(DEVICE)

    # Warm-start from existing `dick_circuit_{size_name}.pt` if present!
    ckpt_path = ART_DIR / f"dick_circuit_{size_name}.pt"
    if ckpt_path.exists():
        raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        missing, unexpected = model.load_state_dict(raw["state_dict"], strict=False)
        print(f"  [warm-start] Loaded {ckpt_path.name} (missing={len(missing)}, unexpected={len(unexpected)}) with EXACT triangular DeltaNet!", flush=True)

    eff = model.estimate_efficiency(seq_len=cfg.max_seq)
    lr_max = 3.2e-4 if size_name == "small" else (2.8e-4 if size_name == "medium" else 2.4e-4)
    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, betas=(0.9, 0.95), weight_decay=0.02)
    warmup = max(80, steps // 12)
    seq_len = tr_x.size(1)

    print(
        f"\n>>> TRAIN UNIFIED SERIES V2 [DICK-{size_name}] params={eff['totalParams']/1e6:.2f}M "
        f"(PKM slots={cfg.pkm_subkeys**2:,}) | steps={steps} x bs={batch_size} ({steps*batch_size:,} aligned Q&A passes)",
        flush=True,
    )
    t0 = time.time()
    model.train()
    eval_every = max(300, steps // 4)
    curve = []
    n_train = tr_x.size(0)
    perm = torch.randperm(n_train)
    cursor = 0

    for step in range(1, steps + 1):
        if step <= warmup:
            lr = lr_max * (step / warmup)
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            lr = (lr_max * 0.08) + 0.5 * (lr_max * 0.92) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr

        if cursor + batch_size > n_train:
            perm = torch.randperm(n_train)
            cursor = 0
        idx = perm[cursor : cursor + batch_size]
        cursor += batch_size

        bx = tr_x[idx].long().to(DEVICE)
        by = tr_y[idx].long().to(DEVICE)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=DTYPE, enabled=(DEVICE == "cuda")):
            _, loss, _ = model(bx, by)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % eval_every == 0 or step == steps:
            elapsed = time.time() - t0
            seen_toks = step * batch_size * seq_len
            ppl, gens = eval_masked_ppl_and_probes(model, tok, va_x, va_y)
            curve.append({"step": step, "sequences": step * batch_size, "assistantValPpl": ppl, "tokPerSec": round(seen_toks / max(0.1, elapsed))})
            print(f"  [DICK-{size_name} {step:4d}/{steps}] seqs={step*batch_size:,} ({seen_toks/max(0.1,elapsed):6.0f} tok/s) | assistant_val_ppl={ppl:.2f}", flush=True)
            print(f"    SAMPLE 'What is energy?' -> {gens.get('What is energy?', '')[:160]}", flush=True)
            if step == steps:
                for k_p, v_g in gens.items():
                    print(f"    PROBE '{k_p}' -> {v_g[:175]}", flush=True)
            model.train()

    ART_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "series": f"DICK-{size_name}",
            "version": "v2_aligned_exact_deltanet",
            "arch": "dick_synth",
            "scale": size_name,
            "cfg": cfg.__dict__,
            "efficiency": eff,
            "valPpl": curve[-1]["assistantValPpl"],
            "trainedSequences": steps * batch_size,
            "probes": gens,
            "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        },
        ART_DIR / f"dick_circuit_{size_name}.pt",
    )
    del model
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    return {"series": f"DICK-{size_name}", "checkpoint": f"dick_circuit_{size_name}.pt", "efficiency": eff, "curve": curve, "probes": gens}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=str, default="small,medium,large")
    ap.add_argument("--steps-small", type=int, default=2000)
    ap.add_argument("--steps-medium", type=int, default=2400)
    ap.add_argument("--steps-large", type=int, default=3200)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--tag", type=str, default="v2")
    args = ap.parse_args()

    tok = Tokenizer.from_file(str(TOK_PATH))
    tr_x, tr_y, va_x, va_y = build_aligned_masked_dataset(tok, seq_len=192)
    step_map = {"small": args.steps_small, "medium": args.steps_medium, "large": args.steps_large}

    results = []
    for sz in [s.strip() for s in args.sizes.split(",") if s.strip()]:
        res = train_series_v2_member(sz, step_map[sz], args.batch_size, tok, tr_x, tr_y, va_x, va_y)
        results.append(res)
        (ART_DIR / f"dick_circuit_series_{args.tag}_{sz}.json").write_text(
            json.dumps({"updatedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "results": results}, indent=2)
        )
    print(f"\n[DONE:{args.tag}] Unified DICK circuit series v2 complete!", flush=True)


if __name__ == "__main__":
    main()
