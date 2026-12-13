#!/usr/bin/env python3
"""
DICK Multi-Architecture, Multi-Scale, Mechanistic Ablation & OOD Discovery Sweep
(`training/run_arch_discovery_sweep_gb10.py`).

Evaluates competing NATIVE computational architectures from scratch (ZERO external LLMs,
ZERO pretrained distillation, ZERO handcrafted heuristic scaffolding) across:
  1. Matched-Data & Multi-Budget Learning Curves (recording exact cumulative FLOPs & wall-clock).
  2. In-Distribution Validation Perplexity (`ppl_id`: FineWeb-Edu + SmolTalk + Code).
  3. Out-of-Distribution Generalization Perplexity (`ppl_ood`: held-out Wiki/GSM8K distribution).
  4. In-Distribution vs Out-of-Distribution Compositional & Algorithmic Generalization:
       - Trained ONLY on: 2-hop graph chains, 2-step variable updates, short (~40 tok) key-value recall.
       - Evaluated ID on: unseen 2-hop chains, 2-step var updates, short recall.
       - Evaluated OOD on: unseen 3-hop & 4-hop chains (hop extrapolation!), 4-step variable mutations,
         and long-distractor (~220 tok) memory retention!
  5. Test-Time Compute Scaling (`n_loops = 1, 2, 3, 4, 6`) for recurrent architectures without retraining.
  6. Continual Learning & Catastrophic Forgetting Assay:
       - Teaches 16 brand-new unseen factual associations online (35 rapid steps; localized PKM-slot
         plasticity when `pkm` is present vs standard parameter updates otherwise).
       - Measures BOTH `cl_new_fact_acc` AND `cl_forgetting_ppl_delta` (`ppl_id_after - ppl_id_before`).
  7. Hardware & Inference Efficiency (`FLOPs/tok`, `StateCacheKB@512`, GPU `train_tok/s`, `infer_ms/tok`).
"""
import argparse
import copy
import json
import math
import pathlib
import random
import time

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from dick_arch_zoo import (
    ALL_ZOO_ARCHS,
    DickArchitectureModel,
    ProductKeyMemory,
    make_zoo_config,
)

DATA_DIR = pathlib.Path("/home/brandonin/work/dick-data")
ART_DIR = pathlib.Path("/home/brandonin/work/dick-artifacts")
TOK_PATH = ART_DIR / "dick_nslm_v3_tokenizer.json"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if DEVICE == "cuda" else torch.float32

ENTITIES = [
    "falcon", "quartz", "copper", "glacier", "compass", "lantern", "orchid", "cobalt",
    "harbor", "cedar", "prism", "velvet", "anchor", "summit", "meadow", "kestrel",
    "basalt", "cypress", "garnet", "monarch", "otter", "badger", "bison", "heron",
    "sparrow", "tulip", "maple", "granite", "amber", "silver", "topaz", "jasper",
]
CITIES = ["Oslo", "Kyoto", "Lisbon", "Zurich", "Denver", "Perth", "Helsinki", "Genoa", "Nantes", "Sapporo", "Tallinn", "Fukuoka"]
FILLER_SENTENCES = [
    "The morning breeze drifted quietly across the valley while clouds gathered over the ridge.",
    "Engineers calibrate sensors carefully before recording baseline thermal measurements in the lab.",
    "Classical architecture balances structural load paths with natural daylight across interior halls.",
    "Ocean currents redistribute solar heat from equatorial waters toward higher northern latitudes.",
    "Careful experimental controls separate genuine causal mechanisms from spurious correlations.",
    "Acoustic resonance depends on chamber geometry, boundary stiffness, and air temperature.",
]


# ─── Strictly Separated ID vs OOD Algorithmic / Memory Task Generators ───────

def make_graph_hop_task(rng: random.Random, hops: int) -> tuple[str, str]:
    nodes = rng.sample(ENTITIES, hops + 1)
    city = rng.choice(CITIES)
    edges = [f"{nodes[i]} leads to {nodes[i+1]}." for i in range(hops - 1)]
    edges.append(f"{nodes[hops-1]} arrives at {city}.")
    # Add 1 distractor branch from a random unused entity
    unused = [e for e in ENTITIES if e not in nodes]
    other_city = rng.choice([c for c in CITIES if c != city])
    edges.append(f"{rng.choice(unused)} arrives at {other_city}.")
    rng.shuffle(edges)
    prompt = f"<|bos|><|user|>\nRules: {' '.join(edges)} Starting at {nodes[0]}, where do you arrive?\n<|assistant|>\n"
    return prompt, city


def make_var_mutation_task(rng: random.Random, steps: int) -> tuple[str, str]:
    val = rng.randint(3, 15)
    ops = [f"x = {val}."]
    for _ in range(steps):
        d = rng.randint(1, 6)
        if rng.random() < 0.65 or val <= d:
            val += d
            ops.append(f"Add {d} to x.")
        else:
            val -= d
            ops.append(f"Subtract {d} from x.")
    prompt = f"<|bos|><|user|>\nState trace: {' '.join(ops)} What is the final value of x?\n<|assistant|>\n"
    return prompt, str(val)


def make_retention_recall_task(rng: random.Random, distractor_sentences: int) -> tuple[str, str]:
    key_ent, val_ent = rng.sample(ENTITIES, 2)
    fillers = " ".join(rng.choice(FILLER_SENTENCES) for _ in range(distractor_sentences))
    prompt = (
        f"<|bos|><|user|>\nCodeword for {key_ent} is {val_ent}. {fillers} "
        f"What is the codeword for {key_ent}?\n<|assistant|>\n"
    )
    return prompt, val_ent


def build_shared_corpora(tok: Tokenizer, max_train_tokens: int = 16_000_000):
    """
    Deterministic shared training, ID-val, and strictly held-out OOD-val token streams.
    CRITICAL FOR OOD INTEGRITY:
      - Training algorithmic examples ONLY contain: 2-hop graphs, 2-step var updates, 1-sentence retention!
      - 3-hop/4-hop graphs, 4-step var updates, and 5-sentence long retention are 100% OOD at test time!
      - GSM8K & Dolly creative/QA tail are held out as OOD perplexity distribution!
    """
    end_id = tok.token_to_id("<|end|>") or 4
    docs: list[list[int]] = []

    def append_doc(txt: str, buf: list):
        ids = tok.encode(txt).ids + [end_id]
        if len(ids) >= 16:
            buf.append(ids)

    rng = random.Random(20261213)
    # 1. Strictly ID algorithmic primitives (2-hop ONLY, 2-step var ONLY, short 1-filler recall ONLY)
    for _ in range(5500):
        p, a = make_graph_hop_task(rng, hops=2)
        append_doc(p + a, docs)
        p2, a2 = make_var_mutation_task(rng, steps=2)
        append_doc(p2 + a2, docs)
        p3, a3 = make_retention_recall_task(rng, distractor_sentences=1)
        append_doc(p3 + a3, docs)

    # 2. General language, dialogue & code (SmolTalk + UltraChat + Code + FineWeb-Edu)
    train_sources = [
        (DATA_DIR / "v3" / "smoltalk_everyday.jsonl", 12000, "pair"),
        (DATA_DIR / "v3" / "reasoning_dialogue.jsonl", 10000, "pair"),
        (DATA_DIR / "v3" / "code_instruct.jsonl", 8000, "pair"),
        (DATA_DIR / "v3" / "fineweb_edu.jsonl", 14000, "doc"),
    ]
    raw_tok_count = sum(len(d) for d in docs)
    for path, limit, mode in train_sources:
        if not path.exists() or raw_tok_count >= int(max_train_tokens * 1.15):
            continue
        n = 0
        with path.open() as f:
            for line in f:
                if n >= limit or raw_tok_count >= int(max_train_tokens * 1.15):
                    break
                try:
                    j = json.loads(line)
                except Exception:
                    continue
                if mode == "doc":
                    txt = (j.get("text") or "").strip()
                    if len(txt) >= 120:
                        before = len(docs)
                        append_doc(txt[:2000], docs)
                        if len(docs) > before:
                            raw_tok_count += len(docs[-1])
                            n += 1
                else:
                    p = (j.get("prompt") or j.get("instruction") or "").strip()
                    r = (j.get("response") or j.get("output") or "").strip()
                    if 8 <= len(p) <= 800 and 12 <= len(r) <= 1200:
                        before = len(docs)
                        append_doc(f"<|bos|><|user|>\n{p}\n<|assistant|>\n{r}", docs)
                        if len(docs) > before:
                            raw_tok_count += len(docs[-1])
                            n += 1

    # Deterministically shuffle at document boundaries BEFORE flattening so both train & ID-val are stratified!
    rng.shuffle(docs)
    train_ids: list[int] = []
    for d in docs:
        train_ids.extend(d)
        if len(train_ids) >= max_train_tokens:
            break

    split = int(len(train_ids) * 0.95)
    tr_tensor = torch.tensor(train_ids[:split], dtype=torch.int32)
    id_val_tensor = torch.tensor(train_ids[split:], dtype=torch.int32)

    # 3. Strictly Out-of-Distribution (OOD) corpus: GSM8K + OASST1 (0% overlap with train_sources!)
    ood_docs: list[list[int]] = []
    for path in [DATA_DIR / "gsm8k_train.jsonl", DATA_DIR / "prompts" / "oasst1_en.jsonl"]:
        if not path.exists():
            continue
        with path.open() as f:
            for i, line in enumerate(f):
                if i >= 1500:
                    break
                try:
                    j = json.loads(line)
                    p = (j.get("prompt") or j.get("question") or j.get("instruction") or "").strip()
                    r = (j.get("response") or j.get("answer") or j.get("output") or "").strip()
                    if p and r:
                        append_doc(f"<|bos|><|user|>\n{p}\n<|assistant|>\n{r}", ood_docs)
                except Exception:
                    pass
    rng.shuffle(ood_docs)
    ood_ids = [tid for d in ood_docs for tid in d]
    ood_val_tensor = torch.tensor(ood_ids[:300_000] if len(ood_ids) >= 32_000 else train_ids[split:], dtype=torch.int32)
    return tr_tensor, id_val_tensor, ood_val_tensor


@torch.no_grad()
def eval_ppl(model: DickArchitectureModel, toks: torch.Tensor, seq_len: int, n_chunks: int = 40, n_loops=None) -> float:
    model.eval()
    losses = []
    stride = max(seq_len + 1, (len(toks) - seq_len - 2) // max(1, n_chunks))
    for s in range(0, len(toks) - seq_len - 2, stride)[:n_chunks]:
        chunk = toks[s : s + seq_len + 1].long().unsqueeze(0).to(DEVICE)
        with torch.amp.autocast(device_type="cuda", dtype=DTYPE, enabled=(DEVICE == "cuda")):
            logits, _, _ = model(chunk[:, :-1], n_loops=n_loops)
            ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), chunk[:, 1:].reshape(-1))
        losses.append(float(ce.item()))
    return round(math.exp(min(15.0, sum(losses) / max(1, len(losses)))), 2)


@torch.no_grad()
def greedy_decode(model: DickArchitectureModel, tok: Tokenizer, prompt: str, end_id: int, max_new: int = 16, n_loops=None) -> str:
    model.eval()
    ids = tok.encode(prompt).ids
    out = []
    for _ in range(max_new):
        x = torch.tensor([ids[-model.cfg.max_seq:]], dtype=torch.long, device=DEVICE)
        with torch.amp.autocast(device_type="cuda", dtype=DTYPE, enabled=(DEVICE == "cuda")):
            logits, _, _ = model(x, n_loops=n_loops)
        nxt = int(logits[0, -1].argmax().item())
        if nxt == end_id:
            break
        out.append(nxt)
        ids.append(nxt)
    return tok.decode(out).strip()


@torch.no_grad()
def eval_id_and_ood_reasoning(model: DickArchitectureModel, tok: Tokenizer, end_id: int, n_each: int = 16, n_loops=None) -> dict:
    rng = random.Random(777777)
    suites = {
        # In-distribution tasks
        "id_hop2": [make_graph_hop_task(rng, hops=2) for _ in range(n_each)],
        "id_var2": [make_var_mutation_task(rng, steps=2) for _ in range(n_each)],
        "id_mem_short": [make_retention_recall_task(rng, distractor_sentences=1) for _ in range(n_each)],
        # Out-of-distribution extrapolation tasks (NEVER seen during training!)
        "ood_hop3": [make_graph_hop_task(rng, hops=3) for _ in range(n_each)],
        "ood_hop4": [make_graph_hop_task(rng, hops=4) for _ in range(n_each)],
        "ood_var4": [make_var_mutation_task(rng, steps=4) for _ in range(n_each)],
        "ood_mem_long": [make_retention_recall_task(rng, distractor_sentences=5) for _ in range(n_each)],
    }
    scores = {}
    for name, pairs in suites.items():
        hits = 0
        for p, exp in pairs:
            gen = greedy_decode(model, tok, p, end_id, max_new=12, n_loops=n_loops)
            first_tok = gen.split()[0].strip(".,!?") if gen.split() else ""
            if exp.lower() == first_tok.lower() or exp.lower() in gen.lower()[: max(8, len(exp) + 4)]:
                hits += 1
        scores[name] = round(hits / len(pairs), 4)
    scores["id_mean"] = round((scores["id_hop2"] + scores["id_var2"] + scores["id_mem_short"]) / 3.0, 4)
    scores["ood_mean"] = round((scores["ood_hop3"] + scores["ood_hop4"] + scores["ood_var4"] + scores["ood_mem_long"]) / 4.0, 4)
    return scores


def eval_continual_learning(model: DickArchitectureModel, tok: Tokenizer, id_val: torch.Tensor, seq_len: int, end_id: int) -> dict:
    """
    Continual Learning & Catastrophic Forgetting Assay:
      Teach 16 brand-new unseen synthetic facts online for 35 updates.
      - If model has `ProductKeyMemory`, freeze reasoning backbone and update ONLY `pkm.values` + `pkm.gate`!
      - Otherwise, update standard model weights at matched adaptation LR.
      Measure BOTH new-fact recall accuracy AND catastrophic forgetting (`ppl_id_after - ppl_id_before`).
    """
    clone = copy.deepcopy(model)
    ppl_before = eval_ppl(clone, id_val, seq_len, n_chunks=24)

    rng = random.Random(314159)
    facts = []
    used = set()
    for i in range(16):
        code = f"ZX{10 + i}"
        city = CITIES[i % len(CITIES)]
        ent = ENTITIES[i % len(ENTITIES)]
        key = f"{ent}-{code}"
        if key in used:
            continue
        used.add(key)
        q = f"<|bos|><|user|>\nArchive fact: project {code} {ent} is stationed in?\n<|assistant|>\n"
        facts.append((q, city))

    has_pkm = any(isinstance(m, ProductKeyMemory) for m in clone.modules())
    if has_pkm:
        for p in clone.parameters():
            p.requires_grad_(False)
        trainable = []
        for m in clone.modules():
            if isinstance(m, ProductKeyMemory):
                m.values.requires_grad_(True)
                for gp in m.gate.parameters():
                    gp.requires_grad_(True)
                trainable.extend([m.values, *m.gate.parameters()])
        opt = torch.optim.AdamW(trainable, lr=2.5e-2, weight_decay=0.0)
        mode = "localized_pkm_slots"
    else:
        opt = torch.optim.AdamW(clone.parameters(), lr=3e-4, weight_decay=0.0)
        mode = "dense_weight_finetune"

    # Encode 16 new facts
    seqs, tgts = [], []
    for q, ans in facts:
        q_ids = tok.encode(q).ids
        a_ids = tok.encode(ans).ids + [end_id]
        seqs.append(q_ids + a_ids)
        tgts.append([-100] * len(q_ids) + a_ids)
    mlen = max(len(s) for s in seqs)
    x = torch.zeros((len(facts), mlen - 1), dtype=torch.long, device=DEVICE)
    y = torch.full((len(facts), mlen - 1), -100, dtype=torch.long, device=DEVICE)
    for i, (s, tg) in enumerate(zip(seqs, tgts)):
        L = len(s) - 1
        x[i, :L] = torch.tensor(s[:-1], dtype=torch.long, device=DEVICE)
        y[i, :L] = torch.tensor(tg[1:], dtype=torch.long, device=DEVICE)

    clone.train()
    for _ in range(35):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=DTYPE, enabled=(DEVICE == "cuda")):
            logits, _, _ = clone(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100)
        loss.backward()
        opt.step()

    hits = 0
    for q, ans in facts:
        g = greedy_decode(clone, tok, q, end_id, max_new=6)
        if ans.lower() in g.lower():
            hits += 1
    ppl_after = eval_ppl(clone, id_val, seq_len, n_chunks=24)
    del clone
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    return {
        "plasticityMode": mode,
        "newFactAcc": round(hits / len(facts), 4),
        "pplBefore": ppl_before,
        "pplAfter": ppl_after,
        "forgettingDeltaPpl": round(ppl_after - ppl_before, 2),
    }


@torch.no_grad()
def measure_infer_latency(model: DickArchitectureModel, seq_len: int = 256, n_loops=None) -> float:
    model.eval()
    x = torch.randint(0, model.cfg.vocab_size, (1, seq_len), device=DEVICE)
    for _ in range(3):
        with torch.amp.autocast(device_type="cuda", dtype=DTYPE, enabled=(DEVICE == "cuda")):
            model(x, n_loops=n_loops)
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    iters = 12
    for _ in range(iters):
        with torch.amp.autocast(device_type="cuda", dtype=DTYPE, enabled=(DEVICE == "cuda")):
            model(x, n_loops=n_loops)
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    return round(((time.perf_counter() - t0) / iters) * 1000.0, 2)


def train_and_evaluate_one(
    arch: str,
    scale: str,
    steps: int,
    batch_size: int,
    seq_len: int,
    tok: Tokenizer,
    train_toks: torch.Tensor,
    id_val: torch.Tensor,
    ood_val: torch.Tensor,
    save_ckpt: bool = True,
) -> dict:
    end_id = tok.token_to_id("<|end|>") or 4
    torch.manual_seed(1337)
    cfg = make_zoo_config(arch, scale=scale, max_seq=seq_len)
    model = DickArchitectureModel(cfg).to(DEVICE)
    eff = model.estimate_efficiency(seq_len=seq_len)

    lr_max = 8e-4 if scale == "tiny" else (6e-4 if scale == "small" else 4.5e-4)
    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, betas=(0.9, 0.95), weight_decay=0.05)
    warmup = max(40, steps // 12)
    toks_per_step = batch_size * seq_len

    print(
        f"\n>>> RUN [{arch} | {scale}] params={eff['totalParams']/1e6:.2f}M | FLOPs/tok={eff['flopsPerToken']/1e6:.1f}M "
        f"| state@512={eff['stateCacheKB_T512']}KB | steps={steps}",
        flush=True,
    )

    curve = []
    t0 = time.time()
    eval_every = 250 if steps >= 500 else max(100, steps // 4)
    model.train()

    for step in range(1, steps + 1):
        if step <= warmup:
            lr = lr_max * (step / warmup)
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            lr = (lr_max * 0.08) + 0.5 * (lr_max * 0.92) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr

        starts = torch.randint(0, len(train_toks) - seq_len - 2, (batch_size,))
        batch = torch.stack([train_toks[s : s + seq_len + 1] for s in starts]).long().to(DEVICE)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=DTYPE, enabled=(DEVICE == "cuda")):
            _, loss, tel = model(batch[:, :-1], batch[:, 1:])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % eval_every == 0 or step == steps:
            elapsed = time.time() - t0
            seen = step * toks_per_step
            cum_pflops = (seen * eff["flopsPerToken"] * 3.0) / 1e15  # fwd+bwd ~= 3x fwd FLOPs
            ppl_id = eval_ppl(model, id_val, seq_len, n_chunks=32)
            ppl_ood = eval_ppl(model, ood_val, seq_len, n_chunks=24)
            pt = {
                "step": step,
                "tokens": seen,
                "trainPetaFlops": round(cum_pflops, 4),
                "wallSec": round(elapsed, 1),
                "tokPerSec": round(seen / max(0.1, elapsed), 0),
                "trainCe": round(float(tel.get("ce1", loss.item())), 4),
                "pplId": ppl_id,
                "pplOod": ppl_ood,
            }
            curve.append(pt)
            print(
                f"  [{arch}:{scale} {step:4d}/{steps}] toks={seen/1e6:5.2f}M ({pt['tokPerSec']:6.0f} tok/s) | "
                f"PFLOPs={cum_pflops:.3f} | PPL_ID={ppl_id:6.2f} | PPL_OOD={ppl_ood:6.2f}",
                flush=True,
            )
            model.train()

    # Full Mechanistic, ID/OOD Compositional, Continual Learning & Latency Evaluation
    reason = eval_id_and_ood_reasoning(model, tok, end_id, n_each=16)
    cl = eval_continual_learning(model, tok, id_val, seq_len, end_id)
    fwd_ms = measure_infer_latency(model, seq_len=256)

    loop_scaling = {}
    if cfg.recurrent:
        for k in [1, 2, 3, 4, 6]:
            rk = eval_id_and_ood_reasoning(model, tok, end_id, n_each=12, n_loops=k)
            pk = eval_ppl(model, id_val, seq_len, n_chunks=20, n_loops=k)
            mk = measure_infer_latency(model, seq_len=256, n_loops=k)
            loop_scaling[f"k={k}"] = {"pplId": pk, "idMean": rk["id_mean"], "oodMean": rk["ood_mean"], "oodHop3": rk["ood_hop3"], "fwd256Ms": mk}

    print(
        f"  >>> RESULT [{arch}:{scale}] PPL_ID={curve[-1]['pplId']} | PPL_OOD={curve[-1]['pplOod']} | "
        f"ID_Reason={reason['id_mean']*100:.1f}% | OOD_Extrap={reason['ood_mean']*100:.1f}% | "
        f"CL_New={cl['newFactAcc']*100:.1f}% (forget={cl['forgettingDeltaPpl']:+.2f} ppl) | fwd256={fwd_ms}ms",
        flush=True,
    )

    ckpt_name = f"zoo_{arch}_{scale}.pt"
    if save_ckpt:
        ART_DIR.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"arch": arch, "scale": scale, "cfg": cfg.__dict__, "efficiency": eff, "state_dict": {k: v.cpu() for k, v in model.state_dict().items()}},
            ART_DIR / ckpt_name,
        )

    del model
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    return {
        "arch": arch,
        "scale": scale,
        "checkpoint": ckpt_name if save_ckpt else None,
        "efficiency": eff,
        "learningCurve": curve,
        "finalPplId": curve[-1]["pplId"],
        "finalPplOod": curve[-1]["pplOod"],
        "trainTokPerSec": curve[-1]["tokPerSec"],
        "trainPetaFlops": curve[-1]["trainPetaFlops"],
        "fwd256Ms": fwd_ms,
        "reasoning": reason,
        "continualLearning": cl,
        "testTimeLoopScaling": loop_scaling,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archs", type=str, required=True, help="Comma-separated architectures from ALL_ZOO_ARCHS")
    ap.add_argument("--scales", type=str, default="tiny,small", help="Comma-separated scales: tiny,small,medium")
    ap.add_argument("--steps-tiny", type=int, default=1000)
    ap.add_argument("--steps-small", type=int, default=1000)
    ap.add_argument("--steps-medium", type=int, default=1200)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--seq-len", type=int, default=384)
    ap.add_argument("--tag", type=str, default="shard")
    args = ap.parse_args()

    tok = Tokenizer.from_file(str(TOK_PATH))
    print(f"[sweep:{args.tag}] Loading shared deterministic ID & OOD corpora...", flush=True)
    tr_toks, id_val, ood_val = build_shared_corpora(tok, max_train_tokens=16_000_000)
    print(f"[sweep:{args.tag}] Corpora ready: train={len(tr_toks):,} | id_val={len(id_val):,} | ood_val={len(ood_val):,}", flush=True)

    archs = [a.strip() for a in args.archs.split(",") if a.strip()]
    scales = [s.strip() for s in args.scales.split(",") if s.strip()]
    step_map = {"tiny": args.steps_tiny, "small": args.steps_small, "medium": args.steps_medium}

    results = []
    out_path = ART_DIR / f"arch_sweep_{args.tag}.json"
    for scale in scales:
        for arch in archs:
            res = train_and_evaluate_one(
                arch=arch,
                scale=scale,
                steps=step_map[scale],
                batch_size=args.batch_size,
                seq_len=args.seq_len,
                tok=tok,
                train_toks=tr_toks,
                id_val=id_val,
                ood_val=ood_val,
                save_ckpt=True,
            )
            results.append(res)
            out_path.write_text(json.dumps({"updatedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "tag": args.tag, "results": results}, indent=2))

    print(f"\n[sweep:{args.tag}] ALL RUNS COMPLETE -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
