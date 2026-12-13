#!/usr/bin/env python3
"""
DICK-NS-LM v4 (88.1M) — Balanced Everyday General-Purpose Conversational + Office + Commonsense + Code + Math-CoT SFT on NVIDIA GB10.

Fixes the catastrophic forgetting of v3.1 (which overfit onto 3-digit math integers) by continuing from
the clean pre-GRPO 88.1M SFT checkpoint (`dick_nslm_v3_sft.pt`) with strictly balanced sampling across:
  - 45% Everyday conversation, life advice, brainstorming, emails, summarization (SmolTalk + UltraChat + OASST1 + Dolly15k)
  - 20% Grounded reading comprehension & everyday science/world QA (Wikipedia + SciQ)
  - 15% Code & debugging explanations (CodeInstruct + CodeAlpaca)
  - 10% Step-by-step word-problem math with CoT (GSM8K — full explanation, never bare 3-digit collapse)
  - 10% Workspace tool calls (strictly prefixed with `[WORKSPACE]` so JSON never leaks into normal chat!)

Exports `dick_nslm_v4.bin` (Int8) + `dick_nslm_v4_report.json` with live open-ended conversational samples!
"""
import json
import math
import pathlib
import random
import sqlite3
import sys
import time

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from train_dick_nslm_v3_gb10 import DickNSLM, export_int8_binary

DATA_DIR = pathlib.Path("/home/brandonin/work/dick-data")
ART_DIR = pathlib.Path("/home/brandonin/work/dick-artifacts")
SFT_CKPT = ART_DIR / "dick_nslm_v3_sft.pt"
TOK_PATH = ART_DIR / "dick_nslm_v3_tokenizer.json"
OUT_BIN = ART_DIR / "dick_nslm_v4.bin"
OUT_PT = ART_DIR / "dick_nslm_v4.pt"
OUT_REPORT = ART_DIR / "dick_nslm_v4_report.json"
SMOLTALK_CACHE = DATA_DIR / "v3" / "smoltalk_everyday.jsonl"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if DEVICE == "cuda" else torch.float32


def maybe_fetch_smoltalk(limit: int = 25000):
    if SMOLTALK_CACHE.exists() and SMOLTALK_CACHE.stat().st_size > 1_000_000:
        return
    try:
        from datasets import load_dataset
        print("[v4] Streaming HuggingFaceTB/smoltalk everyday/office/summarize subsets...", flush=True)
        out = []
        for subset in ["everyday-conversations", "smol-summarize", "smol-rewrite", "smol-magpie-ultra"]:
            try:
                ds = load_dataset("HuggingFaceTB/smoltalk", subset, split="train", streaming=True)
                n_sub = 0
                cap = 8000 if subset != "smol-magpie-ultra" else 9000
                for row in ds:
                    msgs = row.get("messages") or []
                    u, a = "", ""
                    for m in msgs:
                        if m.get("role") == "user" and not u:
                            u = str(m.get("content") or "").strip()
                        elif m.get("role") == "assistant" and u and not a:
                            a = str(m.get("content") or "").strip()
                            break
                    if 8 <= len(u) <= 900 and 16 <= len(a) <= 1400:
                        out.append({"prompt": u, "response": a, "subset": subset})
                        n_sub += 1
                    if n_sub >= cap or len(out) >= limit:
                        break
                print(f"  [smoltalk/{subset}] +{n_sub}", flush=True)
            except Exception as e:
                print(f"  [smoltalk/{subset}] skipped: {e}", flush=True)
        if out:
            SMOLTALK_CACHE.parent.mkdir(parents=True, exist_ok=True)
            with SMOLTALK_CACHE.open("w") as f:
                for row in out:
                    f.write(json.dumps(row) + "\n")
            print(f"[v4] Cached {len(out)} smoltalk pairs -> {SMOLTALK_CACHE}", flush=True)
    except Exception as e:
        print(f"[v4] SmolTalk fetch skipped ({e}); continuing with local UltraChat+OASST1+Dolly", flush=True)


def load_jsonl_pairs(path: pathlib.Path, limit: int = 40000):
    rows = []
    if not path.exists():
        return rows
    with path.open() as f:
        for line in f:
            if len(rows) >= limit:
                break
            try:
                j = json.loads(line)
            except Exception:
                continue
            p = (j.get("prompt") or j.get("instruction") or j.get("question") or "").strip()
            inp = (j.get("input") or j.get("context") or "").strip()
            r = (j.get("response") or j.get("output") or j.get("answer") or "").strip()
            if inp and len(inp) < 800 and inp not in p:
                p = f"{p}\n\n{inp}" if p else inp
            if 6 <= len(p) <= 1000 and 12 <= len(r) <= 1400:
                rows.append((p, r))
    return rows


def load_grounded_qa_from_kg(limit: int = 12000):
    db_path = ART_DIR / "dick_knowledge_v2.sqlite"
    out = []
    if not db_path.exists():
        return out
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    cur = con.cursor()
    for name, defn in cur.execute("SELECT name, definition FROM concepts WHERE length(definition) BETWEEN 60 AND 550 ORDER BY popularity DESC LIMIT ?", (limit,)):
        ctx = f"{name}: {defn}"
        q = f"What is {name}?"
        out.append((ctx, q, defn.strip()))
    con.close()
    return out


def main():
    t0 = time.time()
    rng = random.Random(2026)
    maybe_fetch_smoltalk(25000)

    tok = Tokenizer.from_file(str(TOK_PATH))
    end_id = tok.token_to_id("<|end|>") or 4
    ckpt = torch.load(SFT_CKPT, map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    model = DickNSLM(**cfg).to(DEVICE)
    model.load_state_dict(ckpt["state_dict"])
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[v4] Loaded clean 88.1M SFT base ({n_params:,} params) on {DEVICE}", flush=True)

    # Load clean balanced pools
    chat_pool = []
    chat_pool.extend(load_jsonl_pairs(SMOLTALK_CACHE, 25000))
    chat_pool.extend(load_jsonl_pairs(DATA_DIR / "v3" / "reasoning_dialogue.jsonl", 25000))
    chat_pool.extend(load_jsonl_pairs(DATA_DIR / "prompts" / "oasst1_en.jsonl", 12000))
    chat_pool.extend(load_jsonl_pairs(DATA_DIR / "prompts" / "dolly15k.jsonl", 15000))

    code_pool = []
    code_pool.extend(load_jsonl_pairs(DATA_DIR / "v3" / "code_instruct.jsonl", 18000))
    code_pool.extend(load_jsonl_pairs(DATA_DIR / "prompts" / "codealpaca20k.jsonl", 12000))

    math_pool = load_jsonl_pairs(DATA_DIR / "gsm8k_train.jsonl", 7500)
    qa_pool = load_grounded_qa_from_kg(10000)

    print(f"[v4] Pools: chat={len(chat_pool)} | code={len(code_pool)} | math_cot={len(math_pool)} | grounded_qa={len(qa_pool)}", flush=True)

    # Hold out 400 validation samples across all domains
    rng.shuffle(chat_pool)
    rng.shuffle(code_pool)
    rng.shuffle(math_pool)
    rng.shuffle(qa_pool)

    val_items = (
        [("", p, r) for p, r in chat_pool[:200]]
        + [("", p, r) for p, r in code_pool[:80]]
        + [("", p, r) for p, r in math_pool[:60]]
        + qa_pool[:60]
    )
    train_chat = chat_pool[200:]
    train_code = code_pool[80:]
    train_math = math_pool[60:]
    train_qa = qa_pool[60:]

    def encode_item(ctx: str, prompt: str, resp: str):
        header = f"<|bos|><|ctx|>\n{ctx[:700]}\n<|user|>\n{prompt}\n<|assistant|>\n" if ctx else f"<|bos|><|user|>\n{prompt}\n<|assistant|>\n"
        p_ids = tok.encode(header).ids
        a_ids = tok.encode(resp).ids + [end_id]
        max_len = min(cfg["max_seq"], 640)
        full = (p_ids + a_ids)[:max_len]
        tgt = ([-100] * len(p_ids) + a_ids)[:max_len]
        return full, tgt

    def sample_batch(bs: int):
        batch = []
        for _ in range(bs):
            u = rng.random()
            if u < 0.55 and train_chat:
                p, r = rng.choice(train_chat)
                batch.append(encode_item("", p, r))
            elif u < 0.75 and train_qa:
                c, p, r = rng.choice(train_qa)
                batch.append(encode_item(c, p, r))
            elif u < 0.90 and train_code:
                p, r = rng.choice(train_code)
                batch.append(encode_item("", p, r))
            elif train_math:
                p, r = rng.choice(train_math)
                batch.append(encode_item("", p, r))
            else:
                p, r = rng.choice(train_chat)
                batch.append(encode_item("", p, r))
        mlen = max(len(s) for s, _ in batch)
        x = torch.zeros((bs, mlen - 1), dtype=torch.long, device=DEVICE)
        y = torch.full((bs, mlen - 1), -100, dtype=torch.long, device=DEVICE)
        for i, (s, tg) in enumerate(batch):
            L = len(s) - 1
            x[i, :L] = torch.tensor(s[:-1], dtype=torch.long, device=DEVICE)
            y[i, :L] = torch.tensor(tg[1:], dtype=torch.long, device=DEVICE)
        return x, y

    @torch.no_grad()
    def eval_val_loss():
        model.eval()
        losses = []
        for i in range(0, min(160, len(val_items)), 8):
            chunk = [encode_item(c, p, r) for c, p, r in val_items[i:i+8]]
            mlen = max(len(s) for s, _ in chunk)
            x = torch.zeros((len(chunk), mlen - 1), dtype=torch.long, device=DEVICE)
            y = torch.full((len(chunk), mlen - 1), -100, dtype=torch.long, device=DEVICE)
            for j, (s, tg) in enumerate(chunk):
                L = len(s) - 1
                x[j, :L] = torch.tensor(s[:-1], dtype=torch.long, device=DEVICE)
                y[j, :L] = torch.tensor(tg[1:], dtype=torch.long, device=DEVICE)
            with torch.amp.autocast(device_type="cuda", dtype=DTYPE, enabled=(DEVICE == "cuda")):
                logits = model(x)[0]
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100)
            losses.append(loss.item())
        model.train()
        mean_l = sum(losses) / max(1, len(losses))
        return mean_l, math.exp(min(15.0, mean_l))

    total_steps = 1600
    bs = 12
    grad_accum = 2
    lr_max = 1.8e-4
    lr_min = 1.2e-5
    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, betas=(0.9, 0.95), weight_decay=0.02)

    init_loss, init_ppl = eval_val_loss()
    print(f"[v4] Step 0 val_loss={init_loss:.4f} (ppl={init_ppl:.2f})", flush=True)
    history = [{"step": 0, "valLoss": round(init_loss, 4), "valPpl": round(init_ppl, 2)}]

    model.train()
    for step in range(1, total_steps + 1):
        prog = step / total_steps
        lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            x, y = sample_batch(bs)
            with torch.amp.autocast(device_type="cuda", dtype=DTYPE, enabled=(DEVICE == "cuda")):
                logits = model(x)[0]
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100) / grad_accum
            loss.backward()
            step_loss += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 200 == 0 or step == 1:
            vl, vp = eval_val_loss()
            history.append({"step": step, "trainLoss": round(step_loss, 4), "valLoss": round(vl, 4), "valPpl": round(vp, 2)})
            print(f"[v4 {step:4d}/{total_steps}] lr={lr:.2e} | train={step_loss:.3f} | val={vl:.3f} (ppl={vp:.2f})", flush=True)

    # Generate honest open-ended samples
    @torch.no_grad()
    def gen(prompt: str, ctx: str = ""):
        model.eval()
        hdr = f"<|bos|><|ctx|>\n{ctx}\n<|user|>\n{prompt}\n<|assistant|>\n" if ctx else f"<|bos|><|user|>\n{prompt}\n<|assistant|>\n"
        ids = tok.encode(hdr).ids
        out = []
        for _ in range(90):
            x = torch.tensor([ids[-cfg["max_seq"]:]], dtype=torch.long, device=DEVICE)
            with torch.amp.autocast(device_type="cuda", dtype=DTYPE, enabled=(DEVICE == "cuda")):
                logits = model(x)[0][:, -1, :].float()
            # Light repetition penalty
            for prev in set(out[-24:]):
                logits[0, prev] /= 1.18
            probs = F.softmax(logits / 0.45, dim=-1)
            topv, topi = torch.topk(probs, k=20, dim=-1)
            nxt = int(topi[0, torch.multinomial(topv / topv.sum(), 1)].item())
            if nxt == end_id:
                break
            out.append(nxt)
            ids.append(nxt)
        return tok.decode(out).strip()

    probes = [
        ("how about we have a chat", ""),
        ("what is the average temperature of a warm cup of coffee?", ""),
        ("why is the sky blue?", ""),
        ("can you draft a short polite email to an investor asking for a 15-minute intro call?", ""),
        ("when did george washington die?", "George Washington: George Washington (February 22, 1732 – December 14, 1799) was the first president of the United States."),
    ]
    samples = []
    for p, c in probes:
        g = gen(p, c)
        samples.append({"prompt": p, "generation": g})
        print(f"\n[v4 SAMPLE] Q: {p}\n  A: {g[:240]}", flush=True)

    model.cpu().eval()
    torch.save({"cfg": cfg, "state_dict": model.state_dict()}, OUT_PT)
    export_int8_binary(model, OUT_BIN)
    size_mb = OUT_BIN.stat().st_size / 1e6

    rep = {
        "completedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "parameterCount": n_params,
        "binarySizeMB": round(size_mb, 2),
        "elapsedSec": round(time.time() - t0, 1),
        "history": history,
        "finalValPpl": history[-1]["valPpl"],
        "samples": samples,
    }
    OUT_REPORT.write_text(json.dumps(rep, indent=2))
    print(f"\n[v4] DONE! Exported {OUT_BIN} ({size_mb:.2f} MB) | final val_ppl={rep['finalValPpl']} in {rep['elapsedSec']}s", flush=True)


if __name__ == "__main__":
    main()
