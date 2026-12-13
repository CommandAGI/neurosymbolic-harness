#!/usr/bin/env python3
"""
Fast streaming acquisition of high-signal open pretraining, code, math, and instruction corpora
directly onto `gb10-direct:~/work/dick-data/v3/` (100% public open datasets, zero external LLM APIs).

Streams clean slices (no multi-hundred-GB full downloads):
  1. FineWeb-Edu (`HuggingFaceFW/fineweb-edu`, sample-10BT) -> 45,000 high-educational documents (~35M+ tokens)
  2. Code Instructions & Python/JS/TS (`iamtarun/python_code_instructions_18k_alpaca`, `nickrosh/Evol-Instruct-Code-80k-v1`)
  3. Open Instruction & Reasoning (`teknium/OpenHermes-2.5` or `Open-Orca/SlimOrca-Dedup`, first 35,000 clean turns)
  4. Full MBPP (`google-research-datasets/mbpp` full + sanitized) & GSM8K (`openai/gsm8k`) with executable unit tests!
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from datasets import load_dataset


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def fetch_fineweb_edu(out_path: Path, limit: int = 45000) -> int:
    if out_path.exists() and out_path.stat().st_size > 20_000_000:
        print(f"[fetch] fineweb-edu already cached ({out_path.stat().st_size/1e6:.1f} MB)", flush=True)
        return limit
    t0 = time.perf_counter()
    print(f"[fetch] Streaming FineWeb-Edu (limit={limit:,})...", flush=True)
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    n = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for row in ds:
            txt = (row.get("text") or "").strip()
            score = float(row.get("score") or 0.0)
            if len(txt) < 250 or score < 2.8:
                continue
            f.write(json.dumps({"text": txt[:3200], "score": round(score, 2)}, ensure_ascii=False) + "\n")
            n += 1
            if n % 10000 == 0:
                print(f"  [fineweb-edu] {n:,}/{limit:,} ({time.perf_counter()-t0:.1f}s)", flush=True)
            if n >= limit:
                break
    print(f"[fetch] fineweb-edu DONE: {n:,} docs ({out_path.stat().st_size/1e6:.1f} MB, {time.perf_counter()-t0:.1f}s)", flush=True)
    return n


def fetch_code_instructions(out_path: Path) -> int:
    if out_path.exists() and out_path.stat().st_size > 15_000_000:
        print(f"[fetch] code_instruct already cached ({out_path.stat().st_size/1e6:.1f} MB)", flush=True)
        return 1
    t0 = time.perf_counter()
    rows: list[dict] = []

    # 1. Python Code Instructions 18k
    try:
        ds = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train")
        for r in ds:
            inst = (r.get("instruction") or "").strip()
            inp = (r.get("input") or "").strip()
            out = (r.get("output") or "").strip()
            prompt = f"{inst}\n{inp}".strip() if inp else inst
            if 8 <= len(prompt) <= 800 and 20 <= len(out) <= 2400:
                if "```" not in out:
                    out = f"```python\n{out}\n```"
                rows.append({"prompt": prompt, "response": out, "source": "python_18k"})
        print(f"  [code] python_18k: +{len(rows):,}", flush=True)
    except Exception as e:
        print(f"  [warn] python_18k failed: {e}", flush=True)

    # 2. Evol-Instruct-Code-80k (first 30,000 clean Python/JS/TS/SQL/Go/Rust items)
    try:
        before = len(rows)
        ds = load_dataset("nickrosh/Evol-Instruct-Code-80k-v1", split="train", streaming=True)
        for r in ds:
            pr = (r.get("instruction") or "").strip()
            rs = (r.get("output") or "").strip()
            if 10 <= len(pr) <= 750 and 30 <= len(rs) <= 2600:
                rows.append({"prompt": pr, "response": rs, "source": "evol_code_80k"})
                if len(rows) - before >= 32000:
                    break
        print(f"  [code] evol_code_80k: +{len(rows)-before:,}", flush=True)
    except Exception as e:
        print(f"  [warn] evol_code_80k failed: {e}", flush=True)

    # 3. Magicoder-OSS-Instruct-75K (fallback / additional high-quality code!)
    try:
        before = len(rows)
        ds = load_dataset("ise-uiuc/Magicoder-OSS-Instruct-75K", split="train", streaming=True)
        for r in ds:
            pr = (r.get("problem") or "").strip()
            rs = (r.get("solution") or "").strip()
            if 10 <= len(pr) <= 750 and 30 <= len(rs) <= 2600:
                rows.append({"prompt": pr, "response": rs, "source": "magicoder_75k"})
                if len(rows) - before >= 25000:
                    break
        print(f"  [code] magicoder_75k: +{len(rows)-before:,}", flush=True)
    except Exception as e:
        print(f"  [warn] magicoder_75k failed: {e}", flush=True)

    write_jsonl(out_path, rows)
    print(f"[fetch] code_instruct DONE: {len(rows):,} pairs ({out_path.stat().st_size/1e6:.1f} MB, {time.perf_counter()-t0:.1f}s)", flush=True)
    return len(rows)


def fetch_reasoning_dialogue(out_path: Path, limit: int = 40000) -> int:
    if out_path.exists() and out_path.stat().st_size > 15_000_000:
        print(f"[fetch] reasoning_dialogue already cached ({out_path.stat().st_size/1e6:.1f} MB)", flush=True)
        return limit
    t0 = time.perf_counter()
    rows: list[dict] = []
    sources = [
        ("HuggingFaceH4/ultrachat_200k", "messages"),
        ("Open-Orca/SlimOrca-Dedup", "conversations"),
    ]
    for repo, col in sources:
        if len(rows) >= limit:
            break
        try:
            split = "train_sft" if "ultrachat" in repo else "train"
            ds = load_dataset(repo, split=split, streaming=True)
            before = len(rows)
            for r in ds:
                conv = r.get(col) or []
                if not isinstance(conv, list) or len(conv) < 2:
                    continue
                user_msg, asst_msg = "", ""
                for turn in conv:
                    role = (turn.get("from") or turn.get("role") or "").lower()
                    val = (turn.get("value") or turn.get("content") or "").strip()
                    if role in ("human", "user") and not user_msg:
                        user_msg = val
                    elif role in ("gpt", "assistant") and user_msg and not asst_msg:
                        asst_msg = val
                        break
                if 8 <= len(user_msg) <= 750 and 20 <= len(asst_msg) <= 2200:
                    rows.append({"prompt": user_msg, "response": asst_msg, "source": repo.split("/")[-1]})
                    if len(rows) >= limit:
                        break
            print(f"  [dialogue] {repo}: +{len(rows)-before:,}", flush=True)
        except Exception as e:
            print(f"  [warn] {repo} failed: {e}", flush=True)

    write_jsonl(out_path, rows)
    print(f"[fetch] reasoning_dialogue DONE: {len(rows):,} pairs ({out_path.stat().st_size/1e6:.1f} MB, {time.perf_counter()-t0:.1f}s)", flush=True)
    return len(rows)


def fetch_mbpp_full_and_math(out_dir: Path) -> None:
    t0 = time.perf_counter()
    # Full MBPP (train + test + validation + prompt = 974 problems with executable test_list!)
    mbpp_path = out_dir / "mbpp_all.jsonl"
    if not mbpp_path.exists():
        rows = []
        try:
            for split in ("train", "validation", "test", "prompt"):
                ds = load_dataset("google-research-datasets/mbpp", "full", split=split)
                for r in ds:
                    rows.append({
                        "split": split,
                        "task_id": r.get("task_id"),
                        "prompt": (r.get("text") or "").strip(),
                        "code": (r.get("code") or "").strip(),
                        "test_list": r.get("test_list") or [],
                        "test_setup_code": (r.get("test_setup_code") or "").strip(),
                    })
            write_jsonl(mbpp_path, rows)
            print(f"[fetch] mbpp_all DONE: {len(rows)} tasks ({time.perf_counter()-t0:.1f}s)", flush=True)
        except Exception as e:
            print(f"[warn] mbpp full failed: {e}", flush=True)

    # Extra math reasoning (MetaMathQA slice of 25k verified step-by-step math problems!)
    math_path = out_dir / "metamath_25k.jsonl"
    if not math_path.exists():
        rows = []
        try:
            ds = load_dataset("meta-math/MetaMathQA", split="train", streaming=True)
            for r in ds:
                q = (r.get("query") or "").strip()
                a = (r.get("response") or "").strip()
                if 10 <= len(q) <= 600 and 20 <= len(a) <= 1800:
                    rows.append({"question": q, "answer": a, "type": r.get("type", "")})
                    if len(rows) >= 25000:
                        break
            write_jsonl(math_path, rows)
            print(f"[fetch] metamath_25k DONE: {len(rows):,} math problems ({math_path.stat().st_size/1e6:.1f} MB)", flush=True)
        except Exception as e:
            print(f"[warn] metamath failed: {e}", flush=True)


def main() -> None:
    out_dir = Path(os.path.expanduser("~/work/dick-data/v3"))
    out_dir.mkdir(parents=True, exist_ok=True)
    fetch_mbpp_full_and_math(out_dir)
    fetch_code_instructions(out_dir / "code_instruct.jsonl")
    fetch_reasoning_dialogue(out_dir / "reasoning_dialogue.jsonl", limit=40000)
    fetch_fineweb_edu(out_dir / "fineweb_edu.jsonl", limit=45000)
    print("\n[fetch] ALL V3 CORPORA READY!", flush=True)


if __name__ == "__main__":
    main()
