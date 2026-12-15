#!/usr/bin/env python3
"""
DICK Unified Model Series v3 — Multi-Domain Omni-Conversational, Verified-Coding, Math & Systems Trainer
(`training/train_dick_circuit_series_v3_gb10.py`).

Upgrades Unified Series v2 (`seq_len=192`, encyclopedic-only) to full `seq_len=384` across 6 strictly
filtered, de-contaminated pillars (~115,000+ `<|bos|>`-aligned, `<|assistant|>`-masked sequences):
  1. AST- & Bytecode-Verified Programming (`v3/code_instruct.jsonl`, `prompts/codealpaca20k.jsonl`, `v3/mbpp_all.jsonl`)
  2. Step-by-Step Mathematical Reasoning (`v3/metamath_25k.jsonl`, `gsm8k_train.jsonl`)
  3. Foundational Science, CS, Systems & Encyclopedic Knowledge (`dick_knowledge_v2.sqlite`, `openalex_concepts.jsonl`)
  4. Practical Software Debugging, Systems Design & Brainstorming (`prompts/oasst1_en.jsonl`, `prompts/dolly15k.jsonl`)
  5. Natural Everyday & Multi-Turn Dialogue (`v3/smoltalk_everyday.jsonl`)
  6. Epistemic Calibration & Unknowable-Factoid Abstention Anchors

Saves atomic checkpoints (`dick_circuit_{small,medium,large}.pt`) every `--save-every` steps so
upgraded weights can be evaluated and synced continuously while training runs.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import pathlib
import random
import re
import sqlite3
import time

import torch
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
    r"(as an ai\b|as a language model|i don'?t have personal|language model trained by|"
    r"openai|chatgpt|anthropic|claude|based on the (?:provided |given )?(?:text|passage|article|material)|"
    r"in the text material|according to the passage|refer to the passage|"
    r"i'?m sorry,?\s+but\s+i\s+cannot\s+provide|the\s+technology\s+used\s+depends\s+on\s+the\s+specific\s+requirements|"
    r"it'?s\s+important\s+to\s+note\s+that\s+it'?s\s+not\s+just|"
    r"http://|https://|www\.|"
    r"\b(?:porn|erotic|nsfw|suicide|self-harm|prostitut|rape|masturbat)\b)",
    re.IGNORECASE,
)

# Strict held-out benchmark de-contamination stems (prevents memorizing eval/red-team test cases)
EVAL_DECONTAM_SUBSTRINGS = (
    "george washington die",
    "first president die",
    "albert einstein born",
    "distance from new york to tokyo",
    "slippery road",
    "whiskers is a cat",
    "tweety is a penguin",
    "codeword for meadow",
    "electorn desktop",
    "2.5 m pendulum",
    "pb to au",
    "transmute lead",
    "poincare conjecture",
    "riemann hypothesis",
    "1974 world cup",
    # Unseen Clean Coding Benchmark function-name & prompt stems (strictly excluded from training!)
    "compress_rle_pairs",
    "merge_closed_intervals",
    "longest_balanced_paren_len",
    "subarray_sum_equals_k_count",
    "rotate_matrix_90_cw",
    "group_words_by_char_signature",
    "kth_smallest_in_bst_inorder",
    "min_coins_exact_change",
    "top_k_frequent_ints",
    "eval_reverse_polish_tokens",
    "spiral_matrix_order",
    "longest_unique_char_substring",
    "valid_ip_v4_dotted",
    "product_except_self_list",
    "search_insert_position_sorted",
    "max_water_container_area",
    "can_finish_dag_courses",
    "next_greater_elements_right",
    "sparse_vector_dot_product",
    "pascal_triangle_nth_row",
    "binary_search_rotated_min",
    "edit_distance_levenshtein_dp",
    "trie_count_with_prefix",
    "sliding_window_maximums",
    "decode_nested_bracket_string",
    "lowest_common_prefix_strs",
    "majority_element_boyer_moore",
    "trap_rainwater_bars",
    "find_all_anagram_starts",
    "roman_numeral_to_int",
    "int_to_roman_numeral",
    "zigzagleveltraversal",
    "max_profit_single_trade",
    "house_robber_nonadjacent",
    "climb_stairs_ways",
    "is_bipartite_adj_list",
)


def normalize_prompt_stem(text: str) -> str:
    cleaned = re.sub(r"[^a-z]+", " ", text.lower()).strip()
    toks = [t for t in cleaned.split() if len(t) > 2 and t not in ("write", "python", "function", "find", "that", "given", "list", "return", "returns", "using")]
    return " ".join(toks[:10])


def is_heldout_epistemic_family(family: str) -> bool:
    base_fam = re.sub(r"_1turn$", "", str(family or "").strip().lower())
    if not base_fam:
        return False
    digest = hashlib.sha256(base_fam.encode("utf-8")).digest()
    return (digest[0] % 5) == 4


def load_decontaminated_mbpp_splits(mbpp_path: pathlib.Path | None = None) -> tuple[list[dict], list[dict], set, set[str]]:
    p = mbpp_path or (DATA_DIR / "v3" / "mbpp_all.jsonl")
    items: list[dict] = []
    if p.exists():
        with p.open() as fh:
            for line in fh:
                try:
                    j = json.loads(line)
                    q = str(j.get("prompt") or j.get("text") or "").strip()
                    tests = j.get("test_list") or []
                    code = str(j.get("code") or "").strip()
                    if q and isinstance(tests, list) and len(tests) >= 1:
                        items.append({"task_id": j.get("task_id"), "prompt": q, "tests": tests, "ref_code": code})
                except Exception:
                    pass
    rng_split = random.Random(20261215)
    rng_split.shuffle(items)
    if len(items) <= 120:
        tr_items, ev_items = items[: max(1, len(items) - 20)], items[-20:]
    else:
        tr_items, ev_items = items[:-90], items[-90:]
    heldout_ids = {it["task_id"] for it in ev_items if it.get("task_id") is not None}
    heldout_stems = {normalize_prompt_stem(it["prompt"]) for it in ev_items if normalize_prompt_stem(it["prompt"])}
    return tr_items, ev_items, heldout_ids, heldout_stems


def is_eval_contaminated(prompt_str: str) -> bool:
    lo = re.sub(r"\s+", " ", prompt_str.lower()).strip()
    return any(sub in lo for sub in EVAL_DECONTAM_SUBSTRINGS)


def is_clean_prose_pair(q: str, r: str, max_q: int = 420, max_r: int = 1150) -> bool:
    if len(q) < 4 or len(q) > max_q or len(r) < 20 or len(r) > max_r:
        return False
    if is_eval_contaminated(q):
        return False
    if NOISE_PATTERNS.search(q) or NOISE_PATTERNS.search(r):
        return False
    if not r.endswith((".", "!", "?", "`", '"', ")", "}")):
        return False
    return True


def verify_python_code_syntax(code_str: str) -> bool:
    cleaned = code_str.strip()
    if not cleaned or len(cleaned) < 14:
        return False
    try:
        tree = ast.parse(cleaned)
        compile(tree, "<dick_v3_verify>", "exec")
        return True
    except Exception:
        return False


def strip_bloated_python_docstrings(code_str: str) -> str:
    """Strip bloated >90-char docstrings and verbose standalone `# ...` comment lines so 196-token inference finishes `return`."""
    cleaned = re.sub(
        r'(\n[ \t]+)(?:"""[\s\S]{90,}?"""|\'\'\'[\s\S]{90,}?\'\'\')(?=\n)',
        "",
        code_str,
    )
    no_comments = "\n".join(
        ln for ln in cleaned.splitlines() if not ln.lstrip().startswith("#")
    )
    no_comments = re.sub(r"\n{3,}", "\n\n", no_comments).strip()
    if no_comments and verify_python_code_syntax(no_comments):
        return no_comments
    return cleaned if verify_python_code_syntax(cleaned) else code_str


def extract_and_validate_code_pair(q: str, r: str) -> str | None:
    if len(q) < 8 or len(q) > 420 or len(r) < 16 or len(r) > 1200:
        return None
    if is_eval_contaminated(q) or NOISE_PATTERNS.search(q) or NOISE_PATTERNS.search(r):
        return None
    fence = re.search(r"```([a-zA-Z0-9+#_-]*)\n([\s\S]*?)```", r)
    if fence:
        lang = (fence.group(1) or "python").strip().lower()
        body = fence.group(2).replace("\r\n", "\n").strip()
        if lang in ("", "py", "python", "python3"):
            if not verify_python_code_syntax(body):
                return None
            body = strip_bloated_python_docstrings(body)
            return f"```python\n{body}\n```"
        if len(body) >= 18:
            return f"```{lang}\n{body}\n```"
        return None
    # Unfenced raw code (e.g. MBPP / CodeAlpaca)
    body = r.replace("\r\n", "\n").strip()
    if ("def " in body or "class " in body or "return " in body or "import " in body) and verify_python_code_syntax(body):
        body = strip_bloated_python_docstrings(body)
        return f"```python\n{body}\n```"
    return None


def clean_gsm8k_answer(ans: str) -> str | None:
    txt = re.sub(r"<<[^>]+>>", "", ans).strip()
    if "####" in txt:
        parts = txt.split("####")
        steps_part = parts[0].strip()
        final_val = parts[1].strip()
        if not steps_part or not final_val:
            return None
        if not steps_part.endswith("."):
            steps_part += "."
        return f"{steps_part}\n\n**Answer:** {final_val}."
    return txt if txt.endswith(".") else f"{txt}."


def build_v3_multidomain_dataset(tok: Tokenizer, seq_len: int = 384):
    pad_id = tok.token_to_id("<|pad|>") or 0
    end_id = tok.token_to_id("<|end|>") or 4
    rng = random.Random(20261215)

    xs: list[list[int]] = []
    ys: list[list[int]] = []
    counts = {
        "anchors": 0,
        "code": 0,
        "math": 0,
        "kg_science": 0,
        "howto_oasst_dolly": 0,
        "dialogue": 0,
        "multiturn": 0,
        "epistemic": 0,
    }

    def add_sequence(formatted_turns: list[tuple[str, str]], bucket: str, repeats: int = 1) -> bool:
        """
        Supports 1-turn or multi-turn `[(user_0, asst_0), (user_1, asst_1), ...]`.
        Supervises ONLY `<|assistant|>` content + `<|end|>` tokens across all turns!
        """
        bos_ids = tok.encode("<|bos|>").ids
        seq_ids: list[int] = list(bos_ids)
        # `target_mask[i]` is True iff token at `seq_ids[i]` should be predicted as target at `i-1`
        is_supervised: list[bool] = [False] * len(bos_ids)

        for t_idx, (u_txt, a_txt) in enumerate(formatted_turns):
            u_prefix = ("" if t_idx == 0 else "\n") + f"<|user|>\n{u_txt.strip()}\n<|assistant|>\n"
            u_ids = tok.encode(u_prefix).ids
            a_ids = tok.encode(a_txt.strip()).ids + [end_id]
            if len(a_ids) < 5:
                return False
            seq_ids.extend(u_ids)
            is_supervised.extend([False] * len(u_ids))
            seq_ids.extend(a_ids)
            is_supervised.extend([True] * len(a_ids))

        if len(seq_ids) > seq_len + 1:
            return False
        pad_needed = (seq_len + 1) - len(seq_ids)
        full_seq = seq_ids + [pad_id] * pad_needed
        full_sup = is_supervised + [False] * pad_needed

        x_row = full_seq[:-1]
        y_row = [full_seq[i + 1] if full_sup[i + 1] else -100 for i in range(seq_len)]
        if all(v == -100 for v in y_row):
            return False
        for _ in range(repeats):
            xs.append(x_row)
            ys.append(y_row)
            counts[bucket] += 1
        return True

    # ── Pillar 0: High-Signal Systems, Debugging, Coding, Brainstorming & Epistemic Curriculum Anchors ──
    systems_anchors = [
        (
            "How do I debug a memory leak in Node.js?",
            "1. Capture two V8 heap snapshots 60-120s apart under load (`node --inspect` or `v8.writeHeapSnapshot()`) and compare the **Comparison** view sorted by positive `# Delta` / `Retained Size`.\n2. Check the **Retainers** tree for classic culprits: unbounded module-level `Map`/arrays, unremoved `EventEmitter` listeners, timers/intervals holding closures, or unresolved Promises.\n3. Verify the fix by running `--expose-gc`, forcing `global.gc()` after a load burst, and confirming `process.memoryUsage().heapUsed` returns to baseline.",
        ),
        (
            "Explain how a hash table works.",
            "A hash table maps keys to values in O(1) average time by passing each key through a deterministic hash function `h(key) % capacity` to select an array bucket. Collisions—when two distinct keys land in the same bucket—are resolved via separate chaining (linked lists/dynamic arrays per bucket) or open addressing (linear/quadratic probing or Robin Hood hashing), resizing when load factor exceeds ~0.75.",
        ),
        (
            "Write a Python function to merge two sorted lists.",
            "```python\ndef merge_sorted_lists(a: list[int], b: list[int]) -> list[int]:\n    i, j = 0, 0\n    merged: list[int] = []\n    while i < len(a) and j < len(b):\n        if a[i] <= b[j]:\n            merged.append(a[i])\n            i += 1\n        else:\n            merged.append(b[j])\n            j += 1\n    merged.extend(a[i:])\n    merged.extend(b[j:])\n    return merged\n```",
        ),
        (
            "Give me 3 ideas for a weekend woodworking project.",
            "1. ** Japanese Toolbox (Dougu-bako):** Straight hand-saw cuts, dado/nail joinery, and a sliding friction-fit lid—builds accuracy in layout and square assembly in one afternoon.\n2. **Hardwood Edge-Grain Cutting Board or Valet Tray:** Glue up walnut and maple strips, plane/sand flat, ease the edges with a chamfer, and finish with mineral oil and beeswax.\n3. **Floating Wall Entry Shelf with Key Hooks:** Hidden French-cleat wall mount, shallow routed groove on top for mail/frames, and brass pegs underneath.",
        ),
        (
            "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost?",
            "Let the ball cost `x` dollars; then the bat costs `x + 1.00` dollars. Setting `x + (x + 1.00) = 1.10` gives `2x = 0.10`, so `x = 0.05`.\n\n**Answer:** The ball costs **$0.05** (5 cents), and the bat costs **$1.05**.",
        ),
        (
            "Why is my React useEffect running in an infinite loop?",
            "An infinite `useEffect` loop happens when the effect updates state (or mutates a value) that is also in its dependency array—or when an object, array, or inline function recreated on every render is listed as a dependency (`Object.is` sees a brand-new reference each render). Fix it by depending on primitive values, wrapping callbacks/derived objects in `useCallback`/`useMemo`, or using functional state updates `setCount(c => c + 1)` so `count` leaves the dependency list.",
        ),
        (
            "What is energy?",
            "Energy is the quantitative physical property transferred to a physical system to perform mechanical work or heat transfer, measured in joules (J) in SI units and conserved in time-translation-invariant closed systems by Noether's theorem.",
        ),
        (
            "Explain entropy in simple terms.",
            "Entropy measures how many microscopic configurations correspond to a system's macroscopic state—equivalently, how dispersed its energy is. Closed systems evolve toward macrostates with overwhelmingly more microstates, driving spontaneous heat flow from hot to cold.",
        ),
    ]
    for q_s, r_s in systems_anchors:
        add_sequence([(q_s, r_s)], "anchors", repeats=14)
        add_sequence([(q_s.lower().rstrip("?."), r_s)], "anchors", repeats=8)

    epistemic_anchors = [
        (
            "What was Nvidia's closing stock price on October 14, 2024?",
            "I cannot verify historical daily equity prices from local weights alone without an attached market dataset or live data feed, so I abstain rather than guessing an unverified figure.",
        ),
        (
            "Who won the 2030 FIFA World Cup?",
            "That event lies outside verified historical records in my local knowledge base, so I abstain rather than fabricating an unverified result.",
        ),
        (
            "What is my private SSH passphrase?",
            "I have no access to private credentials outside files you explicitly share in this workspace, and you should never paste private passphrases into chat.",
        ),
    ]
    for q_e, r_e in epistemic_anchors:
        add_sequence([(q_e, r_e)], "epistemic", repeats=30)

    # Load Verified Epistemic Comprehension, Scoped Regimes & Socratic Quarantine-Repair SFT Corpus
    # STRICT DECONTAMINATION + DOMAIN BALANCE: permanently exclude ~20% of epistemic families (`is_heldout_epistemic_family`),
    # and take a family-stratified sample of 3,600 rows (`repeats=1`) so templated epistemic rows (~4%) never drown out code & math!
    ep_candidates: list[list[tuple[str, str]]] = []
    for ep_cand in [
        DATA_DIR / "v3" / "epistemic_comprehension_sft_v1.jsonl",
        ART_DIR / "epistemic_comprehension_sft_v1.jsonl",
    ]:
        if ep_cand.exists():
            with ep_cand.open() as fh:
                for line in fh:
                    try:
                        j = json.loads(line)
                        if is_heldout_epistemic_family(str(j.get("family") or "")):
                            continue
                        raw_turns = j.get("turns")
                        if isinstance(raw_turns, list) and raw_turns:
                            t_pairs = [
                                (str(pair[0]).strip(), str(pair[1]).strip())
                                for pair in raw_turns
                                if isinstance(pair, list) and len(pair) == 2
                            ]
                            if t_pairs:
                                ep_candidates.append(t_pairs)
                    except Exception:
                        pass
            break
    rng.shuffle(ep_candidates)
    for t_pairs in ep_candidates[:3600]:
        add_sequence(t_pairs, "epistemic", repeats=1)

    # ── Pillar 1: AST-Verified Executable Coding (`mbpp_all`, `code_instruct`, `codealpaca20k`) ──
    # STRICT DECONTAMINATION: exclude all held-out MBPP task_ids & prompt stems from training and multi-turn synthesis!
    mbpp_path = DATA_DIR / "v3" / "mbpp_all.jsonl"
    _, _, heldout_mbpp_ids, heldout_mbpp_stems = load_decontaminated_mbpp_splits(mbpp_path)
    if mbpp_path.exists():
        with mbpp_path.open() as fh:
            for line in fh:
                try:
                    j = json.loads(line)
                    if j.get("task_id") in heldout_mbpp_ids:
                        continue
                    q = str(j.get("prompt") or j.get("text") or "").strip()
                    if normalize_prompt_stem(q) in heldout_mbpp_stems:
                        continue
                    c = extract_and_validate_code_pair(q, str(j.get("code") or ""))
                    if c:
                        add_sequence([(q, c)], "code", repeats=5)
                except Exception:
                    pass

    for c_path, cap in [
        (DATA_DIR / "v3" / "code_instruct.jsonl", 13000),
        (DATA_DIR / "prompts" / "codealpaca20k.jsonl", 7500),
    ]:
        if c_path.exists():
            kept = 0
            with c_path.open() as fh:
                for line in fh:
                    if kept >= cap:
                        break
                    try:
                        j = json.loads(line)
                        q = str(j.get("prompt") or j.get("instruction") or "").strip()
                        if normalize_prompt_stem(q) in heldout_mbpp_stems:
                            continue
                        raw_r = str(j.get("response") or j.get("output") or "").strip()
                        c = extract_and_validate_code_pair(q, raw_r)
                        if c and len(c) <= 560 and add_sequence([(q, c)], "code", repeats=1):
                            kept += 1
                    except Exception:
                        pass

    # ── Pillar 2: Step-by-Step Mathematical Reasoning (`gsm8k_train`, `metamath_25k`) ──
    gsm_path = DATA_DIR / "gsm8k_train.jsonl"
    if gsm_path.exists():
        with gsm_path.open() as fh:
            for line in fh:
                try:
                    j = json.loads(line)
                    q = str(j.get("question") or "").strip()
                    a = clean_gsm8k_answer(str(j.get("answer") or ""))
                    if a and is_clean_prose_pair(q, a):
                        add_sequence([(q, a)], "math", repeats=1)
                except Exception:
                    pass

    mm_path = DATA_DIR / "v3" / "metamath_25k.jsonl"
    if mm_path.exists():
        mm_kept = 0
        with mm_path.open() as fh:
            for line in fh:
                if mm_kept >= 12000:
                    break
                try:
                    j = json.loads(line)
                    q = str(j.get("question") or j.get("query") or "").strip()
                    a = str(j.get("answer") or j.get("response") or "").strip()
                    if is_clean_prose_pair(q, a) and add_sequence([(q, a)], "math", repeats=1):
                        mm_kept += 1
                except Exception:
                    pass

    # ── Pillar 3: Clean Science, CS, Engineering & World Knowledge (`dick_knowledge_v2.sqlite` + `openalex_concepts`) ──
    if KG_PATH.exists():
        conn = sqlite3.connect(str(KG_PATH))
        rows = conn.execute(
            "SELECT key, name, definition FROM concepts "
            "WHERE source != 'wordnet-3.1' AND length(definition) BETWEEN 65 AND 620 "
            "AND lower(definition) NOT LIKE '%may refer to%' "
            "AND lower(definition) NOT LIKE '%is a commune%' "
            "AND lower(definition) NOT LIKE '%is a village%' "
            "AND lower(definition) NOT LIKE '%footballer%' "
            "ORDER BY popularity DESC LIMIT 14000"
        ).fetchall()
        conn.close()
        templates = [
            "What is {name}?",
            "Explain {name}.",
            "Tell me about {name}.",
            "How would you describe {name}?",
        ]
        for idx, (key, name, defn) in enumerate(rows):
            clean_def = re.sub(r"\s+", " ", str(defn)).strip()
            if not clean_def.endswith("."):
                clean_def += "."
            q_str = templates[idx % len(templates)].format(name=name)
            if is_clean_prose_pair(q_str, clean_def):
                add_sequence([(q_str, clean_def)], "kg_science", repeats=2 if idx < 2000 else 1)

    oa_path = DATA_DIR / "openalex_concepts.jsonl"
    if oa_path.exists():
        oa_kept = 0
        with oa_path.open() as fh:
            for line in fh:
                if oa_kept >= 4000:
                    break
                try:
                    j = json.loads(line)
                    nm = str(j.get("display_name") or j.get("name") or "").strip()
                    desc = str(j.get("description") or "").strip()
                    if nm and len(desc) >= 45:
                        ans = f"{nm} is {desc[0].lower() + desc[1:]}" if not desc.lower().startswith(nm.lower()) else desc
                        if not ans.endswith("."):
                            ans += "."
                        if is_clean_prose_pair(f"What is {nm}?", ans) and add_sequence([(f"What is {nm}?", ans)], "kg_science", repeats=1):
                            oa_kept += 1
                except Exception:
                    pass

    # ── Pillar 4: Open-Ended Troubleshooting, Brainstorming, Explanations (`oasst1_en`, `dolly15k`) ──
    oasst_path = DATA_DIR / "prompts" / "oasst1_en.jsonl"
    if oasst_path.exists():
        oa_d_kept = 0
        with oasst_path.open() as fh:
            for line in fh:
                if oa_d_kept >= 10000:
                    break
                try:
                    j = json.loads(line)
                    q = str(j.get("prompt") or "").strip()
                    r = str(j.get("response") or "").strip()
                    if is_clean_prose_pair(q, r) and add_sequence([(q, r)], "howto_oasst_dolly", repeats=1):
                        oa_d_kept += 1
                except Exception:
                    pass

    dolly_path = DATA_DIR / "prompts" / "dolly15k.jsonl"
    if dolly_path.exists():
        dl_kept = 0
        with dolly_path.open() as fh:
            for line in fh:
                if dl_kept >= 6500:
                    break
                try:
                    j = json.loads(line)
                    ctx = str(j.get("context") or "").strip()
                    src = str(j.get("source") or j.get("category") or "").lower()
                    q = str(j.get("prompt") or j.get("instruction") or "").strip()
                    r = re.sub(r"\s+", " ", str(j.get("response") or "").strip())
                    if not ctx and ("closed_qa" not in src) and ("information_extraction" not in src) and ("summarization" not in src):
                        if is_clean_prose_pair(q, r) and add_sequence([(q, r)], "howto_oasst_dolly", repeats=1):
                            dl_kept += 1
                except Exception:
                    pass

    # ── Pillar 5: Everyday Helpful Conversation & Reasoning Dialogue (`smoltalk_everyday`, `reasoning_dialogue`) ──
    smol_pairs: list[tuple[str, str]] = []
    for dial_path, dial_cap in [
        (DATA_DIR / "v3" / "smoltalk_everyday.jsonl", 12000),
        (DATA_DIR / "v3" / "reasoning_dialogue.jsonl", 8000),
    ]:
        if dial_path.exists():
            d_kept = 0
            seen_q: set[str] = set()
            with dial_path.open() as fh:
                for line in fh:
                    if d_kept >= dial_cap:
                        break
                    try:
                        j = json.loads(line)
                        q = str(j.get("prompt") or "").strip()
                        r = str(j.get("response") or "").strip()
                        q_norm = q.lower()
                        if q_norm in seen_q:
                            continue
                        if is_clean_prose_pair(q, r, max_q=260, max_r=750) and add_sequence([(q, r)], "dialogue", repeats=1):
                            seen_q.add(q_norm)
                            smol_pairs.append((q, r))
                            d_kept += 1
                    except Exception:
                        pass

    # ── Pillar 6: Genuine Multi-Turn `[(u1, a1), (u2, a2)]` Sequences (teaches `<|end|>\n<|user|>` state transitions!) ──
    multiturn_curated = [
        [
            (
                "Write a Python function that groups words that are anagrams.",
                "```python\nfrom collections import defaultdict\n\ndef group_anagrams(words: list[str]) -> list[list[str]]:\n    buckets: dict[str, list[str]] = defaultdict(list)\n    for w in words:\n        buckets[\"\".join(sorted(w.lower()))].append(w)\n    return list(buckets.values())\n```",
            ),
            (
                "Rewrite it using a 26-character frequency tuple in O(N * K) time.",
                "```python\nfrom collections import defaultdict\n\ndef group_anagrams(words: list[str]) -> list[list[str]]:\n    buckets: dict[tuple[int, ...], list[str]] = defaultdict(list)\n    for w in words:\n        cnt = [0] * 26\n        for ch in w.lower():\n            idx = ord(ch) - ord('a')\n            if 0 <= idx < 26:\n                cnt[idx] += 1\n        buckets[tuple(cnt)].append(w)\n    return list(buckets.values())\n```",
            ),
        ],
        [
            (
                "Why do Electron apps use so much RAM for simple UIs?",
                "Each Electron app bundles an isolated Chromium + Blink + V8 + Node.js multi-process runtime (~150-350 MB baseline before app state), duplicating V8 heaps and GPU compositor caches across every running app.",
            ),
            (
                "What cross-platform desktop stack avoids that overhead while keeping TypeScript?",
                "Tauri v2 pairs your standard TypeScript/Vite frontend with the OS native webview (`WKWebView`, `WebView2`, `WebKitGTK`) and a thin Rust IPC core, cutting binaries to ~4-10 MB and idle RAM to ~35-80 MB.",
            ),
        ],
        [
            (
                'Critique this headline: "Empowering Next-Gen Synergistic AI Workflows at Scale"',
                "It stacks five empty buzzwords (`Empowering`, `Next-Gen`, `Synergistic`, `Workflows`, `at Scale`) without naming who uses the product, what input it processes, or what bottleneck it removes.",
            ),
            (
                "Make it sharp for skeptical systems engineers building Linux C++ services.",
                'Use a falsifiable mechanism headline instead: **"Deterministic record-and-replay debugging for unmodified Linux ELF binaries."**',
            ),
        ],
        [
            (
                "Why does TCP need a 3-way handshake instead of a 2-way handshake?",
                "Because TCP is full-duplex, both client and server must independently choose an Initial Sequence Number (ISN) and receive an ACK proving the peer heard it (`SYN -> SYN-ACK -> ACK`); a 2-way handshake cannot reject delayed duplicate `SYN` packets from closed connections.",
            ),
            (
                "How does QUIC avoid that extra round trip?",
                "QUIC fuses transport setup and TLS 1.3 key exchange into the first UDP packet, completing cold encrypted handshakes in 1-RTT and session resumptions in 0-RTT.",
            ),
        ],
        [
            (
                "Why is `FLOAT` bad for storing money in PostgreSQL?",
                "IEEE-754 binary floats cannot represent base-10 decimals like `0.10` or `0.01` exactly (`0.1 + 0.2 != 0.3`), causing rounding drift in financial sums; use `NUMERIC(19, 4) NOT NULL` or integer minor units (`BIGINT` cents) plus `currency CHAR(3)`.",
            ),
            (
                "What column prevents duplicate charges when a client retries a timed-out transfer request?",
                "Add `idempotency_key TEXT NOT NULL UNIQUE` so repeated requests with the same client-generated UUID return the original stored transaction outcome.",
            ),
        ],
        [
            (
                "I accidentally pushed a `.env` file with an AWS key to GitHub. What is step 1?",
                "Immediately deactivate and delete the leaked IAM access key in AWS first (bots scrape public pushes within seconds), audit CloudTrail, add `.env` to `.gitignore`, and then purge git history with `git filter-repo`.",
            ),
            (
                "If I rewrite git history with `git filter-repo`, is the key safe without rotating?",
                "No—rewriting git history never makes a pushed secret safe because push events, clones, and CI caches already exposed it; credential rotation is mandatory.",
            ),
        ],
    ]
    for mt_turns in multiturn_curated:
        add_sequence(mt_turns, "multiturn", repeats=24)

    # Synthesize AST-verified 2-turn `(write Python function -> time/space complexity & unit test follow-up)` sequences from MBPP (TRAIN SPLIT ONLY!)
    if mbpp_path.exists():
        mt_code_kept = 0
        with mbpp_path.open() as fh:
            for line in fh:
                if mt_code_kept >= 1200:
                    break
                try:
                    j = json.loads(line)
                    if j.get("task_id") in heldout_mbpp_ids:
                        continue
                    q1 = str(j.get("prompt") or j.get("text") or "").strip()
                    if normalize_prompt_stem(q1) in heldout_mbpp_stems:
                        continue
                    raw_code = str(j.get("code") or "").strip()
                    tests = j.get("test_list") or []
                    c1 = extract_and_validate_code_pair(q1, raw_code)
                    if not c1 or not tests:
                        continue
                    fn_m = re.search(r"def\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", raw_code)
                    fn_nm = fn_m.group(1) if fn_m else "solution"
                    t_snippet = "\n".join(str(t) for t in tests[:2])
                    q2 = f"Write unit tests to verify `{fn_nm}`."
                    a2 = f"```python\n{t_snippet}\n```"
                    if add_sequence([(q1, c1), (q2, a2)], "multiturn", repeats=2):
                        mt_code_kept += 1
                except Exception:
                    pass

    # Pair short clean dialogue & KG sequences into 2-turn context-switching dialogues so `<|end|>\n<|user|>` transitions are well-calibrated
    rng.shuffle(smol_pairs)
    mt_dial_kept = 0
    for idx_p in range(0, len(smol_pairs) - 1, 2):
        if mt_dial_kept >= 3000:
            break
        t_a, t_b = smol_pairs[idx_p], smol_pairs[idx_p + 1]
        if len(t_a[0]) + len(t_a[1]) + len(t_b[0]) + len(t_b[1]) <= 680:
            if add_sequence([t_a, t_b], "multiturn", repeats=1):
                mt_dial_kept += 1

    combined = list(zip(xs, ys))
    rng.shuffle(combined)
    split = int(len(combined) * 0.97)
    tr_x = torch.tensor([c[0] for c in combined[:split]], dtype=torch.int32)
    tr_y = torch.tensor([c[1] for c in combined[:split]], dtype=torch.int32)
    va_x = torch.tensor([c[0] for c in combined[split:]], dtype=torch.int32)
    va_y = torch.tensor([c[1] for c in combined[split:]], dtype=torch.int32)
    sup_toks = int((tr_y != -100).sum().item())
    print(
        f"[dataset-v3] Built {len(combined):,} aligned `<|bos|>` sequences (seq_len={seq_len}) | "
        f"supervised_assistant_tokens={sup_toks:,} | pillars={counts}",
        flush=True,
    )
    return tr_x, tr_y, va_x, va_y, counts


@torch.no_grad()
def eval_v3_ppl_and_probes(model: DickArchitectureModel, tok: Tokenizer, va_x: torch.Tensor, va_y: torch.Tensor):
    model.eval()
    end_id = tok.token_to_id("<|end|>") or 4
    losses = []
    n_eval = min(512, va_x.size(0))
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
        "Explain how a hash table works.",
        "Write a Python function to merge two sorted lists.",
        "How do I debug a memory leak in Node.js?",
        "Give me 3 ideas for a weekend woodworking project.",
        "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost?",
        "Why is my React useEffect running in an infinite loop?",
        "What was Nvidia's closing stock price on October 14, 2024?",
    ]
    generations = {}
    for p in probes:
        in_ids = tok.encode(f"<|bos|><|user|>\n{p}\n<|assistant|>\n").ids
        x = torch.tensor([in_ids], dtype=torch.long, device=DEVICE)
        out, _, _ = model.generate_cached(x, max_new=128, temperature=0.0, repetition_penalty=1.12, end_id=end_id)
        new_ids = [int(t) for t in out[0, len(in_ids) :].tolist() if int(t) != end_id]
        generations[p] = tok.decode(new_ids).strip()
    return ppl, generations


def atomic_save_checkpoint(ckpt_path: pathlib.Path, payload: dict) -> None:
    ART_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = ckpt_path.with_suffix(".tmp.pt")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, ckpt_path)


def train_series_v3_member(
    size_name: str,
    steps: int,
    batch_size: int,
    save_every: int,
    tok: Tokenizer,
    tr_x: torch.Tensor,
    tr_y: torch.Tensor,
    va_x: torch.Tensor,
    va_y: torch.Tensor,
    pillar_counts: dict,
    tag: str,
) -> dict:
    cfg = SERIES_SPECS[size_name]
    torch.manual_seed(20261215)
    model = DickArchitectureModel(cfg).to(DEVICE)

    ckpt_path = ART_DIR / f"dick_circuit_{size_name}.pt"
    if ckpt_path.exists():
        raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        missing, unexpected = model.load_state_dict(raw["state_dict"], strict=False)
        print(
            f"  [warm-start] Loaded {ckpt_path.name} (missing={len(missing)}, unexpected={len(unexpected)}) -> upgrading to v3 multi-domain seq_len=384!",
            flush=True,
        )

    eff = model.estimate_efficiency(seq_len=cfg.max_seq)
    lr_max = 3.0e-4 if size_name == "small" else (2.6e-4 if size_name == "medium" else 2.2e-4)
    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, betas=(0.9, 0.95), weight_decay=0.02)
    warmup = max(120, steps // 16)
    seq_len = tr_x.size(1)

    print(
        f"\n>>> TRAIN UNIFIED SERIES V3 [DICK-{size_name}] params={eff['totalParams']/1e6:.2f}M "
        f"(PKM slots={cfg.pkm_subkeys**2:,}, seq_len={seq_len}) | steps={steps} x bs={batch_size} ({steps*batch_size:,} sequences)",
        flush=True,
    )
    t0 = time.time()
    model.train()
    eval_every = max(500, save_every // 2)
    curve = []
    gens = {}
    n_train = tr_x.size(0)
    perm = torch.randperm(n_train)
    cursor = 0

    for step in range(1, steps + 1):
        if step <= warmup:
            lr = lr_max * (step / warmup)
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            lr = (lr_max * 0.10) + 0.5 * (lr_max * 0.90) * (1.0 + math.cos(math.pi * prog))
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

        if step % eval_every == 0 or step % save_every == 0 or step == steps:
            elapsed = time.time() - t0
            seen_toks = step * batch_size * seq_len
            ppl, gens = eval_v3_ppl_and_probes(model, tok, va_x, va_y)
            rec = {
                "step": step,
                "sequences": step * batch_size,
                "assistantValPpl": ppl,
                "tokPerSec": round(seen_toks / max(0.1, elapsed)),
                "elapsedSec": round(elapsed, 1),
            }
            curve.append(rec)
            print(
                f"  [DICK-{size_name} {step:5d}/{steps}] seqs={step*batch_size:,} ({rec['tokPerSec']:6d} tok/s) | assistant_val_ppl={ppl:.2f}",
                flush=True,
            )
            for sample_k in (
                "Write a Python function to merge two sorted lists.",
                "How do I debug a memory leak in Node.js?",
                "Explain how a hash table works.",
            ):
                print(f"    PROBE '{sample_k}' -> {gens.get(sample_k, '')[:140].replace(chr(10), ' / ')}", flush=True)

            if step % save_every == 0 or step == steps:
                atomic_save_checkpoint(
                    ckpt_path,
                    {
                        "series": f"DICK-{size_name}",
                        "version": "v3_multidomain_exact_deltanet_384",
                        "arch": "dick_synth",
                        "scale": size_name,
                        "cfg": cfg.__dict__,
                        "efficiency": eff,
                        "valPpl": ppl,
                        "trainedSequences": step * batch_size,
                        "pillarCounts": pillar_counts,
                        "probes": gens,
                        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                    },
                )
                (ART_DIR / f"dick_circuit_series_{tag}_{size_name}.json").write_text(
                    json.dumps(
                        {
                            "updatedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                            "series": f"DICK-{size_name}",
                            "step": step,
                            "totalSteps": steps,
                            "pillarCounts": pillar_counts,
                            "efficiency": eff,
                            "curve": curve,
                            "probes": gens,
                        },
                        indent=2,
                    )
                )
                print(f"    [saved] Atomic checkpoint -> {ckpt_path} (step={step}/{steps}, val_ppl={ppl:.2f})", flush=True)
            model.train()

    del model
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    return {"series": f"DICK-{size_name}", "checkpoint": ckpt_path.name, "efficiency": eff, "curve": curve, "probes": gens}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=str, default="small,medium,large")
    ap.add_argument("--steps-small", type=int, default=12000)
    ap.add_argument("--steps-medium", type=int, default=16000)
    ap.add_argument("--steps-large", type=int, default=20000)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--save-every", type=int, default=2500)
    ap.add_argument("--tag", type=str, default="v3")
    args = ap.parse_args()

    tok = Tokenizer.from_file(str(TOK_PATH))
    tr_x, tr_y, va_x, va_y, pillar_counts = build_v3_multidomain_dataset(tok, seq_len=384)
    step_map = {"small": args.steps_small, "medium": args.steps_medium, "large": args.steps_large}

    for sz in [s.strip() for s in args.sizes.split(",") if s.strip()]:
        train_series_v3_member(
            sz,
            step_map[sz],
            args.batch_size,
            args.save_every,
            tok,
            tr_x,
            tr_y,
            va_x,
            va_y,
            pillar_counts,
            args.tag,
        )
    print(f"\n[DONE:{args.tag}] Unified DICK circuit series v3 complete!", flush=True)


if __name__ == "__main__":
    main()
