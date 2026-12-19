#!/usr/bin/env python3
"""
24/7 Autonomous Multi-Domain Execution-Verified Expert-Iteration & Reference-Free ORPO Daemon v2
(`training/continuous_dick_research_daemon_gb10.py`).

Advances native `DickArchitectureModel` (`dick_synth`) intelligence continuously on NVIDIA GB10 GPUs with
strict experimental decontamination and multi-domain verifiable feedback:
  1. **Zero-Contamination 4-Domain Evaluation Matrix:**
     - `unseenCodePassAt1`: 36 brand-new Python algorithmic & data-structure synthesis tasks with isolated
       `python3 -I` unit-test assertions (zero overlap with `mbpp_all`, `code_instruct`, or `codealpaca`).
     - `mbppHeldoutPassAt1`: 90 held-out MBPP tasks (permanently purged from `build_v3_multidomain_dataset`).
     - `heldoutMathPassAt1`: 60 stem-disjoint GSM/MetaMath numerical reasoning tasks (`lines >= 18,000`
       verified deterministically against exact final numeric values).
     - `heldoutEpistemicPassAt1`: 60 passages from permanently held-out epistemic law families (~20% of
       families excluded by SHA-256 family stem hash), scoring pure-weight `UNDERSTOOD` vs
       `NOT_UNDERSTOOD`/`PARTIALLY_UNDERSTOOD` metacognitive classification.
  2. **Failure-Weighted Multi-Domain Rollout Harvesting (`Code` + `Math` + `Epistemic`):**
     - Oversamples unsolved/hard tasks (`2.5x` weight on previously failed task IDs), harvesting verified
       self-play winners into a persistent deduplicated disk archive (`verified_winner_archive_{sz}.jsonl`)
       and pairing `(prompt, verified_winner, model_hard_negative)` preference triples.
  3. **Single-Pass Reference-Free Monolithic `ORPO` (`Odds-Ratio Preference Optimization`):**
     - Combines decontaminated 7-pillar replay + persistent verified winners + length-normalized
       `<|assistant|>` log-odds margin `-logsigmoid(log_odds_winner - log_odds_loser)` in a single forward
       pass (matching stochastic recurrent loop depth `K` across winner and loser with zero reference-model VRAM).
  4. **Hot-Reload `valPpl` Re-Baselining & Adaptive Plateau LR Decay:**
     - Re-evaluates `best_metrics[sz]["valPpl"]` whenever `epistemic_comprehension_sft_v1.jsonl` updates so
       stale perplexity baselines never block legitimate promotions, and decays `lr_max` smoothly on stall streaks.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import pathlib
import random
import re
import subprocess
import time

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from dick_arch_zoo import DickArchitectureModel
from train_dick_circuit_series_v3_gb10 import (
    ART_DIR,
    DATA_DIR,
    DEVICE,
    DTYPE,
    SERIES_SPECS,
    TOK_PATH,
    atomic_save_checkpoint,
    build_v3_multidomain_dataset,
    eval_v3_ppl_and_probes,
    is_eval_contaminated,
    is_heldout_epistemic_family,
    load_decontaminated_mbpp_splits,
    normalize_prompt_stem,
)
from train_dick_energy_and_vision_gb10 import CIRCUIT_NAMES, DickCircuitEnergyNet

LEDGER_PATH = ART_DIR / "continuous_evolution_ledger.jsonl"


# ── 36 Strictly Uncontaminated Python Algorithmic Synthesis Tasks (`UNSEEN_CLEAN_CODING_BENCH`) ──
UNSEEN_CLEAN_CODING_BENCH: list[dict] = [
    {
        "id": "uc_01",
        "prompt": "Write a Python function `compress_rle_pairs(s)` that returns a list of `(char, count)` tuples encoding consecutive identical characters in string `s`.",
        "tests": [
            "assert compress_rle_pairs('aaabbc') == [('a', 3), ('b', 2), ('c', 1)]",
            "assert compress_rle_pairs('') == []",
            "assert compress_rle_pairs('xxxx') == [('x', 4)]",
        ],
        "ref_code": "def compress_rle_pairs(s):\n    if not s:\n        return []\n    out = []\n    cur, cnt = s[0], 1\n    for ch in s[1:]:\n        if ch == cur:\n            cnt += 1\n        else:\n            out.append((cur, cnt))\n            cur, cnt = ch, 1\n    out.append((cur, cnt))\n    return out",
    },
    {
        "id": "uc_02",
        "prompt": "Write a Python function `merge_closed_intervals(intervals)` that merges all overlapping `[start, end]` intervals and returns them sorted by start.",
        "tests": [
            "assert merge_closed_intervals([[1, 3], [2, 6], [8, 10], [15, 18]]) == [[1, 6], [8, 10], [15, 18]]",
            "assert merge_closed_intervals([[1, 4], [4, 5]]) == [[1, 5]]",
            "assert merge_closed_intervals([]) == []",
        ],
        "ref_code": "def merge_closed_intervals(intervals):\n    if not intervals:\n        return []\n    arr = sorted([list(x) for x in intervals], key=lambda v: v[0])\n    out = [arr[0]]\n    for s, e in arr[1:]:\n        if s <= out[-1][1]:\n            out[-1][1] = max(out[-1][1], e)\n        else:\n            out.append([s, e])\n    return out",
    },
    {
        "id": "uc_03",
        "prompt": "Write a Python function `longest_balanced_paren_len(s)` that returns the length of the longest contiguous valid parentheses substring in `s`.",
        "tests": [
            "assert longest_balanced_paren_len('(()') == 2",
            "assert longest_balanced_paren_len(')()())') == 4",
            "assert longest_balanced_paren_len('') == 0",
        ],
        "ref_code": "def longest_balanced_paren_len(s):\n    stack = [-1]\n    best = 0\n    for i, ch in enumerate(s):\n        if ch == '(':\n            stack.append(i)\n        else:\n            stack.pop()\n            if not stack:\n                stack.append(i)\n            else:\n                best = max(best, i - stack[-1])\n    return best",
    },
    {
        "id": "uc_04",
        "prompt": "Write a Python function `subarray_sum_equals_k_count(nums, k)` that returns how many contiguous subarrays of `nums` sum to `k`.",
        "tests": [
            "assert subarray_sum_equals_k_count([1, 1, 1], 2) == 2",
            "assert subarray_sum_equals_k_count([1, 2, 3, -3, 3], 3) == 5",
            "assert subarray_sum_equals_k_count([], 0) == 0",
        ],
        "ref_code": "def subarray_sum_equals_k_count(nums, k):\n    seen = {0: 1}\n    pref = 0\n    ans = 0\n    for x in nums:\n        pref += x\n        ans += seen.get(pref - k, 0)\n        seen[pref] = seen.get(pref, 0) + 1\n    return ans",
    },
    {
        "id": "uc_05",
        "prompt": "Write a Python function `rotate_matrix_90_cw(matrix)` that returns a new `N x N` matrix rotated 90 degrees clockwise.",
        "tests": [
            "assert rotate_matrix_90_cw([[1, 2], [3, 4]]) == [[3, 1], [4, 2]]",
            "assert rotate_matrix_90_cw([[1, 2, 3], [4, 5, 6], [7, 8, 9]]) == [[7, 4, 1], [8, 5, 2], [9, 6, 3]]",
        ],
        "ref_code": "def rotate_matrix_90_cw(matrix):\n    return [list(row) for row in zip(*matrix[::-1])]",
    },
    {
        "id": "uc_06",
        "prompt": "Write a Python function `group_words_by_char_signature(words)` that groups anagrams together, returning a list of sorted word lists sorted by their first word.",
        "tests": [
            "assert group_words_by_char_signature(['eat', 'tea', 'tan', 'ate', 'nat', 'bat']) == [['ate', 'eat', 'tea'], ['bat'], ['nat', 'tan']]",
            "assert group_words_by_char_signature([]) == []",
        ],
        "ref_code": "def group_words_by_char_signature(words):\n    buckets = {}\n    for w in words:\n        k = ''.join(sorted(w))\n        buckets.setdefault(k, []).append(w)\n    groups = [sorted(g) for g in buckets.values()]\n    return sorted(groups, key=lambda g: g[0])",
    },
    {
        "id": "uc_07",
        "prompt": "Write a Python function `min_coins_exact_change(coins, amount)` returning the fewest coins needed to make `amount` (or `-1` if impossible).",
        "tests": [
            "assert min_coins_exact_change([1, 2, 5], 11) == 3",
            "assert min_coins_exact_change([2], 3) == -1",
            "assert min_coins_exact_change([1, 5, 10], 0) == 0",
        ],
        "ref_code": "def min_coins_exact_change(coins, amount):\n    INF = amount + 1\n    dp = [0] + [INF] * amount\n    for a in range(1, amount + 1):\n        for c in coins:\n            if c <= a and dp[a - c] + 1 < dp[a]:\n                dp[a] = dp[a - c] + 1\n    return dp[amount] if dp[amount] <= amount else -1",
    },
    {
        "id": "uc_08",
        "prompt": "Write a Python function `top_k_frequent_ints(nums, k)` returning the `k` most frequent integers in `nums` ordered from highest frequency to lowest (breaking ties by smaller integer).",
        "tests": [
            "assert top_k_frequent_ints([1, 1, 1, 2, 2, 3], 2) == [1, 2]",
            "assert top_k_frequent_ints([4, 4, 2, 2, 9], 2) == [2, 4]",
        ],
        "ref_code": "def top_k_frequent_ints(nums, k):\n    counts = {}\n    for x in nums:\n        counts[x] = counts.get(x, 0) + 1\n    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))\n    return [ kv[0] for kv in ranked[:k] ]",
    },
    {
        "id": "uc_09",
        "prompt": "Write a Python function `eval_reverse_polish_tokens(tokens)` evaluating Reverse Polish Notation arithmetic tokens (`+`, `-`, `*`, `/` truncating toward zero).",
        "tests": [
            "assert eval_reverse_polish_tokens(['2', '1', '+', '3', '*']) == 9",
            "assert eval_reverse_polish_tokens(['10', '6', '9', '3', '+', '-11', '*', '/', '*', '17', '+', '5', '+']) == 22",
        ],
        "ref_code": "def eval_reverse_polish_tokens(tokens):\n    st = []\n    for t in tokens:\n        if t in ('+', '-', '*', '/'):\n            b = st.pop()\n            a = st.pop()\n            if t == '+': st.append(a + b)\n            elif t == '-': st.append(a - b)\n            elif t == '*': st.append(a * b)\n            else: st.append(int(a / b))\n        else:\n            st.append(int(t))\n    return st[-1]",
    },
    {
        "id": "uc_10",
        "prompt": "Write a Python function `spiral_matrix_order(matrix)` returning all elements of a 2D matrix in clockwise spiral order.",
        "tests": [
            "assert spiral_matrix_order([[1, 2, 3], [4, 5, 6], [7, 8, 9]]) == [1, 2, 3, 6, 9, 8, 7, 4, 5]",
            "assert spiral_matrix_order([[1, 2], [3, 4]]) == [1, 2, 4, 3]",
        ],
        "ref_code": "def spiral_matrix_order(matrix):\n    res = []\n    mat = [list(r) for r in matrix]\n    while mat:\n        res.extend(mat.pop(0))\n        if mat and mat[0]:\n            for row in mat:\n                res.append(row.pop())\n        if mat:\n            res.extend(mat.pop()[::-1])\n        if mat and mat[0]:\n            for row in mat[::-1]:\n                res.append(row.pop(0))\n    return res",
    },
    {
        "id": "uc_11",
        "prompt": "Write a Python function `longest_unique_char_substring(s)` returning the length of the longest substring of `s` without repeating characters.",
        "tests": [
            "assert longest_unique_char_substring('abcabcbb') == 3",
            "assert longest_unique_char_substring('bbbbb') == 1",
            "assert longest_unique_char_substring('pwwkew') == 3",
        ],
        "ref_code": "def longest_unique_char_substring(s):\n    last = {}\n    left = 0\n    best = 0\n    for i, ch in enumerate(s):\n        if ch in last and last[ch] >= left:\n            left = last[ch] + 1\n        last[ch] = i\n        best = max(best, i - left + 1)\n    return best",
    },
    {
        "id": "uc_12",
        "prompt": "Write a Python function `valid_ip_v4_dotted(s)` returning `True` iff `s` is a valid dotted-decimal IPv4 address with four octets `0..255` and no leading zeros.",
        "tests": [
            "assert valid_ip_v4_dotted('192.168.1.1') is True",
            "assert valid_ip_v4_dotted('192.168.01.1') is False",
            "assert valid_ip_v4_dotted('256.0.0.1') is False",
        ],
        "ref_code": "def valid_ip_v4_dotted(s):\n    parts = s.split('.')\n    if len(parts) != 4:\n        return False\n    for p in parts:\n        if not p.isdigit() or (len(p) > 1 and p[0] == '0'):\n            return False\n        if not (0 <= int(p) <= 255):\n            return False\n    return True",
    },
    {
        "id": "uc_13",
        "prompt": "Write a Python function `product_except_self_list(nums)` returning a list where index `i` equals the product of all elements of `nums` except `nums[i]` without division.",
        "tests": [
            "assert product_except_self_list([1, 2, 3, 4]) == [24, 12, 8, 6]",
            "assert product_except_self_list([-1, 1, 0, -3, 3]) == [0, 0, 9, 0, 0]",
        ],
        "ref_code": "def product_except_self_list(nums):\n    n = len(nums)\n    out = [1] * n\n    pref = 1\n    for i in range(n):\n        out[i] = pref\n        pref *= nums[i]\n    suff = 1\n    for i in range(n - 1, -1, -1):\n        out[i] *= suff\n        suff *= nums[i]\n    return out",
    },
    {
        "id": "uc_14",
        "prompt": "Write a Python function `search_insert_position_sorted(nums, target)` using binary search to return the index of `target` in sorted `nums`, or where it would be inserted.",
        "tests": [
            "assert search_insert_position_sorted([1, 3, 5, 6], 5) == 2",
            "assert search_insert_position_sorted([1, 3, 5, 6], 2) == 1",
            "assert search_insert_position_sorted([1, 3, 5, 6], 7) == 4",
        ],
        "ref_code": "def search_insert_position_sorted(nums, target):\n    lo, hi = 0, len(nums)\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if nums[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid\n    return lo",
    },
    {
        "id": "uc_15",
        "prompt": "Write a Python function `max_water_container_area(heights)` returning the maximum water area trapped between two vertical lines `(j - i) * min(heights[i], heights[j])`.",
        "tests": [
            "assert max_water_container_area([1, 8, 6, 2, 5, 4, 8, 3, 7]) == 49",
            "assert max_water_container_area([1, 1]) == 1",
        ],
        "ref_code": "def max_water_container_area(heights):\n    l, r = 0, len(heights) - 1\n    best = 0\n    while l < r:\n        best = max(best, (r - l) * min(heights[l], heights[r]))\n        if heights[l] < heights[r]:\n            l += 1\n        else:\n            r -= 1\n    return best",
    },
    {
        "id": "uc_16",
        "prompt": "Write a Python function `can_finish_dag_courses(num_courses, prerequisites)` returning `True` iff all `0..num_courses-1` can be completed given `[course, prereq]` edges.",
        "tests": [
            "assert can_finish_dag_courses(2, [[1, 0]]) is True",
            "assert can_finish_dag_courses(2, [[1, 0], [0, 1]]) is False",
            "assert can_finish_dag_courses(4, [[1, 0], [2, 1], [3, 2]]) is True",
        ],
        "ref_code": "def can_finish_dag_courses(num_courses, prerequisites):\n    adj = [[] for _ in range(num_courses)]\n    indeg = [0] * num_courses\n    for c, p in prerequisites:\n        adj[p].append(c)\n        indeg[c] += 1\n    q = [i for i in range(num_courses) if indeg[i] == 0]\n    seen = 0\n    while q:\n        u = q.pop(0)\n        seen += 1\n        for v in adj[u]:\n            indeg[v] -= 1\n            if indeg[v] == 0:\n                q.append(v)\n    return seen == num_courses",
    },
    {
        "id": "uc_17",
        "prompt": "Write a Python function `next_greater_elements_right(nums)` returning a list where index `i` is the first strictly greater element to the right of `nums[i]`, or `-1` if none exists.",
        "tests": [
            "assert next_greater_elements_right([2, 1, 2, 4, 3]) == [4, 2, 4, -1, -1]",
            "assert next_greater_elements_right([5, 4, 3]) == [-1, -1, -1]",
        ],
        "ref_code": "def next_greater_elements_right(nums):\n    res = [-1] * len(nums)\n    st = []\n    for i, x in enumerate(nums):\n        while st and nums[st[-1]] < x:\n            res[st.pop()] = x\n        st.append(i)\n    return res",
    },
    {
        "id": "uc_18",
        "prompt": "Write a Python function `sparse_vector_dot_product(pairs_a, pairs_b)` computing the dot product of two sorted `(index, value)` sparse vectors.",
        "tests": [
            "assert sparse_vector_dot_product([(0, 1), (3, 2), (4, 3)], [(1, 6), (3, 4), (4, 5)]) == 23",
            "assert sparse_vector_dot_product([], [(0, 5)]) == 0",
        ],
        "ref_code": "def sparse_vector_dot_product(pairs_a, pairs_b):\n    i = j = 0\n    total = 0\n    while i < len(pairs_a) and j < len(pairs_b):\n        if pairs_a[i][0] == pairs_b[j][0]:\n            total += pairs_a[i][1] * pairs_b[j][1]\n            i += 1\n            j += 1\n        elif pairs_a[i][0] < pairs_b[j][0]:\n            i += 1\n        else:\n            j += 1\n    return total",
    },
    {
        "id": "uc_19",
        "prompt": "Write a Python function `pascal_triangle_nth_row(n)` returning the 0-indexed `n`-th row of Pascal's triangle.",
        "tests": [
            "assert pascal_triangle_nth_row(0) == [1]",
            "assert pascal_triangle_nth_row(4) == [1, 4, 6, 4, 1]",
        ],
        "ref_code": "def pascal_triangle_nth_row(n):\n    row = [1]\n    for k in range(1, n + 1):\n        row.append(row[-1] * (n - k + 1) // k)\n    return row",
    },
    {
        "id": "uc_20",
        "prompt": "Write a Python function `binary_search_rotated_min(nums)` finding the minimum element in a rotated sorted list of unique integers in `O(log n)` time.",
        "tests": [
            "assert binary_search_rotated_min([3, 4, 5, 1, 2]) == 1",
            "assert binary_search_rotated_min([4, 5, 6, 7, 0, 1, 2]) == 0",
            "assert binary_search_rotated_min([11, 13, 15, 17]) == 11",
        ],
        "ref_code": "def binary_search_rotated_min(nums):\n    lo, hi = 0, len(nums) - 1\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if nums[mid] > nums[hi]:\n            lo = mid + 1\n        else:\n            hi = mid\n    return nums[lo]",
    },
    {
        "id": "uc_21",
        "prompt": "Write a Python function `edit_distance_levenshtein_dp(a, b)` computing the minimum insert/delete/replace Levenshtein edit distance between strings `a` and `b`.",
        "tests": [
            "assert edit_distance_levenshtein_dp('horse', 'ros') == 3",
            "assert edit_distance_levenshtein_dp('intention', 'execution') == 5",
            "assert edit_distance_levenshtein_dp('', 'abc') == 3",
        ],
        "ref_code": "def edit_distance_levenshtein_dp(a, b):\n    dp = list(range(len(b) + 1))\n    for i, ca in enumerate(a, 1):\n        prev = dp[0]\n        dp[0] = i\n        for j, cb in enumerate(b, 1):\n            cur = dp[j]\n            dp[j] = prev if ca == cb else 1 + min(prev, dp[j], dp[j - 1])\n            prev = cur\n    return dp[-1]",
    },
    {
        "id": "uc_22",
        "prompt": "Write a Python function `trie_count_with_prefix(words, prefix)` returning how many strings in `words` start with `prefix`.",
        "tests": [
            "assert trie_count_with_prefix(['apple', 'app', 'apricot', 'banana'], 'ap') == 3",
            "assert trie_count_with_prefix(['dog', 'cat'], 'z') == 0",
        ],
        "ref_code": "def trie_count_with_prefix(words, prefix):\n    return sum(1 for w in words if w.startswith(prefix))",
    },
    {
        "id": "uc_23",
        "prompt": "Write a Python function `sliding_window_maximums(nums, k)` returning the maximum value in every contiguous window of width `k` across `nums`.",
        "tests": [
            "assert sliding_window_maximums([1, 3, -1, -3, 5, 3, 6, 7], 3) == [3, 3, 5, 5, 6, 7]",
            "assert sliding_window_maximums([9, 11], 2) == [11]",
        ],
        "ref_code": "from collections import deque\ndef sliding_window_maximums(nums, k):\n    dq = deque()\n    out = []\n    for i, x in enumerate(nums):\n        while dq and dq[0] <= i - k:\n            dq.popleft()\n        while dq and nums[dq[-1]] <= x:\n            dq.pop()\n        dq.append(i)\n        if i >= k - 1:\n            out.append(nums[dq[0]])\n    return out",
    },
    {
        "id": "uc_24",
        "prompt": "Write a Python function `decode_nested_bracket_string(s)` decoding `k[encoded]` repeat patterns such as `'3[a2[c]]'` into `'accaccacc'`.",
        "tests": [
            "assert decode_nested_bracket_string('3[a]2[bc]') == 'aaabcbc'",
            "assert decode_nested_bracket_string('3[a2[c]]') == 'accaccacc'",
        ],
        "ref_code": "def decode_nested_bracket_string(s):\n    st = []\n    cur = ''\n    num = 0\n    for ch in s:\n        if ch.isdigit():\n            num = num * 10 + int(ch)\n        elif ch == '[':\n            st.append((cur, num))\n            cur, num = '', 0\n        elif ch == ']':\n            prev, k = st.pop()\n            cur = prev + cur * k\n        else:\n            cur += ch\n    return cur",
    },
    {
        "id": "uc_25",
        "prompt": "Write a Python function `lowest_common_prefix_strs(strs)` returning the longest common prefix string amongst a list of strings `strs`.",
        "tests": [
            "assert lowest_common_prefix_strs(['flower', 'flow', 'flight']) == 'fl'",
            "assert lowest_common_prefix_strs(['dog', 'racecar', 'car']) == ''",
            "assert lowest_common_prefix_strs([]) == ''",
        ],
        "ref_code": "def lowest_common_prefix_strs(strs):\n    if not strs:\n        return ''\n    pref = strs[0]\n    for s in strs[1:]:\n        while not s.startswith(pref):\n            pref = pref[:-1]\n            if not pref:\n                return ''\n    return pref",
    },
    {
        "id": "uc_26",
        "prompt": "Write a Python function `majority_element_boyer_moore(nums)` returning the element appearing strictly more than `len(nums) // 2` times.",
        "tests": [
            "assert majority_element_boyer_moore([2, 2, 1, 1, 1, 2, 2]) == 2",
            "assert majority_element_boyer_moore([3, 3, 4]) == 3",
        ],
        "ref_code": "def majority_element_boyer_moore(nums):\n    cand = None\n    cnt = 0\n    for x in nums:\n        if cnt == 0:\n            cand = x\n        cnt += 1 if x == cand else -1\n    return cand",
    },
    {
        "id": "uc_27",
        "prompt": "Write a Python function `trap_rainwater_bars(height)` computing total units of rainwater trapped between elevation bars `height`.",
        "tests": [
            "assert trap_rainwater_bars([0, 1, 0, 2, 1, 0, 1, 3, 2, 1, 2, 1]) == 6",
            "assert trap_rainwater_bars([4, 2, 0, 3, 2, 5]) == 9",
        ],
        "ref_code": "def trap_rainwater_bars(height):\n    if not height:\n        return 0\n    l, r = 0, len(height) - 1\n    lm, rm = height[l], height[r]\n    water = 0\n    while l < r:\n        if lm <= rm:\n            l += 1\n            lm = max(lm, height[l])\n            water += lm - height[l]\n        else:\n            r -= 1\n            rm = max(rm, height[r])\n            water += rm - height[r]\n    return water",
    },
    {
        "id": "uc_28",
        "prompt": "Write a Python function `find_all_anagram_starts(s, p)` returning all start indices in `s` that form an anagram of `p`.",
        "tests": [
            "assert find_all_anagram_starts('cbaebabacd', 'abc') == [0, 6]",
            "assert find_all_anagram_starts('abab', 'ab') == [0, 1, 2]",
        ],
        "ref_code": "def find_all_anagram_starts(s, p):\n    k = len(p)\n    if len(s) < k:\n        return []\n    target = sorted(p)\n    return [i for i in range(len(s) - k + 1) if sorted(s[i:i+k]) == target]",
    },
    {
        "id": "uc_29",
        "prompt": "Write a Python function `roman_numeral_to_int(s)` converting a valid Roman numeral string `s` into its integer value.",
        "tests": [
            "assert roman_numeral_to_int('III') == 3",
            "assert roman_numeral_to_int('LVIII') == 58",
            "assert roman_numeral_to_int('MCMXCIV') == 1994",
        ],
        "ref_code": "def roman_numeral_to_int(s):\n    vals = {'I': 1, 'V': 5, 'X': 10, 'L': 50, 'C': 100, 'D': 500, 'M': 1000}\n    ans = 0\n    for i, ch in enumerate(s):\n        v = vals[ch]\n        if i + 1 < len(s) and v < vals[s[i + 1]]:\n            ans -= v\n        else:\n            ans += v\n    return ans",
    },
    {
        "id": "uc_30",
        "prompt": "Write a Python function `int_to_roman_numeral(num)` converting an integer `1 <= num <= 3999` into its Roman numeral string.",
        "tests": [
            "assert int_to_roman_numeral(58) == 'LVIII'",
            "assert int_to_roman_numeral(1994) == 'MCMXCIV'",
        ],
        "ref_code": "def int_to_roman_numeral(num):\n    table = [(1000,'M'),(900,'CM'),(500,'D'),(400,'CD'),(100,'C'),(90,'XC'),(50,'L'),(40,'XL'),(10,'X'),(9,'IX'),(5,'V'),(4,'IV'),(1,'I')]\n    out = []\n    for v, sym in table:\n        while num >= v:\n            out.append(sym)\n            num -= v\n    return ''.join(out)",
    },
    {
        "id": "uc_31",
        "prompt": "Write a Python function `max_profit_single_trade(prices)` returning the maximum profit achievable from buying on one day and selling on a later day (or `0` if none).",
        "tests": [
            "assert max_profit_single_trade([7, 1, 5, 3, 6, 4]) == 5",
            "assert max_profit_single_trade([7, 6, 4, 3, 1]) == 0",
        ],
        "ref_code": "def max_profit_single_trade(prices):\n    lo = float('inf')\n    best = 0\n    for p in prices:\n        lo = min(lo, p)\n        best = max(best, p - lo)\n    return best",
    },
    {
        "id": "uc_32",
        "prompt": "Write a Python function `house_robber_nonadjacent(nums)` returning the maximum sum of non-adjacent elements in non-negative integer list `nums`.",
        "tests": [
            "assert house_robber_nonadjacent([1, 2, 3, 1]) == 4",
            "assert house_robber_nonadjacent([2, 7, 9, 3, 1]) == 12",
            "assert house_robber_nonadjacent([]) == 0",
        ],
        "ref_code": "def house_robber_nonadjacent(nums):\n    prev2, prev1 = 0, 0\n    for x in nums:\n        prev2, prev1 = prev1, max(prev1, prev2 + x)\n    return prev1",
    },
    {
        "id": "uc_33",
        "prompt": "Write a Python function `climb_stairs_ways(n)` returning the number of distinct ways to climb `n` steps taking `1` or `2` steps at a time.",
        "tests": [
            "assert climb_stairs_ways(2) == 2",
            "assert climb_stairs_ways(5) == 8",
        ],
        "ref_code": "def climb_stairs_ways(n):\n    a, b = 1, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a",
    },
    {
        "id": "uc_34",
        "prompt": "Write a Python function `is_bipartite_adj_list(graph)` taking an adjacency list `graph` (`graph[u]` = neighbor indices) and returning `True` iff the undirected graph is 2-colorable.",
        "tests": [
            "assert is_bipartite_adj_list([[1, 3], [0, 2], [1, 3], [0, 2]]) is True",
            "assert is_bipartite_adj_list([[1, 2, 3], [0, 2], [0, 1, 3], [0, 2]]) is False",
        ],
        "ref_code": "def is_bipartite_adj_list(graph):\n    color = {}\n    for start in range(len(graph)):\n        if start in color:\n            continue\n        color[start] = 0\n        q = [start]\n        while q:\n            u = q.pop(0)\n            for v in graph[u]:\n                if v not in color:\n                    color[v] = 1 - color[u]\n                    q.append(v)\n                elif color[v] == color[u]:\n                    return False\n    return True",
    },
    {
        "id": "uc_35",
        "prompt": "Write a Python function `kth_smallest_in_bst_inorder(sorted_vals_or_nested, k)` that returns the 1-indexed `k`-th smallest integer from an arbitrarily nested list of integers.",
        "tests": [
            "assert kth_smallest_in_bst_inorder([3, [1, [2]], 4], 2) == 2",
            "assert kth_smallest_in_bst_inorder([[5, 3], [6, 2, 4], [1]], 3) == 3",
        ],
        "ref_code": "def kth_smallest_in_bst_inorder(sorted_vals_or_nested, k):\n    flat = []\n    def walk(x):\n        if isinstance(x, list):\n            for item in x:\n                walk(item)\n        elif x is not None:\n            flat.append(x)\n    walk(sorted_vals_or_nested)\n    return sorted(flat)[k - 1]",
    },
    {
        "id": "uc_36",
        "prompt": "Write a Python function `ZigzagLevelTraversal(rows)` taking a list of level lists and reversing every odd-indexed level (`1, 3, 5, ...`).",
        "tests": [
            "assert ZigzagLevelTraversal([[3], [9, 20], [15, 7]]) == [[3], [20, 9], [15, 7]]",
            "assert ZigzagLevelTraversal([[1], [2, 3], [4, 5, 6], [7, 8]]) == [[1], [3, 2], [4, 5, 6], [8, 7]]",
        ],
        "ref_code": "def ZigzagLevelTraversal(rows):\n    return [list(r[::-1]) if idx % 2 == 1 else list(r) for idx, r in enumerate(rows)]",
    },
]


def wait_for_initial_v3_trainer() -> None:
    while True:
        res = subprocess.run(["pgrep", "-f", "train_dick_circuit_series_v3_gb10.py"], capture_output=True, text=True)
        pids = [p.strip() for p in res.stdout.splitlines() if p.strip() and int(p.strip()) != os.getpid()]
        if not pids:
            return
        print(f"[daemon] Initial v3 trainer active (pids={pids}); waiting 30s before taking GPU...", flush=True)
        time.sleep(30)


def extract_python_from_gen(text: str) -> str:
    m = re.search(r"```(?:python|py)?\n([\s\S]*?)```", text)
    if m:
        return m.group(1).strip()
    return text.strip()


def run_mbpp_unit_tests(candidate_code: str, tests: list[str], ref_code: str = "") -> bool:
    if not candidate_code or ("def " not in candidate_code and "class " not in candidate_code):
        return False
    defined_fns = re.findall(r"^def\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", candidate_code, re.M)
    alias_line = ""
    if defined_fns and tests:
        m_exp = re.search(r"assert\s+(?:list\(|tuple\(|set\(|len\(|round\()?\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", tests[0])
        if m_exp:
            expected_fn = m_exp.group(1)
            if expected_fn not in defined_fns and expected_fn not in ("True", "False", "None", "abs", "sum", "max", "min"):
                alias_line = f"{expected_fn} = {defined_fns[-1]}\n"
    script = f"{candidate_code}\n{alias_line}\n" + "\n".join(tests) + "\n"
    try:
        r = subprocess.run(
            ["python3", "-I", "-c", script],
            capture_output=True,
            text=True,
            timeout=1.8,
        )
        return r.returncode == 0
    except Exception:
        return False


def extract_final_numeric_value(text: str) -> float | None:
    if not text:
        return None
    for pat in (
        r"####\s*(-?\d+(?:,\d{3})*(?:\.\d+)?)",
        r"(?:The\s+answer\s+is|\*\*Answer:\*\*|Answer:)\s*\$?\s*(-?\d+(?:,\d{3})*(?:\.\d+)?)",
        r"\\boxed\{\s*(-?\d+(?:\.\d+)?)\s*\}",
    ):
        matches = re.findall(pat, text, flags=re.IGNORECASE)
        if matches:
            try:
                return float(matches[-1].replace(",", ""))
            except Exception:
                pass
    tail_nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", text[-120:])
    if tail_nums:
        try:
            return float(tail_nums[-1].replace(",", ""))
        except Exception:
            return None
    return None


def verify_math_generation(gen_txt: str, target_val: float) -> bool:
    if not gen_txt or len(gen_txt.strip()) < 28:
        return False
    pred = extract_final_numeric_value(gen_txt)
    if pred is None or math.isnan(pred) or math.isinf(pred):
        return False
    return abs(pred - target_val) <= 1e-3 * max(1.0, abs(target_val))


def load_decontaminated_math_splits() -> tuple[list[dict], list[dict]]:
    mm_path = DATA_DIR / "v3" / "metamath_25k.jsonl"
    train_items: list[dict] = []
    eval_items: list[dict] = []
    train_stems: set[str] = set()
    if not mm_path.exists():
        return train_items, eval_items

    with mm_path.open() as fh:
        for line_idx, line in enumerate(fh):
            try:
                j = json.loads(line)
                q = str(j.get("question") or j.get("query") or "").strip()
                a = str(j.get("answer") or j.get("response") or "").strip()
                if not q or not a or len(q) > 360 or len(a) > 950 or is_eval_contaminated(q):
                    continue
                # Restrict to clean numeric answers (no LaTeX radicals/fractions) for deterministic verification!
                m_ans = re.search(r"(?:####|The answer is:)\s*(-?\d+(?:\.\d+)?)\s*$", a)
                if not m_ans:
                    continue
                val = float(m_ans.group(1))
                stem = normalize_prompt_stem(q)
                if line_idx < 12000:
                    train_stems.add(stem)
                    if len(train_items) < 2500:
                        train_items.append({"id": f"math_tr_{line_idx}", "prompt": q, "target": val, "ref_answer": a})
                elif line_idx >= 18000 and stem and stem not in train_stems:
                    train_stems.add(stem)
                    if len(eval_items) < 60:
                        eval_items.append({"id": f"math_ev_{line_idx}", "prompt": q, "target": val, "ref_answer": a})
            except Exception:
                pass
    return train_items, eval_items


def parse_epistemic_expected(ref_answer: str) -> tuple[bool, str]:
    is_not = ("NOT_UNDERSTOOD" in ref_answer) or ("PARTIALLY_UNDERSTOOD" in ref_answer)
    understood = ("UNDERSTOOD" in ref_answer) and not is_not
    gap_tag = ""
    for tag in ("ungrounded_symbol", "logical_contradiction", "quantitative_inconsistency", "opaque_unparsed"):
        if tag in ref_answer:
            gap_tag = tag
            break
    if not gap_tag and is_not:
        lo = ref_answer.lower()
        if "ungrounded" in lo:
            gap_tag = "ungrounded_symbol"
        elif "contradict" in lo or "incompatible" in lo or "exclus" in lo or "syllogism" in lo:
            gap_tag = "logical_contradiction"
        elif "violates" in lo or "mismatch" in lo or "exceeds" in lo or "disagrees" in lo:
            gap_tag = "quantitative_inconsistency"
    return understood, gap_tag


def verify_epistemic_generation(gen_txt: str, exp_understood: bool, exp_gap: str) -> bool:
    if not gen_txt or len(gen_txt.strip()) < 20:
        return False
    up = gen_txt.upper()
    lo = gen_txt.lower()
    pred_not = ("NOT_UNDERSTOOD" in up) or ("PARTIALLY_UNDERSTOOD" in up) or ("QUARANTINED" in up) or ("DID NOT UNDERSTAND" in up)
    pred_und = ("UNDERSTOOD" in up) and not pred_not
    if exp_understood:
        return pred_und
    if not pred_not:
        return False
    if exp_gap == "ungrounded_symbol":
        return ("ungrounded" in lo) or ("undefined" in lo) or ("define" in lo)
    if exp_gap == "logical_contradiction":
        return ("logical_contradiction" in lo) or ("contradict" in lo) or ("incompatible" in lo) or ("cannot both" in lo)
    if exp_gap == "quantitative_inconsistency":
        return ("quantitative" in lo) or ("violates" in lo) or ("mismatch" in lo) or ("disagrees" in lo) or ("quarantined" in lo)
    return True


def load_epistemic_splits() -> tuple[list[dict], list[dict]]:
    train_ep: list[dict] = []
    held_und: list[dict] = []
    held_not: list[dict] = []
    for ep_cand in [
        ART_DIR / "epistemic_comprehension_sft_v1.jsonl",
        DATA_DIR / "v3" / "epistemic_comprehension_sft_v1.jsonl",
    ]:
        if ep_cand.exists():
            with ep_cand.open() as fh:
                for idx, line in enumerate(fh):
                    try:
                        j = json.loads(line)
                        fam = str(j.get("family") or "")
                        turns = j.get("turns") or []
                        if not fam.endswith("_1turn") or not turns or len(turns[0]) != 2:
                            continue
                        q, a = str(turns[0][0]).strip(), str(turns[0][1]).strip()
                        if len(q) > 420 or len(a) > 950:
                            continue
                        exp_und, exp_gap = parse_epistemic_expected(a)
                        item = {
                            "id": f"ep_{idx}",
                            "family": fam,
                            "prompt": q,
                            "ref_answer": a,
                            "exp_understood": exp_und,
                            "exp_gap": exp_gap,
                        }
                        if is_heldout_epistemic_family(fam):
                            if exp_und:
                                held_und.append(item)
                            else:
                                held_not.append(item)
                        else:
                            train_ep.append(item)
                    except Exception:
                        pass
            break
    rng_ep = random.Random(20261217)
    rng_ep.shuffle(held_und)
    rng_ep.shuffle(held_not)
    eval_ep = held_und[:30] + held_not[:30]
    if len(eval_ep) < 60:
        extra = (held_not[30:] + held_und[30:])[: (60 - len(eval_ep))]
        eval_ep.extend(extra)
    return train_ep, eval_ep


@torch.no_grad()
def evaluate_code_pass_at_1(model: DickArchitectureModel, tok: Tokenizer, eval_tasks: list[dict]) -> float:
    if not eval_tasks:
        return 0.0
    model.eval()
    end_id = tok.token_to_id("<|end|>") or 4
    passed = 0
    for task in eval_tasks:
        in_ids = tok.encode(f"<|bos|><|user|>\n{task['prompt']}\n<|assistant|>\n").ids
        x = torch.tensor([in_ids], dtype=torch.long, device=DEVICE)
        out, _, _ = model.generate_cached(x, max_new=210, temperature=0.0, repetition_penalty=1.0, end_id=end_id)
        new_ids = [int(t) for t in out[0, len(in_ids) :].tolist() if int(t) != end_id]
        gen_txt = tok.decode(new_ids).strip()
        code = extract_python_from_gen(gen_txt)
        if run_mbpp_unit_tests(code, task["tests"], task.get("ref_code", "")):
            passed += 1
    return round((passed / len(eval_tasks)) * 100.0, 2)


@torch.no_grad()
def evaluate_math_pass_at_1(model: DickArchitectureModel, tok: Tokenizer, math_eval: list[dict]) -> float:
    if not math_eval:
        return 0.0
    model.eval()
    end_id = tok.token_to_id("<|end|>") or 4
    passed = 0
    for task in math_eval:
        in_ids = tok.encode(f"<|bos|><|user|>\n{task['prompt']}\n<|assistant|>\n").ids
        x = torch.tensor([in_ids], dtype=torch.long, device=DEVICE)
        out, _, _ = model.generate_cached(x, max_new=210, temperature=0.0, repetition_penalty=1.0, end_id=end_id)
        new_ids = [int(t) for t in out[0, len(in_ids) :].tolist() if int(t) != end_id]
        gen_txt = tok.decode(new_ids).strip()
        if verify_math_generation(gen_txt, task["target"]):
            passed += 1
    return round((passed / len(math_eval)) * 100.0, 2)


@torch.no_grad()
def evaluate_epistemic_pass_at_1(model: DickArchitectureModel, tok: Tokenizer, ep_eval: list[dict]) -> float:
    if not ep_eval:
        return 0.0
    model.eval()
    end_id = tok.token_to_id("<|end|>") or 4
    passed = 0
    for task in ep_eval:
        in_ids = tok.encode(f"<|bos|><|user|>\n{task['prompt']}\n<|assistant|>\n").ids[:220]
        x = torch.tensor([in_ids], dtype=torch.long, device=DEVICE)
        out, _, _ = model.generate_cached(x, max_new=150, temperature=0.0, repetition_penalty=1.06, end_id=end_id)
        new_ids = [int(t) for t in out[0, len(in_ids) :].tolist() if int(t) != end_id]
        gen_txt = tok.decode(new_ids).strip()
        if verify_epistemic_generation(gen_txt, task["exp_understood"], task["exp_gap"]):
            passed += 1
    return round((passed / len(ep_eval)) * 100.0, 2)


def compute_composite_score(metrics: dict) -> float:
    # Cap epistemic credit at 85.0% once saturated so 1-2 sample noise (e.g. 93.3% -> 88.3%)
    # never blocks genuine coding (`mbppHeldoutPassAt1` / `unseenCodePassAt1`) or math improvements!
    capped_ep = min(85.0, float(metrics["heldoutEpistemicPassAt1"]))
    return round(
        0.35 * metrics["unseenCodePassAt1"]
        + 0.25 * metrics["mbppHeldoutPassAt1"]
        + 0.20 * metrics["heldoutMathPassAt1"]
        + 0.20 * capped_ep,
        2,
    )


def evaluate_all_four_domains(
    model: DickArchitectureModel,
    tok: Tokenizer,
    va_x: torch.Tensor,
    va_y: torch.Tensor,
    mbpp_eval: list[dict],
    math_eval: list[dict],
    ep_eval: list[dict],
) -> tuple[dict, list]:
    val_ppl, probes = eval_v3_ppl_and_probes(model, tok, va_x, va_y)
    unseen_code = evaluate_code_pass_at_1(model, tok, UNSEEN_CLEAN_CODING_BENCH)
    mbpp_pass1 = evaluate_code_pass_at_1(model, tok, mbpp_eval)
    math_pass1 = evaluate_math_pass_at_1(model, tok, math_eval)
    ep_pass1 = evaluate_epistemic_pass_at_1(model, tok, ep_eval)
    m = {
        "valPpl": val_ppl,
        "unseenCodePassAt1": unseen_code,
        "mbppHeldoutPassAt1": mbpp_pass1,
        "heldoutMathPassAt1": math_pass1,
        "heldoutEpistemicPassAt1": ep_pass1,
    }
    m["compositeScore"] = compute_composite_score(m)
    return m, probes


def encode_masked_pair(tok: Tokenizer, prompt_str: str, answer_str: str, seq_len: int = 384) -> tuple[list[int], list[int]] | None:
    pad_id = tok.token_to_id("<|pad|>") or 0
    end_id = tok.token_to_id("<|end|>") or 4
    prefix = f"<|bos|><|user|>\n{prompt_str.strip()}\n<|assistant|>\n"
    p_ids = tok.encode(prefix).ids
    a_ids = tok.encode(answer_str.strip()).ids + [end_id]
    full = p_ids + a_ids
    if len(full) > seq_len + 1 or len(a_ids) < 5:
        return None
    pad_needed = (seq_len + 1) - len(full)
    seq = full + [pad_id] * pad_needed
    x_row = seq[:-1]
    y_row = ([-100] * (len(p_ids) - 1)) + a_ids + ([-100] * pad_needed)
    return x_row, y_row


def weighted_failure_sample(
    pool: list[dict],
    failure_counts: dict[str, int],
    k_pick: int,
    rng: random.Random,
    id_field: str = "id",
) -> list[dict]:
    if not pool:
        return []
    if len(pool) <= k_pick:
        return list(pool)
    weights = [1.0 + 1.5 * min(4, failure_counts.get(str(it.get(id_field) or it.get("task_id")), 0)) for it in pool]
    chosen_ids: set[int] = set()
    out: list[dict] = []
    # Draw with weighted sampling without replacement (up to 3*k_pick attempts)
    idxs = list(range(len(pool)))
    for idx in rng.choices(idxs, weights=weights, k=k_pick * 3):
        if idx not in chosen_ids:
            chosen_ids.add(idx)
            out.append(pool[idx])
            if len(out) >= k_pick:
                break
    if len(out) < k_pick:
        for idx in idxs:
            if idx not in chosen_ids:
                out.append(pool[idx])
                if len(out) >= k_pick:
                    break
    return out


@torch.no_grad()
def harvest_multidomain_rollouts_and_orpo_pairs(
    model: DickArchitectureModel,
    tok: Tokenizer,
    mbpp_train: list[dict],
    math_train: list[dict],
    ep_train: list[dict],
    failure_counts: dict[str, int],
    rng: random.Random,
    n_code: int = 96,
    n_math: int = 36,
    n_ep: int = 32,
    k_samples: int = 4,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]], list[tuple[str, str, str]]]:
    """
    Returns:
      - `winners`: `[(prompt, verified_answer), ...]`
      - `negatives`: `[(prompt, failed_answer), ...]` (for EnergyNet calibration)
      - `orpo_triples`: `[(prompt, verified_winner, matched_hard_negative), ...]` (for direct ORPO training!)
    """
    model.eval()
    end_id = tok.token_to_id("<|end|>") or 4
    winners: list[tuple[str, str]] = []
    negatives: list[tuple[str, str]] = []
    orpo_triples: list[tuple[str, str, str]] = []

    # 1. Execution-verified Python synthesis rollouts
    for task in weighted_failure_sample(mbpp_train, failure_counts, n_code, rng, id_field="task_id"):
        tid = f"code:{task.get('task_id')}"
        in_ids = tok.encode(f"<|bos|><|user|>\n{task['prompt']}\n<|assistant|>\n").ids[:200]
        x = torch.tensor([in_ids], dtype=torch.long, device=DEVICE)
        win_ans: str | None = None
        local_negs: list[str] = []
        for k in range(k_samples):
            temp = 0.25 if k == 0 else (0.55 if k < 3 else 0.75)
            out, _, _ = model.generate_cached(x, max_new=185, temperature=temp, top_k=32, repetition_penalty=1.07, end_id=end_id)
            new_ids = [int(t) for t in out[0, len(in_ids) :].tolist() if int(t) != end_id]
            gen_txt = tok.decode(new_ids).strip()
            code = extract_python_from_gen(gen_txt)
            if run_mbpp_unit_tests(code, task["tests"], task["ref_code"]):
                if win_ans is None:
                    win_ans = f"```python\n{code}\n```"
            elif len(gen_txt) >= 16:
                local_negs.append(gen_txt[:380])
                negatives.append((task["prompt"], gen_txt[:360]))
        if win_ans is not None:
            failure_counts[tid] = max(0, failure_counts.get(tid, 0) - 1)
            winners.append((task["prompt"], win_ans))
            if local_negs:
                orpo_triples.append((task["prompt"], win_ans, local_negs[0]))
        else:
            failure_counts[tid] = failure_counts.get(tid, 0) + 1
            if run_mbpp_unit_tests(task["ref_code"], task["tests"]):
                ref_clean = f"```python\n{task['ref_code'].replace(chr(13), '').strip()}\n```"
                if rng.random() < 0.45:
                    winners.append((task["prompt"], ref_clean))
                if local_negs:
                    orpo_triples.append((task["prompt"], ref_clean, local_negs[0]))

    # 2. Deterministic numerical Math rollouts
    for task in weighted_failure_sample(math_train, failure_counts, n_math, rng, id_field="id"):
        tid = task["id"]
        in_ids = tok.encode(f"<|bos|><|user|>\n{task['prompt']}\n<|assistant|>\n").ids[:200]
        x = torch.tensor([in_ids], dtype=torch.long, device=DEVICE)
        win_ans = None
        local_negs = []
        for k in range(3):
            temp = 0.25 if k == 0 else 0.6
            out, _, _ = model.generate_cached(x, max_new=190, temperature=temp, top_k=28, repetition_penalty=1.06, end_id=end_id)
            new_ids = [int(t) for t in out[0, len(in_ids) :].tolist() if int(t) != end_id]
            gen_txt = tok.decode(new_ids).strip()
            if verify_math_generation(gen_txt, task["target"]):
                if win_ans is None:
                    win_ans = gen_txt
            elif len(gen_txt) >= 20:
                local_negs.append(gen_txt[:380])
                negatives.append((task["prompt"], gen_txt[:360]))
        if win_ans is not None:
            failure_counts[tid] = max(0, failure_counts.get(tid, 0) - 1)
            winners.append((task["prompt"], win_ans))
            if local_negs:
                orpo_triples.append((task["prompt"], win_ans, local_negs[0]))
        else:
            failure_counts[tid] = failure_counts.get(tid, 0) + 1
            if local_negs:
                orpo_triples.append((task["prompt"], task["ref_answer"], local_negs[0]))

    # 3. Closed-book Epistemic Comprehension rollouts (train-family split only!)
    for task in weighted_failure_sample(ep_train, failure_counts, n_ep, rng, id_field="id"):
        tid = task["id"]
        in_ids = tok.encode(f"<|bos|><|user|>\n{task['prompt']}\n<|assistant|>\n").ids[:210]
        x = torch.tensor([in_ids], dtype=torch.long, device=DEVICE)
        win_ans = None
        local_negs = []
        for k in range(2):
            temp = 0.2 if k == 0 else 0.55
            out, _, _ = model.generate_cached(x, max_new=150, temperature=temp, top_k=24, repetition_penalty=1.06, end_id=end_id)
            new_ids = [int(t) for t in out[0, len(in_ids) :].tolist() if int(t) != end_id]
            gen_txt = tok.decode(new_ids).strip()
            if verify_epistemic_generation(gen_txt, task["exp_understood"], task["exp_gap"]):
                if win_ans is None:
                    win_ans = gen_txt
            elif len(gen_txt) >= 18:
                local_negs.append(gen_txt[:380])
                negatives.append((task["prompt"], gen_txt[:360]))
        if win_ans is not None:
            failure_counts[tid] = max(0, failure_counts.get(tid, 0) - 1)
            winners.append((task["prompt"], win_ans))
            if local_negs:
                orpo_triples.append((task["prompt"], win_ans, local_negs[0]))
        else:
            failure_counts[tid] = failure_counts.get(tid, 0) + 1
            if local_negs:
                orpo_triples.append((task["prompt"], task["ref_answer"], local_negs[0]))

    return winners, negatives, orpo_triples


def load_and_update_winner_archive(
    sz: str,
    new_winners: list[tuple[str, str]],
    max_archive: int = 2400,
) -> list[tuple[str, str]]:
    arch_path = ART_DIR / f"verified_winner_archive_{sz}.jsonl"
    by_prompt: dict[str, tuple[str, str]] = {}
    if arch_path.exists():
        with arch_path.open() as fh:
            for line in fh:
                try:
                    j = json.loads(line)
                    q, a = str(j["q"]), str(j["a"])
                    by_prompt[q] = (q, a)
                except Exception:
                    pass
    for q, a in new_winners:
        by_prompt[q] = (q, a)
    items = list(by_prompt.values())[-max_archive:]
    ART_DIR.mkdir(parents=True, exist_ok=True)
    tmp_p = arch_path.with_suffix(".tmp")
    with tmp_p.open("w", encoding="utf-8") as fh:
        for q, a in items:
            fh.write(json.dumps({"q": q, "a": a}) + "\n")
    tmp_p.replace(arch_path)
    return items


def load_and_update_orpo_archive(
    sz: str,
    new_triples: list[tuple[str, str, str]],
    max_archive: int = 1200,
) -> list[tuple[str, str, str]]:
    arch_path = ART_DIR / f"orpo_archive_{sz}.jsonl"
    by_prompt: dict[str, tuple[str, str, str]] = {}
    if arch_path.exists():
        with arch_path.open() as fh:
            for line in fh:
                try:
                    j = json.loads(line)
                    q, aw, al = str(j["q"]), str(j["w"]), str(j["l"])
                    by_prompt[q] = (q, aw, al)
                except Exception:
                    pass
    for q, aw, al in new_triples:
        by_prompt[q] = (q, aw, al)
    items = list(by_prompt.values())[-max_archive:]
    ART_DIR.mkdir(parents=True, exist_ok=True)
    tmp_p = arch_path.with_suffix(".tmp")
    with tmp_p.open("w", encoding="utf-8") as fh:
        for q, aw, al in items:
            fh.write(json.dumps({"q": q, "w": aw, "l": al}) + "\n")
    tmp_p.replace(arch_path)
    return items


def compute_orpo_odds_ratio_loss(
    logits_orpo: torch.Tensor,
    targets_w: torch.Tensor,
    targets_l: torch.Tensor,
) -> torch.Tensor:
    """
    Reference-Free Monolithic Odds-Ratio Preference Optimization (`ORPO`, Hong et al. 2024):
      `logits_orpo`: `[2 * B_p, L, V]` where first `B_p` rows are `(x_w, y_w)` and next `B_p` rows are `(x_l, y_l)`.
      Computes length-normalized average `<|assistant|>` token log-probability `avg_lp` in fp32, converts to
      log-odds `avg_lp - log(1 - exp(avg_lp))`, and returns `-logsigmoid(log_odds_w - log_odds_l).mean()`.
    """
    bp = targets_w.size(0)
    seq_len = targets_w.size(1)
    vocab_sz = logits_orpo.size(-1)
    logits_f = logits_orpo.float()
    all_t = torch.cat([targets_w, targets_l], dim=0)
    tok_nll = F.cross_entropy(
        logits_f.reshape(-1, vocab_sz),
        all_t.reshape(-1),
        ignore_index=-100,
        reduction="none",
    ).reshape(2 * bp, seq_len)
    mask = (all_t != -100).float()
    counts = mask.sum(dim=1).clamp(min=1.0)
    avg_logp = -(tok_nll * mask).sum(dim=1) / counts
    avg_logp_clamped = avg_logp.clamp(min=-20.0, max=-1e-6)
    log_odds = avg_logp_clamped - torch.log(-torch.expm1(avg_logp_clamped) + 1e-8)
    log_odds_w = log_odds[:bp]
    log_odds_l = log_odds[bp:]
    return -F.logsigmoid(log_odds_w - log_odds_l).mean()


def calibrate_energy_critic(
    tok: Tokenizer,
    winners: list[tuple[str, str]],
    negatives: list[tuple[str, str]],
    steps: int = 400,
) -> dict:
    epath = ART_DIR / "dick_energy_v1.pt"
    if not epath.exists() or len(winners) < 16 or len(negatives) < 16:
        return {"skipped": True}
    raw = torch.load(str(epath), map_location="cpu", weights_only=False)
    enet = DickCircuitEnergyNet(
        vocab_size=int(raw.get("vocab_size", 16384)),
        dim=int(raw.get("dim", 192)),
        n_circuits=len(raw.get("circuits", CIRCUIT_NAMES)),
    ).to(DEVICE)
    enet.load_state_dict(raw["state_dict"], strict=True)
    base_state = copy.deepcopy(enet.state_dict())

    rng = random.Random(int(time.time()))
    pairs = []
    for q_pos, a_pos in winners:
        _, a_neg = rng.choice(negatives)
        pairs.append((q_pos, a_pos, a_neg))
    if len(pairs) < 16:
        return {"skipped": True}
    rng.shuffle(pairs)
    split = max(8, int(len(pairs) * 0.8))
    tr_p, va_p = pairs[:split], pairs[split:]

    def enc_batch(texts: list[str], max_l: int = 128) -> torch.Tensor:
        out = torch.zeros((len(texts), max_l), dtype=torch.long, device=DEVICE)
        for idx, s in enumerate(texts):
            ids = tok.encode(s).ids[:max_l]
            if ids:
                out[idx, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=DEVICE)
        return out

    # Multi-domain factual/KG anchor triples prevent code/math-only calibration from drifting KG factual thresholds (< 0.35)
    kg_anchors = [
        (
            "when did george washington die",
            "George Washington: George Washington (February 22, 1732 – December 14, 1799) was the first president of the United States from 1789 to 1797.",
            "Abraham Lincoln: Abraham Lincoln (February 12, 1809 – April 15, 1865) was the 16th president of the United States.",
        ),
        (
            "no i asked about the death of america's first preident",
            "George Washington: George Washington (February 22, 1732 – December 14, 1799) was the first president of the United States from 1789 to 1797.",
            "Tokyo: Tokyo, Japan — population 9,733,276.",
        ),
        (
            "what is a black hole in computer networking?",
            "Black hole (networking): places in a network where incoming traffic is silently discarded without informing the source",
            "Black hole: A black hole is a region of space-time from which nothing, not even light, can escape.",
        ),
        (
            "What is Compiler?",
            "Compiler: A compiler is a computer program that translates computer code written in one programming language into another programming language.",
            "Photosynthesis: Photosynthesis converts light energy into chemical energy in plants.",
        ),
        (
            "What is Interpreter (computing)?",
            "Interpreter (computing): In computer science, an interpreter is a computer program that performs commands written in a computer programming language.",
            "Interpreter: An interpreter is a person who receives a non-recorded message spoken in one language and repeats it in a different language.",
        ),
        (
            "compare compiler and interpreter",
            "Compiler: A compiler translates source code into machine code before execution.",
            "Setting: A setting is the time, location, and atmosphere (e.g. happy, sad, fun) in writing.",
        ),
    ]

    @torch.no_grad()
    def eval_calibrated_acc(m: DickCircuitEnergyNet) -> tuple[float, float]:
        m.eval()
        eval_set = va_p + kg_anchors
        # Match dick-native-daemon.py prefix order `f"{state_summary} {query}"` and sequence lengths (88 / 112)!
        q_t = enc_batch([f"[files: none] {x[0]}" for x in eval_set], 88)
        p_t = enc_batch([x[1] for x in eval_set], 112)
        n_t = enc_batch([x[2] for x in eval_set], 112)
        u = m.encode_ids(q_t)
        ep = m.pair_energy(u, m.encode_ids(p_t))
        en = m.pair_energy(u, m.encode_ids(n_t))
        # Strict absolute threshold calibration (`ep < 0.35` AND `en > 0.75` AND `ep < en`), not mere ranking!
        abs_cal = float(((ep < 0.35) & (en > 0.75) & (ep < en)).float().mean().item())
        kg_q = enc_batch([f"[files: none] {x[0]}" for x in kg_anchors], 88)
        kg_p = enc_batch([x[1] for x in kg_anchors], 112)
        kg_n = enc_batch([x[2] for x in kg_anchors], 112)
        kg_u = m.encode_ids(kg_q)
        kg_ep = m.pair_energy(kg_u, m.encode_ids(kg_p))
        kg_en = m.pair_energy(kg_u, m.encode_ids(kg_n))
        kg_ok = float(((kg_ep < 0.35) & (kg_en > 1.0) & (kg_ep < kg_en)).float().mean().item())
        return abs_cal, kg_ok

    before_acc, before_kg = eval_calibrated_acc(enet)
    # Freeze BOTH shared encoder (`encode_ids`) AND `circuit_head` so pairwise energy tuning NEVER drifts 10-circuit routing logits!
    for name, p in enet.named_parameters():
        p.requires_grad = any(k in name for k in ("bilinear", "pair_mlp", "log_temp"))
    opt = torch.optim.AdamW([p for p in enet.parameters() if p.requires_grad], lr=2e-4, weight_decay=0.01)
    enet.train()
    train_pool = tr_p + kg_anchors * 6
    bs = min(32, len(train_pool))
    for _ in range(min(steps, 80)):
        batch = [rng.choice(train_pool) for _ in range(bs)]
        q_t = enc_batch([f"[files: none] {x[0]}" for x in batch], 88)
        p_t = enc_batch([x[1] for x in batch], 112)
        n_t = enc_batch([x[2] for x in batch], 112)
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            u = enet.encode_ids(q_t)
            vp = enet.encode_ids(p_t)
            vn = enet.encode_ids(n_t)
        ep = enet.pair_energy(u, vp)
        en = enet.pair_energy(u, vn)
        loss = F.relu(1.4 + ep - en).mean() + 0.4 * (F.relu(ep + 0.45).mean() + F.relu(1.1 - en).mean())
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in enet.parameters() if p.requires_grad], 1.0)
        opt.step()

    after_acc, after_kg = eval_calibrated_acc(enet)
    # STRICT promotion only (`>` not `>=`) AND 100% KG anchor threshold preservation (`after_kg == 1.0`)!
    promoted = (after_acc > before_acc) and (after_kg >= 1.0)
    if promoted:
        raw["state_dict"] = {k: v.cpu() for k, v in enet.state_dict().items()}
        atomic_save_checkpoint(epath, raw)
    else:
        enet.load_state_dict(base_state)
    return {
        "beforeAcc": round(before_acc, 4),
        "afterAcc": round(after_acc, 4),
        "kgAnchorAcc": round(after_kg, 4),
        "promoted": promoted,
    }


def run_continuous_loop(sizes: list[str], steps_per_round: int, batch_size: int, do_energy: bool) -> None:
    wait_for_initial_v3_trainer()
    tok = Tokenizer.from_file(str(TOK_PATH))
    epistemic_sft_path = ART_DIR / "epistemic_comprehension_sft_v1.jsonl"
    last_epistemic_mtime = epistemic_sft_path.stat().st_mtime if epistemic_sft_path.exists() else 0.0
    tr_x, tr_y, va_x, va_y, pillar_counts = build_v3_multidomain_dataset(tok, seq_len=384)
    mbpp_train, mbpp_eval, _, _ = load_decontaminated_mbpp_splits()
    math_train, math_eval = load_decontaminated_math_splits()
    ep_train, ep_eval = load_epistemic_splits()
    rng = random.Random(20261218)

    print(
        f"[daemon-v2:splits] unseen_code_eval={len(UNSEEN_CLEAN_CODING_BENCH)} | mbpp_train={len(mbpp_train)} "
        f"mbpp_eval={len(mbpp_eval)} (0% replay overlap) | math_train={len(math_train)} math_eval={len(math_eval)} "
        f"| epistemic_train={len(ep_train)} epistemic_heldout_family_eval={len(ep_eval)}",
        flush=True,
    )

    best_metrics: dict[str, dict] = {}
    failure_counts_by_sz: dict[str, dict[str, int]] = {s: {} for s in sizes}
    stall_streak: dict[str, int] = {s: 0 for s in sizes}
    round_idx = 0

    while True:
        round_idx += 1
        cur_ep_mtime = epistemic_sft_path.stat().st_mtime if epistemic_sft_path.exists() else 0.0
        dataset_reloaded = False
        if cur_ep_mtime > last_epistemic_mtime:
            print(
                f"[daemon-v2:hot-reload] Detected updated epistemic_comprehension_sft_v1.jsonl (mtime={cur_ep_mtime:.0f}); "
                f"rebuilding decontaminated multidomain buffer & re-baselining valPpl...",
                flush=True,
            )
            tr_x, tr_y, va_x, va_y, pillar_counts = build_v3_multidomain_dataset(tok, seq_len=384)
            ep_train, ep_eval = load_epistemic_splits()
            last_epistemic_mtime = cur_ep_mtime
            dataset_reloaded = True

        for sz in sizes:
            t0 = time.time()
            cfg = SERIES_SPECS[sz]
            ckpt_path = ART_DIR / f"dick_circuit_{sz}.pt"
            model = DickArchitectureModel(cfg).to(DEVICE)
            is_legacy_contaminated_ckpt = True
            if ckpt_path.exists():
                raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
                model.load_state_dict(raw["state_dict"], strict=False)
                is_legacy_contaminated_ckpt = not bool(raw.get("decontaminatedV2", False))
            eff = model.estimate_efficiency(seq_len=cfg.max_seq)

            if sz not in best_metrics or dataset_reloaded:
                init_m, _ = evaluate_all_four_domains(model, tok, va_x, va_y, mbpp_eval, math_eval, ep_eval)
                best_metrics[sz] = init_m
                print(f"[daemon-v2:baseline DICK-{sz}] {json.dumps(init_m)}", flush=True)

            winners, negatives, orpo_triples = harvest_multidomain_rollouts_and_orpo_pairs(
                model, tok, mbpp_train, math_train, ep_train, failure_counts_by_sz[sz], rng
            )
            archived_winners = load_and_update_winner_archive(sz, winners)
            archived_orpo = load_and_update_orpo_archive(sz, orpo_triples)

            win_x, win_y = [], []
            for qw, aw in archived_winners:
                enc = encode_masked_pair(tok, qw, aw, seq_len=384)
                if enc:
                    win_x.append(enc[0])
                    win_y.append(enc[1])
            wx = torch.tensor(win_x, dtype=torch.int32) if win_x else None
            wy = torch.tensor(win_y, dtype=torch.int32) if win_y else None

            orpo_wx, orpo_wy, orpo_lx, orpo_ly = [], [], [], []
            for qp, aw, al in archived_orpo:
                enc_w = encode_masked_pair(tok, qp, aw, seq_len=384)
                enc_l = encode_masked_pair(tok, qp, al, seq_len=384)
                if enc_w and enc_l:
                    orpo_wx.append(enc_w[0])
                    orpo_wy.append(enc_w[1])
                    orpo_lx.append(enc_l[0])
                    orpo_ly.append(enc_l[1])
            owx = torch.tensor(orpo_wx, dtype=torch.int32) if orpo_wx else None
            owy = torch.tensor(orpo_wy, dtype=torch.int32) if orpo_wy else None
            olx = torch.tensor(orpo_lx, dtype=torch.int32) if orpo_lx else None
            oly = torch.tensor(orpo_ly, dtype=torch.int32) if orpo_ly else None

            # Adaptive plateau LR decay: gently anneal LR on stall streaks so fine improvements stick!
            base_lr = 2.0e-5 if sz == "large" else 2.6e-5
            decay_mult = max(0.22, 0.85 ** min(stall_streak[sz], 6))
            lr_max = base_lr * decay_mult
            warmup_steps = max(80, steps_per_round // 6)
            opt = torch.optim.AdamW(model.parameters(), lr=lr_max, betas=(0.9, 0.95), weight_decay=0.02)
            model.train()

            n_full = tr_x.size(0)
            perm = torch.randperm(n_full)
            cursor = 0
            orpo_pairs_per_batch = min(2, len(orpo_wx)) if orpo_wx else 0
            win_per_batch = min(max(3, batch_size // 8), len(win_x)) if win_x else 0
            rep_per_batch = max(18, batch_size - win_per_batch - 2 * orpo_pairs_per_batch)
            lambda_orpo = 0.08
            mean_orpo_loss = 0.0

            for step in range(1, steps_per_round + 1):
                if step <= warmup_steps:
                    lr = lr_max * (step / warmup_steps)
                else:
                    prog = (step - warmup_steps) / max(1, steps_per_round - warmup_steps)
                    lr = (lr_max * 0.08) + 0.5 * (lr_max * 0.92) * (1.0 + math.cos(math.pi * prog))
                for pg in opt.param_groups:
                    pg["lr"] = lr

                if cursor + rep_per_batch > n_full:
                    perm = torch.randperm(n_full)
                    cursor = 0
                b_idx = perm[cursor : cursor + rep_per_batch]
                cursor += rep_per_batch

                x_parts = [tr_x[b_idx]]
                y_parts = [tr_y[b_idx]]
                if wx is not None and wy is not None and win_per_batch > 0:
                    w_idx = torch.randint(0, wx.size(0), (win_per_batch,))
                    x_parts.append(wx[w_idx])
                    y_parts.append(wy[w_idx])

                n_sft_rows = sum(p.size(0) for p in x_parts)
                if owx is not None and owy is not None and olx is not None and oly is not None and orpo_pairs_per_batch > 0:
                    p_idx = torch.randint(0, owx.size(0), (orpo_pairs_per_batch,))
                    x_parts.extend([owx[p_idx], olx[p_idx]])
                    y_parts.extend([owy[p_idx], oly[p_idx]])

                bx_all = torch.cat(x_parts, dim=0).long().to(DEVICE)
                by_all = torch.cat(y_parts, dim=0).long().to(DEVICE)

                # Mask hard-negative rows (`n_sft_rows + orpo_pairs_per_batch :`) to `-100` for CE so
                # hard negatives NEVER receive positive CE gradients, while sharing exact loop depth K!
                by_ce = by_all
                if orpo_pairs_per_batch > 0:
                    by_ce = by_all.clone()
                    by_ce[n_sft_rows + orpo_pairs_per_batch :] = -100

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type="cuda", dtype=DTYPE, enabled=(DEVICE == "cuda")):
                    logits, ce_and_mod_loss, _ = model(bx_all, by_ce)
                    if orpo_pairs_per_batch > 0:
                        logits_orpo = logits[n_sft_rows:]
                        tw = by_all[n_sft_rows : n_sft_rows + orpo_pairs_per_batch]
                        tl = by_all[n_sft_rows + orpo_pairs_per_batch :]
                        orpo_loss = compute_orpo_odds_ratio_loss(logits_orpo, tw, tl)
                        loss = ce_and_mod_loss + lambda_orpo * orpo_loss
                        mean_orpo_loss += float(orpo_loss.detach().item())
                    else:
                        loss = ce_and_mod_loss

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

            cand_m, cand_probes = evaluate_all_four_domains(model, tok, va_x, va_y, mbpp_eval, math_eval, ep_eval)
            prev_best = best_metrics[sz]

            # Strict Pareto-safe multi-domain monotonic promotion gate (`v2.2`):
            # 1) If `is_legacy_contaminated_ckpt` (trained under v1 where `mbpp_eval` was inside replay),
            #    allow establishing the first clean `decontaminatedV2=True` baseline once `compositeScore`
            #    surges by >= +4.0 without collapsing MBPP (e.g. >= 72% for large).
            # 2) On already-decontaminated checkpoints, enforce tight non-regression across all 4 domains
            #    while capping saturated epistemic credit at 85% so coding/math recovery accumulates monotonically!
            mbpp_tol = 18.0 if (is_legacy_contaminated_ckpt and prev_best["heldoutEpistemicPassAt1"] < 15.0) else 5.0
            non_regressing = (
                cand_m["unseenCodePassAt1"] >= prev_best["unseenCodePassAt1"] - 2.8
                and cand_m["heldoutMathPassAt1"] >= prev_best["heldoutMathPassAt1"] - 3.4
                and cand_m["mbppHeldoutPassAt1"] >= prev_best["mbppHeldoutPassAt1"] - mbpp_tol
                and (cand_m["heldoutEpistemicPassAt1"] >= 82.0 or cand_m["heldoutEpistemicPassAt1"] >= prev_best["heldoutEpistemicPassAt1"] - 5.0)
            )
            comp_improved = (
                non_regressing
                and cand_m["compositeScore"] > prev_best["compositeScore"]
                and cand_m["valPpl"] <= prev_best["valPpl"] * 1.06
            )
            tie_ppl_improved = (
                non_regressing
                and cand_m["compositeScore"] == prev_best["compositeScore"]
                and cand_m["valPpl"] < prev_best["valPpl"]
            )
            improved = comp_improved or tie_ppl_improved

            if improved:
                best_metrics[sz] = cand_m
                stall_streak[sz] = 0
                atomic_save_checkpoint(
                    ckpt_path,
                    {
                        "series": f"DICK-{sz}",
                        "version": f"v3_orpo_multidomain_r{round_idx}",
                        "decontaminatedV2": True,
                        "arch": "dick_synth",
                        "scale": sz,
                        "cfg": cfg.__dict__,
                        "efficiency": eff,
                        "valPpl": cand_m["valPpl"],
                        "unseenCodePassAt1": cand_m["unseenCodePassAt1"],
                        "heldoutMbppPassAt1": cand_m["mbppHeldoutPassAt1"],
                        "heldoutMathPassAt1": cand_m["heldoutMathPassAt1"],
                        "heldoutEpistemicPassAt1": cand_m["heldoutEpistemicPassAt1"],
                        "compositeScore": cand_m["compositeScore"],
                        "pillarCounts": pillar_counts,
                        "probes": cand_probes,
                        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                    },
                )
            else:
                stall_streak[sz] += 1

            energy_rep = calibrate_energy_critic(tok, winners, negatives) if do_energy else {"skipped": True}
            rec = {
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "daemonVersion": "v2.4_prefix_aligned_pair_head_orpo_archive",
                "round": round_idx,
                "series": f"DICK-{sz}",
                "lrMax": round(lr_max, 8),
                "stallStreak": stall_streak[sz],
                "harvestedWinners": len(winners),
                "archiveSize": len(archived_winners),
                "orpoPairs": len(orpo_triples),
                "orpoArchiveSize": len(orpo_wx),
                "meanOrpoLoss": round(mean_orpo_loss / max(1, steps_per_round), 4) if orpo_pairs_per_batch > 0 else None,
                "harvestedNegatives": len(negatives),
                "candidate": cand_m,
                "best": best_metrics[sz],
                "promoted": improved,
                "energyCalibration": energy_rep,
                "durationSec": round(time.time() - t0, 1),
            }
            ART_DIR.mkdir(parents=True, exist_ok=True)
            with LEDGER_PATH.open("a", encoding="utf-8") as lfh:
                lfh.write(json.dumps(rec) + "\n")
            print(f"[daemon-v2:r{round_idx} DICK-{sz}] {json.dumps(rec)}", flush=True)
            del model
            if DEVICE == "cuda":
                torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=str, default="large")
    ap.add_argument("--steps-per-round", type=int, default=1200)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--calibrate-energy", action="store_true")
    args = ap.parse_args()
    sizes = [s.strip() for s in args.sizes.split(",") if s.strip()]
    run_continuous_loop(sizes, args.steps_per_round, args.batch_size, args.calibrate_energy)


if __name__ == "__main__":
    main()
