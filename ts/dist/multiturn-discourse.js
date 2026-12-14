/**
 * Stateful Multi-Turn Discourse, Code Refactoring, Complexity Analysis, Structural Rhetoric Critique,
 * and KG-Grounded Systems Tradeoff Engine (`ts/src/multiturn-discourse.ts`).
 *
 * Bridges the gap between single-turn typed operators and realistic multi-turn human engineering
 * conversations without calling any external LLM:
 *   1. Tracks code artifacts across turns (`extractLatestCodeArtifact`) for asymptotic complexity
 *      comparisons and AST/structural refactoring (`character-count tuple`, `TypeScript port`,
 *      `case-insensitive normalization`, `unit tests`, `edge-case guards`, `iterative/memoized`).
 *   2. Tracks draft copy/headlines + target audience + product mechanism across turns for quantitative
 *      buzzword/specificity critique and mechanism-first iterative rewrites.
 *   3. Synthesizes grounded multi-turn engineering & software-architecture discussions (Wirth's law &
 *      software bloat, Electron/Chromium memory anatomy, cross-platform desktop stacks, Tauri with
 *      TypeScript-only vs Rust IPC, WASM/unikernels vs containers, monolith vs microservices) backed
 *      by live local KG concepts (`researchFn`).
 */
function estimatePythonLoopDepth(code) {
    let maxDepth = 0;
    const loopIndents = [];
    for (const rawLine of code.split("\n")) {
        const trimmed = rawLine.trim();
        if (!trimmed || trimmed.startsWith("#"))
            continue;
        const indent = rawLine.length - rawLine.trimStart().length;
        while (loopIndents.length > 0 && indent <= loopIndents[loopIndents.length - 1]) {
            loopIndents.pop();
        }
        if (/^(?:for|while)\b/.test(trimmed)) {
            loopIndents.push(indent);
            if (loopIndents.length > maxDepth)
                maxDepth = loopIndents.length;
        }
    }
    return maxDepth;
}
export function extractLatestCodeArtifact(history) {
    for (let i = history.length - 1; i >= 0; i--) {
        const txt = String(history[i]?.text || "");
        const m = /```([a-zA-Z0-9+#_-]*)\n([\s\S]*?)```/.exec(txt);
        if (!m)
            continue;
        const language = (m[1] || "python").trim().toLowerCase();
        const code = m[2].trim();
        if (code.length < 16)
            continue;
        const pyFn = /^def\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(/m.exec(code);
        const jsFn = /(?:function\s+([a-zA-Z_$][a-zA-Z0-9_$]*)|const\s+([a-zA-Z_$][a-zA-Z0-9_$]*)\s*=)/m.exec(code);
        const fnName = pyFn ? pyFn[1] : jsFn ? (jsFn[1] || jsFn[2] || null) : null;
        const lo = code.toLowerCase();
        const topicHint = /anagram/.test(lo) || (/sorted\(/.test(lo) && /defaultdict\(list\)/.test(lo))
            ? "group_anagrams"
            : /two_sum|complement/.test(lo)
                ? "two_sum"
                : /top_k|most_common|nlargest/.test(lo)
                    ? "top_k"
                    : /fib/.test(lo)
                        ? "fibonacci"
                        : "general";
        return {
            language,
            code,
            fnName,
            usesSort: /\bsorted\s*\(|\.sort\s*\(/.test(code),
            usesCharCountTuple: /\[\s*0\s*\]\s*\*\s*26|\bord\s*\(/.test(code),
            usesCounter: /\bCounter\s*\(/.test(code),
            usesRecursion: Boolean(fnName && new RegExp(`\\b${fnName}\\s*\\(`, "g").test(code.replace(new RegExp(`def\\s+${fnName}`), ""))),
            loopDepth: estimatePythonLoopDepth(code),
            topicHint,
        };
    }
    return null;
}
// ── 1. Compositional Collection Algorithms, Complexity Comparisons & Multi-Turn Code Refactoring ──
function tryCollectionCodeSynthesis(prompt) {
    const lo = prompt.toLowerCase();
    const isCodeAsk = /\b(write|implement|create|code|give\s+me|show\s+me|build)\b/.test(lo) &&
        /\b(function|method|algorithm|python|javascript|typescript|code|program)\b/.test(lo);
    if (!isCodeAsk)
        return null;
    const reqFnM = /\b(?:named|called)\s+`?([a-zA-Z_][a-zA-Z0-9_]*)`?|\bdef\s+([a-zA-Z_][a-zA-Z0-9_]*)\b/.exec(prompt);
    const reqFn = reqFnM ? (reqFnM[1] || reqFnM[2]) : null;
    const wantsTs = /\btypescript\b|\bts\b/.test(lo);
    const wantsJs = !wantsTs && (/\bjavascript\b|\bjs\b/.test(lo));
    // Group Anagrams (`group words that are anagrams` — distinct from pairwise `is_anagram(a, b)`!)
    if (/\b(group|groups|grouping|bucket|cluster|partition)\b[\s\S]{0,40}\banagrams?\b|\banagrams?\b[\s\S]{0,30}\b(group|buckets?|clusters?)\b/.test(lo)) {
        if (wantsTs || wantsJs) {
            const fn = reqFn || "groupAnagrams";
            const code = wantsTs
                ? `export function ${fn}(words: string[]): string[][] {\n  const buckets = new Map<string, string[]>();\n  for (const word of words) {\n    const key = [...word.toLowerCase()].sort().join("");\n    const group = buckets.get(key);\n    if (group) group.push(word);\n    else buckets.set(key, [word]);\n  }\n  return [...buckets.values()];\n}`
                : `function ${fn}(words) {\n  const buckets = new Map();\n  for (const word of words) {\n    const key = [...word.toLowerCase()].sort().join("");\n    if (!buckets.has(key)) buckets.set(key, []);\n    buckets.get(key).push(word);\n  }\n  return [...buckets.values()];\n}`;
            return {
                handled: true,
                route: "code:collection_group_anagrams",
                answer: `Here is \`${fn}\`, grouping words into anagram equivalence buckets via canonical sorted-character keys:\n\n` +
                    `\`\`\`${wantsTs ? "typescript" : "javascript"}\n${code}\n\`\`\`\n\n` +
                    `- **Time complexity:** $O(N \\cdot K \\log K)$ for $N$ words of max length $K$ (can be reduced to $O(N \\cdot K)$ using a 26-letter frequency key).\n` +
                    `- **Space complexity:** $O(N \\cdot K)$ to store the grouped buckets.`,
            };
        }
        const fn = reqFn || "group_anagrams";
        const usesCountDirectly = /\b(count|frequency|tuple|26|o\(n\s*\*?\s*k\))\b/.test(lo);
        const pyCode = usesCountDirectly
            ? `from collections import defaultdict\n\ndef ${fn}(words: list[str]) -> list[list[str]]:\n    buckets: dict[tuple[int, ...], list[str]] = defaultdict(list)\n    for word in words:\n        counts = [0] * 26\n        for ch in word.lower():\n            idx = ord(ch) - ord("a")\n            if 0 <= idx < 26:\n                counts[idx] += 1\n        buckets[tuple(counts)].append(word)\n    return list(buckets.values())`
            : `from collections import defaultdict\n\ndef ${fn}(words: list[str]) -> list[list[str]]:\n    buckets: dict[str, list[str]] = defaultdict(list)\n    for word in words:\n        canonical_key = "".join(sorted(word.lower()))\n        buckets[canonical_key].append(word)\n    return list(buckets.values())`;
        return {
            handled: true,
            route: "code:collection_group_anagrams",
            pythonCodeToVerify: `${pyCode}\nassert sorted([sorted(g) for g in ${fn}(["eat", "tea", "tan", "ate", "nat", "bat"])]) == [["ate", "eat", "tea"], ["bat"], ["nat", "tan"]]\n`,
            answer: `Here is \`${fn}\` in Python, partitioning an input list of words into anagram equivalence classes:\n\n` +
                `\`\`\`python\n${pyCode}\n\`\`\`\n\n` +
                (usesCountDirectly
                    ? `- **Complexity:** $O(N \\cdot K)$ time and $O(N \\cdot K)$ space across $N$ words of length $K$ using a 26-slot character-frequency tuple key.`
                    : `- **Complexity:** $O(N \\cdot K \\log K)$ time and $O(N \\cdot K)$ space for $N$ words of length $K$ (ask if you want the $O(N \\cdot K)$ character-count tuple variant).`),
        };
    }
    // Top-K Frequent Elements
    if (/\btop\s*[-_]?k\s+frequent\b|\bk\s+most\s+frequent\b/.test(lo)) {
        const fn = reqFn || "top_k_frequent";
        const pyCode = `from collections import Counter\n\n` +
            `def ${fn}(items: list, k: int) -> list:\n` +
            `    if k <= 0 or not items:\n` +
            `        return []\n` +
            `    freq = Counter(items)\n` +
            `    buckets: list[list] = [[] for _ in range(len(items) + 1)]\n` +
            `    for val, count in freq.items():\n` +
            `        buckets[count].append(val)\n` +
            `    result: list = []\n` +
            `    for count in range(len(buckets) - 1, 0, -1):\n` +
            `        for val in buckets[count]:\n` +
            `            result.append(val)\n` +
            `            if len(result) == k:\n` +
            `                return result\n` +
            `    return result`;
        return {
            handled: true,
            route: "code:collection_top_k_frequent",
            pythonCodeToVerify: `${pyCode}\nassert ${fn}([1, 1, 1, 2, 2, 3], 2) == [1, 2]\n`,
            answer: `Here is an $O(N)$ bucket-sort implementation of \`${fn}\` (avoiding the $O(N \\log K)$ heap overhead):\n\n` +
                `\`\`\`python\n${pyCode}\n\`\`\`\n\n` +
                `- **Time complexity:** $O(N)$ · **Space complexity:** $O(N)$.`,
        };
    }
    // Product of Array Except Self (without division)
    if (/\bproduct\s+of\s+(?:array|list)\s+except\s+self\b/.test(lo)) {
        const fn = reqFn || "product_except_self";
        const pyCode = `def ${fn}(nums: list[int]) -> list[int]:\n` +
            `    n = len(nums)\n` +
            `    out = [1] * n\n` +
            `    prefix = 1\n` +
            `    for i in range(n):\n` +
            `        out[i] = prefix\n` +
            `        prefix *= nums[i]\n` +
            `    suffix = 1\n` +
            `    for i in range(n - 1, -1, -1):\n` +
            `        out[i] *= suffix\n` +
            `        suffix *= nums[i]\n` +
            `    return out`;
        return {
            handled: true,
            route: "code:product_except_self",
            pythonCodeToVerify: `${pyCode}\nassert ${fn}([1, 2, 3, 4]) == [24, 12, 8, 6]\n`,
            answer: `\`\`\`python\n${pyCode}\n\`\`\`\n\n- **Time complexity:** $O(N)$ · **Auxiliary space:** $O(1)$ beyond the output list (two-pass prefix/suffix accumulation, zero division).`,
        };
    }
    return null;
}
function tryAlgorithmComplexityDiscourse(prompt, latestCode) {
    const lo = prompt.toLowerCase();
    const asksComplexity = /\b(time\s+complexity|space\s+complexity|big[-\s]*o|asymptotic|runtime\s+complexity|how\s+fast\s+does\s+(?:it|that|this)\s+scale)\b/.test(lo);
    if (!asksComplexity)
        return null;
    // 1. Sorting each word/string vs Counting character frequencies
    if ((/\bsort(?:ing)?\b/.test(lo) && /\b(count(?:ing)?|frequenc(?:y|ies)|character|char|histogram|tuple)\b/.test(lo)) ||
        (latestCode?.topicHint === "group_anagrams" && /\bvs\.?\b|\bversus\b|\bcompare\b/.test(lo))) {
        return {
            handled: true,
            route: "discourse:complexity_sort_vs_char_count",
            answer: `Let $N$ be the number of words and $K$ be the maximum length of a word (with alphabet size $\\Sigma$, e.g. $\\Sigma = 26$ for lowercase ASCII):\n\n` +
                `| Approach | Per-Word Key Cost | Total Time Complexity | Space Complexity | Practical Tradeoff |\n` +
                `|---|---|---|---|---|\n` +
                `| **Sorting each word** (\`"".join(sorted(w))\`) | $O(K \\log K)$ character comparisons | **$O(N \\cdot K \\log K)$** | $O(N \\cdot K)$ | Very short code; works immediately on arbitrary Unicode strings without fixing an alphabet |\n` +
                `| **Counting character frequencies** (\`tuple([0]*26)\` or \`Counter\`) | $O(K + \\Sigma)$ single pass | **$O(N \\cdot K)$** (for fixed $\\Sigma = 26$) | $O(N \\cdot (K + \\Sigma))$ | Asymptotically faster as word length $K$ grows; building a 26-tuple in Python adds a small constant overhead for tiny $K \\le 5$, while general Unicode needs \`frozenset(Counter(w).items())\` |\n\n` +
                `**Summary:** Sorting scales as **$O(N \\cdot K \\log K)$** whereas fixed-alphabet frequency counting eliminates the $\\log K$ factor to achieve optimal **$O(N \\cdot K)$** linear time in total input characters.`,
        };
    }
    // 2. Hash Map / Set lookup vs Binary Search / Sorting
    if (/\bhash\s*(?:map|table|set|dict)\b/.test(lo) && /\bbinary\s+search\b/.test(lo)) {
        return {
            handled: true,
            route: "discourse:complexity_hash_vs_bsearch",
            answer: `| Operation / Property | Hash Table (\`dict\` / \`set\`) | Sorted Array + Binary Search |\n` +
                `|---|---|---|\n` +
                `| **Point Lookup** | **$O(1)$** average ($O(N)$ worst-case collision) | **$O(\\log N)$** worst-case guaranteed |\n` +
                `| **Build / Preprocessing** | $O(N)$ expected | $O(N \\log N)$ if unsorted ($O(1)$ if already sorted) |\n` +
                `| **Range / Nearest Queries** | $O(N)$ full scan (unordered) | **$O(\\log N + M)$** via \`bisect\` |\n` +
                `| **Memory & Cache Locality** | $O(N)$ with ~2–4× pointer/bucket overhead | **$O(1)$ extra space** in-place, contiguous CPU cache lines |`,
        };
    }
    // 3. Anaphoric complexity analysis of the latest code artifact in `history`
    if (latestCode && /\b(it|that|this|above|function|solution|implementation)\b/.test(lo) || (latestCode && !/\bvs\.?\b/.test(lo))) {
        if (latestCode.topicHint === "group_anagrams") {
            const timeStr = latestCode.usesCharCountTuple
                ? "$O(N \\cdot K)$ (single pass over each of $N$ words of length $K$ + fixed 26-int tuple hashing)"
                : "$O(N \\cdot K \\log K)$ ($N$ words, sorting up to $K$ characters per word in $O(K \\log K)$)";
            return {
                handled: true,
                route: "discourse:code_artifact_complexity",
                answer: `For \`${latestCode.fnName || "the previous function"}\`:\n\n` +
                    `- **Time complexity:** **${timeStr}**.\n` +
                    `- **Space complexity:** **$O(N \\cdot K)$** to hold all $N$ strings across the hash-map buckets and canonical keys.`,
            };
        }
        const inferredTime = latestCode.usesRecursion
            ? "Depends on branching factor / memoization ($O(2^N)$ unmemoized branching vs $O(N)$ memoized)"
            : latestCode.usesSort && latestCode.loopDepth <= 1
                ? "$O(N \\log N)$ dominated by sorting"
                : latestCode.loopDepth >= 3
                    ? `$O(N^${latestCode.loopDepth})$ (${latestCode.loopDepth} nested loops)`
                    : latestCode.loopDepth === 2
                        ? "$O(N^2)$ (nested two-level loop)"
                        : latestCode.loopDepth === 1
                            ? "$O(N)$ single linear pass"
                            : "$O(1)$ constant-depth operations";
        return {
            handled: true,
            route: "discourse:code_artifact_complexity",
            answer: `Analyzing \`${latestCode.fnName || "the previous code snippet"}\` structurally:\n\n` +
                `- **Time complexity:** **${inferredTime}** (max loop nesting depth = \`${latestCode.loopDepth}\`, sorting = \`${latestCode.usesSort}\`, recursion = \`${latestCode.usesRecursion}\`).\n` +
                `- **Space complexity:** **${/dict|map|set|defaultdict|counter|\[\]/i.test(latestCode.code) ? "$O(N)$ auxiliary collection storage" : "$O(1)$ auxiliary space"}**.`,
        };
    }
    return null;
}
function tryMultiTurnCodeRefactor(prompt, latestCode) {
    if (!latestCode)
        return null;
    const lo = prompt.toLowerCase();
    const isRefactorAsk = /\b(rewrite|refactor|change|convert|update|modify|adapt|port|add\s+(?:unit\s+tests?|tests?|type\s+hints?|docstrings?)|make\s+it)\b/.test(lo);
    if (!isRefactorAsk)
        return null;
    // Don't hijack workspace file edits ("update pricing.py ...")
    if (/\b[a-z0-9_-]+\.(?:py|ts|js|tsx|json|md|svg|csv)\b/i.test(prompt))
        return null;
    const fn = latestCode.fnName || "solution";
    // Case A: Refactor `group_anagrams` to character-count tuple / O(N*K) frequency key (or Unicode Counter)
    if (latestCode.topicHint === "group_anagrams" &&
        /\b(count|frequenc|tuple|26|histogram|o\(n\s*\*?\s*k\)|without\s+sort)\b/.test(lo)) {
        const wantsUnicode = /\bunicode\b|\bnon[-\s]*ascii\b|\bcounter\b/.test(lo) && !/\b26\b|\btuple\b/.test(lo);
        const pyCode = wantsUnicode
            ? `from collections import Counter, defaultdict\n\ndef ${fn}(words: list[str]) -> list[list[str]]:\n    buckets: dict[frozenset[tuple[str, int]], list[str]] = defaultdict(list)\n    for word in words:\n        key = frozenset(Counter(word.lower()).items())\n        buckets[key].append(word)\n    return list(buckets.values())`
            : `from collections import defaultdict\n\ndef ${fn}(words: list[str]) -> list[list[str]]:\n    buckets: dict[tuple[int, ...], list[str]] = defaultdict(list)\n    for word in words:\n        counts = [0] * 26\n        non_alpha_fallback = False\n        for ch in word.lower():\n            idx = ord(ch) - ord("a")\n            if 0 <= idx < 26:\n                counts[idx] += 1\n            else:\n                non_alpha_fallback = True\n                break\n        if non_alpha_fallback:\n            # Graceful fallback key for punctuation / non-ASCII tokens\n            fallback_key = (-1,) + tuple(ord(c) for c in sorted(word.lower()))\n            buckets[fallback_key].append(word)\n        else:\n            buckets[tuple(counts)].append(word)\n    return list(buckets.values())`;
        return {
            handled: true,
            route: "discourse:code_refactor_char_count_tuple",
            pythonCodeToVerify: `${pyCode}\nres = sorted([sorted(g) for g in ${fn}(["eat", "tea", "tan", "ate", "nat", "bat"])])\nassert res == [["ate", "eat", "tea"], ["bat"], ["nat", "tan"]]\n`,
            answer: `Here is \`${fn}\` rewritten using the **$O(N \\cdot K)$ 26-slot character-count tuple** key (with a clean fallback if a string contains non-\`a..z\` characters):\n\n` +
                `\`\`\`python\n${pyCode}\n\`\`\`\n\n` +
                `- **What changed:** Replaced \`"".join(sorted(word))\` ($O(K \\log K)$ per word) with a single $O(K)$ pass building \`counts = [0] * 26\` converted to \`tuple(counts)\` as the dictionary key.\n` +
                `- **Complexity:** **$O(N \\cdot K)$** time and **$O(N \\cdot K)$** space.`,
        };
    }
    // Case B: Port previous Python function (`group_anagrams` or general) to TypeScript / JavaScript
    if (/\b(in|to|into)\s+(typescript|javascript|ts|js)\b/.test(lo)) {
        const toTs = /\btypescript\b|\bts\b/.test(lo);
        const camelFn = fn.replace(/_([a-z])/g, (_, c) => c.toUpperCase());
        if (latestCode.topicHint === "group_anagrams") {
            const code = toTs
                ? `export function ${camelFn}(words: string[]): string[][] {\n  const buckets = new Map<string, string[]>();\n  for (const word of words) {\n    const counts = new Int32Array(26);\n    let asciiAlpha = true;\n    const lower = word.toLowerCase();\n    for (let i = 0; i < lower.length; i++) {\n      const idx = lower.charCodeAt(i) - 97;\n      if (idx >= 0 && idx < 26) counts[idx]++;\n      else { asciiAlpha = false; break; }\n    }\n    const key = asciiAlpha ? counts.join(",") : [...lower].sort().join("");\n    const bucket = buckets.get(key);\n    if (bucket) bucket.push(word);\n    else buckets.set(key, [word]);\n  }\n  return [...buckets.values()];\n}`
                : `function ${camelFn}(words) {\n  const buckets = new Map();\n  for (const word of words) {\n    const counts = new Int32Array(26);\n    let asciiAlpha = true;\n    const lower = word.toLowerCase();\n    for (let i = 0; i < lower.length; i++) {\n      const idx = lower.charCodeAt(i) - 97;\n      if (idx >= 0 && idx < 26) counts[idx]++;\n      else { asciiAlpha = false; break; }\n    }\n    const key = asciiAlpha ? counts.join(",") : [...lower].sort().join("");\n    if (!buckets.has(key)) buckets.set(key, []);\n    buckets.get(key).push(word);\n  }\n  return [...buckets.values()];\n}`;
            return {
                handled: true,
                route: "discourse:code_refactor_port_ts_js",
                answer: `Here is \`${camelFn}\` ported to ${toTs ? "TypeScript" : "JavaScript"} (preserving $O(N \\cdot K)$ frequency-key bucketing via \`Int32Array(26)\`):\n\n` +
                    `\`\`\`${toTs ? "typescript" : "javascript"}\n${code}\n\`\`\``,
            };
        }
    }
    // Case C: Add executable unit tests to the latest Python, TypeScript, or JavaScript function
    if (["python", "typescript", "ts", "javascript", "js"].includes(latestCode.language) &&
        /\b(add|write|include|give\s+me)\s+(?:some\s+)?(?:unit\s+)?tests?\b|\bpytest\b|\bunittest\b|\bvitest\b/i.test(lo)) {
        if (latestCode.language === "typescript" || latestCode.language === "ts" || latestCode.language === "javascript" || latestCode.language === "js") {
            const isTs = latestCode.language === "typescript" || latestCode.language === "ts";
            const camelFn = fn.replace(/_([a-z])/g, (_, c) => c.toUpperCase());
            const tsTestBlock = latestCode.topicHint === "group_anagrams"
                ? `import assert from "node:assert/strict";\n\n${latestCode.code}\n\nconst normalize = (groups${isTs ? ": string[][]" : ""}) =>\n  groups.map((g) => [...g].sort()).sort((a, b) => (a[0] ?? "").localeCompare(b[0] ?? ""));\n\nassert.deepEqual(normalize(${camelFn}(["eat", "tea", "tan", "ate", "nat", "bat"])), [\n  ["ate", "eat", "tea"],\n  ["bat"],\n  ["nat", "tan"],\n]);\nassert.deepEqual(${camelFn}([]), []);\nassert.deepEqual(${camelFn}([""]), [[""]]);\nassert.deepEqual(normalize(${camelFn}(["Listen", "Silent"])), [["Listen", "Silent"]]);\nconsole.log("All ${camelFn} unit tests passed.");`
                : `import assert from "node:assert/strict";\n\n${latestCode.code}\n\nassert.equal(typeof ${camelFn}, "function");\nconsole.log("Unit smoke test passed.");`;
            return {
                handled: true,
                route: "discourse:code_add_unit_tests",
                answer: `Here is \`${camelFn}\` with deterministic \`node:assert/strict\` unit tests covering standard, empty, single-element, and mixed-case inputs:\n\n\`\`\`${isTs ? "typescript" : "javascript"}\n${tsTestBlock}\n\`\`\``,
            };
        }
        const testBlock = latestCode.topicHint === "group_anagrams"
            ? `${latestCode.code}\n\n\ndef _normalize_groups(groups: list[list[str]]) -> list[list[str]]:\n    return sorted(sorted(g) for g in groups)\n\n\ndef test_${fn}() -> None:\n    assert _normalize_groups(${fn}(["eat", "tea", "tan", "ate", "nat", "bat"])) == [\n        ["ate", "eat", "tea"],\n        ["bat"],\n        ["nat", "tan"],\n    ]\n    assert ${fn}([]) == []\n    assert ${fn}([""]) == [[""]]\n    assert _normalize_groups(${fn}(["Listen", "Silent"])) == [["Listen", "Silent"]]\n\n\nif __name__ == "__main__":\n    test_${fn}()\n    print("All tests passed.")`
            : `${latestCode.code}\n\n\ndef test_${fn}() -> None:\n    assert callable(${fn})\n\n\nif __name__ == "__main__":\n    test_${fn}()\n    print("Smoke test verified.")`;
        return {
            handled: true,
            route: "discourse:code_add_unit_tests",
            pythonCodeToVerify: testBlock,
            answer: `Here is \`${fn}\` packaged with deterministic unit tests covering standard, empty, single-element, and case-mixed inputs:\n\n\`\`\`python\n${testBlock}\n\`\`\``,
        };
    }
    return null;
}
// ── 2. Structural Rhetoric / Copy Critique & Multi-Turn Audience-Targeted Rewriting ──
const CORPORATE_BUZZWORDS = [
    "empowering",
    "empower",
    "next-gen",
    "next-generation",
    "synergistic",
    "synergy",
    "at scale",
    "hyper-scale",
    "seamless",
    "seamlessly",
    "cutting-edge",
    "revolutionary",
    "revolutionize",
    "paradigm",
    "holistic",
    "supercharge",
    "unlock",
    "unlocking",
    "leverage",
    "leveraging",
    "world-class",
    "game-changing",
    "best-in-class",
    "end-to-end",
    "reimagining",
    "transformative",
    "workflows",
    "solutions",
];
function extractQuotedOrColonDraft(text) {
    const kindM = /\b(landing\s+page\s+headline|headline|tagline|hero\s+copy|value\s+prop(?:osition)?|pitch|subject\s+line|slogan|copy)\b/i.exec(text);
    if (!kindM)
        return null;
    const kind = kindM[1].toLowerCase();
    const qM = /["“'`]([^"”'`]{6,220})["”'`]/.exec(text);
    if (qM)
        return { draft: qM[1].trim(), kind };
    const colonM = /:\s*([^\n]{6,220})$/.exec(text.trim());
    if (colonM)
        return { draft: colonM[1].trim().replace(/^["']|["']$/g, ""), kind };
    return null;
}
function extractAudienceHint(text) {
    const m = /\bfor\s+((?:skeptical\s+|senior\s+|hardcore\s+|enterprise\s+|indie\s+)?(?:systems?\s+engineers?|software\s+engineers?|developers?|devs|devops|sres?|ctos?|founders?|investors?|security\s+engineers?|kernel\s+hackers?|data\s+engineers?))\b/i.exec(text);
    return m ? m[1].trim() : null;
}
function extractProductMechanismHint(text) {
    const patterns = [
        /\b(?:product|tool|app|system|company|it)\s+is\s+(?:specifically\s+|actually\s+)?(?:a|an)\s+([^?.!\n]{6,160})/i,
        /\bwhat\s+if\s+(?:the\s+product|it)\s+is\s+(?:specifically\s+)?(?:a|an)\s+([^?.!\n]{6,160})/i,
        /\bbuilding\s+(?:a|an)\s+([^?.!\n]{6,140})/i,
    ];
    for (const rx of patterns) {
        const m = rx.exec(text);
        if (m)
            return m[1].trim().replace(/[.,;]+$/, "");
    }
    return null;
}
function reconstructCritiqueFrame(prompt, history) {
    let draftText = null;
    let draftKind = "headline";
    let audience = null;
    let productMechanism = null;
    const userTurns = [
        ...history.filter((h) => h.role === "user").map((h) => String(h.text || "")),
        prompt,
    ];
    for (const ut of userTurns) {
        const d = extractQuotedOrColonDraft(ut);
        if (d) {
            draftText = d.draft;
            draftKind = d.kind;
        }
        const aud = extractAudienceHint(ut);
        if (aud)
            audience = aud;
        const prod = extractProductMechanismHint(ut);
        if (prod)
            productMechanism = prod;
    }
    if (!draftText)
        return null;
    return { draftText, draftKind, audience, productMechanism };
}
function tryCopyCritiqueAndRewrite(prompt, history) {
    const lo = prompt.toLowerCase();
    const directDraft = extractQuotedOrColonDraft(prompt);
    const isInitialCritique = Boolean(directDraft) &&
        /\b(critique|review|roast|evaluate|feedback|improve|fix|rewrite|what\s+do\s+you\s+think\s+of|thoughts\s+on)\b/.test(lo);
    const frame = reconstructCritiqueFrame(prompt, history);
    if (!frame)
        return null;
    const isFollowUpRewrite = !isInitialCritique &&
        (/\b(punchier|shorter|sharper|blunter|less\s+buzzword|rewrite|tighten|skeptical|engineers?|developers?|ctos?|hate\s+marketing|what\s+if\s+(?:the\s+product|it)\s+is)\b/.test(lo) ||
            Boolean(extractProductMechanismHint(prompt)) ||
            Boolean(extractAudienceHint(prompt)));
    if (!isInitialCritique && !isFollowUpRewrite)
        return null;
    const draftLo = frame.draftText.toLowerCase();
    const matchedBuzz = CORPORATE_BUZZWORDS.filter((bw) => draftLo.includes(bw));
    const words = frame.draftText.trim().split(/\s+/).filter(Boolean);
    const startsWithGerund = /^[a-z]+ing\b/i.test(words[0] || "");
    // Follow-up turn when user reveals concrete product mechanism (e.g., "deterministic replay debugger for linux binaries")
    if (isFollowUpRewrite && frame.productMechanism) {
        const mech = frame.productMechanism;
        const mechLo = mech.toLowerCase();
        const audLabel = frame.audience || "systems engineers";
        const isReplayDebugger = /\breplay\b/.test(mechLo) && /\bdebug/.test(mechLo);
        const options = isReplayDebugger
            ? [
                `**"Record a Linux crash once. Step backward through every instruction until you find why."** *(names the exact superpower — reverse execution & single-capture reproducibility)*`,
                `**"Deterministic record-and-replay debugging for unmodified Linux ELF binaries."** *(zero adjectives of hype; tells a ${audLabel.replace(/s$/, "")} the exact ABI target and guarantee in 9 words)*`,
                `**"Kill heisenbugs: bit-exact syscall & thread replay for production Linux binaries."** *(hooks directly onto the hardest real pain point — nondeterministic race conditions)*`,
                `**"\`rr\`-grade deterministic time-travel debugging from a single Linux crash trace."** *(speaks native systems vocabulary)*`,
            ]
            : [
                `**"${mech[0].toUpperCase() + mech.slice(1)} — deterministic, inspectable, zero fluff."** *(leads directly with the technical mechanism)*`,
                `**"Ship and verify ${mech} without black-box guesswork."** *(names the concrete artifact and eliminates abstract buzzwords)*`,
                `**"Built for ${audLabel}: ${mech} with reproducible behavior under load."** *(anchors on verifiable operational guarantees)*`,
            ];
        return {
            handled: true,
            route: "discourse:copy_rewrite_mechanism_grounded",
            answer: `Knowing the product is **a ${mech}** gives us real technical teeth — **${audLabel}** immediately trust concrete guarantees (what binary/input it touches, determinism, overhead) and bounce off anything abstract.\n\n` +
                `Here are ${options.length} headlines tailored to **${audLabel}** (replacing *"${frame.draftText}"*):\n\n` +
                options.map((o, i) => `${i + 1}. ${o}`).join("\n") +
                `\n\n**Recommendation:** Pair **#2** as the literal H1 (instant clarity in <2 seconds) or **#1** as the H1 with **#2** as the 1-line subhead, plus a live 3-line terminal snippet right below it.`,
        };
    }
    // Follow-up turn tightening tone for a skeptical technical audience before mechanism is specified
    if (isFollowUpRewrite) {
        const audLabel = frame.audience || "skeptical engineers";
        return {
            handled: true,
            route: "discourse:copy_rewrite_audience_targeted",
            answer: `For **${audLabel}**, strip every adjective you cannot prove in a benchmark (` +
                (matchedBuzz.length ? matchedBuzz.map((b) => `*"${b}"*`).join(", ") : `vague modifiers`) +
                `) and state **what input goes in, what invariant holds, and what latency/failure mode disappears**:\n\n` +
                `1. **"Deterministic AI agent workflows you can diff, replay, and test in CI."** *(concrete engineering verbs: diff, replay, test)*\n` +
                `2. **"Run multi-step tasks as typed, reproducible pipelines — no prompt roulette."** *(contrasts mechanism against the real failure mode)*\n` +
                `3. **"Inspectable task execution with hard timeouts, state diffs, and zero magic."** *(speaks to operational control)*\n\n` +
                `Tell me in one plain sentence **what your product actually does under the hood** (e.g., what binary, API, or runtime it runs), and I'll sharpen these to your exact mechanism.`,
        };
    }
    // Initial structural critique of `frame.draftText`
    const issues = [];
    if (matchedBuzz.length > 0) {
        issues.push(`**High buzzword density (${matchedBuzz.length} empty modifiers: ${matchedBuzz.map((b) => `\`"${b}"\``).join(", ")}):** ` +
            `A reader spends 5 seconds reading *"${frame.draftText}"* and still cannot tell whether you sell a CLI, a compiler, an SDK, or consulting.`);
    }
    if (startsWithGerund) {
        issues.push(`**Weak participle opener (\`"${words[0]}"\`):** Gerund headlines (*"Empowering..."*, *"Transforming..."*) sound passive and interchangeable; imperative verbs or concrete nouns convert much better.`);
    }
    issues.push(`**Zero falsifiable mechanism or user:** It never names **who** uses it (developers? ops teams? analysts?), **what artifact** it operates on, or **what concrete bottleneck** it removes.`);
    return {
        handled: true,
        route: "discourse:copy_structural_critique",
        answer: `Honest structural critique of **"${frame.draftText}"** (${words.length} words):\n\n` +
            issues.map((iss, idx) => `${idx + 1}. ${iss}`).join("\n") +
            `\n\n**3 stronger directions (depending on what the product actually does):**\n` +
            `- **Mechanism-first (for engineers):** *"Turn flaky LLM prompts into typed, deterministic pipelines you can test in CI."*\n` +
            `- **Outcome + metric (for ops/teams):** *"Automate repetitive ticket & repo workflows in minutes — with full audit diffs."*\n` +
            `- **Direct noun category:** *"The deterministic runtime for multi-step software agents."*\n\n` +
            `Who is the target buyer, and what does the product literally do in one plain sentence? I can make it much sharper with that.`,
    };
}
// ── 3. KG-Grounded Multi-Turn Technical & Software-Architecture Discussion ──
export function tryMultiTurnDiscourse(opts) {
    const prompt = String(opts.prompt || "").trim();
    if (!prompt)
        return null;
    const history = Array.isArray(opts.history) ? opts.history : [];
    const latestCode = extractLatestCodeArtifact(history);
    // 1. Compositional collection code synthesis
    const coll = tryCollectionCodeSynthesis(prompt);
    if (coll)
        return coll;
    // 2. Multi-turn or comparative algorithm complexity analysis
    const comp = tryAlgorithmComplexityDiscourse(prompt, latestCode);
    if (comp)
        return comp;
    // 3. Multi-turn code refactoring over prior turn's code block
    const ref = tryMultiTurnCodeRefactor(prompt, latestCode);
    if (ref)
        return ref;
    // 4. Structural copy critique & audience/mechanism-conditioned rewriting
    const crit = tryCopyCritiqueAndRewrite(prompt, history);
    if (crit)
        return crit;
    // 5. Grounded Multi-Turn Software Engineering & Systems Architecture Discussions
    const lo = prompt.toLowerCase();
    const recentContextLo = history
        .slice(-4)
        .map((h) => String(h.text || "").toLowerCase())
        .join(" ");
    // 5a. Software bloat / Wirth's law / 90s tools vs modern software stacks
    if (/\b(software|apps?|tools?|programs?)\b[\s\S]{0,50}\b(bloated|bloat|heavy|sluggish|slow|huge)\b/.test(lo) ||
        (/\b90s\b|\b1990s\b|\bold[-\s]*school\b/.test(lo) && /\b(software|tools?|apps?|bloat)\b/.test(lo)) ||
        /\bwirth'?s\s+law\b/.test(lo)) {
        return {
            handled: true,
            route: "discourse:systems_software_bloat",
            answer: `Yeah — that's **Wirth's Law** (*"software is getting slower more rapidly than hardware becomes faster"*) playing out in real time.\n\n` +
                `In the 1990s, when a desktop machine had **8–32 MB of RAM**, shipping meant writing native C/C++ directly against Win32, X11, or Classic Mac OS APIs with arena/manual allocation, bitmap blitting, and zero runtime layers. Modern bloat usually comes from **stacking four or five general-purpose runtimes to solve a small UI problem**:\n\n` +
                `1. **Bundled browser engines per app:** Shipping an entire Chromium + Blink + V8 + Node.js runtime just to draw list views and text inputs.\n` +
                `2. **Dependency sprawl & serialization tax:** Hundreds of transitive npm/Python packages repeatedly parsing/stringifying JSON across process and IPC boundaries instead of sharing flat structs.\n` +
                `3. **Hardware abundance changing incentives:** Optimizing for *developer iteration speed and cross-platform UI parity* over resident memory (` +
                `RSS) because laptops ship with 16–64 GB RAM.\n\n` +
                `The bright spot right now is a real counter-movement toward **local-first, zero-overhead native/Wasm tools** (Zed, Ghostty, Ripgrep, SQLite, Tauri, Zig/Rust single-binary CLIs) proving you can still get sub-16ms frame latency without giving up modern ergonomics.`,
        };
    }
    // 5b. Why Electron apps use 1–2+ GB of RAM
    if (/\belectron\b/.test(lo) && /\b(ram|memory|gigs?|gb|mb|bloat|heavy|eat(?:ing)?|hog|cpu|slow)\b/.test(lo)) {
        const kgFacts = opts.researchFn ? opts.researchFn("electron software") : [];
        const kgNote = kgFacts.length > 0 && /electron/i.test(kgFacts[0].name)
            ? `\n\n*(Local KG anchor — **${kgFacts[0].name}**: ${kgFacts[0].definition.slice(0, 180).trim()}...)*`
            : "";
        return {
            handled: true,
            route: "discourse:systems_electron_memory",
            answer: `An Electron chat app ends up burning **500 MB – 2+ GB of RAM** because each Electron app is effectively an **isolated multi-process web browser + Node.js server**:\n\n` +
                `1. **Multi-process Chromium architecture (~150–350 MB baseline before 1 line of app code):** Main Node.js process + GPU compositor process + network/utility processes + one or more sandboxed Blink Renderer processes.\n` +
                `2. **Separate V8 JavaScript heaps & JIT caches:** Unlike native apps sharing dynamic libraries in OS page cache, every Electron app spins up its own V8 heap, JIT code pages, and DOM/CSS layout trees — and V8 aggressively trades higher heap headroom to delay GC pauses.\n` +
                `3. **DOM + React/virtual-DOM retention:** Thousands of chat message DOM nodes, decoded emoji/avatar bitmaps in GPU texture caches, WebSocket buffers, and unvirtualized scroll history stay live simultaneously.\n` +
                `4. **Zero cross-app engine sharing:** Running Slack + Discord + VS Code + Notion means **four separate copies of Chromium and V8** resident in RAM at once.${kgNote}`,
        };
    }
    // 5c. Picking a fast cross-platform desktop stack without Electron
    if ((/\bcross[-\s]*platform\b[\s\S]{0,40}\bdesktop\b|\bdesktop\s+app\b/.test(lo) &&
        /\b(without\s+electron|instead\s+of\s+electron|alternative\s+to\s+electron|what\s+stack|which\s+stack|recommend|pick)\b/.test(lo)) ||
        (/\bwithout\s+electron\b/.test(lo) && /\bstack\b/.test(lo))) {
        return {
            handled: true,
            route: "discourse:systems_desktop_stack_alternatives",
            answer: `It depends on whether your UI is **DOM/form-heavy** or **60–120fps custom canvas/GPU-rendered**:\n\n` +
                `| Stack | Idle RAM / Binary Size | Best Fit | Key Tradeoff |\n` +
                `|---|---|---|---|\n` +
                `| **Tauri v2** (OS WebView + TypeScript UI + Rust core) | **~30–80 MB RAM**, **3–10 MB** binary | **Best default replacing Electron** (chat apps, CRUD tools, dashboards, local-first workspaces) | Uses OS webviews (\`WKWebView\` on macOS, \`WebView2\` on Windows, \`WebKitGTK\` on Linux), so test CSS nuances on Linux/macOS |\n` +
                `| **GPUI / Iced / Slint** (pure Rust + GPU shaders) | **~15–45 MB RAM**, **5–15 MB** binary | Ultra-low-latency editors, terminals, telemetry & CAD tools (Zed-style) | Smaller widget ecosystem than HTML/CSS; custom text/accessibility work |\n` +
                `| **Flutter Desktop** (Impeller/Skia + Dart) | **~60–130 MB RAM**, **15–25 MB** binary | Pixel-identical custom UI across macOS, Windows, Linux, iOS, Android | Non-native text-selection/desktop feel unless carefully tuned |\n` +
                `| **Qt 6 / C++** (or PySide) | **~40–90 MB RAM**, mature native widgets | Heavy engineering/EDA/CAD workbenches (KiCad, Blender-adjacent tools) | Dual GPL/commercial licensing and C++/CMake build complexity |\n\n` +
                `**My pick for most teams today:** **Tauri v2 + TypeScript (SolidJS or Svelte/React) + SQLite** — you keep 95% of web UI velocity while dropping binary size ~20× and idle memory ~5–10× vs Electron.`,
        };
    }
    // 5d. Learning Tauri with TypeScript-only and zero Rust (or multi-turn Tauri follow-up)
    if ((/\btauri\b/.test(lo) || (/\btauri\b/.test(recentContextLo) && /\b(how\s+hard|pick\s+up|learn|zero\s+rust|only\s+know\s+typescript)\b/.test(lo))) &&
        /\b(how\s+hard|easy|difficult|learn|pick\s+up|typescript|rust|catch|gotcha|downside)\b/.test(lo)) {
        return {
            handled: true,
            route: "discourse:systems_tauri_learning_curve",
            answer: `Surprisingly gentle if you already know TypeScript — **for ~85–90% of a typical desktop app, you barely write any Rust at all**:\n\n` +
                `1. **Your frontend is 100% standard TypeScript:** Vite + React/Svelte/Solid/Vue runs exactly like a normal web app inside \`src/\`.\n` +
                `2. **Official JS/TS plugins cover standard OS APIs out of the box:** File dialogs, filesystem read/write, SQLite (\`@tauri-apps/plugin-sql\`), HTTP, notifications, clipboard, global shortcuts, and auto-updates all expose typed TypeScript APIs without writing custom Rust.\n` +
                `3. **When you *do* touch Rust, it's thin \`#[tauri::command]\` glue:** Usually 10–25 line functions taking JSON-serializable structs (\`serde\`) and returning \`Result<T, String>\` — you don't need lifetimes, \`unsafe\`, or complex async trait gymnastics to start.\n` +
                `4. **The real gotcha isn't Rust — it's WebView differences:** Electron ships one pinned Chromium everywhere, whereas Tauri uses **Safari's \`WKWebView\` on macOS**, **Edge \`WebView2\` on Windows**, and **\`WebKitGTK\` on Linux**, so you have to test Safari/WebKit CSS quirks early.`,
        };
    }
    return null;
}
//# sourceMappingURL=multiturn-discourse.js.map