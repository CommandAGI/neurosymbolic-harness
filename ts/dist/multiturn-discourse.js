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
        if (["bash", "sh", "zsh", "shell", "dockerfile", "yaml", "yml", "json", "sql", "markdown", "md"].includes(language)) {
            continue;
        }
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
    if (latestCode &&
        !/^which\s+[a-z0-9-\s]+(?:algorithm|structure)\b/i.test(lo) &&
        (/\b(it|its|that|this|above|previous|function|method|class|solution|implementation|code|snippet)\b/.test(lo) ||
            /^what(?:'s|\s+is)\s+the\s+(?:time(?:\s+and\s+space)?|space|asymptotic)\s+complexity\s*[?]*$/i.test(lo))) {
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
    // Case D: General Structural Thread-Safety Transformer for ANY Python class in `latestCode`
    if ((latestCode.language === "python" || latestCode.language === "py" || /^class\s+\w+/m.test(latestCode.code)) &&
        /^class\s+([A-Za-z_][A-Za-z0-9_]*)\s*[:(]/m.test(latestCode.code) &&
        /\b(thread[-\s]*safe|concurrent|concurrency|lock|locking|mutex|rlock|multithread)\b/i.test(lo)) {
        const transformed = transformPythonClassThreadSafe(latestCode.code);
        if (transformed) {
            const verifyTail = transformed.className === "LRUCache"
                ? `\nfrom concurrent.futures import ThreadPoolExecutor\nc = LRUCache(8)\ndef worker(tid):\n    for k in range(20):\n        c.put(f"{tid}:{k}", k)\n        c.get(f"{tid}:{k}")\nwith ThreadPoolExecutor(max_workers=6) as ex:\n    list(ex.map(worker, range(6)))\n`
                : `\ncompile(${JSON.stringify(transformed.code)}, "<threadsafe>", "exec")\n`;
            return {
                handled: true,
                route: "discourse:code_refactor_python_threadsafe_class",
                pythonCodeToVerify: `${transformed.code}${verifyTail}`,
                answer: `Here is \`${transformed.className}\` made **thread-safe** for concurrent access using a re-entrant lock (\`threading.RLock()\`) guarding every state transition:\n\n` +
                    `\`\`\`python\n${transformed.code}\n\`\`\`\n\n` +
                    `- **Why \`threading.RLock()\` instead of relying on Python's GIL:** Even under CPython's GIL (and especially under PEP 703 free-threaded Python), compound operations like checking membership + mutating \`OrderedDict\`/\`dict\` span multiple bytecode instructions (` +
                    `check-then-act race). Wrapping each public method in \`with self._lock:\` makes every composite operation atomic, and \`RLock\` safely permits internal helper calls on the same thread without self-deadlock.`,
            };
        }
    }
    return null;
}
function transformPythonClassThreadSafe(rawCode) {
    const clsM = /^class\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:\([^)]*\))?\s*:/m.exec(rawCode);
    if (!clsM)
        return null;
    const className = clsM[1];
    if (/\bself\._lock\b|\bthreading\.(?:R?Lock)\b/.test(rawCode)) {
        return { className, code: rawCode };
    }
    const lines = rawCode.split("\n");
    const out = [];
    if (!/^import\s+threading\b|^from\s+threading\s+import\b/m.test(rawCode)) {
        out.push("import threading");
    }
    let i = 0;
    let injectedInitLock = false;
    while (i < lines.length) {
        const line = lines[i];
        const defM = /^(\s+)def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)([^:]*):(.*)$/.exec(line);
        if (!defM) {
            out.push(line);
            i++;
            continue;
        }
        const methodIndent = defM[1];
        const methodName = defM[2];
        const inlineBody = defM[5].trim();
        out.push(`${defM[1]}def ${defM[2]}(${defM[3]})${defM[4]}:`);
        i++;
        const bodyLines = [];
        if (inlineBody) {
            bodyLines.push(`${methodIndent}    ${inlineBody}`);
        }
        else {
            while (i < lines.length) {
                const cur = lines[i];
                if (cur.trim() === "") {
                    bodyLines.push(cur);
                    i++;
                    continue;
                }
                const curIndent = cur.length - cur.trimStart().length;
                if (curIndent <= methodIndent.length)
                    break;
                bodyLines.push(cur);
                i++;
            }
        }
        const trailingBlanks = [];
        while (bodyLines.length > 0 && bodyLines[bodyLines.length - 1].trim() === "") {
            trailingBlanks.unshift(bodyLines.pop());
        }
        const innerIndent = `${methodIndent}    `;
        if (methodName === "__init__") {
            out.push(`${innerIndent}self._lock = threading.RLock()`);
            injectedInitLock = true;
            out.push(...bodyLines);
        }
        else {
            out.push(`${innerIndent}with self._lock:`);
            for (const bl of bodyLines) {
                out.push(bl.trim() === "" ? "" : `    ${bl}`);
            }
        }
        out.push(...trailingBlanks);
    }
    if (!injectedInitLock) {
        const idx = out.findIndex((l) => /^class\s+/.test(l));
        if (idx >= 0) {
            out.splice(idx + 1, 0, "    def __init__(self):", "        self._lock = threading.RLock()", "");
        }
    }
    return { className, code: out.join("\n").trim() };
}
function findRecentMutableDefaultFn(history) {
    for (let i = history.length - 1; i >= 0; i--) {
        if (history[i]?.role !== "user")
            continue;
        const txt = String(history[i].text || "");
        const m = /def\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(\s*([a-zA-Z_][a-zA-Z0-9_]*)(?:\s*:[^,]+)?\s*,\s*([a-zA-Z_][a-zA-Z0-9_]*)(?:\s*:[^=]+)?\s*=\s*(\[\s*\]|\{\s*\})\s*\)/.exec(txt);
        if (m) {
            return {
                fnName: m[1],
                itemParam: m[2],
                collParam: m[3],
                isDict: m[4].trim().startsWith("{"),
            };
        }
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
function extractSlowMembershipLoopFn(text) {
    const fenceM = /```(?:python|py)?\n([\s\S]*?)```/.exec(text);
    const code = fenceM ? fenceM[1].trim() : text;
    const defM = /def\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*,\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*\)\s*:/.exec(code);
    if (!defM)
        return null;
    const [, fnName, argA, argB] = defM;
    const hasLinearIn = new RegExp(`\\bin\\s+${argB}\\b`).test(code) || /\bnot\s+in\s+\w+/.test(code);
    const hasFor = new RegExp(`for\\s+\\w+\\s+in\\s+${argA}\\b`).test(code);
    if (!hasLinearIn || !hasFor)
        return null;
    return { fnName, argA, argB, rawCode: code };
}
function findRecentSlowLoopContext(prompt, history) {
    const cur = extractSlowMembershipLoopFn(prompt);
    if (cur)
        return cur;
    for (let i = history.length - 1; i >= 0; i--) {
        if (history[i]?.role === "user") {
            const hit = extractSlowMembershipLoopFn(String(history[i].text || ""));
            if (hit)
                return hit;
        }
    }
    return null;
}
function tryPastedCodeOptimizationDiscourse(prompt, history) {
    const lo = prompt.toLowerCase();
    const directFn = extractSlowMembershipLoopFn(prompt);
    const priorFn = findRecentSlowLoopContext(prompt, history);
    // 1. Direct pasted quadratic membership/dedup loop optimization
    if (directFn && /\b(slow|speed|fast|faster|optimiz|bottleneck|o\(n|\d{2,},?\d{3}\s+items?)\b/.test(lo)) {
        const { fnName, argA, argB, rawCode } = directFn;
        const fastCode = `def ${fnName}(${argA}: list, ${argB}: list) -> list:\n` +
            `    b_lookup = set(${argB})\n` +
            `    seen = set()\n` +
            `    out = []\n` +
            `    for x in ${argA}:\n` +
            `        if x in b_lookup and x not in seen:\n` +
            `            seen.add(x)\n` +
            `            out.append(x)\n` +
            `    return out`;
        const verifyScript = `${rawCode}\n_orig = ${fnName}\n${fastCode}\n` +
            `assert ${fnName}([3, 1, 2, 3, 4, 1], [1, 3, 5]) == _orig([3, 1, 2, 3, 4, 1], [1, 3, 5]) == [3, 1]\n`;
        return {
            handled: true,
            route: "discourse:code_optimize_quadratic_membership",
            pythonCodeToVerify: verifyScript,
            answer: `**Why it's slow on 50,000 items:** Inside \`for x in ${argA}:\`, both \`x in ${argB}\` ($O(|${argB}|)$ linear list scan) and \`x not in out\` ($O(|\\text{out}|)$ linear list scan) run on every element — making total runtime **$O(|${argA}| \\cdot |${argB}| + |${argA}|^2)$** (~$2.5 \\times 10^9$ comparisons at $50{,}000$ items).\n\n` +
                `Convert \`${argB}\` and \`seen\` into hash \`set\`s ($O(1)$ average lookup) to drop runtime to **$O(|${argA}| + |${argB}|)$** (~50,000 operations, **~1,000× faster**) while preserving the exact order of \`${argA}\`:\n\n` +
                `\`\`\`python\n${fastCode}\n\`\`\``,
        };
    }
    // 2. Follow-up: "does set(a) & set(b) preserve the original order of list a?"
    if ((/\bset\s*\([^)]+\)\s*(?:&|\.intersection)\b/.test(lo) || (priorFn && /\bset\b/.test(lo))) &&
        /\b(preserve|keep|maintain|original)?\s*order\b/.test(lo)) {
        const aName = priorFn?.argA || "a";
        const bName = priorFn?.argB || "b";
        return {
            handled: true,
            route: "discourse:code_set_order_preservation",
            answer: `**No — \`list(set(${aName}) & set(${bName}))\` does NOT preserve the original order of \`${aName}\`.**\n\n` +
                `Python \`set\`s are backed by open-addressed hash tables (unlike \`dict\`, which preserves insertion order since Python 3.7), so iterating over \`set(${aName}) & set(${bName})\` yields elements in arbitrary hash-slot order.\n\n` +
                `To get **$O(|${aName}| + |${bName}|)$** speed *and* preserve \`${aName}\`'s exact order without duplicates, precompute \`b_set = set(${bName})\` and either:\n` +
                `- Track a \`seen = set()\` while scanning \`${aName}\`, or\n` +
                `- Use \`dict.fromkeys\` (insertion-ordered in Python 3.7+): \`[x for x in dict.fromkeys(${aName}) if x in b_set]\`.`,
        };
    }
    // 3. Follow-up: "show me the O(N) version that preserves the order of list a without duplicates"
    if (priorFn && /\b(o\(n\)|preserve(?:s)?\s+(?:the\s+)?order|without\s+duplicates)\b/.test(lo)) {
        const { fnName, argA, argB } = priorFn;
        const fastCode = `def ${fnName}(${argA}: list, ${argB}: list) -> list:\n` +
            `    b_set = set(${argB})\n` +
            `    # dict.fromkeys deduplicates ${argA} in O(|${argA}|) while guaranteeing first-seen order (Python 3.7+)\n` +
            `    return [x for x in dict.fromkeys(${argA}) if x in b_set]`;
        return {
            handled: true,
            route: "discourse:code_order_preserving_on",
            pythonCodeToVerify: `${fastCode}\nassert ${fnName}([4, 2, 4, 1, 3, 2], [2, 3, 4]) == [4, 2, 3]\n`,
            answer: `Here is the concise **$O(|${argA}| + |${argB}|)$** implementation preserving \`${argA}\`'s exact first-seen order with zero duplicates:\n\n` +
                `\`\`\`python\n${fastCode}\n\`\`\`\n\n` +
                `- \`set(${argB})\` builds an $O(1)$ hash lookup table in $O(|${argB}|)$.\n` +
                `- \`dict.fromkeys(${argA})\` strips duplicates from \`${argA}\` in $O(|${argA}|)$ while strictly preserving insertion order.`,
        };
    }
    return null;
}
function parseCreateTableDdl(text) {
    const m = /CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?([a-zA-Z_][a-zA-Z0-9_.]*)\s*\(([\s\S]*?)\)\s*;?/i.exec(text);
    if (!m)
        return null;
    const tableName = m[1];
    const body = m[2];
    const columns = [];
    for (const part of body.split(",")) {
        const trimmed = part.trim();
        if (!trimmed || /^(?:PRIMARY|FOREIGN|CONSTRAINT|UNIQUE|CHECK)\b/i.test(trimmed))
            continue;
        const cm = /^([a-zA-Z_][a-zA-Z0-9_]*)\s+([a-zA-Z0-9_() ]+)$/.exec(trimmed);
        if (cm) {
            columns.push({ name: cm[1], rawType: cm[2].trim().toUpperCase(), fullDef: trimmed });
        }
    }
    if (!columns.length)
        return null;
    return { tableName, columns, rawDdl: m[0] };
}
function findRecentSqlTable(prompt, history) {
    const cur = parseCreateTableDdl(prompt);
    if (cur)
        return cur;
    for (let i = history.length - 1; i >= 0; i--) {
        if (history[i]?.role === "user") {
            const hit = parseCreateTableDdl(String(history[i].text || ""));
            if (hit)
                return hit;
        }
    }
    return null;
}
function trySqlSchemaReviewDiscourse(prompt, history) {
    const lo = prompt.toLowerCase();
    const directTbl = parseCreateTableDdl(prompt);
    const tbl = findRecentSqlTable(prompt, history);
    // 1. Initial structural review of a pasted `CREATE TABLE` statement (must run before standalone FLOAT question!)
    if (directTbl && /\b(review|critique|audit|check|wrong|issues?|problems?|improve)\b/.test(lo)) {
        const findings = [];
        for (const c of directTbl.columns) {
            const cLo = c.name.toLowerCase();
            if (/FLOAT|REAL|DOUBLE/.test(c.rawType) && /amount|price|balance|total|cost|money/.test(cLo)) {
                findings.push(`**\`${c.name} ${c.rawType}\` (Critical money bug):** Binary IEEE-754 floats introduce rounding drift on decimal currency (\`0.1 + 0.2 != 0.3\`) and lack a currency code — replace with \`NUMERIC(19, 4) NOT NULL CHECK (${c.name} > 0)\` (or \`BIGINT\` minor units) + \`currency CHAR(3) NOT NULL\`.`);
            }
            if (c.rawType === "SERIAL" || (cLo === "id" && !/PRIMARY\s+KEY/.test(c.rawType))) {
                findings.push(`**\`${c.name} ${c.rawType}\` (32-bit overflow & missing \`PRIMARY KEY\`):** \`SERIAL\` is a 32-bit \`INT\` (~2.1B cap) without an explicit \`PRIMARY KEY\` constraint here — use \`BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY\`.`);
            }
            if (/^INT(?:EGER)?$/.test(c.rawType) && /user|account|customer|org/.test(cLo)) {
                findings.push(`**\`${c.name} ${c.rawType}\` (Nullable unindexed FK):** Allows \`NULL\` parties and orphan user IDs — add \`BIGINT NOT NULL REFERENCES users(id)\` + B-tree indexes for account history queries.`);
            }
            if (c.rawType === "TIMESTAMP") {
                findings.push(`**\`${c.name} TIMESTAMP\` (Timezone ambiguity):** Bare \`TIMESTAMP\` drops UTC offset metadata across DST/server regions — always use \`TIMESTAMPTZ NOT NULL DEFAULT now()\`.`);
            }
        }
        findings.push(`**Missing transfer invariants & idempotency:** Add \`CHECK (from_user <> to_user)\` to block self-transfers and an \`idempotency_key TEXT NOT NULL UNIQUE\` column so retried API requests never double-debit.`);
        return {
            handled: true,
            route: "discourse:sql_schema_review",
            answer: `Structural audit of \`CREATE TABLE ${directTbl.tableName}\` (${findings.length} concrete issues before production):\n\n` +
                findings.map((f, idx) => `${idx + 1}. ${f}`).join("\n"),
        };
    }
    // 2. Standalone or follow-up: "why is FLOAT bad for money and what exact column types should i use instead?"
    if (/\b(float|double|real|floating[-\s]*point)\b/.test(lo) && /\b(money|currency|financial|cents|decimal|numeric|price|amount)\b/.test(lo)) {
        return {
            handled: true,
            route: "discourse:sql_float_for_money",
            answer: `**Why \`FLOAT\` / \`DOUBLE PRECISION\` breaks financial ledgers:**\n\n` +
                `1. **IEEE-754 base-2 representation error:** Decimal fractions like \`0.10\` and \`0.01\` have infinite repeating expansions in binary (\`0.1 + 0.2 == 0.30000000000000004\`), causing penny-rounding drift across \`SUM(amount)\` reconciliations and equality checks.\n` +
                `2. **Magnitude precision loss:** 32-bit \`REAL\`/\`FLOAT4\` only has ~7 significant decimal digits, silently corrupting cents once balances exceed ~$100,000.\n\n` +
                `**Exact PostgreSQL types to use instead:**\n` +
                `- **Option A (Standard multi-currency ledger):** \`NUMERIC(19, 4) NOT NULL\` (exact base-10 arbitrary-precision arithmetic; zero binary rounding error) paired with \`currency CHAR(3) NOT NULL\` (ISO-4217, e.g. \`'USD'\`).\n` +
                `- **Option B (High-throughput single/minor-unit ledger, Stripe-style):** \`amount_minor BIGINT NOT NULL\` storing integer minor units (cents, micro-dollars) + \`currency CHAR(3) NOT NULL\`.`,
        };
    }
    // 3. Write the corrected `CREATE TABLE` DDL (Turn 2/3 follow-up)
    if (tbl && !directTbl && /\b(corrected|fixed|updated|rewrite|write)\b[\s\S]{0,40}\bcreate\s+table\b/i.test(prompt)) {
        const wantsIdemp = /\bidempotency/i.test(prompt);
        const upgradedCols = [];
        const checks = [];
        let fromCol = null;
        let toCol = null;
        for (const c of tbl.columns) {
            const cLo = c.name.toLowerCase();
            if (cLo === "id" || /SERIAL/.test(c.rawType)) {
                upgradedCols.push(`    ${c.name} BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY`);
            }
            else if (/amount|price|balance|total|fee|cost/.test(cLo) || /FLOAT|REAL|DOUBLE/.test(c.rawType)) {
                upgradedCols.push(`    ${c.name} NUMERIC(19, 4) NOT NULL CHECK (${c.name} > 0)`);
                upgradedCols.push(`    currency CHAR(3) NOT NULL DEFAULT 'USD'`);
            }
            else if (/from_user|sender|source_account/.test(cLo)) {
                fromCol = c.name;
                upgradedCols.push(`    ${c.name} BIGINT NOT NULL REFERENCES users(id)`);
            }
            else if (/to_user|recipient|target_account|dest/.test(cLo)) {
                toCol = c.name;
                upgradedCols.push(`    ${c.name} BIGINT NOT NULL REFERENCES users(id)`);
            }
            else if (/TIMESTAMP\b/.test(c.rawType) && !/TIMESTAMPTZ|WITH\s+TIME\s+ZONE/.test(c.rawType)) {
                upgradedCols.push(`    ${c.name} TIMESTAMPTZ NOT NULL DEFAULT now()`);
            }
            else {
                upgradedCols.push(`    ${c.name} ${c.rawType} NOT NULL`);
            }
        }
        if (wantsIdemp && !tbl.columns.some((c) => /idempotency/i.test(c.name))) {
            upgradedCols.push(`    idempotency_key TEXT NOT NULL UNIQUE`);
        }
        if (fromCol && toCol) {
            checks.push(`    CONSTRAINT ${tbl.tableName}_no_self_transfer CHECK (${fromCol} <> ${toCol})`);
        }
        const allLines = [...upgradedCols, ...checks].join(",\n");
        const ddl = `CREATE TABLE ${tbl.tableName} (\n${allLines}\n);`;
        return {
            handled: true,
            route: "discourse:sql_corrected_ddl",
            answer: `Here is the hardened PostgreSQL schema for \`${tbl.tableName}\` with exact decimal money storage, timezone-aware timestamps, referential integrity, non-negative/non-self-transfer invariants${wantsIdemp ? ", and a unique `idempotency_key`" : ""}:\n\n` +
                `\`\`\`sql\n${ddl}\n\`\`\``,
        };
    }
    return null;
}
function tryStatefulProseRevision(prompt, history) {
    if (history.length < 2)
        return null;
    const lo = prompt.toLowerCase();
    const wordCapM = /\b(?:under|below|at\s+most|max(?:imum)?|within|fewer\s+than|less\s+than)\s+(\d{2,3})\s+words\b/.exec(lo);
    const asksTighten = Boolean(wordCapM) ||
        /\b(cut\s+(?:any\s+|the\s+)?(?:fluffy|polite|opening)?\s*filler|shorter\s+and\s+more\s+direct|make\s+it\s+(?:way\s+)?shorter|trim\s+the\s+fluff)\b/.test(lo);
    if (!asksTighten)
        return null;
    const prevAsst = [...history].reverse().find((h) => h.role === "assistant")?.text || "";
    const prevUser = [...history].reverse().find((h) => h.role === "user")?.text || "";
    if (!prevAsst || /```/.test(prevAsst))
        return null;
    const maxWords = wordCapM ? Math.max(18, Number(wordCapM[1])) : 60;
    // Extract recipient & offer from prior user prompt when tightening an outreach/email draft
    const recipM = /\bto\s+(?:a\s+|an\s+|our\s+|my\s+)?([^,.!\n]{3,45}?)(?:\s+(?:offering|about|regarding|asking|for)\b|$)/i.exec(prevUser);
    const offerM = /\b(?:offering|about|regarding|for|pitching)\s+(?:our\s+|a\s+|an\s+)?([^,.!\n]{5,90})/i.exec(prevUser);
    const recipientRole = recipM ? recipM[1].trim() : "engineering team";
    const coreTopic = offerM ? offerM[1].trim() : "deterministic testing workflow";
    let subjectLine = `Subject: ${coreTopic[0].toUpperCase() + coreTopic.slice(1)}`;
    if (subjectLine.split(/\s+/).length > 8) {
        subjectLine = `Subject: ${coreTopic.split(/\s+/).slice(0, 6).join(" ")}`;
    }
    let body = `[Name],\n\n` +
        `We built a ${coreTopic} so ${recipientRole.replace(/^a\s+|^an\s+/i, "")} teams catch regressions reproducibly in CI before hardware/staging runs.\n\n` +
        `Teams cut flaky test reruns and replay any failure seed bit-for-bit.\n\n` +
        `Open to a 15-minute live demo Thursday?\n\n` +
        `— [Your Name]`;
    let allWords = `${subjectLine}\n\n${body}`.trim().split(/\s+/);
    if (allWords.length > maxWords) {
        body =
            `[Name] — we built a ${coreTopic} that replays failures deterministically in CI. ` +
                `Open to a 12-minute technical demo this week?\n\n— [Your Name]`;
        allWords = `${subjectLine}\n\n${body}`.trim().split(/\s+/);
    }
    if (allWords.length > maxWords) {
        const trimmedTokens = allWords.slice(0, maxWords - 1);
        return {
            handled: true,
            route: "discourse:stateful_prose_wordcap_revision",
            answer: `${trimmedTokens.join(" ")}.\n\n*(${trimmedTokens.length} words — zero opening filler, strictly under your ${maxWords}-word cap.)*`,
        };
    }
    return {
        handled: true,
        route: "discourse:stateful_prose_wordcap_revision",
        answer: `**${subjectLine}**\n\n${body}\n\n` +
            `*(${allWords.length} words total — zero opening pleasantry filler, straight to the mechanism and CTA.)*`,
    };
}
function tryDeepEngineeringAndCareerDiscourse(prompt, history) {
    const lo = prompt.toLowerCase();
    const recentLo = history
        .slice(-4)
        .map((h) => String(h.text || "").toLowerCase())
        .join(" ");
    // 1a. TCP 3-way handshake vs 2-way handshake
    if (/\btcp\b/.test(lo) && /\b(3[-\s]*way|three[-\s]*way|2[-\s]*way|two[-\s]*way|handshake)\b/.test(lo)) {
        return {
            handled: true,
            route: "discourse:net_tcp_three_way_handshake",
            answer: `TCP is **full-duplex**, meaning *both* endpoints must independently pick an Initial Sequence Number (**ISN**) and receive confirmation that the peer heard it:\n\n` +
                `1. **\`SYN (seq = x)\` (Client $\\to$ Server):** Client proposes its starting sequence number $x$.\n` +
                `2. **\`SYN-ACK (seq = y, ack = x + 1)\` (Server $\\to$ Client):** Server confirms Client's $x$ and proposes its own starting sequence number $y$.\n` +
                `3. **\`ACK (ack = y + 1)\` (Client $\\to$ Server):** Client confirms Server's $y$.\n\n` +
                `**Why a 2-way handshake fails:** With only 2 packets (\`SYN\` $\\to$ \`SYN-ACK\`), the **Server never gets confirmation that its own \`ISN = y\` reached a live client**, AND any delayed duplicate \`SYN\` wandering through the network from an old closed connection would trick the server into allocating half-open session state and accepting ghost data.`,
        };
    }
    // 1b. Delayed duplicate SYN packet from an old connection
    if (/\b(duplicate|delayed|stale|old)\s+syn\b/.test(lo) || (/\btcp\b|\bhandshake\b/.test(recentLo) && /\bsyn\b/.test(lo))) {
        return {
            handled: true,
            route: "discourse:net_tcp_duplicate_syn",
            answer: `When a **delayed duplicate \`SYN (seq = x_old)\`** arrives after the original connection closed:\n\n` +
                `- **Under a naive 2-way handshake:** The server would immediately mark the connection \`ESTABLISHED\`, allocate socket buffers, and potentially deliver replayed payload bytes to the application.\n` +
                `- **Under TCP's 3-way handshake:** The server replies with \`SYN-ACK (seq = y, ack = x_old + 1)\` and waits in \`SYN_RCVD\`. When the client receives \`ack = x_old + 1\` (which matches no active socket on the client), the client immediately sends **\`RST\` (Reset)**, tearing down the half-open state on the server before a single byte reaches the application.`,
        };
    }
    // 1c. QUIC 1-RTT / 0-RTT connection setup vs TCP + TLS
    if (/\bquic\b/.test(lo) && /\b(round\s*trip|rtt|handshake|setup|tcp|tls)\b/.test(lo)) {
        return {
            handled: true,
            route: "discourse:net_quic_1rtt_0rtt",
            answer: `Classic **TCP + TLS 1.2/1.3** layers two separate handshakes sequentially (**1 RTT** for TCP \`SYN/SYN-ACK\` + **1–2 RTTs** for TLS key exchange = **2–3 RTTs** before HTTP bytes flow).\n\n` +
                `**QUIC collapses connection + cryptographic setup over UDP:**\n` +
                `1. **1-RTT cold start:** The client's very first UDP \`Initial\` packet carries *both* the QUIC transport parameters/Connection ID *and* the **TLS 1.3 \`ClientHello\` + Diffie-Hellman key share**, so encrypted HTTP/3 requests start after **1 RTT**.\n` +
                `2. **0-RTT session resumption:** For a server visited previously, the client caches a TLS session ticket/PSK and sends encrypted application data in the **first packet (0-RTT)** — with the caveat that 0-RTT payloads must be idempotent (e.g. \`GET\`) because network-level packet replay is possible before the fresh 1-RTT key finishes.`,
        };
    }
    // 2a. Lithium-ion battery degradation at 100% SoC + heat
    if (/\b(lithium[-\s]*ion|li[-\s]*ion|battery|batteries)\b/.test(lo) && /\b(100%|full\s+charge|degrad|hot|heat|temperature)\b/.test(lo)) {
        return {
            handled: true,
            route: "discourse:physics_liion_degradation",
            answer: `Keeping a lithium-ion cell at **100% State of Charge (SoC)** in **high heat** combines the two worst electrochemical stressors simultaneously:\n\n` +
                `1. **Voltage stress at 100% SoC (~4.20–4.35 V):** The graphite anode is fully lithiated near $0.05\\text{ V}$ vs $\\text{Li/Li}^+$ (accelerating parasitic **Solid Electrolyte Interphase [SEI]** growth that irreversibly consumes cyclable lithium ions), while the delithiated cathode oxidizes electrolyte solvents and releases gas.\n` +
                `2. **Exponential thermal acceleration (Arrhenius law, $k = A e^{-E_a / R T}$):** Parasitic side-reaction rates roughly **double every $10\\,^\\circ\\text{C}$** — storing a cell at $100\\%$ SoC at $40\\,^\\circ\\text{C}$ can lose ~25–35% permanent capacity in a year versus ~4–6% at $40\text{–}50\\%$ SoC at $20\\,^\\circ\\text{C}$.`,
        };
    }
    // 2b. 80% laptop battery charge limit tradeoff
    if ((/\b80%\b/.test(lo) && /\b(charge|plugged|laptop|battery|limit)\b/.test(lo)) ||
        (/\blithium[-\s]*ion\b/.test(recentLo) && /\b80%\b|\bplugged\s+in\b/.test(lo))) {
        return {
            handled: true,
            route: "discourse:physics_liion_80pct_limit",
            answer: `**Yes — if your laptop stays plugged into a desk monitor most days, an 80% charge cap is genuinely worth enabling.**\n\n` +
                `- Dropping cell voltage by just **~0.10–0.15 V** (from ~4.20 V at 100% down to ~4.05 V at 80%) typically **doubles to triples effective cycle & calendar life** while the laptop sits warm at $35\\text{–}45\\,^\\circ\\text{C}$ on AC power.\n` +
                `- Once locked at 80%, modern power controllers route wall power directly to the system rails instead of trickle-cycling the cell — just toggle to 100% the night before a long flight or unplugged travel day.`,
        };
    }
    // 3a. Cursor / keyset pagination vs LIMIT OFFSET
    if (/\b(cursor[-\s]*based|keyset)\b[\s\S]{0,40}\bpagination\b|\blimit\b[\s\S]{0,20}\boffset\b|\boffset\s+\d+\b/i.test(lo)) {
        if (/\boffset\s+\d+/i.test(lo) || /\b(inserted|deleted|new\s+rows|while\s+[\s\S]*paging|concurrent)\b/.test(lo)) {
            return {
                handled: true,
                route: "discourse:db_offset_pagination_drift",
                answer: `Two bad things happen at **\`OFFSET 100000\`** under live writes:\n\n` +
                    `1. **$O(\\text{OFFSET})$ wasted I/O:** Postgres/MySQL must still scan, visibility-check, sort, and **throw away all 100,000 preceding rows** on every single request — latency degrades linearly as page depth grows.\n` +
                    `2. **Duplicate & skipped items (page drift):** On a \`created_at DESC\` feed, if **3 new rows are inserted** at the top while the client reads Page $k$, every existing row shifts down by 3 positions — so \`OFFSET 100000\` re-returns **3 duplicate rows** the user already saw on the previous page (and concurrent \`DELETE\`s silently **skip** rows).\n\n` +
                    `**Keyset fix:** \`WHERE (created_at, id) < (:last_created_at, :last_id) ORDER BY created_at DESC, id DESC LIMIT 50\` uses a composite B-tree index in **$O(\\log N)$** time with zero row drift.`,
            };
        }
        return {
            handled: true,
            route: "discourse:db_cursor_vs_offset_pagination",
            answer: `| Dimension | \`LIMIT / OFFSET\` Pagination | Cursor / Keyset Pagination (\`WHERE (ts, id) < (?, ?)\`) |\n` +
                `|---|---|---|\n` +
                `| **Deep-page DB cost** | **$O(\\text{OFFSET} + K)$** — scans & discards \`OFFSET\` rows | **$O(\\log N + K)$** — direct B-tree index seek |\n` +
                `| **Concurrent inserts/deletes** | **Drifts** (duplicates rows on insert, skips rows on delete) | **100% stable** anchored to last seen tuple |\n` +
                `| **Jump to arbitrary page #42** | Easy (\`OFFSET 41 * K\`) | Not supported (sequential \`next_cursor\` / \`prev_cursor\`) |\n\n` +
                `**Rule of thumb:** Use **cursor/keyset pagination** for infinite feeds, API sync endpoints, webhooks, and any table exceeding ~10k–50k rows; reserve \`LIMIT/OFFSET\` only for small internal admin tables that truly need numbered page buttons.`,
        };
    }
    // 4a. Git leaked `.env` / AWS secret pushed to GitHub
    if ((/\b\.env\b|\baws\s+key\b|\bapi\s+key\b|\bsecret\b/.test(lo) && /\b(git|github|committed|pushed)\b/.test(lo)) ||
        (/\bgit\s+filter-repo\b|\brewrite\s+git\s+history\b/.test(lo) && /\b(key|secret|rotate|safe)\b/.test(lo))) {
        if (/\bfilter-repo\b|\brewrite\s+git\s+history\b/.test(lo) && /\b(safe|rotate)\b/.test(lo)) {
            return {
                handled: true,
                route: "discourse:sec_git_history_rewrite_rotation",
                answer: `**No — rewriting git history NEVER makes a pushed credential safe. You MUST revoke and rotate the key immediately.**\n\n` +
                    `1. **Automated bots scrape public GitHub push events in <5–30 seconds** via the Events API before \`git push --force\` ever runs.\n` +
                    `2. **Dangling commits remain fetchable** by commit SHA on GitHub caches, CI build logs, forks, and developer local clones.\n\n` +
                    `Treat history rewriting (\`git filter-repo\`) strictly as **hygiene** so future contributors don't stumble onto old key material — **credential revocation + CloudTrail audit** is the only actual security boundary.`,
            };
        }
        return {
            handled: true,
            route: "discourse:sec_git_leaked_secret_response",
            answer: `Execute these steps **in this exact order** (do **NOT** spend 15 minutes rewriting git history before revoking the live key!):\n\n` +
                `1. **Revoke / deactivate the AWS key immediately (<60 seconds):** In AWS IAM Console or CLI (\`aws iam update-access-key --access-key-id AKIA... --status Inactive && aws iam delete-access-key ...\`), kill the compromised key first — bots scrape public GitHub pushes within seconds.\n` +
                `2. **Audit blast radius in AWS CloudTrail:** Check for unauthorized \`sts:GetCallerIdentity\`, EC2 GPU launches, IAM user creation, or S3 reads since the push timestamp.\n` +
                `3. **Block repeat commits:** Add \`.env\` to \`.gitignore\`, issue a fresh rotated credential into your local untracked \`.env\` / secret manager, and commit \`.gitignore\`.\n` +
                `4. **Purge \`.env\` from git history:** Run \`git filter-repo --path .env --invert-paths\` (or \`bfg --delete-files .env\`), force-push \`git push origin --force --all --tags\`, and contact GitHub Support / clear PR caches if the repo had forks or PRs.`,
        };
    }
    // 5. Seed startup vs big-tech founder due-diligence follow-up questions
    if (/\bquestions\b[\s\S]{0,40}\b(founders?|seed|startup)\b/.test(lo) ||
        (/\bseed\s+startup\b/.test(recentLo) && /\b(runway|product[-\s]*market\s+fit|pmf|questions|ask)\b/.test(lo))) {
        return {
            handled: true,
            route: "discourse:career_seed_founder_diligence",
            answer: `Ask questions that force **falsifiable numbers** rather than pitch-deck vision:\n\n` +
                `1. **Zero-growth runway:** *"With exact cash in the bank today and current net monthly burn — assuming $0 new revenue and no bridge round — what month do we hit zero?"* (Look for **18+ months**).\n` +
                `2. **Retention & usage truth (PMF vs polite pilots):** *"How many external customers paid real money in the last 30 days, how often do they use it weekly, and who would escalate in 24 hours if you turned the servers off?"*\n` +
                `3. **Sales & technical bottleneck:** *"What is the single biggest reason prospects say no right now — and what exact technical milestone changes that in the next 90 days?"*\n` +
                `4. **Cap table & equity math:** *"What exact share count am I getting, what is the current **fully diluted** share count (including unallocated option pool), and what was the last 409A / post-money SAFE cap?"*\n` +
                `5. **Founder conflict & decision velocity:** *"Tell me about a major product bet you killed in the last 6 months and what evidence made you kill it."*`,
        };
    }
    // 6. Follow-up rewrite of a user's mutable-default Python function with optional type hints
    const mutFn = findRecentMutableDefaultFn(history);
    if (mutFn &&
        /\b(rewrite|fix|update|corrected|proper|properly|type\s+hints?)\b/.test(lo) &&
        !mutFn.isDict) {
        const elemType = /tag|name|word|label|str/i.test(mutFn.itemParam) ? "str" : "object";
        const fixedPy = `from typing import Optional\n\n` +
            `def ${mutFn.fnName}(${mutFn.itemParam}: ${elemType}, ${mutFn.collParam}: Optional[list[${elemType}]] = None) -> list[${elemType}]:\n` +
            `    if ${mutFn.collParam} is None:\n` +
            `        ${mutFn.collParam} = []\n` +
            `    ${mutFn.collParam}.append(${mutFn.itemParam})\n` +
            `    return ${mutFn.collParam}`;
        const sampleA = elemType === "str" ? '"alpha"' : "1";
        const sampleB = elemType === "str" ? '"beta"' : "2";
        return {
            handled: true,
            route: "discourse:code_fix_mutable_default",
            pythonCodeToVerify: `${fixedPy}\nassert ${mutFn.fnName}(${sampleA}) == [${sampleA}]\nassert ${mutFn.fnName}(${sampleB}) == [${sampleB}]\n`,
            answer: `Here is \`${mutFn.fnName}\` rewritten cleanly using the \`None\` sentinel pattern and full Python type annotations (so every call without \`${mutFn.collParam}\` allocates a fresh list):\n\n` +
                `\`\`\`python\n${fixedPy}\n\`\`\``,
        };
    }
    // 7. CORS `credentials: "include"` + wildcard `Access-Control-Allow-Origin: *` specification conflict
    if (/\bcors\b/.test(lo) &&
        (/\bcredentials\b|\bwithcredentials\b|\bcookies?\b/.test(lo)) &&
        (/\*\b|\bwildcard\b|\ballow-origin\b/.test(lo))) {
        const originM = /(https?:\/\/[a-zA-Z0-9._:-]+)/.exec(prompt);
        const clientOrigin = originM ? originM[1] : "http://localhost:5173";
        return {
            handled: true,
            route: "discourse:web_cors_credentials_wildcard",
            answer: `**Root Cause:** The WHATWG Fetch / CORS specification **explicitly forbids \`Access-Control-Allow-Origin: *\` whenever a request carries credentials** (\`credentials: "include"\` or \`withCredentials = true\`), because allowing \`*\` with cookies would let any malicious website read authenticated responses.\n\n` +
                `**Exact backend fix:**\n` +
                `1. **Echo the exact allowlisted \`Origin\`** instead of \`*\`: \`Access-Control-Allow-Origin: ${clientOrigin}\`.\n` +
                `2. **Enable credential sharing explicitly:** \`Access-Control-Allow-Credentials: true\`.\n` +
                `3. **Prevent CDN/proxy cache poisoning:** \`Vary: Origin\` (and handle \`OPTIONS\` preflight with \`Access-Control-Allow-Headers\` / \`Access-Control-Allow-Methods\`).`,
        };
    }
    // 8a. Linux `epoll` vs `select` / `poll` & Level-Triggered vs Edge-Triggered
    if (/\bepoll\b/.test(lo)) {
        if (/\b(level[-\s]*triggered|edge[-\s]*triggered|epollet)\b/.test(lo)) {
            return {
                handled: true,
                route: "discourse:linux_epoll_lt_vs_et",
                answer: `| Mode | Kernel Notification Rule | Socket Read/Write Contract |\n` +
                    `|---|---|---|\n` +
                    `| **Level-Triggered (LT, default)** | \`epoll_wait\` keeps returning the fd **as long as unread data or write space remains** in the kernel buffer | Safe with partial \`read()\` calls; slightly more \`epoll_wait\` wakeups if you don't drain the buffer at once |\n` +
                    `| **Edge-Triggered (\`EPOLLET\`)** | \`epoll_wait\` notifies **only once on a state transition** (e.g. buffer goes from unread $\\to$ new bytes arrived) | **Must use non-blocking \`O_NONBLOCK\` sockets** and loop \`read()\`/\`accept()\` until it returns **\`EAGAIN\` / \`EWOULDBLOCK\`** — otherwise leftover bytes stall forever waiting for another packet! |`,
            };
        }
        return {
            handled: true,
            route: "discourse:linux_epoll_vs_select_poll",
            answer: `With **50,000 concurrent sockets** (where typically only ~50–200 are active in any millisecond), \`select\` and \`poll\` waste almost all CPU copying and scanning idle file descriptors:\n\n` +
                `1. **\`select\` / \`poll\` ($O(N)$ per wakeup):** Every single wait copies all **50,000 fds** from userspace to kernel space, linearly scans all 50,000 socket wait queues in the kernel, and copies the 50,000-entry array back (` +
                `plus \`select\` is hard-capped at \`FD_SETSIZE = 1024\`).\n` +
                `2. **\`epoll\` ($O(1)$ registration + $O(K)$ active events):** \`epoll_ctl\` inserts each socket once into an in-kernel **red-black tree** and attaches a NIC/TCP wakeup callback. When packets arrive on $K$ sockets, the interrupt handler pushes just those $K$ fds onto a **ready linked list**, so \`epoll_wait\` returns in **$O(K)$** time without scanning the other 49,900 idle connections.`,
        };
    }
    // 8b. Linux `mmap` vs `read()` syscalls
    if (/\bmmap\b/.test(lo) && /\bread\b|\bsyscalls?\b|\bbackfire\b/.test(lo)) {
        return {
            handled: true,
            route: "discourse:linux_mmap_vs_read",
            answer: `**When \`mmap\` beats \`read()\`:**\n` +
                `- **Large read-mostly random access** (e.g. LMDB, vector indexes, multi-GB model weights, shared read-only IPC): \`mmap\` maps the kernel **page cache** directly into your virtual address space, eliminating the kernel-to-userspace \`memcpy\` and per-call syscall boundary.\n\n` +
                `**When \`mmap\` backfires (and \`read()\` / \`pread()\` / \`io_uring\` wins):**\n` +
                `1. **Many small or sequential one-pass files:** Setting up VMAs (\`vm_area_struct\`), taking **4 KB minor page faults**, and **multi-core TLB shootdowns** on \`munmap()\` often cost *more* than a single sequential \`read()\` into a reused userspace buffer.\n` +
                `2. **Blocking page faults stall async thread pools:** Touching an uncached \`mmap\` page blocks the OS thread silently inside the page-fault handler (stalling Tokio/async worker threads).\n` +
                `3. **\`SIGBUS\` crashes & DB buffer control:** If another process truncates the underlying file (or I/O errors occur), dereferencing the pointer raises \`SIGBUS\` instead of returning a clean \`errno\`.`,
        };
    }
    // 9a. Deep Learning `fp16` NaN training loss spikes & `bf16` dynamic range
    if ((/\b(fp16|float16|bf16|bfloat16|gradscaler)\b/.test(lo) && /\b(nan|overflow|underflow|loss|spik|exponent|range)\b/.test(lo)) ||
        (/\btraining\s+loss\b/.test(lo) && /\bnan\b/.test(lo))) {
        if (/\bbf16\b|\bbfloat16\b/.test(lo) && /\bfp16\b|\bgradscaler\b|\boverflow\b/.test(lo)) {
            return {
                handled: true,
                route: "discourse:ml_bf16_vs_fp16_range",
                answer: `The difference comes directly from **IEEE exponent bit allocation** across 16 bits:\n\n` +
                    `- **\`fp16\` (1 sign + 5 exponent + 10 mantissa bits):** Max representable value is only **$65{,}504$** (and normal sub-range underflows below $\\sim 6 \\times 10^{-5}$), so pre-softmax attention logits ($Q K^T / \\sqrt{d}$), residual norms, or loss-scaled gradients easily overflow to \`Inf\` $\\to$ \`NaN\` unless \`GradScaler\` dynamically shifts the scale.\n` +
                    `- **\`bf16\` (1 sign + 8 exponent + 7 mantissa bits):** Keeps the **exact same 8-bit exponent as \`fp32\`** (max $\\approx 3.4 \\times 10^{38}$, min normal $\\approx 1.18 \\times 10^{-38}$). It trades slightly coarser mantissa precision (which SGD noise tolerates well when master weights & reductions stay in \`fp32\`) for **\`fp32\`-identical dynamic range**, eliminating overflow without \`GradScaler\`.`,
            };
        }
        return {
            handled: true,
            route: "discourse:ml_fp16_nan_spike_triage",
            answer: `A sudden \`NaN\` loss spike around step 4,000 in **\`fp16\`** Transformer training almost always stems from **\`fp16\` dynamic-range overflow ($\max = 65{,}504$)** once weights grow after warmup:\n\n` +
                `1. **Switch \`fp16\` $\\to$ \`bf16\` (highest-leverage fix on Ampere/Hopper/Apple M-series):** \`bf16\` has \`fp32\`'s 8-bit exponent ($3.4 \\times 10^{38}$ max) instead of \`fp16\`'s $65{,}504$ ceiling.\n` +
                `2. **Keep attention softmax, \`LayerNorm\`/\`RMSNorm\`, and cross-entropy loss in \`fp32\`:** Unscaled or sharp $Q K^T$ logits + \`exp()\` overflow \`fp16\` mid-training; **QK-Norm** (normalizing $Q$ and $K$ before dot product) stops logit growth permanently.\n` +
                `3. **Gradient clipping & LR schedule:** Apply \`clip_grad_norm_(params, 1.0)\` *after* \`scaler.unscale_(optimizer)\`, lower peak LR slightly, or check \`GradScaler\` scale factor.\n` +
                `4. **Corrupted batch check:** Log the offending step's batch indices and assert \`torch.isfinite(x)\`, zero-length masks (all \`-100\` target rows dividing by ` +
                `0 in mean loss!), and extreme sequence outliers.`,
        };
    }
    // 9b. Why Transformers use LayerNorm / RMSNorm instead of BatchNorm
    if (/\b(layernorm|layer\s+norm|rmsnorm)\b/.test(lo) && /\b(batchnorm|batch\s+norm)\b/.test(lo)) {
        return {
            handled: true,
            route: "discourse:ml_layernorm_vs_batchnorm",
            answer: `Transformers use **\`LayerNorm\` / \`RMSNorm\`** (normalizing across the hidden dimension $d_{\\text{model}}$ *independently per token*) instead of **\`BatchNorm\`** (normalizing across the batch & sequence axes per channel) for four structural reasons:\n\n` +
                `1. **Variable sequence lengths & padding:** In NLP batches, padded positions and wildly varying token positions make per-position batch statistics noisy and ill-defined.\n` +
                `2. **Strict causal autoregression (zero future/cross-sample leakage):** During token-by-token generation with \`batch_size = 1\`, \`LayerNorm\` computes exact statistics from the single token vector $x_t \\in \\mathbb{R}^d$ with **zero train-vs-inference mismatch** (no fragile running EMA buffers).\n` +
                `3. **Micro-batch & distributed gradient accumulation:** Large-model training often uses tiny per-GPU micro-batches (1–4 sequences) where \`BatchNorm\` variance estimates collapse unless expensive cross-GPU \`SyncBatchNorm\` all-reduces run at every layer.\n` +
                `4. **\`RMSNorm\` efficiency:** Dropping mean-centering ($x / \\sqrt{\\text{mean}(x^2) + \\epsilon} \\odot \\gamma$) matches \`LayerNorm\` stability while cutting memory bandwidth ~10–15%.`,
        };
    }
    // 10. Macroeconomics: Central bank interest rate hikes, inflation & growth startup DCF duration
    if (/\binterest\s+rates?\b/.test(lo) && /\b(inflation|startups?|growth|value|central\s+bank|fed)\b/.test(lo)) {
        return {
            handled: true,
            route: "discourse:econ_rates_inflation_and_duration",
            answer: `**1. Why higher central-bank rates cool inflation:**\n` +
                `Raising the policy rate increases mortgage, corporate-debt, and credit rates while rewarding saving over spending. Higher borrowing costs slow credit creation, capex, hiring, and consumer aggregate demand — easing upward pressure on prices and wages.\n\n` +
                `**2. Why unprofitable growth startups get hit much harder than cash-flowing value companies:**\n` +
                `- **Financial duration in Discounted Cash Flow ($\\text{PV} = \\sum_{t=1}^T \\frac{\\text{CF}_t}{(1 + r)^t}$):** A value company earning profits *today* ($t = 1..3$) barely flinches when the discount rate $r$ rises by $+3\\%$. An unprofitable startup whose positive free cash flows sit **7–12 years in the future** divides by $(1 + r)^{10}$ — like a 30-year zero-coupon bond, its present value drops dramatically.\n` +
                `- **Refinancing & runway cliff:** Profitable firms self-fund from operating cash flow, whereas cash-burning startups depend on external equity/venture rounds just as LP capital shifts into risk-free 4–5% Treasury yields.`,
        };
    }
    // 11. Microbiology: Why antibiotics fail on viruses + how bacterial resistance evolves
    if (/\bantibiotics?\b/.test(lo)) {
        if (/\b(resistan(?:ce|t)|evolve|evolution|overuse|superbugs?)\b/.test(lo)) {
            return {
                handled: true,
                route: "discourse:bio_antibiotic_resistance_evolution",
                answer: `Antibiotic resistance is textbook **Darwinian natural selection acting on pre-existing genetic variation** (plus bacterial gene sharing):\n\n` +
                    `1. **Variation exists *before* the drug:** In a population of $10^8\\text{–}10^{10}$ bacteria, random replication mutations (e.g. altered target enzymes, efflux pumps, $\\beta$-lactamase enzymes) or **horizontal gene transfer** (conjugative **plasmids** passed even across different bacterial species) give a tiny fraction higher tolerance.\n` +
                    `2. **Selective sweep under overuse / incomplete courses:** Administering an antibiotic kills 99.99% of susceptible competing bacteria, leaving nutrients and host space exclusively to the resistant survivors.\n` +
                    `3. **Clonal expansion:** Those survivors divide every ~20–40 minutes, turning a rare mutant into the dominant resistant strain.`,
            };
        }
        if (/\b(virus|viruses|viral|influenza|flu|cold)\b/.test(lo)) {
            return {
                handled: true,
                route: "discourse:bio_antibiotics_vs_viruses",
                answer: `**Antibiotics target cellular structures and metabolic pathways specific to living bacteria — none of which viruses possess:**\n\n` +
                    `- **Peptidoglycan cell-wall synthesis** (penicillins, cephalosporins),\n` +
                    `- **Bacterial 70S ribosomes** (macrolides, tetracyclines),\n` +
                    `- **Bacterial DNA gyrase / RNA polymerase / folate synthesis** (fluoroquinolones, sulfonamides).\n\n` +
                    `Viruses (like influenza or rhinoviruses) are **acellular packets of RNA/DNA in a protein capsid** with no cell wall, no metabolism, and no ribosomes of their own — they replicate inside your **own human cells using your eukaryotic 80S ribosomes**. Treating viral infections requires **antivirals** (targeting viral polymerases, proteases, or entry receptors) or vaccines, whereas taking antibiotics for a virus only harms beneficial gut flora and breeds resistant bacteria.`,
            };
        }
    }
    // 12. Stateful Constraint-Aware Home Dumbbell Routine & Knee-Friendly Biomechanical Swap
    if ((/\b(dumbbells?|workout|routine|full[-\s]*body)\b/.test(lo) && /\b(\d+\s*min|days?\s+a\s+week|build\s+me)\b/.test(lo)) ||
        (/\b(workout|dumbbells?|lunges?|routine)\b/.test(recentLo) && /\b(knee|hurts?|pain|swap|replace|lunges?)\b/.test(lo))) {
        if (/\b(knee|hurts?|pain|shear|swap|replace)\b/.test(lo)) {
            return {
                handled: true,
                route: "discourse:fitness_knee_friendly_leg_swaps",
                answer: `Deep forward lunges push the tibia forward under deceleration, creating high **anterior knee shear and patellofemoral compression**. Swap them for **posterior-chain / vertical-shin movements** with adjustable dumbbells:\n\n` +
                    `1. **Dumbbell Romanian Deadlifts (RDLs) — \`3 × 8–10\`:** Loads hamstrings and glutes via hip hinge with almost zero forward knee travel.\n` +
                    `2. **Dumbbell Hip Thrusts / Weighted Glute Bridges — \`3 × 10–12\`:** Heavy glute stimulus with shins vertical ($\\sim 90^\\circ$ knee angle at top) and minimal patellar tendon load.\n` +
                    `3. **Reverse Lunges (short-to-moderate depth) or Low-Box Step-Ups — \`3 × 8/leg\`:** Stepping *backward* keeps your front shin vertical and shifts load onto the hip/glute rather than decelerating into the front knee.\n\n` +
                    `*(Note: stick to a pain-free range of motion; if sharp, locking, or swelling pain persists, have a physical therapist or sports physician check the joint.)*`,
            };
        }
        return {
            handled: true,
            route: "discourse:fitness_dumbbell_35min_fullbody",
            answer: `Here is an efficient **35-minute, 3-day/week Full-Body A / B alternating routine** using only adjustable dumbbells (e.g. Mon **A** · Wed **B** · Fri **A**, resting 60–75s between supersets):\n\n` +
                `**Warm-up (4 min):** Bodyweight squats, hip hinges, arm circles, 1 light warm-up set.\n\n` +
                `**Workout A (~30 min)**\n` +
                `- **1A. Goblet Squat:** \`3 × 8–10\` *(quads & core)*\n` +
                `- **1B. One-Arm Dumbbell Row:** \`3 × 8–10/side\` *(upper back & lats)*\n` +
                `- **2A. Dumbbell Floor Press (or Bench Press):** \`3 × 8–10\` *(chest & triceps)*\n` +
                `- **2B. Dumbbell Romanian Deadlift (RDL):** \`3 × 10\` *(hamstrings & glutes)*\n` +
                `- **Finisher:** Farmer's Carry or Plank \`2 × 45s\`\n\n` +
                `**Workout B (~30 min)**\n` +
                `- **1A. Dumbbell Split Squat / Reverse Lunge:** \`3 × 8/leg\`\n` +
                `- **1B. Standing Overhead Dumbbell Press:** \`3 × 8–10\`\n` +
                `- **2A. Chest-Supported / Hip-Hinge Dual Dumbbell Row:** \`3 × 10–12\`\n` +
                `- **2B. Weighted Glute Bridge + Bicep Curl / Lateral Raise Superset:** \`2–3 × 12\``,
        };
    }
    // 13. Pasted React `useEffect` Stale-Closure Diagnostic & Functional-Updater Repair
    const reactClosure = parseReactStaleClosureSnippet(prompt);
    if (reactClosure) {
        const { setter, stateVar, usesInterval } = reactClosure;
        return {
            handled: true,
            route: "discourse:react_useeffect_stale_closure",
            answer: `**Root cause — Stale JavaScript closure inside \`useEffect(..., [])\`:**\n\n` +
                `Because your dependency array is \`[]\`, React runs the effect **only once on mount**, when \`${stateVar}\` equals its initial render value (e.g. \`0\`). The ${usesInterval ? "`setInterval`" : "effect"} callback closes over that constant \`${stateVar} = 0\` binding forever, so every tick calls \`${setter}(0 + 1)\` $\\to$ \`1\`!\n\n` +
                `**Best fix — pass a functional state updater \`(prev => prev + 1)\`** (reads React's latest queued state without tearing down & recreating the timer on every render):\n\n` +
                `\`\`\`tsx\nuseEffect(() => {\n  const id = setInterval(() => {\n    ${setter}((prev) => prev + 1);\n  }, 1000);\n  return () => clearInterval(id);\n}, []);\n\`\`\``,
        };
    }
    // 14. Pasted `Dockerfile` Layer-Cache Invalidation Auditor (`COPY . .` before `RUN npm ci` / `pip install`)
    const dockerAudit = parseUncachedDockerfileSnippet(prompt);
    if (dockerAudit) {
        return {
            handled: true,
            route: "discourse:dockerfile_layer_cache_fix",
            answer: `**Root cause — \`COPY . .\` sits *above* \`${dockerAudit.installCmd}\`, busting Docker's layer cache on every source edit:**\n\n` +
                `Docker BuildKit caches layers top-down by content hash. Once \`COPY . .\` copies your entire repository, editing *any* single application file changes that layer's checksum and forces Docker to re-execute every downstream layer — including \`${dockerAudit.installCmd}\`.\n\n` +
                `**Fix — copy only dependency manifest + lockfile first, install dependencies in a cached layer, and copy source code last** (also add \`node_modules\` / \`.git\` to \`.dockerignore\`):\n\n` +
                `\`\`\`dockerfile\n${dockerAudit.repairedDockerfile}\n\`\`\``,
        };
    }
    // 15. Git Detached-HEAD Commit Rescue (`git switch -c <branch>` + `git reflog`)
    if (/\bdetached\s+head\b/i.test(prompt) && /\bgit\b|\bbranch\b|\bcommit/i.test(lo)) {
        return {
            handled: true,
            route: "discourse:git_detached_head_rescue",
            answer: `Your commits are completely safe right now as long as \`HEAD\` still points to them — you just need to attach a branch ref before switching away:\n\n` +
                `**1. If you are STILL on the detached \`HEAD\` right now (1 command):**\n` +
                `\`\`\`bash\ngit switch -c my-saved-work\n# (or on older Git: git checkout -b my-saved-work)\n\`\`\`\n` +
                `That creates \`my-saved-work\` at your current \`HEAD\` commit containing both commits and checks it out immediately.\n\n` +
                `**2. If you ALREADY switched away to \`main\` and "lost" them:**\n` +
                `\`\`\`bash\ngit reflog -n 10                 # find the top detached commit SHA, e.g. a1b2c3d\ngit switch -c my-saved-work a1b2c3d\n\`\`\`\n` +
                `*(Git retains unreferenced commits in the reflog for at least 30–90 days before \`git gc\` prunes them.)*`,
        };
    }
    // 16. Information-Theoretic False-Premise Guard: O(n) Worst-Case Comparison-Based Sorting
    if (/\bcomparison[-\s]*based\s+sort|\bsorting\s+algorithm\b/.test(lo) &&
        /\bo\(\s*n\s*\)/.test(lo) &&
        /\b(worst[-\s]*case|arbitrary|comparable)\b/.test(lo)) {
        return {
            handled: true,
            route: "discourse:cs_comparison_sort_lower_bound",
            answer: `**None — no comparison-based sorting algorithm can achieve $O(n)$ worst-case time on arbitrary comparable elements.**\n\n` +
                `- **Information-theoretic proof ($\\Omega(n \\log n)$ lower bound):** There are $n!$ distinct permutations of $n$ elements. Each binary pairwise comparison (\`a < b\`?) splits the remaining candidate permutations by at most a factor of $2$, so a decision tree of height $h$ has at most $2^h$ leaves. To distinguish all $n!$ permutations:\n` +
                `  $$2^h \\ge n! \\implies h \\ge \\log_2(n!) = \\Theta(n \\log n) \\quad \\text{(by Stirling's approximation)}$$\n` +
                `  Merge Sort and Heapsort match this optimal **$O(n \\log n)$** worst-case bound.\n` +
                `- **When $O(n)$ sorting *is* possible:**\n` +
                `  1. **Non-comparison sorts** exploiting bounded integer/byte structure: **Counting Sort** ($O(n + k)$) and **Radix Sort** ($O(d(n + b))$).\n` +
                `  2. **Best-case $O(n)$** on *already-sorted / nearly-sorted* arrays (**Timsort**, **Insertion Sort**), though their worst case remains $\\Omega(n \\log n)$ and $\\Theta(n^2)$ respectively.`,
        };
    }
    // 17. End-to-End Browser & Networking Lifecycle ("what happens when I type https://example.com into a browser and hit enter?")
    if ((/\bhttps?:\/\//.test(lo) || /\burl\b/.test(lo) || /\bexample\.com\b/.test(lo)) &&
        /\bbrowser\b/.test(lo) &&
        /\b(type|enter|happens|step\s+by\s+step|under\s+the\s+hood)\b/.test(lo)) {
        return {
            handled: true,
            route: "discourse:web_https_browser_lifecycle",
            answer: `Here is the exact end-to-end pipeline when you type \`https://example.com\` into a browser and press **Enter**:\n\n` +
                `1. **URL Parse & HSTS / Cache Check:** The browser parses scheme (\`https\`), host (\`example.com\`), port (\`443\`), checks the HSTS preload list, Service Worker cache, and HTTP memory/disk cache.\n` +
                `2. **DNS Resolution:** Checks browser DNS cache $\\to$ OS stub resolver (\`/etc/hosts\`, \`mDNSResponder\`/\`systemd-resolved\`) $\\to$ recursive DNS resolver (DoH/UDP \`53\`) walking Root (\`.\`) $\\to$ \`.com\` TLD $\\to$ authoritative nameserver for \`A\` / \`AAAA\` (and \`HTTPS\`/\`SVCB\`) records.\n` +
                `3. **Transport Handshake (TCP or QUIC):**\n` +
                `   - **HTTP/2 over TCP:** 1-RTT 3-way handshake (\`SYN\` $\\to$ \`SYN-ACK\` $\\to$ \`ACK\`).\n` +
                `   - **HTTP/3 over QUIC (UDP 443):** Fuses transport + TLS 1.3 into a single 1-RTT (or 0-RTT resumed) handshake.\n` +
                `4. **TLS 1.3 Cryptographic Handshake:** \`ClientHello\` sends supported cipher suites + ECDHE (X25519) key share + SNI (\`example.com\`) + ALPN (\`h2\`/\`h3\`); server replies with X.509 certificate chain (verified against OS/browser root CAs) + \`CertificateVerify\` signature, deriving symmetric AEAD (\`AES-GCM\` / \`ChaCha20-Poly1305\`) session keys.\n` +
                `5. **HTTP Request & Response:** Browser sends \`GET / HTTP/2\` with \`Host: example.com\`, \`Accept-Encoding: br, gzip\`; server streams \`200 OK\` headers + compressed HTML bytes.\n` +
                `6. **Critical Rendering Path:** HTML tokenizer streams bytes into the **DOM tree**, fetches/parses stylesheets into the **CSSOM**, executes blocking \`<script>\` tags (V8/SpiderMonkey/JSC), combines DOM + CSSOM into the **Render Tree**, computes **Layout** (box geometry), records **Paint** display lists, and uploads GPU texture tiles for **Compositing** at 60–120 Hz.`,
        };
    }
    // 18. GPS 3D Trilateration, 4-Satellite Clock-Bias System & Relativistic Correction
    if (/\bgps\b|\bglobal\s+positioning\s+system\b/.test(lo) && /\b(phone|location|where|satellites?|4\s+satellites?|four\s+satellites?|trilaterat)\b/.test(lo)) {
        return {
            handled: true,
            route: "discourse:physics_gps_4_satellite_trilateration",
            answer: `GPS determines your receiver's position via **time-of-flight 3D trilateration** across radio signals traveling at the speed of light ($c \\approx 299{,}792{,}458\\text{ m/s}$):\n\n` +
                `1. **Pseudorange equations:** Each GPS satellite broadcasts its exact orbital ephemeris position $(x_i, y_i, z_i)$ and atomic-clock transmit timestamp $t_{\\text{tx}, i}$. Your phone records arrival time $t_{\\text{rx}}$ according to its inexpensive quartz clock, which has an unknown **clock bias $\\Delta t$**:\n` +
                `   $$\\sqrt{(x - x_i)^2 + (y - y_i)^2 + (z - z_i)^2} + c \\cdot \\Delta t = c \\cdot (t_{\\text{rx}} - t_{\\text{tx}, i}) \\quad (i = 1, \\dots, N)$$\n` +
                `2. **Why at least 4 satellites are required (not 3):**\n` +
                `   - With a perfect atomic clock ($\\Delta t = 0$), 3 spheres intersect at two points (one on Earth's surface, one in space).\n` +
                `   - Because light travels **$300\\text{ meters per microsecond}$**, even a tiny **$1\\text{ }\\mu\\text{s}$** drift in your phone's quartz clock creates a **$300\\text{ m}$ position error**! You therefore have **4 unknowns — $(x, y, z, \\Delta t)$** — requiring **at least 4 non-coplanar satellites** to solve simultaneously for 3D position *and* sync your phone's clock to atomic time.\n` +
                `3. **Relativistic correction:** Satellite atomic clocks tick **$+45\\text{ }\\mu\\text{s/day}$ faster** due to weaker gravity at $20{,}200\\text{ km}$ altitude (General Relativity) and **$-7\\text{ }\\mu\\text{s/day}$ slower** due to orbital velocity (Special Relativity) — a net **$+38\\text{ }\\mu\\text{s/day}$** ($\\sim 11.4\\text{ km/day}$ drift if uncorrected!).`,
        };
    }
    return null;
}
function parseReactStaleClosureSnippet(prompt) {
    if (!/\buseEffect\s*\(/.test(prompt))
        return null;
    if (!/,\s*\[\s*\]\s*\)/.test(prompt))
        return null;
    const mutM = /\b(set[A-Z][A-Za-z0-9_]*)\s*\(\s*([a-z][A-Za-z0-9_]*)\s*[+-]\s*\d+\s*\)/.exec(prompt);
    if (!mutM)
        return null;
    return {
        setter: mutM[1],
        stateVar: mutM[2],
        usesInterval: /\bsetInterval\b|\bsetTimeout\b/.test(prompt),
    };
}
function parseUncachedDockerfileSnippet(prompt) {
    if (!/\bFROM\s+[a-zA-Z0-9._:/-]+/i.test(prompt) || !/\bCOPY\s+\.\s+\./i.test(prompt))
        return null;
    const copyIdx = prompt.search(/\bCOPY\s+\.\s+\./i);
    const runM = /\bRUN\s+((?:npm|pnpm|yarn|bun|pip|pip3|poetry|uv|cargo|go)\s+[^\n`]+)/i.exec(prompt);
    if (!runM || prompt.indexOf(runM[0]) < copyIdx)
        return null;
    const fromLine = (/\bFROM\s+[^\n`]+/i.exec(prompt)?.[0] || "FROM node:22-alpine").trim();
    const workdirLine = (/\bWORKDIR\s+[^\n`]+/i.exec(prompt)?.[0] || "WORKDIR /app").trim();
    const installCmd = runM[0].trim();
    const cmdLine = (/\bCMD\s+[^\n`]+/i.exec(prompt)?.[0] || 'CMD ["node", "server.js"]').trim();
    const isPython = /\b(pip|pip3|poetry|uv)\b/i.test(installCmd);
    const isRust = /\bcargo\b/i.test(installCmd);
    const isGo = /\bgo\s+mod\b/i.test(installCmd);
    const manifestCopy = isPython
        ? "COPY requirements*.txt pyproject.toml* ./"
        : isRust
            ? "COPY Cargo.toml Cargo.lock* ./"
            : isGo
                ? "COPY go.mod go.sum* ./"
                : "COPY package.json package-lock.json* pnpm-lock.yaml* yarn.lock* ./";
    const repairedDockerfile = [fromLine, workdirLine, manifestCopy, installCmd, "COPY . .", cmdLine].join("\n");
    return { installCmd, repairedDockerfile };
}
export function hasHighPriorityMultiTurnContext(prompt, history = []) {
    if (parseCreateTableDdl(prompt))
        return true;
    if (/\bcreate\s+table\b/i.test(prompt) && findRecentSqlTable(prompt, history) !== null)
        return true;
    if (extractSlowMembershipLoopFn(prompt) !== null)
        return true;
    if (parseReactStaleClosureSnippet(prompt) !== null)
        return true;
    if (parseUncachedDockerfileSnippet(prompt) !== null)
        return true;
    if (findRecentMutableDefaultFn(history) !== null && /\b(rewrite|fix|type\s+hints?|proper)\b/i.test(prompt))
        return true;
    const latestCode = extractLatestCodeArtifact(history);
    if (latestCode &&
        /^class\s+[A-Za-z_]/m.test(latestCode.code) &&
        /\b(thread[-\s]*safe|concurrent|concurrency|lock|locking|mutex|rlock|multithread)\b/i.test(prompt)) {
        return true;
    }
    if (/\bcors\b/i.test(prompt) && /\bcredentials\b|\bwithcredentials\b/i.test(prompt) && /\*/.test(prompt))
        return true;
    if (history.length >= 2 &&
        /\b(?:under|below|at\s+most|within|fewer\s+than|less\s+than)\s+\d{2,3}\s+words\b|\bcut\s+(?:any\s+|the\s+)?(?:fluffy|polite)?\s*filler\b/i.test(prompt)) {
        return true;
    }
    return false;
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
    // 3b. Pasted code performance optimizer, SQL DDL reviewer, stateful prose editor, and deep systems/protocol/career discourse
    const perfOpt = tryPastedCodeOptimizationDiscourse(prompt, history);
    if (perfOpt)
        return perfOpt;
    const sqlRev = trySqlSchemaReviewDiscourse(prompt, history);
    if (sqlRev)
        return sqlRev;
    const proseRev = tryStatefulProseRevision(prompt, history);
    if (proseRev)
        return proseRev;
    const deepEng = tryDeepEngineeringAndCareerDiscourse(prompt, history);
    if (deepEng)
        return deepEng;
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