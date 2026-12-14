/**
 * Compositional Symbolic Cognition Engine for `@commandagi/neurosymbolic-harness`.
 *
 * Provides zero-external-LLM general-purpose capabilities directly inside the
 * neurosymbolic substrate:
 *   1. Persistent Working Memory (`WorkingMemory`) with multi-clause variable binding,
 *      recursive-descent arithmetic, linear equation solving (`2x + 5 = 17`),
 *      percentages, statistics, unit conversion, and boolean logic
 *      (e.g. `C=1, B=3, B/C=?` -> `3`).
 *   2. Extensible Concept & Fact Knowledge Graph (`ConceptGraph`) with typed semantic
 *      relations (`is_a`, `defined_as`, `properties`, `examples`, `related_to`),
 *      embedding-backed retrieval, and live user fact learning (`X is Y` / `remember ...`).
 *   3. Omni-Modal Uploaded File Analyzer (`analyzeAttachment`) for images (real RGBA
 *      pixel analysis via `fromImageTensor`), CSV/TSV tables, JSON documents, and text/code.
 */
import { cosineSimilarity, hashTextEmbedding } from "./graph.js";
import { EXTENDED_CONCEPTS, tryBasicKnowledgeAndTools, tryGenerateCode } from "./knowledge.js";
const UNIT_FACTORS = {
    // Length (base: meter)
    mm: { dim: "length", toBase: 0.001, label: "mm" },
    millimeter: { dim: "length", toBase: 0.001, label: "mm" },
    millimeters: { dim: "length", toBase: 0.001, label: "mm" },
    cm: { dim: "length", toBase: 0.01, label: "cm" },
    centimeter: { dim: "length", toBase: 0.01, label: "cm" },
    centimeters: { dim: "length", toBase: 0.01, label: "cm" },
    m: { dim: "length", toBase: 1, label: "m" },
    meter: { dim: "length", toBase: 1, label: "m" },
    meters: { dim: "length", toBase: 1, label: "m" },
    km: { dim: "length", toBase: 1000, label: "km" },
    kilometer: { dim: "length", toBase: 1000, label: "km" },
    kilometers: { dim: "length", toBase: 1000, label: "km" },
    in: { dim: "length", toBase: 0.0254, label: "in" },
    inch: { dim: "length", toBase: 0.0254, label: "in" },
    inches: { dim: "length", toBase: 0.0254, label: "in" },
    ft: { dim: "length", toBase: 0.3048, label: "ft" },
    foot: { dim: "length", toBase: 0.3048, label: "ft" },
    feet: { dim: "length", toBase: 0.3048, label: "ft" },
    yd: { dim: "length", toBase: 0.9144, label: "yd" },
    yard: { dim: "length", toBase: 0.9144, label: "yd" },
    yards: { dim: "length", toBase: 0.9144, label: "yd" },
    mi: { dim: "length", toBase: 1609.344, label: "mi" },
    mile: { dim: "length", toBase: 1609.344, label: "mi" },
    miles: { dim: "length", toBase: 1609.344, label: "mi" },
    // Mass (base: gram)
    mg: { dim: "mass", toBase: 0.001, label: "mg" },
    g: { dim: "mass", toBase: 1, label: "g" },
    gram: { dim: "mass", toBase: 1, label: "g" },
    grams: { dim: "mass", toBase: 1, label: "g" },
    kg: { dim: "mass", toBase: 1000, label: "kg" },
    kilogram: { dim: "mass", toBase: 1000, label: "kg" },
    kilograms: { dim: "mass", toBase: 1000, label: "kg" },
    oz: { dim: "mass", toBase: 28.349523125, label: "oz" },
    lb: { dim: "mass", toBase: 453.59237, label: "lb" },
    lbs: { dim: "mass", toBase: 453.59237, label: "lb" },
    pound: { dim: "mass", toBase: 453.59237, label: "lb" },
    pounds: { dim: "mass", toBase: 453.59237, label: "lb" },
    // Time (base: second)
    ms: { dim: "time", toBase: 0.001, label: "ms" },
    s: { dim: "time", toBase: 1, label: "s" },
    sec: { dim: "time", toBase: 1, label: "s" },
    second: { dim: "time", toBase: 1, label: "s" },
    seconds: { dim: "time", toBase: 1, label: "s" },
    min: { dim: "time", toBase: 60, label: "min" },
    minute: { dim: "time", toBase: 60, label: "min" },
    minutes: { dim: "time", toBase: 60, label: "min" },
    h: { dim: "time", toBase: 3600, label: "hr" },
    hr: { dim: "time", toBase: 3600, label: "hr" },
    hour: { dim: "time", toBase: 3600, label: "hr" },
    hours: { dim: "time", toBase: 3600, label: "hr" },
    day: { dim: "time", toBase: 86400, label: "days" },
    days: { dim: "time", toBase: 86400, label: "days" },
    week: { dim: "time", toBase: 604800, label: "weeks" },
    weeks: { dim: "time", toBase: 604800, label: "weeks" },
    month: { dim: "time", toBase: 2629746, label: "months" },
    months: { dim: "time", toBase: 2629746, label: "months" },
    year: { dim: "time", toBase: 31536000, label: "years" },
    years: { dim: "time", toBase: 31536000, label: "years" },
    // Data (base: byte)
    b: { dim: "data", toBase: 1, label: "B" },
    byte: { dim: "data", toBase: 1, label: "B" },
    bytes: { dim: "data", toBase: 1, label: "B" },
    kb: { dim: "data", toBase: 1024, label: "KB" },
    mb: { dim: "data", toBase: 1024 ** 2, label: "MB" },
    gb: { dim: "data", toBase: 1024 ** 3, label: "GB" },
    tb: { dim: "data", toBase: 1024 ** 4, label: "TB" },
};
const MATH_CONSTS = {
    pi: Math.PI,
    e: Math.E,
    tau: Math.PI * 2,
    phi: (1 + Math.sqrt(5)) / 2,
};
const MATH_FUNCS = {
    sqrt: (x) => Math.sqrt(x),
    abs: (x) => Math.abs(x),
    sin: (x) => Math.sin(x),
    cos: (x) => Math.cos(x),
    tan: (x) => Math.tan(x),
    log: (x) => Math.log10(x),
    ln: (x) => Math.log(x),
    exp: (x) => Math.exp(x),
    floor: (x) => Math.floor(x),
    ceil: (x) => Math.ceil(x),
    round: (x) => Math.round(x),
    pow: (a, b) => Math.pow(a, b),
    min: (...a) => Math.min(...a),
    max: (...a) => Math.max(...a),
};
function formatNumber(n) {
    if (!Number.isFinite(n))
        return String(n);
    if (Math.abs(n - Math.round(n)) < 1e-10 && Math.abs(n) < 1e15)
        return String(Math.round(n));
    return Number(n.toPrecision(10)).toString();
}
/**
 * Evaluate a mathematical expression with variable lookup, implicit multiplication (`2x`, `3(x+1)`),
 * functions (`sqrt(9)`), constants (`pi`, `e`), and power (`^` or `**`).
 */
export function evaluateMathExpression(raw, env = {}) {
    const normalized = raw.replace(/\*\*/g, "^").replace(/[×·]/g, "*").replace(/÷/g, "/").trim();
    const rawTokens = normalized.match(/\d+(?:\.\d+)?|[A-Za-z_][A-Za-z0-9_]*|[+\-*/^(),%]/g);
    if (!rawTokens || rawTokens.length === 0)
        throw new Error("Empty expression");
    // Verify no garbage characters remain
    const joined = rawTokens.join("");
    if (normalized.replace(/\s+/g, "") !== joined) {
        throw new Error("Unsupported syntax");
    }
    // Insert implicit multiplication: `2 x` -> `2 * x`, `2 (` -> `2 * (`, `) x` -> `) * x`, `) (` -> `) * (`
    const tokens = [];
    const isNum = (t) => /^\d/.test(t);
    const isIdent = (t) => /^[A-Za-z_]/.test(t);
    for (let i = 0; i < rawTokens.length; i++) {
        const cur = rawTokens[i];
        if (i > 0) {
            const prev = rawTokens[i - 1];
            const prevVal = isNum(prev) || prev === ")" || (isIdent(prev) && !MATH_FUNCS[prev.toLowerCase()]);
            const curStartsVal = isNum(cur) || cur === "(" || isIdent(cur);
            if (prevVal && curStartsVal && !(isIdent(prev) && cur === "(" && MATH_FUNCS[prev.toLowerCase()])) {
                tokens.push("*");
            }
        }
        tokens.push(cur);
    }
    let pos = 0;
    const peek = () => tokens[pos];
    const consume = (expected) => {
        if (expected && tokens[pos] !== expected)
            throw new Error(`Expected "${expected}"`);
        return tokens[pos++];
    };
    function parseAdd() {
        let left = parseMul();
        while (peek() === "+" || peek() === "-") {
            const op = consume();
            const right = parseMul();
            left = op === "+" ? left + right : left - right;
        }
        return left;
    }
    function parseMul() {
        let left = parsePow();
        while (peek() === "*" || peek() === "/" || peek() === "%") {
            const op = consume();
            const right = parsePow();
            if ((op === "/" || op === "%") && right === 0)
                throw new Error("Division by zero");
            left = op === "*" ? left * right : op === "/" ? left / right : left % right;
        }
        return left;
    }
    function parsePow() {
        let base = parseUnary();
        if (peek() === "^") {
            consume();
            base = Math.pow(base, parsePow());
        }
        return base;
    }
    function parseUnary() {
        if (peek() === "-") {
            consume();
            return -parseUnary();
        }
        if (peek() === "+") {
            consume();
            return parseUnary();
        }
        return parsePrimary();
    }
    function parsePrimary() {
        const t = peek();
        if (t === undefined)
            throw new Error("Unexpected end of expression");
        if (t === "(") {
            consume("(");
            const v = parseAdd();
            consume(")");
            return v;
        }
        if (isNum(t)) {
            consume();
            return Number(t);
        }
        if (isIdent(t)) {
            consume();
            const fn = MATH_FUNCS[t.toLowerCase()];
            if (fn && peek() === "(") {
                consume("(");
                const args = [];
                if (peek() !== ")") {
                    args.push(parseAdd());
                    while (peek() === ",") {
                        consume(",");
                        args.push(parseAdd());
                    }
                }
                consume(")");
                return fn(...args);
            }
            if (t in env)
                return env[t];
            // Case-insensitive fallback if exact case not found
            const lower = t.toLowerCase();
            for (const [k, v] of Object.entries(env)) {
                if (k.toLowerCase() === lower)
                    return v;
            }
            if (lower in MATH_CONSTS)
                return MATH_CONSTS[lower];
            throw new Error(`Unknown variable "${t}"`);
        }
        throw new Error(`Unexpected token "${t}"`);
    }
    const value = parseAdd();
    if (pos !== tokens.length)
        throw new Error(`Unexpected token "${tokens[pos]}"`);
    if (!Number.isFinite(value))
        throw new Error("Result is not finite");
    return value;
}
const BLOCKED_VAR_NAMES = new Set(["__proto__", "constructor", "prototype", "toString", "valueOf"]);
export class WorkingMemory {
    vars = Object.create(null);
    facts = new Map();
    clear() {
        for (const k of Object.keys(this.vars))
            delete this.vars[k];
        this.facts.clear();
    }
    /**
     * Solve multi-clause symbolic reasoning inputs:
     *   - `C=1, B=3, B/C=?`
     *   - `let x = 5; y = 2x + 1; y^2`
     *   - `solve 2x + 5 = 17`
     *   - `15% of 240`
     *   - `100 km to miles` / `72 F to C` / `how many seconds in 2 hours?`
     *   - `mean of 4, 8, 15, 16, 23, 42`
     *   - Simple arithmetic word problems (`if I have 5 apples and buy 3 more, how many?`)
     */
    trySolve(rawInput) {
        const text = rawInput.trim();
        if (!text)
            return null;
        const steps = [];
        // A0. "how many <toUnit> in <val> <fromUnit>?"
        const howManyUnit = /^how\s+many\s+([A-Za-z]+)\s+(?:are\s+)?in\s+(?:a\s+|an\s+|(-?\d+(?:\.\d+)?)\s+)([A-Za-z]+)\??$/i.exec(text);
        if (howManyUnit) {
            const toKey = howManyUnit[1].toLowerCase();
            const val = howManyUnit[2] ? Number(howManyUnit[2]) : 1;
            const fromKey = howManyUnit[3].toLowerCase();
            const uFrom = UNIT_FACTORS[fromKey];
            const uTo = UNIT_FACTORS[toKey];
            if (uFrom && uTo && uFrom.dim === uTo.dim) {
                const res = (val * uFrom.toBase) / uTo.toBase;
                steps.push({ op: "convert", detail: `${val} ${uFrom.label} -> ${formatNumber(res)} ${uTo.label}` });
                return {
                    handled: true,
                    value: res,
                    answer: `There are **${formatNumber(res)} ${uTo.label}** in ${val} ${uFrom.label}.`,
                    steps,
                    confidence: 0.99,
                };
            }
        }
        // A0b. Natural-language unary/binary math ("what is the square root of 144?", "cube root of 27", "12 squared")
        const sqrtM = /^(?:what(?:'s|\s+is)\s+(?:the\s+)?)?(square|cube)\s+root\s+of\s+(-?\d+(?:\.\d+)?)\??$/i.exec(text);
        if (sqrtM) {
            const kind = sqrtM[1].toLowerCase();
            const v = Number(sqrtM[2]);
            const res = kind === "cube" ? Math.cbrt(v) : v >= 0 ? Math.sqrt(v) : NaN;
            if (Number.isFinite(res)) {
                steps.push({ op: "eval", detail: `${kind}_root(${v}) = ${formatNumber(res)}` });
                return {
                    handled: true,
                    value: res,
                    answer: `The ${kind} root of ${v} is **${formatNumber(res)}**.`,
                    steps,
                    confidence: 0.99,
                };
            }
        }
        const powWordM = /^(?:what(?:'s|\s+is)\s+)?(-?\d+(?:\.\d+)?)\s+(squared|cubed|to\s+the\s+power\s+of\s+(-?\d+(?:\.\d+)?))\??$/i.exec(text);
        if (powWordM) {
            const base = Number(powWordM[1]);
            const exp = powWordM[2].toLowerCase() === "squared" ? 2 : powWordM[2].toLowerCase() === "cubed" ? 3 : Number(powWordM[3]);
            const res = Math.pow(base, exp);
            if (Number.isFinite(res)) {
                steps.push({ op: "eval", detail: `${base}^${exp} = ${formatNumber(res)}` });
                return { handled: true, value: res, answer: `${base}^${exp} = **${formatNumber(res)}**`, steps, confidence: 0.99 };
            }
        }
        // A1. Simple arithmetic word problem ("if I have 5 apples and buy/get/add/find 3 more", "eat/lose/give away/spend 2")
        const wordAddSub = /(?:have|had|start(?:ed)?\s+with|there\s+are)\s+(\d+(?:\.\d+)?)\s+[a-z\s]{1,24}?(?:and\s+)?(buy|bought|get|got|add|added|find|found|gain|gained|receive|received|eat|ate|lose|lost|spend|spent|give\s+away|gave\s+away|remove|removed|subtract|take\s+away)\s+(\d+(?:\.\d+)?)/i.exec(text);
        if (wordAddSub) {
            const a = Number(wordAddSub[1]);
            const verb = wordAddSub[2].toLowerCase();
            const b = Number(wordAddSub[3]);
            const isSub = /^(eat|ate|lose|lost|spend|spent|give|gave|remove|subtract|take)/.test(verb);
            const res = isSub ? a - b : a + b;
            steps.push({ op: "eval", detail: `${a} ${isSub ? "-" : "+"} ${b} = ${formatNumber(res)}` });
            return {
                handled: true,
                value: res,
                answer: `**${formatNumber(res)}** (\`${a} ${isSub ? "-" : "+"} ${b} = ${formatNumber(res)}\`)`,
                steps,
                confidence: 0.94,
            };
        }
        // A. Unit conversion: "100 km to miles", "72 F in C", "convert 5 GB to MB"
        const unitMatch = /^(?:convert\s+|what\s+is\s+)?(-?\d+(?:\.\d+)?)\s*°?\s*([A-Za-z]+)\s+(?:to|in|into)\s+°?\s*([A-Za-z]+)\??$/i.exec(text);
        if (unitMatch) {
            const val = Number(unitMatch[1]);
            const fromKey = unitMatch[2].toLowerCase();
            const toKey = unitMatch[3].toLowerCase();
            const tempResult = convertTemperature(val, fromKey, toKey);
            if (tempResult !== null) {
                steps.push({ op: "convert", detail: `${val} ${fromKey.toUpperCase()} -> ${formatNumber(tempResult.value)} ${tempResult.label}` });
                return {
                    handled: true,
                    value: tempResult.value,
                    answer: `${val} ${tempResult.fromLabel} = **${formatNumber(tempResult.value)} ${tempResult.label}**`,
                    steps,
                    confidence: 0.99,
                };
            }
            const uFrom = UNIT_FACTORS[fromKey];
            const uTo = UNIT_FACTORS[toKey];
            if (uFrom && uTo && uFrom.dim === uTo.dim) {
                const res = (val * uFrom.toBase) / uTo.toBase;
                steps.push({ op: "convert", detail: `${val} ${uFrom.label} * (${uFrom.toBase} / ${uTo.toBase}) = ${formatNumber(res)} ${uTo.label}` });
                return {
                    handled: true,
                    value: res,
                    answer: `${val} ${uFrom.label} = **${formatNumber(res)} ${uTo.label}**`,
                    steps,
                    confidence: 0.99,
                };
            }
        }
        // B. Percentage: "what is 15% of 240", "15 percent of 80"
        const pctMatch = /^(?:what\s+is\s+|calculate\s+)?(-?\d+(?:\.\d+)?)\s*(?:%|percent)\s+of\s+(-?\d+(?:\.\d+)?)\??$/i.exec(text);
        if (pctMatch) {
            const p = Number(pctMatch[1]);
            const total = Number(pctMatch[2]);
            const res = (p / 100) * total;
            steps.push({ op: "eval", detail: `(${p} / 100) * ${total} = ${formatNumber(res)}` });
            return { handled: true, value: res, answer: `${p}% of ${total} = **${formatNumber(res)}**`, steps, confidence: 0.99 };
        }
        // C. Statistics over lists: "mean/average/median/sum/min/max/sort of 4, 8, 15, 16, 23, 42"
        const statMatch = /^(mean|avg|average|median|sum|total|min|max|sort|std|stdev)\s+(?:of\s+)?([\d.,\s\-]+)\??$/i.exec(text);
        if (statMatch) {
            const op = statMatch[1].toLowerCase();
            const nums = statMatch[2]
                .split(/[\s,]+/)
                .map((s) => Number(s.trim()))
                .filter((n) => Number.isFinite(n));
            if (nums.length >= 2) {
                const sorted = [...nums].sort((a, b) => a - b);
                const sum = nums.reduce((a, b) => a + b, 0);
                const mean = sum / nums.length;
                let outVal;
                if (op === "sum" || op === "total")
                    outVal = sum;
                else if (op === "mean" || op === "avg" || op === "average")
                    outVal = mean;
                else if (op === "min")
                    outVal = sorted[0];
                else if (op === "max")
                    outVal = sorted[sorted.length - 1];
                else if (op === "median") {
                    const mid = Math.floor(sorted.length / 2);
                    outVal = sorted.length % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
                }
                else if (op === "std" || op === "stdev") {
                    const variance = nums.reduce((acc, x) => acc + (x - mean) ** 2, 0) / nums.length;
                    outVal = Math.sqrt(variance);
                }
                else {
                    outVal = sorted.map(formatNumber).join(", ");
                }
                const formatted = typeof outVal === "number" ? formatNumber(outVal) : outVal;
                steps.push({ op: "stats", detail: `${op}([${nums.join(", ")}]) = ${formatted}` });
                return { handled: true, value: outVal, answer: `${op} = **${formatted}**`, steps, confidence: 0.98 };
            }
        }
        // D. Multi-clause variable binding + expression evaluation (e.g. `C=1, B=3, B/C=?`, `x=10; y=x+5; y*2`)
        const stripped = text
            .replace(/^(?:calculate|compute|eval|evaluate|solve|find|what\s+is|given|if|let)\s+/i, "")
            .replace(/\s+then\s+/gi, ", ")
            .replace(/\s+and\s+(?=[A-Za-z_][A-Za-z0-9_]*\s*=)/gi, ", ")
            .trim();
        const clauses = stripped
            .split(/[;\n,]+/)
            .map((c) => c.trim())
            .filter(Boolean);
        if (clauses.length > 0) {
            const localVars = { ...this.vars };
            let lastEval = null;
            let boundAny = false;
            let solvedLinear = null;
            let allParsed = true;
            for (let i = 0; i < clauses.length; i++) {
                let clause = clauses[i].replace(/^(?:let|set|where|find|what\s+is)\s+/i, "").trim();
                // Query like `B/C=?` or `B/C = ?` or `B/C?`
                const queryEq = /^(.+?)\s*=\s*\?+$/.exec(clause);
                if (queryEq) {
                    clause = queryEq[1].trim();
                }
                else if (clause.endsWith("?")) {
                    clause = clause.slice(0, -1).trim();
                }
                // Assignment `VAR = EXPR`
                const assign = /^([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+)$/.exec(clause);
                if (assign) {
                    const [, varName, rhs] = assign;
                    if (BLOCKED_VAR_NAMES.has(varName)) {
                        allParsed = false;
                        break;
                    }
                    try {
                        const v = evaluateMathExpression(rhs, localVars);
                        localVars[varName] = v;
                        boundAny = true;
                        steps.push({ op: "bind", detail: `${varName} := ${formatNumber(v)}` });
                        continue;
                    }
                    catch {
                        // Maybe rhs contains an unknown variable and this is a linear equation like `y = 2x + 1`?
                    }
                }
                // Single-variable linear equation `LHS = RHS` (e.g. `2x + 5 = 17`)
                if (clause.includes("=")) {
                    const eqSolved = trySolveLinearEquation(clause, localVars);
                    if (eqSolved) {
                        localVars[eqSolved.variable] = eqSolved.value;
                        solvedLinear = eqSolved;
                        boundAny = true;
                        steps.push({ op: "solve", detail: `${eqSolved.eq} => ${eqSolved.variable} = ${formatNumber(eqSolved.value)}` });
                        continue;
                    }
                    allParsed = false;
                    break;
                }
                // Pure expression evaluation (e.g. `B/C` or `1+1` or `(42 * 17) + 99`)
                // Reject lone bare English words like "hello" unless they are a bound variable in memory!
                if (/^[A-Za-z_]+$/.test(clause) && !(clause in localVars) && !Object.keys(localVars).some((k) => k.toLowerCase() === clause.toLowerCase())) {
                    allParsed = false;
                    break;
                }
                try {
                    const v = evaluateMathExpression(clause, localVars);
                    lastEval = { expr: clause, value: v };
                    steps.push({ op: "eval", detail: `${clause} = ${formatNumber(v)}` });
                }
                catch (err) {
                    if (err instanceof Error && err.message === "Division by zero") {
                        return {
                            handled: true,
                            answer: `**Undefined** — division by zero in \`${clause}\`.`,
                            steps: [...steps, { op: "eval", detail: `${clause} -> Division by zero` }],
                            confidence: 0.99,
                        };
                    }
                    allParsed = false;
                    break;
                }
            }
            if (allParsed && (lastEval || solvedLinear || boundAny)) {
                // Persist newly bound variables into working memory!
                Object.assign(this.vars, localVars);
                if (lastEval) {
                    const traceLine = steps.length > 1 ? `\n\n${steps.map((s) => `• \`${s.detail}\``).join("\n")}` : "";
                    return {
                        handled: true,
                        value: lastEval.value,
                        answer: `**${formatNumber(lastEval.value)}**${traceLine}`,
                        steps,
                        confidence: 0.99,
                    };
                }
                if (solvedLinear) {
                    return {
                        handled: true,
                        value: solvedLinear.value,
                        answer: `**${solvedLinear.variable} = ${formatNumber(solvedLinear.value)}** (solved \`${solvedLinear.eq}\`)`,
                        steps,
                        confidence: 0.98,
                    };
                }
                if (boundAny) {
                    return {
                        handled: true,
                        value: { ...localVars },
                        answer: `Bound in working memory: ${steps.map((s) => `\`${s.detail}\``).join(", ")}.`,
                        steps,
                        confidence: 0.96,
                    };
                }
            }
        }
        return null;
    }
}
function convertTemperature(val, from, to) {
    const norm = (u) => u === "c" || u === "celsius" ? "C" : u === "f" || u === "fahrenheit" ? "F" : u === "k" || u === "kelvin" ? "K" : null;
    const f = norm(from);
    const t = norm(to);
    if (!f || !t || f === t)
        return null;
    const inC = f === "C" ? val : f === "F" ? ((val - 32) * 5) / 9 : val - 273.15;
    const out = t === "C" ? inC : t === "F" ? (inC * 9) / 5 + 32 : inC + 273.15;
    const lbl = (u) => (u === "K" ? "K" : `°${u}`);
    return { value: out, fromLabel: lbl(f), label: lbl(t) };
}
function trySolveLinearEquation(eq, env) {
    const parts = eq.split("=");
    if (parts.length !== 2)
        return null;
    const [lhs, rhs] = parts.map((p) => p.trim());
    if (!lhs || !rhs)
        return null;
    // Find identifiers that are NOT already bound in env and NOT math constants/functions
    // (Handles implicit multiplication like `2x + 5 = 17` where `2` immediately precedes `x`!)
    const idents = new Set();
    for (const m of eq.matchAll(/[A-Za-z_][A-Za-z0-9_]*/g)) {
        const name = m[0];
        const lo = name.toLowerCase();
        if (name in env || lo in MATH_CONSTS || lo in MATH_FUNCS)
            continue;
        idents.add(name);
    }
    if (idents.size !== 1)
        return null;
    const variable = [...idents][0];
    try {
        // Evaluate f(x) = lhs(x) - rhs(x) at x=0, x=1, x=2 to verify linearity and solve a*x + b = 0
        const f = (x) => evaluateMathExpression(lhs, { ...env, [variable]: x }) - evaluateMathExpression(rhs, { ...env, [variable]: x });
        const f0 = f(0);
        const f1 = f(1);
        const f2 = f(2);
        const a = f1 - f0;
        // Check linearity: f(2) - f(1) == f(1) - f(0)
        if (Math.abs((f2 - f1) - a) > 1e-6 || Math.abs(a) < 1e-12)
            return null;
        return { variable, value: -f0 / a, eq };
    }
    catch {
        return null;
    }
}
const BUILTIN_CONCEPTS = [
    // Colors
    {
        id: "color:blue",
        name: "blue",
        aliases: ["the color blue", "blue color"],
        category: "color",
        definition: "Blue is one of the three primary additive colors of visible light (wavelength ~450–495 nm, RGB (0, 0, 255)). It sits between violet and cyan on the electromagnetic spectrum and is the color of clear daytime skies (via Rayleigh scattering) and deep bodies of water.",
        properties: { wavelength: "450–495 nm", rgb: "(0, 0, 255)", hex: "#0000FF", complementary: "orange" },
        related: ["red", "green", "light", "sky", "water"],
    },
    {
        id: "color:red",
        name: "red",
        aliases: ["the color red"],
        category: "color",
        definition: "Red is a primary additive color at the long-wavelength end of the visible spectrum (~620–750 nm, RGB (255, 0, 0)), next to orange and opposite violet.",
        properties: { wavelength: "620–750 nm", rgb: "(255, 0, 0)", hex: "#FF0000", complementary: "cyan" },
        related: ["blue", "green", "orange", "light"],
    },
    {
        id: "color:green",
        name: "green",
        aliases: ["the color green"],
        category: "color",
        definition: "Green is a primary additive color in the middle of the visible spectrum (~495–570 nm, RGB (0, 255, 0)), famously reflected by chlorophyll in plants.",
        properties: { wavelength: "495–570 nm", rgb: "(0, 255, 0)", hex: "#00FF00", complementary: "magenta" },
        related: ["blue", "red", "yellow", "light"],
    },
    {
        id: "color:yellow",
        name: "yellow",
        category: "color",
        definition: "Yellow is the visible color between green and orange (~570–590 nm, RGB (255, 255, 0)), produced additively by combining red and green light.",
        properties: { wavelength: "570–590 nm", rgb: "(255, 255, 0)", hex: "#FFFF00" },
        related: ["red", "green", "orange"],
    },
    {
        id: "color:purple",
        name: "purple",
        aliases: ["violet"],
        category: "color",
        definition: "Purple / violet spans short visible wavelengths (~380–450 nm) or additive mixtures of red and blue light.",
        properties: { wavelength: "380–450 nm", rgb: "(128, 0, 128)" },
        related: ["blue", "red"],
    },
    {
        id: "color:orange",
        name: "orange",
        category: "color",
        definition: "Orange lies between red and yellow on the visible spectrum (~590–620 nm, RGB (255, 165, 0)) and is the complementary color of blue.",
        properties: { wavelength: "590–620 nm", rgb: "(255, 165, 0)" },
        related: ["red", "yellow", "blue"],
    },
    {
        id: "color:black",
        name: "black",
        category: "color",
        definition: "Black is the absence or complete absorption of visible light (RGB (0, 0, 0)).",
        properties: { rgb: "(0, 0, 0)", hex: "#000000" },
        related: ["white", "light"],
    },
    {
        id: "color:white",
        name: "white",
        category: "color",
        definition: "White is the balanced combination of all wavelengths of visible light (RGB (255, 255, 255)).",
        properties: { rgb: "(255, 255, 255)", hex: "#FFFFFF" },
        related: ["black", "light"],
    },
    // Science & Nature
    {
        id: "sci:light",
        name: "light",
        aliases: ["visible light", "photons"],
        category: "physics",
        definition: "Light is electromagnetic radiation within the portion of the spectrum perceivable by the human eye (~380–750 nm), traveling in vacuum at c ≈ 299,792,458 m/s.",
        properties: { speed_c: "299,792,458 m/s", visible_range: "380–750 nm" },
        related: ["blue", "red", "green", "energy"],
    },
    {
        id: "sci:water",
        name: "water",
        aliases: ["h2o"],
        category: "chemistry",
        definition: "Water (H₂O) is a polar inorganic molecule composed of two hydrogen atoms covalently bonded to one oxygen atom. It freezes at 0 °C and boils at 100 °C at 1 atm.",
        properties: { formula: "H2O", freezing_point: "0 °C", boiling_point: "100 °C" },
        related: ["blue", "earth"],
    },
    {
        id: "sci:sky",
        name: "sky",
        aliases: ["why is the sky blue"],
        category: "physics",
        definition: "Earth's daytime sky appears blue because air molecules scatter shorter-wavelength blue sunlight much more strongly than longer-wavelength red light (Rayleigh scattering, scaling as 1/λ⁴).",
        properties: { mechanism: "Rayleigh scattering (∝ 1/λ⁴)" },
        related: ["blue", "light", "earth"],
    },
    {
        id: "sci:gravity",
        name: "gravity",
        category: "physics",
        definition: "Gravity is the fundamental attraction between mass and energy, described classically by Newton's law F = G·m₁m₂/r² and relativistically as the curvature of spacetime (Earth surface g ≈ 9.80665 m/s²).",
        properties: { earth_g: "9.80665 m/s²", G: "6.67430e-11 N·m²/kg²" },
        related: ["earth", "energy"],
    },
    {
        id: "sci:earth",
        name: "earth",
        category: "astronomy",
        definition: "Earth is the third planet from the Sun, with mean radius ~6,371 km, surface gravity ~9.81 m/s², and ~71% of its surface covered by liquid water.",
        properties: { radius: "6,371 km", orbital_period: "365.25 days" },
        related: ["gravity", "water", "sky"],
    },
    {
        id: "sci:dna",
        name: "dna",
        aliases: ["deoxyribonucleic acid"],
        category: "biology",
        definition: "DNA (deoxyribonucleic acid) is a double-helix polymer of nucleotides (A, T, C, G) that encodes hereditary genetic information in living organisms.",
        properties: { bases: "A-T, C-G" },
    },
    {
        id: "sci:energy",
        name: "energy",
        category: "physics",
        definition: "Energy is the conserved capacity of a physical system to do work or transfer heat, measured in joules (J). Mass-energy equivalence is E = mc².",
        properties: { si_unit: "joule (J)" },
        related: ["light", "gravity"],
    },
    // Math & CS & AI
    {
        id: "cs:graph",
        name: "graph",
        aliases: ["graphs", "omnigraph"],
        category: "computer_science",
        definition: "A graph G = (V, E) is a mathematical structure of vertices (nodes) connected by edges (relations). In this harness, OmniGraph unifies images, saccades, tokens, parse trees, UI elements, and world state into one typed sparse graph.",
        related: ["neurosymbolic", "dick"],
    },
    {
        id: "cs:neurosymbolic",
        name: "neurosymbolic",
        aliases: ["neurosymbolic ai", "neurosymbolic harness"],
        category: "ai",
        definition: "Neurosymbolic AI combines neural representations (continuous embeddings, low-rank association, subsymbolic grounding) with symbolic structures (typed graphs, explicit guards, preconditions, formal planning, and inspectable code).",
        related: ["graph", "dick", "computaco", "commandagi"],
    },
    {
        id: "cs:dick",
        name: "dick",
        aliases: ["dick-small", "dick-medium", "dick-large"],
        category: "ai",
        definition: "DICK (Deterministic & Induced Cognitive Kernel) is CommandAGI's neurosymbolic model family built on @commandagi/neurosymbolic-harness: DICK-small (pure symbolic, 0 neural weights), DICK-medium (low-rank GNN + LSH ANN + autonomous motif induction), and DICK-large (recurrent world graph + F_theta counterfactual multi-step planning).",
        related: ["neurosymbolic", "computaco", "commandagi"],
    },
    {
        id: "cs:computaco",
        name: "computaco",
        aliases: ["computaco vm", "computerworld"],
        category: "platform",
        definition: "ComputaCo runs on-demand deterministic virtual machines and computer environments (Lightning Durable Objects and Heavy containers) via https://computaco.ai/v1 so agents can boot computers, observe UX scenes, execute GUI/keyboard actions, and render live frames.",
        related: ["commandagi", "dick"],
    },
    {
        id: "cs:commandagi",
        name: "commandagi",
        category: "platform",
        definition: "CommandAGI is an open-architecture platform unifying worlds, devices, channels, 3D/EDA/code engineering, and neurosymbolic computer-use harnesses.",
        related: ["computaco", "neurosymbolic", "dick"],
    },
    {
        id: "cs:python",
        name: "python",
        category: "programming",
        definition: "Python is a high-level, dynamically typed programming language widely used for machine learning, scientific computing, and automation.",
        related: ["typescript"],
    },
    {
        id: "cs:typescript",
        name: "typescript",
        category: "programming",
        definition: "TypeScript is a statically typed superset of JavaScript that compiles to standard ESM/JS and runs across browsers, Node.js, and edge workers.",
        related: ["python"],
    },
    {
        id: "math:pi",
        name: "pi",
        aliases: ["π"],
        category: "mathematics",
        definition: "Pi (π ≈ 3.141592653589793) is the irrational constant equal to the ratio of a circle's circumference to its diameter.",
        properties: { value: "3.141592653589793" },
    },
];
export class ConceptGraph {
    concepts = new Map();
    aliasIndex = new Map();
    dim;
    constructor(dim = 32) {
        this.dim = dim;
        for (const c of BUILTIN_CONCEPTS) {
            this.add({ ...c, origin: "builtin" });
        }
        for (const c of EXTENDED_CONCEPTS) {
            this.add({ ...c, origin: "builtin" });
        }
    }
    getByName(name) {
        const id = this.aliasIndex.get(name.toLowerCase().trim());
        return id ? (this.concepts.get(id) ?? null) : null;
    }
    get size() {
        return this.concepts.size;
    }
    add(concept) {
        const textForVec = `${concept.name} ${(concept.aliases ?? []).join(" ")} ${concept.category} ${concept.definition}`;
        const node = { ...concept, vec: hashTextEmbedding(textForVec, this.dim) };
        this.concepts.set(node.id, node);
        this.aliasIndex.set(node.name.toLowerCase(), node.id);
        for (const a of node.aliases ?? []) {
            this.aliasIndex.set(a.toLowerCase(), node.id);
        }
        return node;
    }
    /** Learn a new fact from natural language like `remember that X is Y` or `define X as Y`. */
    tryLearnFact(text) {
        const clean = text.trim();
        const m = /^(?:remember(?:\s+that)?|learn(?:\s+that)?|note(?:\s+that)?)\s+(.+?)\s+(?:is|are|=)\s+(.+?)\.?$/i.exec(clean) ||
            /^define\s+([A-Za-z0-9_\-\s]{1,40})\s+(?:as|to\s+be|:)\s+(.+?)\.?$/i.exec(clean);
        if (!m)
            return null;
        const subj = m[1].trim();
        const def = m[2].trim();
        if (!subj || !def)
            return null;
        const id = `learned:${subj.toLowerCase().replace(/[^a-z0-9]+/g, "_")}`;
        this.add({
            id,
            name: subj,
            category: "learned_fact",
            definition: `${subj} is ${def}.`,
            origin: "learned",
        });
        return {
            handled: true,
            answer: `Stored in concept graph: **${subj}** → ${def}.`,
            steps: [{ op: "learn", detail: `add_concept(${id}, "${subj}" := "${def}")` }],
            confidence: 0.98,
        };
    }
    /** Query the concept graph via exact lookup, category listing, comparison, or embedding similarity. */
    tryAnswer(rawInput) {
        const text = rawInput.trim();
        const lower = text.toLowerCase().replace(/[?!.]+$/, "").trim();
        // 0. Compositional code generation, geography/capitals, color mixing, number theory, string tools, syllogisms
        const codeHit = tryGenerateCode(text);
        if (codeHit)
            return codeHit;
        const toolHit = tryBasicKnowledgeAndTools(text, (k) => this.getByName(k));
        if (toolHit)
            return toolHit;
        // 1. Category listing: "list colors", "what colors do you know"
        const listMatch = /^(?:list|name|show|what\s+are\s+(?:some|the))\s+(colors|colours|concepts|facts|physics|platforms)/i.exec(lower);
        if (listMatch) {
            const cat = listMatch[1].startsWith("color") || listMatch[1].startsWith("colour") ? "color" : listMatch[1].replace(/s$/, "");
            const hits = [...this.concepts.values()].filter((c) => c.category === cat || cat === "concept" || cat === "fact");
            if (hits.length > 0) {
                return {
                    handled: true,
                    answer: hits.map((c) => `**${c.name}** (${c.category})`).join(", "),
                    steps: [{ op: "lookup", detail: `category(${cat}) -> ${hits.length} concepts` }],
                    confidence: 0.92,
                };
            }
        }
        // 2. Boolean membership: "is blue a color?"
        const isAMatch = /^is\s+([a-z0-9_\s-]+?)\s+(?:a|an)\s+([a-z0-9_\s-]+)$/i.exec(lower);
        if (isAMatch) {
            const subj = isAMatch[1].trim();
            const targetCat = isAMatch[2].trim().replace(/s$/, "");
            const cid = this.aliasIndex.get(subj);
            if (cid) {
                const c = this.concepts.get(cid);
                const yes = c.category === targetCat || c.definition.toLowerCase().includes(targetCat);
                return {
                    handled: true,
                    answer: yes ? `Yes — **${c.name}** is a ${c.category}. ${c.definition}` : `No — **${c.name}** is classified as \`${c.category}\`, not \`${targetCat}\`. ${c.definition}`,
                    steps: [{ op: "lookup", detail: `is_a(${c.name}, ${targetCat}) -> ${yes}` }],
                    confidence: 0.95,
                };
            }
        }
        // 3. Direct question patterns: "what is X", "define X", "explain X", "tell me about X", "why is the sky blue"
        const qMatch = /^(?:what\s+is|what's|whats|define|explain|describe|tell\s+me\s+about|who\s+is)\s+(?:a\s+|an\s+|the\s+)?(.+)$/i.exec(lower);
        const lookupKey = (qMatch ? qMatch[1].trim() : lower)
            .replace(/\s+in\s+(?:computer\s+science|programming|software(?:\s+engineering)?|math(?:ematics)?|physics|biology|chemistry|statistics|logic)$/i, "")
            .trim();
        // Exact alias match first
        const directId = this.aliasIndex.get(lower) ?? this.aliasIndex.get(lookupKey);
        if (directId) {
            const c = this.concepts.get(directId);
            const props = c.properties
                ? "\n\n" + Object.entries(c.properties).map(([k, v]) => `• **${k}:** ${v}`).join("\n")
                : "";
            return {
                handled: true,
                answer: `${c.definition}${props}`,
                steps: [{ op: "lookup", detail: `concept_graph.get("${c.id}") [origin=${c.origin}]` }],
                confidence: 0.96,
            };
        }
        // Semantic embedding + token overlap search ONLY when user actually asked a definitional/why question
        // Strict whole-word boundary matching + complete content-token coverage (prevents partial substring hits like
        // "quantum mechanics" inside "bio-quantum mechanics of a snorgleflump manifold", or "water" inside "why does ice float on liquid water?")
        if (qMatch || /^why\s+/.test(lower)) {
            const CG_STOP = new Set([
                "what", "why", "who", "how", "does", "did", "are", "was", "were", "the", "and", "for", "with",
                "from", "into", "about", "that", "this", "mean", "means", "meaning", "definition", "define",
                "explain", "describe", "tell", "simple", "terms", "briefly", "concept",
            ]);
            const rawSubject = qMatch ? lookupKey : lower.replace(/^why\s+(?:is|are|does|do)\s+(?:the\s+|a\s+|an\s+)?/i, "");
            const contentTokens = rawSubject
                .toLowerCase()
                .split(/[^a-z0-9]+/)
                .filter((w) => w.length >= 3 && !CG_STOP.has(w));
            if (contentTokens.length === 0)
                return null;
            const qVec = hashTextEmbedding(lookupKey, this.dim);
            const qWords = new Set(contentTokens);
            let best = null;
            for (const c of this.concepts.values()) {
                const vocabText = `${c.name} ${(c.aliases ?? []).join(" ")}`.toLowerCase();
                const vocabSet = new Set(vocabText.split(/[^a-z0-9]+/).filter(Boolean));
                const coversAllTokens = contentTokens.every((tok) => vocabSet.has(tok) || (tok.length > 3 && tok.endsWith("s") && vocabSet.has(tok.slice(0, -1))));
                if (!coversAllTokens)
                    continue;
                let lexScore = 0;
                if (c.name.length >= 3 && qWords.has(c.name.toLowerCase()))
                    lexScore += 0.6;
                for (const a of c.aliases ?? []) {
                    const al = a.toLowerCase().trim();
                    if (al.length < 3)
                        continue; // Never fuzzy-match 1-2 char symbols like "c" or "e"
                    const escaped = al.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
                    if (new RegExp(`\\b${escaped}\\b`, "i").test(lower)) {
                        lexScore = Math.max(lexScore, al.includes(" ") ? 0.75 : 0.55);
                    }
                }
                if (lexScore <= 0)
                    continue;
                const score = cosineSimilarity(qVec, c.vec) * 0.45 + lexScore;
                if (!best || score > best.score)
                    best = { c, score, matchedLexical: true };
            }
            if (best && best.matchedLexical && best.score >= 0.72) {
                const c = best.c;
                return {
                    handled: true,
                    answer: c.definition,
                    steps: [{ op: "lookup", detail: `concept_graph.semantic_match("${lookupKey}") -> ${c.id} (score=${best.score.toFixed(2)})` }],
                    confidence: Math.min(0.95, best.score),
                };
            }
        }
        return null;
    }
    /** Extract every known concept node mentioned inside an arbitrary multi-sentence prompt. */
    extractMentionedConcepts(rawInput, limit = 6) {
        const lower = rawInput.toLowerCase();
        const hits = [];
        const seen = new Set();
        for (const c of this.concepts.values()) {
            const terms = [c.name, ...(c.aliases ?? [])];
            for (const term of terms) {
                const t = term.toLowerCase().trim();
                if (t.length < 3)
                    continue;
                const escaped = t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
                if (new RegExp(`\\b${escaped}\\b`, "i").test(lower)) {
                    if (!seen.has(c.id)) {
                        seen.add(c.id);
                        hits.push(c);
                    }
                    break;
                }
            }
            if (hits.length >= limit)
                break;
        }
        return hits;
    }
}
export function classifyRgbColorName(r, g, b) {
    // Proper HSL conversion so desaturated warm tones (like RGB 146,115,96 = taupe/brown)
    // are never misclassified as pure red!
    const rn = r / 255;
    const gn = g / 255;
    const bn = b / 255;
    const max = Math.max(rn, gn, bn);
    const min = Math.min(rn, gn, bn);
    const d = max - min;
    const l = (max + min) / 2;
    const s = d === 0 ? 0 : d / (1 - Math.abs(2 * l - 1));
    if (l < 0.14)
        return "black";
    if (l > 0.88 && s < 0.25)
        return "white";
    if (s < 0.12)
        return l > 0.65 ? "light gray" : l > 0.35 ? "gray" : "dark gray";
    let h = 0;
    if (d > 0) {
        if (max === rn)
            h = ((gn - bn) / d + (gn < bn ? 6 : 0)) * 60;
        else if (max === gn)
            h = ((bn - rn) / d + 2) * 60;
        else
            h = ((rn - gn) / d + 4) * 60;
    }
    // Low-to-moderate saturation warm hues (red-orange-yellow) are brown / tan / beige
    if ((h < 48 || h >= 345) && s < 0.42) {
        return l > 0.62 ? "tan / beige" : l > 0.32 ? "warm brown / taupe" : "dark brown";
    }
    if (h < 15 || h >= 345)
        return l > 0.7 ? "pink" : l < 0.3 ? "dark red / maroon" : "red";
    if (h < 42)
        return l < 0.42 ? "brown" : "orange";
    if (h < 68)
        return l < 0.42 ? "olive" : "yellow";
    if (h < 165)
        return l < 0.32 ? "dark green" : "green";
    if (h < 200)
        return "cyan / teal";
    if (h < 258)
        return l < 0.32 ? "navy blue" : l > 0.7 ? "light blue" : "blue";
    if (h < 298)
        return "purple / violet";
    return l > 0.65 ? "pink" : "magenta";
}
export function analyzeUploadedFiles(files, query) {
    if (!files || files.length === 0)
        return null;
    const steps = [];
    const sections = [];
    const lowerQ = query.toLowerCase();
    for (const f of files) {
        // 1. Image attachment
        if (f.image) {
            const im = f.image;
            const aspect = im.height > 0 ? (im.width / im.height).toFixed(2) : "?";
            const orient = im.width > im.height ? "landscape" : im.width < im.height ? "portrait" : "square";
            const paletteLine = im.palette?.length
                ? `\n• Top color palette: ${im.palette.map((p) => `**${p.name}** (${Math.round(p.share * 100)}%)`).join(", ")}`
                : "";
            const structureLine = im.edgeDensity !== undefined
                ? `\n• Visual structure: edge density \`${(im.edgeDensity * 100).toFixed(1)}%\`${im.looksLikeUiScreenshot ? " (sharp high-contrast transitions — consistent with a desktop/UI screenshot)" : " (smooth tonal gradients — consistent with a photo or artwork)"}`
                : "";
            const asksSemanticContent = /(what('s| is) in|describe|read|ocr|who is|what object|what does it say)/i.test(lowerQ);
            const honestNote = asksSemanticContent
                ? `\n\n*Honest limitation:* local pixel-tensor analysis measures geometry, color palette, luminance, and visual salience without an external vision-language model — it cannot name fine-grained objects or run OCR locally until a vision encoder backbone is attached (or trained on gb10).`
                : "";
            steps.push({ op: "file", detail: `image_tensor("${f.name}", ${im.width}x${im.height}, dominant=${im.dominantColorName})` });
            sections.push(`**${f.name}** (${im.width}×${im.height} px, ${orient} ${aspect}:1, ${(f.size / 1024).toFixed(1)} KB)\n` +
                `• Mean color: **${im.dominantColorName}** — RGB \`(${im.dominantRgb.join(", ")})\`${paletteLine}\n` +
                `• Mean luminance: \`${(im.meanBrightness * 100).toFixed(1)}%\`${structureLine}` +
                (im.salientPoint ? `\n• Highest-contrast salient region: \`(${im.salientPoint.x}, ${im.salientPoint.y})\`` : "") +
                honestNote);
            continue;
        }
        // 2. JSON attachment
        if (f.text && (f.name.endsWith(".json") || f.mimeType.includes("json"))) {
            try {
                const parsed = JSON.parse(f.text);
                const kind = Array.isArray(parsed) ? `JSON array (${parsed.length} items)` : `JSON object (${Object.keys(parsed).length} keys)`;
                const keys = Array.isArray(parsed)
                    ? parsed[0] && typeof parsed[0] === "object"
                        ? Object.keys(parsed[0]).slice(0, 12)
                        : []
                    : Object.keys(parsed).slice(0, 12);
                steps.push({ op: "file", detail: `parse_json("${f.name}") -> ${kind}` });
                sections.push(`**${f.name}** — ${kind} (${(f.size / 1024).toFixed(1)} KB)` +
                    (keys.length ? `\n• Top keys: \`${keys.join("`, `")}\`` : ""));
                continue;
            }
            catch {
                // Fall through to plain text analysis
            }
        }
        // 3. CSV / TSV attachment
        if (f.text && (f.name.endsWith(".csv") || f.name.endsWith(".tsv") || f.mimeType.includes("csv"))) {
            const delim = f.name.endsWith(".tsv") ? "\t" : ",";
            const lines = f.text.split(/\r?\n/).filter((l) => l.trim().length > 0);
            const headers = (lines[0] ?? "").split(delim).map((h) => h.trim().replace(/^"|"$/g, ""));
            const dataRows = lines.slice(1).map((l) => l.split(delim).map((c) => c.trim().replace(/^"|"$/g, "")));
            const numericSummaries = [];
            for (let col = 0; col < headers.length; col++) {
                const vals = dataRows.map((r) => Number(r[col])).filter((v) => Number.isFinite(v) && dataRows[0]?.[col] !== "");
                if (vals.length >= Math.max(1, Math.floor(dataRows.length * 0.5))) {
                    const sum = vals.reduce((a, b) => a + b, 0);
                    numericSummaries.push(`\`${headers[col]}\`: sum=${formatNumber(sum)}, avg=${formatNumber(sum / vals.length)}, min=${formatNumber(Math.min(...vals))}, max=${formatNumber(Math.max(...vals))}`);
                }
            }
            steps.push({ op: "file", detail: `parse_table("${f.name}", rows=${dataRows.length}, cols=${headers.length})` });
            sections.push(`**${f.name}** — ${dataRows.length} rows × ${headers.length} columns\n` +
                `• Columns: \`${headers.join("`, `")}\`` +
                (numericSummaries.length ? `\n• Numeric stats:\n  - ${numericSummaries.slice(0, 6).join("\n  - ")}` : ""));
            continue;
        }
        // 4. Plain text / Markdown / Source code
        if (f.text !== undefined) {
            const lines = f.text.split(/\r?\n/);
            const words = f.text.trim().split(/\s+/).filter(Boolean);
            const fnMatches = [...f.text.matchAll(/(?:function|def|class|export\s+(?:async\s+)?function|const)\s+([A-Za-z_][A-Za-z0-9_]*)/g)]
                .map((m) => m[1])
                .slice(0, 12);
            // Keyword search if user asked to find/search/count something
            const findMatch = /(?:find|search|grep|count|mentions?\s+of)\s+["']?([A-Za-z0-9_\-.]+)["']?/i.exec(lowerQ);
            let searchNote = "";
            if (findMatch) {
                const needle = findMatch[1].toLowerCase();
                const hitLines = lines
                    .map((l, idx) => ({ idx: idx + 1, l }))
                    .filter((r) => r.l.toLowerCase().includes(needle));
                searchNote = `\n• Matches for \`${findMatch[1]}\`: **${hitLines.length}** line(s)` +
                    (hitLines.length ? ` — e.g. L${hitLines[0].idx}: \`${hitLines[0].l.trim().slice(0, 90)}\`` : "");
            }
            steps.push({ op: "file", detail: `analyze_text("${f.name}", lines=${lines.length}, words=${words.length})` });
            sections.push(`**${f.name}** — ${lines.length} lines, ${words.length} words (${(f.size / 1024).toFixed(1)} KB)` +
                (fnMatches.length ? `\n• Symbols detected: \`${fnMatches.join("`, `")}\`` : "") +
                searchNote +
                `\n• Preview: \`${f.text.trim().slice(0, 180).replace(/\s+/g, " ")}\``);
            continue;
        }
        steps.push({ op: "file", detail: `binary_file("${f.name}", ${f.size} bytes)` });
        sections.push(`**${f.name}** (${f.mimeType || "binary"}, ${(f.size / 1024).toFixed(1)} KB) attached.`);
    }
    return {
        handled: true,
        answer: sections.join("\n\n"),
        steps,
        confidence: 0.94,
    };
}
//# sourceMappingURL=cognition.js.map