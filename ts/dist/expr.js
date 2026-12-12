/**
 * Typed Symbolic Expression Engine & Slot Template Interpolator.
 *
 * Used for motif guards (e.g., `and(eq(target.attrs.enabled, true), gt(patch.attrs.salience, 0.3))`)
 * and structured output slot filling (`{target.spatial.x}`, `{verb.label}`, `{arg.attrs.text}`).
 * Pure, total, zero-eval, safe inside Cloudflare Workers and untrusted sandboxes.
 */
function tokenize(src) {
    const tokens = [];
    let i = 0;
    while (i < src.length) {
        const ch = src[i];
        if (/\s/.test(ch)) {
            i++;
            continue;
        }
        if ("(),[]".includes(ch)) {
            tokens.push({ t: "sym", v: ch });
            i++;
            continue;
        }
        if (ch === '"' || ch === "'") {
            const quote = ch;
            i++;
            let buf = "";
            while (i < src.length && src[i] !== quote) {
                if (src[i] === "\\" && i + 1 < src.length) {
                    i++;
                    const esc = src[i];
                    buf += esc === "n" ? "\n" : esc === "t" ? "\t" : esc;
                }
                else {
                    buf += src[i];
                }
                i++;
            }
            if (src[i] !== quote)
                throw new Error(`Unterminated string in expression: ${src}`);
            i++;
            tokens.push({ t: "str", v: buf });
            continue;
        }
        if (/[0-9]/.test(ch) || (ch === "-" && /[0-9]/.test(src[i + 1] ?? ""))) {
            let j = i + 1;
            while (j < src.length && /[0-9.eE+-]/.test(src[j]))
                j++;
            const n = Number(src.slice(i, j));
            if (!Number.isFinite(n))
                throw new Error(`Invalid number in expression: ${src.slice(i, j)}`);
            tokens.push({ t: "num", v: n });
            i = j;
            continue;
        }
        if (/[A-Za-z_]/.test(ch)) {
            let j = i + 1;
            while (j < src.length && /[A-Za-z0-9_.-]/.test(src[j]))
                j++;
            tokens.push({ t: "id", v: src.slice(i, j) });
            i = j;
            continue;
        }
        throw new Error(`Unexpected character "${ch}" in expression: ${src}`);
    }
    return tokens;
}
const AST_CACHE = new Map();
export function parseExpr(src) {
    const cached = AST_CACHE.get(src);
    if (cached)
        return cached;
    const tokens = tokenize(src);
    let pos = 0;
    const peek = () => tokens[pos];
    const next = () => tokens[pos++];
    function parseOne() {
        const tok = next();
        if (!tok)
            throw new Error(`Unexpected end of expression: ${src}`);
        if (tok.t === "num" || tok.t === "str")
            return { kind: "lit", value: tok.v };
        if (tok.t === "sym" && tok.v === "[") {
            const items = [];
            if (peek()?.t === "sym" && peek()?.v === "]") {
                next();
                return { kind: "list", items };
            }
            while (true) {
                items.push(parseOne());
                const sep = next();
                if (sep?.t === "sym" && sep.v === "]")
                    break;
                if (!(sep?.t === "sym" && sep.v === ","))
                    throw new Error(`Expected "," or "]" in list: ${src}`);
            }
            return { kind: "list", items };
        }
        if (tok.t === "id") {
            if (tok.v === "true")
                return { kind: "lit", value: true };
            if (tok.v === "false")
                return { kind: "lit", value: false };
            if (tok.v === "null")
                return { kind: "lit", value: null };
            if (peek()?.t === "sym" && peek()?.v === "(") {
                next();
                const args = [];
                if (peek()?.t === "sym" && peek()?.v === ")") {
                    next();
                    return { kind: "call", op: tok.v, args };
                }
                while (true) {
                    args.push(parseOne());
                    const sep = next();
                    if (sep?.t === "sym" && sep.v === ")")
                        break;
                    if (!(sep?.t === "sym" && sep.v === ","))
                        throw new Error(`Expected "," or ")" in call ${tok.v}: ${src}`);
                }
                return { kind: "call", op: tok.v, args };
            }
            return { kind: "ref", path: tok.v.split(".") };
        }
        throw new Error(`Unexpected token in expression: ${src}`);
    }
    const ast = parseOne();
    if (pos < tokens.length)
        throw new Error(`Trailing tokens in expression: ${src}`);
    if (AST_CACHE.size < 2048)
        AST_CACHE.set(src, ast);
    return ast;
}
export function resolvePath(path, env) {
    let cur = env;
    for (const seg of path) {
        if (cur == null || typeof cur !== "object")
            return undefined;
        cur = cur[seg];
    }
    return cur;
}
const OPS = {
    eq: (a, b) => a === b || (typeof a === "string" && typeof b === "string" && a.toLowerCase() === b.toLowerCase()),
    strict_eq: (a, b) => a === b,
    neq: (a, b) => !OPS.eq(a, b),
    lt: (a, b) => Number(a) < Number(b),
    le: (a, b) => Number(a) <= Number(b),
    gt: (a, b) => Number(a) > Number(b),
    ge: (a, b) => Number(a) >= Number(b),
    and: (...xs) => xs.every(Boolean),
    or: (...xs) => xs.some(Boolean),
    not: (a) => !a,
    if: (c, a, b) => (c ? a : b),
    add: (a, b) => Number(a) + Number(b),
    sub: (a, b) => Number(a) - Number(b),
    mul: (a, b) => Number(a) * Number(b),
    div: (a, b) => (Number(b) === 0 ? 0 : Number(a) / Number(b)),
    min: (...xs) => Math.min(...xs.map(Number)),
    max: (...xs) => Math.max(...xs.map(Number)),
    abs: (a) => Math.abs(Number(a)),
    round: (a, p = 0) => {
        const k = 10 ** Number(p);
        return Math.round(Number(a) * k) / k;
    },
    lower: (a) => String(a ?? "").toLowerCase(),
    upper: (a) => String(a ?? "").toUpperCase(),
    trim: (a) => String(a ?? "").trim(),
    contains: (a, b) => Array.isArray(a)
        ? a.includes(b)
        : String(a ?? "").toLowerCase().includes(String(b ?? "").toLowerCase()),
    in: (a, list) => Array.isArray(list) &&
        list.some((x) => (typeof x === "string" && typeof a === "string" ? x.toLowerCase() === a.toLowerCase() : x === a)),
    starts: (a, b) => String(a ?? "").toLowerCase().startsWith(String(b ?? "").toLowerCase()),
    ends: (a, b) => String(a ?? "").toLowerCase().endsWith(String(b ?? "").toLowerCase()),
    concat: (...xs) => xs.map((x) => String(x ?? "")).join(""),
    len: (a) => (Array.isArray(a) || typeof a === "string" ? a.length : 0),
    exists: (a) => a !== undefined && a !== null && a !== "",
    coalesce: (...xs) => xs.find((x) => x !== undefined && x !== null && x !== ""),
};
export function evaluateExpr(astOrSrc, env) {
    const ast = typeof astOrSrc === "string" ? parseExpr(astOrSrc) : astOrSrc;
    switch (ast.kind) {
        case "lit":
            return ast.value;
        case "ref":
            return resolvePath(ast.path, env);
        case "list":
            return ast.items.map((x) => evaluateExpr(x, env));
        case "call": {
            const fn = OPS[ast.op];
            if (!fn)
                throw new Error(`Unknown symbolic expression operator: ${ast.op}`);
            const vals = ast.args.map((a) => evaluateExpr(a, env));
            return fn(...vals);
        }
    }
}
/**
 * Recursively interpolate `{slot.path}` placeholders inside any output template object/string/array.
 * A string consisting solely of `{path}` preserves the native typed value (number, boolean, object, array).
 */
export function fillTemplate(value, env) {
    if (typeof value === "string") {
        const exact = /^\{([A-Za-z_][A-Za-z0-9_.-]*)\}$/.exec(value);
        if (exact) {
            return resolvePath(exact[1].split("."), env);
        }
        return value.replace(/\{([A-Za-z_][A-Za-z0-9_.-]*)\}/g, (_m, ref) => {
            const v = resolvePath(String(ref).split("."), env);
            return v == null ? "" : typeof v === "string" ? v : JSON.stringify(v);
        });
    }
    if (Array.isArray(value))
        return value.map((item) => fillTemplate(item, env));
    if (value && typeof value === "object") {
        const out = {};
        for (const [k, v] of Object.entries(value)) {
            const filled = fillTemplate(v, env);
            if (filled !== undefined)
                out[k] = filled;
        }
        return out;
    }
    return value;
}
//# sourceMappingURL=expr.js.map