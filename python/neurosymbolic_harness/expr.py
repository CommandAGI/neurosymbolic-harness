"""Typed Symbolic Expression Engine & Slot Template Interpolator (exact mirror of ``ts/src/expr.ts``)."""
from __future__ import annotations

import json
import re
from typing import Any

_AST_CACHE: dict[str, Any] = {}


def _tokenize(src: str) -> list[tuple[str, Any]]:
    tokens: list[tuple[str, Any]] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if ch.isspace():
            i += 1
            continue
        if ch in "(),[]":
            tokens.append(("sym", ch))
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            i += 1
            buf = []
            while i < n and src[i] != quote:
                if src[i] == "\\" and i + 1 < n:
                    i += 1
                    esc = src[i]
                    buf.append("\n" if esc == "n" else "\t" if esc == "t" else esc)
                else:
                    buf.append(src[i])
                i += 1
            if i >= n or src[i] != quote:
                raise ValueError(f"Unterminated string in expression: {src}")
            i += 1
            tokens.append(("str", "".join(buf)))
            continue
        if ch.isdigit() or (ch == "-" and i + 1 < n and src[i + 1].isdigit()):
            j = i + 1
            while j < n and src[j] in "0123456789.eE+-":
                j += 1
            tokens.append(("num", float(src[i:j])))
            i = j
            continue
        if ch.isalpha() or ch == "_":
            j = i + 1
            while j < n and (src[j].isalnum() or src[j] in "_.-"):
                j += 1
            tokens.append(("id", src[i:j]))
            i = j
            continue
        raise ValueError(f"Unexpected character '{ch}' in expression: {src}")
    return tokens


def parse_expr(src: str) -> dict[str, Any]:
    if src in _AST_CACHE:
        return _AST_CACHE[src]
    tokens = _tokenize(src)
    pos = 0

    def peek() -> tuple[str, Any] | None:
        return tokens[pos] if pos < len(tokens) else None

    def nxt() -> tuple[str, Any] | None:
        nonlocal pos
        if pos >= len(tokens):
            return None
        t = tokens[pos]
        pos += 1
        return t

    def parse_one() -> dict[str, Any]:
        tok = nxt()
        if tok is None:
            raise ValueError(f"Unexpected end of expression: {src}")
        kind, val = tok
        if kind in ("num", "str"):
            return {"kind": "lit", "value": val}
        if kind == "sym" and val == "[":
            items = []
            if peek() == ("sym", "]"):
                nxt()
                return {"kind": "list", "items": items}
            while True:
                items.append(parse_one())
                sep = nxt()
                if sep == ("sym", "]"):
                    break
                if sep != ("sym", ","):
                    raise ValueError(f"Expected ',' or ']' in list: {src}")
            return {"kind": "list", "items": items}
        if kind == "id":
            if val == "true":
                return {"kind": "lit", "value": True}
            if val == "false":
                return {"kind": "lit", "value": False}
            if val == "null":
                return {"kind": "lit", "value": None}
            if peek() == ("sym", "("):
                nxt()
                args = []
                if peek() == ("sym", ")"):
                    nxt()
                    return {"kind": "call", "op": val, "args": args}
                while True:
                    args.append(parse_one())
                    sep = nxt()
                    if sep == ("sym", ")"):
                        break
                    if sep != ("sym", ","):
                        raise ValueError(f"Expected ',' or ')' in call {val}: {src}")
                return {"kind": "call", "op": val, "args": args}
            return {"kind": "ref", "path": val.split(".")}
        raise ValueError(f"Unexpected token {tok} in expression: {src}")

    ast = parse_one()
    if pos < len(tokens):
        raise ValueError(f"Trailing tokens in expression: {src}")
    if len(_AST_CACHE) < 2048:
        _AST_CACHE[src] = ast
    return ast


def resolve_path(path: list[str], env: dict[str, Any]) -> Any:
    cur: Any = env
    for seg in path:
        if cur is None:
            return None
        if isinstance(cur, dict):
            cur = cur.get(seg)
        elif hasattr(cur, seg):
            cur = getattr(cur, seg)
        else:
            return None
    return cur


def _eq(a: Any, b: Any) -> bool:
    if isinstance(a, str) and isinstance(b, str):
        return a.lower() == b.lower()
    return a == b


_OPS: dict[str, Any] = {
    "eq": _eq,
    "strict_eq": lambda a, b: a == b,
    "neq": lambda a, b: not _eq(a, b),
    "lt": lambda a, b: float(a) < float(b),
    "le": lambda a, b: float(a) <= float(b),
    "gt": lambda a, b: float(a) > float(b),
    "ge": lambda a, b: float(a) >= float(b),
    "and": lambda *xs: all(bool(x) for x in xs),
    "or": lambda *xs: any(bool(x) for x in xs),
    "not": lambda a: not bool(a),
    "if": lambda c, a, b: a if c else b,
    "add": lambda a, b: float(a) + float(b),
    "sub": lambda a, b: float(a) - float(b),
    "mul": lambda a, b: float(a) * float(b),
    "div": lambda a, b: 0.0 if float(b) == 0 else float(a) / float(b),
    "min": lambda *xs: min(float(x) for x in xs),
    "max": lambda *xs: max(float(x) for x in xs),
    "abs": lambda a: abs(float(a)),
    "round": lambda a, p=0: round(float(a), int(p)),
    "lower": lambda a: str(a or "").lower(),
    "upper": lambda a: str(a or "").upper(),
    "trim": lambda a: str(a or "").strip(),
    "contains": lambda a, b: (b in a) if isinstance(a, list) else (str(b or "").lower() in str(a or "").lower()),
    "in": lambda a, lst: isinstance(lst, list) and any(_eq(a, x) for x in lst),
    "starts": lambda a, b: str(a or "").lower().startswith(str(b or "").lower()),
    "ends": lambda a, b: str(a or "").lower().endswith(str(b or "").lower()),
    "concat": lambda *xs: "".join(str(x or "") for x in xs),
    "len": lambda a: len(a) if isinstance(a, (list, str, dict)) else 0,
    "exists": lambda a: a is not None and a != "",
    "coalesce": lambda *xs: next((x for x in xs if x is not None and x != ""), None),
}


def evaluate_expr(ast_or_src: dict[str, Any] | str, env: dict[str, Any]) -> Any:
    ast = parse_expr(ast_or_src) if isinstance(ast_or_src, str) else ast_or_src
    k = ast["kind"]
    if k == "lit":
        return ast["value"]
    if k == "ref":
        return resolve_path(ast["path"], env)
    if k == "list":
        return [evaluate_expr(item, env) for item in ast["items"]]
    if k == "call":
        fn = _OPS.get(ast["op"])
        if fn is None:
            raise ValueError(f"Unknown symbolic expression operator: {ast['op']}")
        return fn(*[evaluate_expr(a, env) for a in ast["args"]])
    raise ValueError(f"Invalid AST node: {ast}")


_EXACT_RE = re.compile(r"^\{([A-Za-z_][A-Za-z0-9_.-]*)\}$")
_INTERP_RE = re.compile(r"\{([A-Za-z_][A-Za-z0-9_.-]*)\}")


def fill_template(value: Any, env: dict[str, Any]) -> Any:
    if isinstance(value, str):
        m = _EXACT_RE.match(value)
        if m:
            return resolve_path(m.group(1).split("."), env)
        return _INTERP_RE.sub(
            lambda mo: ""
            if (v := resolve_path(mo.group(1).split("."), env)) is None
            else (v if isinstance(v, str) else json.dumps(v)),
            value,
        )
    if isinstance(value, list):
        return [fill_template(item, env) for item in value]
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for k, v in value.items():
            filled = fill_template(v, env)
            if filled is not None:
                out[k] = filled
        return out
    return value
