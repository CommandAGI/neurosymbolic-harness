"""Omni-Modal Input Encoders — lift ANY structure into an ``OmniGraph``.

Supports:
  - Solid wall of image tensors (H, W, C) or patch grids (Gh, Gw, D) — accepts flat lists, nested lists, NumPy arrays, or Torch tensors
  - Foveated saccade graph of image embeddings
  - 1D string graph of token embeddings (with dilated skip-edges)
  - Tree graph of token embeddings from a formally parsed sentence (+ built-in parser)
  - GUI / UX accessibility graphs
  - CommandAGI world tools / devices / entities
  - Multi-modal bundle composition (`encode_omni_input`)
"""
from __future__ import annotations

import math
import re
from typing import Any, Sequence

from .graph import OmniGraph, compose_graphs, hash_text_embedding, l2_normalize, to_vec

_DETERMINERS = {"the", "a", "an", "this", "that", "my", "our", "any"}
_PREPOSITIONS = {"into", "in", "on", "to", "from", "with", "at", "for", "of", "by", "under", "over"}
_KNOWN_VERBS = {
    "click", "press", "tap", "open", "launch", "select", "choose", "submit", "save", "close",
    "type", "enter", "write", "fill", "input", "scroll", "drag", "focus", "look", "foveate",
    "find", "locate", "inspect", "run", "call", "invoke", "execute", "deploy", "move", "grasp", "set",
}


def _flatten_tensor(data: Any) -> tuple[list[float], tuple[int, ...]]:
    """Accept flat sequence, nested 3D list, NumPy ndarray, or PyTorch tensor."""
    if hasattr(data, "detach"):
        data = data.detach().cpu().numpy()
    if hasattr(data, "shape") and hasattr(data, "reshape"):
        shape = tuple(int(s) for s in data.shape)
        return [float(x) for x in data.reshape(-1).tolist()], shape
    if isinstance(data, (list, tuple)) and data and isinstance(data[0], (list, tuple)):
        h = len(data)
        w = len(data[0])
        if data[0] and isinstance(data[0][0], (list, tuple)):
            c = len(data[0][0])
            flat = [float(v) for row in data for cell in row for v in cell]
            return flat, (h, w, c)
        flat = [float(v) for row in data for v in row]
        return flat, (h, w, 1)
    return [float(x) for x in data], ()


def from_image_tensor(
    data: Any,
    *,
    height: int | None = None,
    width: int | None = None,
    channels: int | None = None,
    patch_size: int = 1,
    connect_diagonals: bool = False,
    pyramid_levels: int = 1,
    dim: int = 32,
    graph_id: str = "image",
) -> OmniGraph:
    """Lift a solid wall of image tensors (H, W, C) or (Gh, Gw, D) into a sparse lattice + quadtree OmniGraph."""
    flat, inferred = _flatten_tensor(data)
    if inferred:
        if len(inferred) == 2:
            height = height or inferred[0]
            width = width or inferred[1]
            channels = channels or 1
        elif len(inferred) >= 3:
            height = height or inferred[0]
            width = width or inferred[1]
            channels = channels or inferred[2]
    if not height or not width or not channels:
        raise ValueError("from_image_tensor requires height, width, and channels (or a 2D/3D array/tensor)")

    ps = max(1, int(patch_size))
    gh = max(1, math.ceil(height / ps))
    gw = max(1, math.ceil(width / ps))
    g = OmniGraph(
        graph_id=graph_id,
        meta={"modality": "image", "width": width, "height": height, "channels": channels, "gridWidth": gw, "gridHeight": gh, "patchSize": ps},
    )

    probe_max = max((abs(flat[i]) for i in range(min(len(flat), 256))), default=0.0)
    scale_div = 255.0 if probe_max > 1.5 else 1.0

    patch_luma: list[list[float]] = [[0.0] * gw for _ in range(gh)]
    for py in range(gh):
        for px in range(gw):
            y0, x0 = py * ps, px * ps
            y1, x1 = min(height, y0 + ps), min(width, x0 + ps)
            area = max(1, (y1 - y0) * (x1 - x0))
            mean_ch = [0.0] * channels
            sq_ch = [0.0] * channels
            for y in range(y0, y1):
                for x in range(x0, x1):
                    base = (y * width + x) * channels
                    for c in range(channels):
                        v = (flat[base + c] if base + c < len(flat) else 0.0) / scale_div
                        mean_ch[c] += v
                        sq_ch[c] += v * v
            energy = 0.0
            variance = 0.0
            for c in range(channels):
                mean_ch[c] /= area
                variance += max(0.0, sq_ch[c] / area - mean_ch[c] * mean_ch[c])
                energy += mean_ch[c] * mean_ch[c]
            luma = (0.299 * mean_ch[0] + 0.587 * mean_ch[1] + 0.114 * mean_ch[2]) if channels >= 3 else mean_ch[0]
            patch_luma[py][px] = luma
            nx = px / (gw - 1) if gw > 1 else 0.5
            ny = py / (gh - 1) if gh > 1 else 0.5

            vec = [0.0] * dim
            if channels == dim:
                vec = list(mean_ch)
            else:
                for i in range(min(channels, dim)):
                    vec[i] = mean_ch[i]
                if channels < dim:
                    bp = min(channels, max(0, dim - 6))
                    vals = [
                        math.sqrt(variance / max(1, channels)),
                        luma,
                        math.sin(nx * math.pi),
                        math.cos(nx * math.pi),
                        math.sin(ny * math.pi),
                        math.cos(ny * math.pi),
                    ]
                    for k, val in enumerate(vals):
                        if bp + k < dim:
                            vec[bp + k] = val
            g.add_node(
                f"p_{px}_{py}",
                "image_patch",
                modality="image",
                label=f"patch({px},{py})",
                vec=l2_normalize(vec),
                spatial={"x": (x0 + x1) / 2.0, "y": (y0 + y1) / 2.0, "w": float(x1 - x0), "h": float(y1 - y0), "scale": float(ps)},
                attrs={
                    "gx": px,
                    "gy": py,
                    "luma": luma,
                    "variance": variance / max(1, channels),
                    "energy": math.sqrt(energy / max(1, channels)),
                    "salience": 0.0,
                },
            )

    dirs = [(1, 0, "spatial_right"), (0, 1, "spatial_down")]
    if connect_diagonals:
        dirs.extend([(1, 1, "spatial_diag"), (-1, 1, "spatial_diag")])

    for py in range(gh):
        for px in range(gw):
            cur = g.get_node(f"p_{px}_{py}")
            assert cur is not None
            diff_sum = 0.0
            nb = 0
            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nx, ny = px + dx, py + dy
                if 0 <= nx < gw and 0 <= ny < gh:
                    diff_sum += abs(patch_luma[py][px] - patch_luma[ny][nx])
                    nb += 1
            contrast = diff_sum / nb if nb else 0.0
            cur.attrs["salience"] = min(1.0, contrast * 2.5 + float(cur.attrs["variance"]) * 2.0 + float(cur.attrs["energy"]) * 0.25)
            for dx, dy, etype in dirs:
                nx, ny = px + dx, py + dy
                if 0 <= nx < gw and 0 <= ny < gh:
                    rev = "spatial_left" if etype == "spatial_right" else "spatial_up" if etype == "spatial_down" else etype
                    g.add_edge(f"p_{px}_{py}", f"p_{nx}_{ny}", etype, weight=1.0, vec=[dx / gw, dy / gh])
                    g.add_edge(f"p_{nx}_{ny}", f"p_{px}_{py}", rev, weight=1.0, vec=[-dx / gw, -dy / gh])

    prev_w, prev_h, prev_pfx = gw, gh, "p"
    for lvl in range(1, max(0, int(pyramid_levels)) + 1):
        if prev_w <= 1 and prev_h <= 1:
            break
        cur_w, cur_h, pfx = max(1, math.ceil(prev_w / 2)), max(1, math.ceil(prev_h / 2)), f"q{lvl}"
        for cy in range(cur_h):
            for cx in range(cur_w):
                kids = []
                pooled = [0.0] * dim
                sx, sy, max_sal = 0.0, 0.0, 0.0
                for dy in range(2):
                    for dx in range(2):
                        ox, oy = cx * 2 + dx, cy * 2 + dy
                        if ox < prev_w and oy < prev_h:
                            cid = f"{prev_pfx}_{ox}_{oy}"
                            cn = g.get_node(cid)
                            if cn:
                                kids.append(cid)
                                if cn.vec:
                                    for i in range(min(dim, len(cn.vec))):
                                        pooled[i] += cn.vec[i]
                                sx += (cn.spatial or {}).get("x", 0.0)
                                sy += (cn.spatial or {}).get("y", 0.0)
                                max_sal = max(max_sal, float(cn.attrs.get("salience", 0.0)))
                nid = f"{pfx}_{cx}_{cy}"
                nk = max(1, len(kids))
                g.add_node(
                    nid,
                    "image_region",
                    modality="image",
                    label=f"region_L{lvl}({cx},{cy})",
                    vec=l2_normalize(pooled),
                    spatial={"x": sx / nk, "y": sy / nk, "scale": float(ps * (2**lvl))},
                    attrs={"level": lvl, "gx": cx, "gy": cy, "salience": max_sal, "childCount": len(kids)},
                )
                for cid in kids:
                    g.add_edge(nid, cid, "contains", weight=1.0)
                    g.add_edge(cid, nid, "part_of", weight=1.0)
        prev_w, prev_h, prev_pfx = cur_w, cur_h, pfx

    return g


def from_saccade_graph(
    fixations: Sequence[dict[str, Any]],
    *,
    spatial_radius: float | None = None,
    edges: Sequence[dict[str, Any]] | None = None,
    viewport: dict[str, float] | None = None,
    graph_id: str = "saccade",
) -> OmniGraph:
    """Lift a foveated saccade graph of image embeddings into an OmniGraph."""
    is_px = any(abs(float(f["x"])) > 2 or abs(float(f["y"])) > 2 for f in fixations)
    norm_w = max(float((viewport or {}).get("width", 1000)), 1000.0) if is_px else 1.0
    norm_h = max(float((viewport or {}).get("height", 1000)), 1000.0) if is_px else 1.0
    radius = spatial_radius if spatial_radius is not None else (180.0 if is_px else 0.25)

    g = OmniGraph(graph_id=graph_id, meta={"modality": "saccade", "fixationCount": len(fixations), "viewport": viewport})
    ids: list[str] = []
    for i, f in enumerate(fixations):
        nid = str(f.get("id") or f"fix_{i}")
        ids.append(nid)
        vec = l2_normalize(to_vec(f.get("embedding")) or [0.0] * 32)
        g.add_node(
            nid,
            "saccade_fixation",
            modality="saccade",
            label=str(f.get("label") or f"fixation_{i}"),
            vec=vec,
            spatial={"x": float(f["x"]), "y": float(f["y"]), "scale": float(f.get("scale", 1.0))},
            t=float(f.get("t", i)),
            attrs={
                "index": i,
                "salience": float(f.get("salience", 0.5)),
                "visited": bool(f.get("visited", True)),
                **(f.get("attrs") or {}),
            },
        )

    for i in range(len(fixations) - 1):
        a, b = fixations[i], fixations[i + 1]
        dx = (float(b["x"]) - float(a["x"])) / norm_w
        dy = (float(b["y"]) - float(a["y"])) / norm_h
        ds = float(b.get("scale", 1.0)) - float(a.get("scale", 1.0))
        dt = float(b.get("t", i + 1)) - float(a.get("t", i))
        g.add_edge(ids[i], ids[i + 1], "saccade_next", weight=1.0, vec=[dx, dy, ds, dt], attrs={"dx": dx, "dy": dy, "dscale": ds, "dt": dt})

    max_k = 4
    for i in range(len(fixations)):
        a = fixations[i]
        nearby: list[tuple[float, int]] = []
        for j in range(len(fixations)):
            if i == j:
                continue
            b = fixations[j]
            dist = math.hypot(float(b["x"]) - float(a["x"]), float(b["y"]) - float(a["y"]))
            if dist <= radius:
                nearby.append((dist, j))
        nearby.sort(key=lambda pair: pair[0])
        for dist, j in nearby[:max_k]:
            b = fixations[j]
            dx = (float(b["x"]) - float(a["x"])) / norm_w
            dy = (float(b["y"]) - float(a["y"])) / norm_h
            w = max(0.1, 1.0 - dist / max(1e-6, radius))
            etype = "return_fixation" if (abs(j - i) > 1 and dist <= radius * 0.4) else "saccade_near"
            g.add_edge(ids[i], ids[j], etype, weight=w, vec=[dx, dy, 0.0, float(j - i)])

    for e in edges or ():
        if g.has_node(e["src"]) and g.has_node(e["dst"]):
            g.add_edge(e["src"], e["dst"], e.get("type", "saccade_link"), weight=float(e.get("weight", 1.0)))

    return g


def from_token_string(
    tokens: str | Sequence[str | dict[str, Any]],
    *,
    dim: int = 32,
    skip_strides: Sequence[int] = (2, 4),
    graph_id: str = "tokens",
) -> OmniGraph:
    """Lift a 1D string of tokens + embeddings into a sparse sequential + dilated-skip OmniGraph."""
    if isinstance(tokens, str):
        raw = [{"text": t} for t in tokens.strip().split() if t]
    else:
        raw = [{"text": t} if isinstance(t, str) else dict(t) for t in tokens]

    g = OmniGraph(graph_id=graph_id, meta={"modality": "tokens", "length": len(raw), "text": " ".join(t["text"] for t in raw)})
    ids: list[str] = []
    for i, tok in enumerate(raw):
        nid = str(tok.get("id") or f"tok_{i}")
        ids.append(nid)
        vec = l2_normalize(to_vec(tok["embedding"])) if tok.get("embedding") is not None else hash_text_embedding(tok["text"], dim)
        attrs = {"index": i, "text": tok["text"], "lower": tok["text"].lower(), **(tok.get("attrs") or {})}
        if tok.get("pos"):
            attrs["pos"] = tok["pos"]
        g.add_node(nid, "token", modality="tokens", label=tok["text"], vec=vec, t=float(i), attrs=attrs)

    for i in range(len(ids) - 1):
        g.add_edge(ids[i], ids[i + 1], "next", weight=1.0)
        g.add_edge(ids[i + 1], ids[i], "prev", weight=0.8)
    for stride in skip_strides:
        for i in range(len(ids) - stride):
            g.add_edge(ids[i], ids[i + stride], f"skip_{stride}", weight=1.0 / stride)
    return g


def parse_sentence_to_tree(sentence: str, token_embeddings: dict[str, Any] | None = None) -> dict[str, Any]:
    """Formal constituency + semantic-role sentence parser mirroring ``ts/src/encoders.ts``."""
    raw_parts: list[tuple[str, bool]] = []
    for m in re.finditer(r'"([^"]*)"|\'([^\']*)\'|([^\s,;]+)', sentence):
        if m.group(1) is not None:
            raw_parts.append((m.group(1), True))
        elif m.group(2) is not None:
            raw_parts.append((m.group(2), True))
        elif m.group(3) is not None:
            w = re.sub(r"[.!?]+$", "", m.group(3))
            if w:
                raw_parts.append((w, False))
    if not raw_parts:
        return {"id": "parse_root", "type": "S", "label": "", "children": []}

    seq = 0

    def next_id(pfx: str) -> str:
        nonlocal seq
        seq += 1
        return f"{pfx}_{seq}"

    def emb_of(word: str) -> Any:
        if not token_embeddings:
            return None
        return token_embeddings.get(word, token_embeddings.get(word.lower()))

    def build_np(parts: list[tuple[str, bool]], role: str) -> dict[str, Any]:
        phrase = " ".join(p[0] for p in parts)
        kids = []
        content = []
        for i, (text, quoted) in enumerate(parts):
            lw = text.lower()
            if quoted:
                kids.append({"id": next_id("lit"), "type": "LIT", "label": text, "role": "literal", "embedding": emb_of(text), "attrs": {"text": text, "quoted": True}})
                content.append(text)
            elif lw in _DETERMINERS and i == 0 and len(parts) > 1:
                kids.append({"id": next_id("det"), "type": "DET", "label": text, "role": "det", "embedding": emb_of(text), "attrs": {"text": text}})
            elif i == len(parts) - 1:
                kids.append({"id": next_id("n"), "type": "N", "label": text, "role": "head", "embedding": emb_of(text), "attrs": {"text": text}})
                content.append(text)
            else:
                kids.append({"id": next_id("mod"), "type": "MOD", "label": text, "role": "mod", "embedding": emb_of(text), "attrs": {"text": text}})
                content.append(text)
        clean_phrase = " ".join(content) or phrase
        return {"id": next_id("np"), "type": "NP", "label": clean_phrase, "role": role, "attrs": {"phrase": clean_phrase, "rawPhrase": phrase}, "children": kids}

    verb_idx = 1 if (len(raw_parts) > 1 and raw_parts[0][0].lower() not in _KNOWN_VERBS and raw_parts[1][0].lower() in _KNOWN_VERBS) else 0
    root_kids = []
    if verb_idx > 0:
        root_kids.append(build_np(raw_parts[:verb_idx], "subj"))

    verb_text, _ = raw_parts[verb_idx]
    vp_kids: list[dict[str, Any]] = [
        {"id": next_id("v"), "type": "V", "label": verb_text.lower(), "role": "verb", "embedding": emb_of(verb_text), "attrs": {"text": verb_text, "lemma": verb_text.lower()}}
    ]

    segments: list[tuple[str | None, list[tuple[str, bool]]]] = []
    cur_prep: str | None = None
    cur_toks: list[tuple[str, bool]] = []
    for text, quoted in raw_parts[verb_idx + 1 :]:
        lw = text.lower()
        if not quoted and lw in _PREPOSITIONS and cur_toks:
            segments.append((cur_prep, cur_toks))
            cur_prep = lw
            cur_toks = []
        elif not quoted and lw in _PREPOSITIONS and cur_prep is None and not cur_toks:
            cur_prep = lw
        else:
            cur_toks.append((text, quoted))
    if cur_toks or cur_prep is not None:
        segments.append((cur_prep, cur_toks))

    for prep, toks in segments:
        if prep is None:
            if len(toks) == 1 and toks[0][1]:
                t = toks[0][0]
                vp_kids.append({"id": next_id("lit"), "type": "LIT", "label": t, "role": "value", "embedding": emb_of(t), "attrs": {"text": t, "quoted": True}})
            elif toks:
                vp_kids.append(build_np(toks, "obj"))
        else:
            pp_kids: list[dict[str, Any]] = [{"id": next_id("p"), "type": "P", "label": prep, "role": "prep", "embedding": emb_of(prep), "attrs": {"text": prep}}]
            if toks:
                t_role = "target" if prep in ("into", "on", "at", "to") else "prep_obj"
                pp_kids.append(build_np(toks, t_role))
            vp_kids.append({"id": next_id("pp"), "type": "PP", "label": f"{prep} {' '.join(x[0] for x in toks)}".strip(), "role": "pp", "attrs": {"prep": prep}, "children": pp_kids})

    root_kids.append({"id": next_id("vp"), "type": "VP", "label": sentence.strip(), "role": "predicate", "children": vp_kids})
    return {"id": "parse_root", "type": "S", "label": sentence.strip(), "role": "root", "attrs": {"sentence": sentence.strip()}, "children": root_kids}


def from_parse_tree(
    tree_or_sentence: dict[str, Any] | str,
    *,
    dim: int = 32,
    token_embeddings: dict[str, Any] | None = None,
    graph_id: str = "parse_tree",
) -> OmniGraph:
    root = parse_sentence_to_tree(tree_or_sentence, token_embeddings) if isinstance(tree_or_sentence, str) else tree_or_sentence
    g = OmniGraph(graph_id=graph_id, meta={"modality": "parse_tree", "rootLabel": root.get("label", "")})
    seq = 0

    def visit(node: dict[str, Any], depth: int) -> tuple[str, list[float]]:
        nonlocal seq
        seq += 1
        nid = str(node.get("id") or f"pt_{seq}")
        child_res: list[tuple[str, list[float], str | None]] = []
        for c in node.get("children") or ():
            cid, cvec = visit(c, depth + 1)
            child_res.append((cid, cvec, c.get("role")))
        if node.get("embedding") is not None:
            vec = l2_normalize(to_vec(node["embedding"]) or [0.0] * dim)
        elif child_res:
            own = hash_text_embedding(str(node.get("label", "")), dim)
            vec = [own[i] * 0.5 for i in range(dim)]
            for _, cvec, _ in child_res:
                for i in range(min(dim, len(cvec))):
                    vec[i] += cvec[i] / len(child_res)
            vec = l2_normalize(vec)
        else:
            vec = hash_text_embedding(str(node.get("label", "")), dim)

        g.add_node(
            nid,
            f"parse_{str(node['type']).lower()}",
            modality="parse_tree",
            label=str(node.get("label", "")),
            vec=vec,
            attrs={"category": node["type"], "role": node.get("role"), "depth": depth, **(node.get("attrs") or {})},
        )
        for idx, (cid, _, role) in enumerate(child_res):
            g.add_edge(nid, cid, f"syn_{role}" if role else "syn_child", weight=1.0)
            g.add_edge(cid, nid, "syn_parent", weight=0.7)
            if idx + 1 < len(child_res):
                g.add_edge(cid, child_res[idx + 1][0], "syn_sibling", weight=0.6)
        return nid, vec

    visit(root, 0)
    return g


def from_ux_graph(ux: dict[str, Any], *, dim: int = 32, graph_id: str = "ux") -> OmniGraph:
    raw = ux.get("nodes") or ux.get("elements") or ux.get("items") or []
    g = OmniGraph(graph_id=graph_id, meta={"modality": "ux", "app": ux.get("app"), "window": ux.get("window"), "count": len(raw)})
    ids: list[str] = []
    for i, n in enumerate(raw):
        nid = str(n.get("id") or n.get("interaction") or f"ux_{i}")
        ids.append(nid)
        label = str(n.get("label") or n.get("name") or n.get("text") or n.get("interaction") or "").strip()
        role = str(n.get("role") or "element").lower()
        b = n.get("bounds")
        if b is None and n.get("box"):
            bx = n["box"]
            b = {"x": bx[0], "y": bx[1], "w": bx[2], "h": bx[3]}
        spatial = None
        if b:
            w = float(b.get("width", b.get("w", 0)))
            h = float(b.get("height", b.get("h", 0)))
            spatial = {"x": float(b["x"]) + w / 2.0, "y": float(b["y"]) + h / 2.0, "w": w, "h": h}
        vec = l2_normalize(to_vec(n["embedding"])) if n.get("embedding") is not None else hash_text_embedding(f"{label} {role}", dim)
        ntype = "ux_input" if role in {"input", "textbox", "textarea", "searchbox", "field", "edit", "combobox"} else "ux_control" if role in {"button", "link", "menuitem", "tab", "checkbox", "submit"} else "ux_node"
        val = str(n.get("value") or "")
        g.add_node(
            nid,
            ntype,
            modality="ux",
            label=label,
            vec=vec,
            spatial=spatial,
            attrs={
                "role": role,
                "interaction": n.get("interaction") or nid,
                "value": val,
                "enabled": n.get("enabled", True) is not False,
                "focused": bool(n.get("focused", False)),
                "hasValue": len(val) > 0,
                **(n.get("attrs") or {}),
            },
        )
    for i, n in enumerate(raw):
        p = n.get("parent")
        if p and g.has_node(p):
            g.add_edge(p, ids[i], "ux_contains", weight=1.0)
    nodes = g.nodes()
    max_ux_k = 4
    for i in range(len(nodes)):
        a = nodes[i]
        if not a.spatial:
            continue
        nearby_ux: list[tuple[float, GraphNode]] = []
        for j in range(len(nodes)):
            if i == j:
                continue
            b = nodes[j]
            if not b.spatial:
                continue
            dist = math.hypot(b.spatial["x"] - a.spatial["x"], b.spatial["y"] - a.spatial["y"])
            if dist <= 260:
                nearby_ux.append((dist, b))
        nearby_ux.sort(key=lambda pair: pair[0])
        for dist, b in nearby_ux[:max_ux_k]:
            w = max(0.1, 1.0 - dist / 260.0)
            g.add_edge(a.id, b.id, "ux_near", weight=w)
    return g


def from_world_state(world: dict[str, Any], *, dim: int = 32, graph_id: str = "world") -> OmniGraph:
    g = OmniGraph(graph_id=graph_id, meta={"modality": "world"})
    for key, default_type in (("tools", "tool"), ("devices", "device"), ("entities", "entity")):
        for item in world.get(key) or ():
            vec = (
                l2_normalize(to_vec(item["embedding"]))
                if item.get("embedding") is not None
                else hash_text_embedding(f"{item['name']} {item.get('description', '')}", dim)
            )
            g.add_node(
                str(item["id"]),
                str(item.get("type") or default_type),
                modality="world",
                label=str(item["name"]),
                vec=vec,
                attrs={"name": item["name"], "description": item.get("description", ""), "params": item.get("params", []), **(item.get("attrs") or {})},
            )
    for rel in world.get("relations") or ():
        if g.has_node(rel["src"]) and g.has_node(rel["dst"]):
            g.add_edge(rel["src"], rel["dst"], rel["type"], weight=float(rel.get("weight", 1.0)))
    return g


def from_conversation(turns: Sequence[dict[str, Any]], *, dim: int = 32, graph_id: str = "dialogue") -> OmniGraph:
    """Lift a multi-turn conversation into a typed dialogue OmniGraph."""
    g = OmniGraph(graph_id=graph_id, meta={"modality": "dialogue", "turnCount": len(turns)})
    ids: list[str] = []
    for i, turn in enumerate(turns):
        nid = str(turn.get("id") or f"turn_{i}")
        ids.append(nid)
        text = str(turn.get("text", ""))
        vec = l2_normalize(to_vec(turn["embedding"])) if turn.get("embedding") is not None else hash_text_embedding(text, dim)
        is_q = text.strip().endswith("?") or bool(re.match(r"^(what|who|where|when|why|how|can|is|are|do|does)\b", text.strip(), re.I))
        g.add_node(
            nid,
            "dialogue_turn",
            modality="dialogue",
            label=text,
            vec=vec,
            t=float(turn.get("t", i)),
            attrs={"role": str(turn.get("role", "user")), "text": text, "index": i, "isLatest": i == len(turns) - 1, "isQuestion": is_q, **(turn.get("attrs") or {})},
        )
        if i > 0:
            g.add_edge(ids[i - 1], nid, "reply_to", weight=1.0)
    return g


def from_kinematic_graph(robot: dict[str, Any], *, dim: int = 32, graph_id: str = "robot") -> OmniGraph:
    """Lift a robot kinematic chain + goal pose into a typed motor OmniGraph."""
    joints = robot.get("joints") or []
    mode = str(robot.get("controlMode") or robot.get("control_mode") or "position_delta")
    g = OmniGraph(graph_id=graph_id, meta={"modality": "motor", "controlMode": mode, "jointCount": len(joints)})
    for i, j in enumerate(joints):
        pos = float(j["position"])
        vel = float(j.get("velocity", 0.0))
        tgt = float(j.get("target", pos))
        err = tgt - pos
        raw_v = [pos, vel, tgt, err, i / max(1, len(joints))] + [0.0] * max(0, dim - 5)
        vec = l2_normalize(to_vec(j["embedding"])) if j.get("embedding") is not None else l2_normalize(raw_v[:dim])
        g.add_node(
            str(j["id"]),
            "robot_joint",
            modality="motor",
            label=str(j.get("name") or j["id"]),
            vec=vec,
            attrs={"index": i, "position": pos, "velocity": vel, "target": tgt, "error": err, "limits": j.get("limits"), "controlMode": mode},
        )
    for j in joints:
        p = j.get("parent")
        if p and g.has_node(str(p)):
            g.add_edge(str(p), str(j["id"]), "kinematic_child", weight=1.0)
            g.add_edge(str(j["id"]), str(p), "kinematic_parent", weight=0.8)
    goal_pose = robot.get("goalPose") or robot.get("goal_pose")
    if goal_pose:
        ee = robot.get("endEffectorPose") or robot.get("end_effector_pose") or [0.0] * len(goal_pose)
        delta = [float(goal_pose[i]) - float(ee[i] if i < len(ee) else 0.0) for i in range(len(goal_pose))]
        g.add_node("goal_pose", "robot_goal", modality="motor", label="goal_pose", vec=l2_normalize(delta), attrs={"goalPose": list(goal_pose), "endEffectorPose": list(ee), "poseDelta": delta})
        for j in joints:
            g.add_edge(str(j["id"]), "goal_pose", "targets_goal", weight=1.0)
    return g


def from_video_frames(frames: Sequence[Any], *, dim: int = 32, graph_id: str = "video") -> OmniGraph:
    """Lift a sequence of image frames into a spatio-temporal video OmniGraph for next-frame prediction."""
    g = OmniGraph(graph_id=graph_id, meta={"modality": "video", "frameCount": len(frames)})
    if not frames:
        return g
    per_frame: list[OmniGraph] = []
    for t, f in enumerate(frames):
        if isinstance(f, dict):
            fg = from_image_tensor(f["data"], height=f.get("height"), width=f.get("width"), channels=f.get("channels"), patch_size=f.get("patchSize", f.get("patch_size", 1)), pyramid_levels=0, dim=dim, graph_id=f"f{t}")
        else:
            fg = from_image_tensor(f, pyramid_levels=0, dim=dim, graph_id=f"f{t}")
        per_frame.append(fg)
        is_latest = t == len(frames) - 1
        for n in fg.nodes():
            g.add_node(f"t{t}_{n.id}", "video_patch_latest" if is_latest else "video_patch", modality="video", label=n.label, vec=n.vec, spatial=n.spatial, t=float(t), attrs={**n.attrs, "frameIndex": t, "isLatest": is_latest, "patchKey": n.id})
        for e in fg.edges():
            g.add_edge(f"t{t}_{e.src}", f"t{t}_{e.dst}", e.type, weight=e.weight, vec=e.vec)
    for t in range(len(per_frame) - 1):
        pg, cg = per_frame[t], per_frame[t + 1]
        for pn in pg.nodes():
            cn = cg.get_node(pn.id)
            if not cn:
                continue
            dluma = float(cn.attrs.get("luma", 0.0)) - float(pn.attrs.get("luma", 0.0))
            pv, cv = pn.vec or [0.0] * dim, cn.vec or [0.0] * dim
            dv = [cv[i] - pv[i] for i in range(min(len(pv), len(cv)))]
            g.add_edge(f"t{t}_{pn.id}", f"t{t+1}_{cn.id}", "temporal_next", weight=1.0, vec=dv, attrs={"dluma": dluma, "prevLuma": pn.attrs.get("luma", 0.0), "currLuma": cn.attrs.get("luma", 0.0)})
    return g


def encode_omni_input(inp: OmniGraph | dict[str, Any], *, dim: int = 32) -> OmniGraph:
    if isinstance(inp, OmniGraph):
        return inp
    parts: list[tuple[str | None, OmniGraph]] = []
    if inp.get("graph") is not None:
        parts.append((None, inp["graph"]))
    if inp.get("image") is not None:
        img = inp["image"]
        if isinstance(img, dict):
            parts.append(("img", from_image_tensor(
                img["data"],
                height=img.get("height"),
                width=img.get("width"),
                channels=img.get("channels"),
                patch_size=img.get("patchSize", img.get("patch_size", 1)),
                connect_diagonals=img.get("connectDiagonals", img.get("connect_diagonals", False)),
                pyramid_levels=img.get("pyramidLevels", img.get("pyramid_levels", 1)),
                dim=dim,
            )))
        else:
            parts.append(("img", from_image_tensor(img, dim=dim)))
    if inp.get("video") is not None:
        v = inp["video"]
        frames = v["frames"] if isinstance(v, dict) else v
        parts.append(("vid", from_video_frames(frames, dim=dim)))
    if inp.get("saccades") is not None:
        sac = inp["saccades"]
        if isinstance(sac, dict):
            parts.append(("sac", from_saccade_graph(sac.get("fixations", []), spatial_radius=sac.get("spatialRadius", sac.get("spatial_radius")), edges=sac.get("edges"), viewport=sac.get("viewport"))))
        else:
            parts.append(("sac", from_saccade_graph(sac)))
    if inp.get("tokens") is not None:
        parts.append(("tok", from_token_string(inp["tokens"], dim=dim)))
    if inp.get("conversation"):
        parts.append(("dlg", from_conversation(inp["conversation"], dim=dim)))
    if inp.get("robot") is not None:
        parts.append(("rob", from_kinematic_graph(inp["robot"], dim=dim)))
    if inp.get("parseTree") is not None or inp.get("parse_tree") is not None:
        parts.append(("syn", from_parse_tree(inp.get("parseTree") or inp["parse_tree"], dim=dim)))
    elif inp.get("sentence") or inp.get("goal"):
        parts.append(("syn", from_parse_tree(str(inp.get("sentence") or inp["goal"]), dim=dim)))
    if inp.get("ux") is not None:
        parts.append(("ux", from_ux_graph(inp["ux"], dim=dim)))
    if inp.get("world") is not None:
        parts.append(("wld", from_world_state(inp["world"], dim=dim)))
    q_emb = inp.get("queryEmbedding") if "queryEmbedding" in inp else inp.get("query_embedding")
    if q_emb is not None:
        qg = OmniGraph(graph_id="query", meta={"modality": "custom"})
        qlabel = str(inp.get("queryLabel") or inp.get("query_label") or inp.get("goal") or inp.get("sentence") or "query")
        qg.add_node("node", "query", modality="custom", label=qlabel, vec=l2_normalize(to_vec(q_emb) or [0.0] * dim), attrs={"label": qlabel})
        parts.append(("qry", qg))

    if not parts:
        return OmniGraph(graph_id="empty", meta=inp.get("meta"))
    if len(parts) == 1 and parts[0][0] is None:
        return parts[0][1]
    return compose_graphs(parts, graph_id="omni", meta=inp.get("meta"))
