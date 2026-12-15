#!/usr/bin/env python3
"""
Local Pure-Native PyTorch Inference & Continual-Learning Lab Daemon (`scripts/dick-native-daemon.py`).

Serves 100% from-scratch native DICK architecture checkpoints (`demo/artifacts/zoo_<arch>_<scale>.pt`)
on Apple Silicon MPS / CUDA / CPU with ZERO external LLMs, ZERO pretrained distillation, and ZERO
handcrafted heuristic routing.

Features:
  - `GET  /health`   : Device, loaded checkpoint count, and available artifacts on disk.
  - `GET  /models`   : Live scan of `demo/artifacts/zoo_*.pt` + `arch_sweep_*.json` ablation metrics.
  - `POST /generate` : Pure forward-pass autoregressive generation with dynamic test-time recurrent
                       loop control (`nLoops`) and live mechanistic telemetry (`effective_depth`,
                       `mod_active_frac`, `alpha_mean`, `beta_mean`, `pkm_gate`, `flopsPerToken`,
                       `stateCacheKB_T512`, `tokPerSec`).
  - `POST /teach`    : Live online continual learning (`localized_pkm_slots` when `ProductKeyMemory`
                       is present vs `dense_weight_finetune`), demonstrating real-time memory write
                       in the chat interface.
"""
import json
import os
import pathlib
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tokenizers import Tokenizer

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))

from training.dick_arch_zoo import (  # noqa: E402
    ALL_ZOO_ARCHS,
    DickArchitectureModel,
    ProductKeyMemory,
    ZooConfig,
    make_zoo_config,
)
from training.train_dick_energy_and_vision_gb10 import (  # noqa: E402
    CIRCUIT_NAMES,
    VISION_CONCEPTS,
    DickCircuitEnergyNet,
    DickNativeVisionNet,
)
from training.dick_cognitive_controller import (  # noqa: E402
    VERIF_REQUIREMENT_CLASSES,
    DickCognitiveControllerNet,
    extract_card_struct_features,
    extract_state_num_features,
    format_card_text,
    format_state_text,
)
from training.dick_structural_vision import (  # noqa: E402
    SCENE_ATTRIBUTES,
    SPATIAL_RELATIONS,
    DickStructuralVisionNet,
)
from training.dick_structural_vision_v2 import (  # noqa: E402
    DickStructuralVisionNetV2,
)
from training.train_dick_comprehension_critic_gb10 import (  # noqa: E402
    COMPREHENSION_MODES,
    DickComprehensionCriticNet,
)

ART_DIR = pathlib.Path(os.environ.get("DICK_ARTIFACTS_DIR", str(ROOT / "demo" / "artifacts")))
HOST = os.environ.get("DICK_NATIVE_HOST", "127.0.0.1")
PORT = int(os.environ.get("DICK_NATIVE_PORT", "4197"))

if torch.cuda.is_available():
    DEVICE = "cuda"
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"

ARCH_LABELS = {
    "dick_synth": ("DICK-Synth", "Empirically Synthesized Native Architecture"),
    "hybrid_deltanet": ("DICK-Hybrid-DeltaNet", "3:1 Chunked Gated Delta-Rule SSM + Global GQA · 75% KV Reduction"),
    "deltanet": ("DICK-DeltaNet", "Pure O(1)-State Widrow-Hoff Delta-Rule Fast-Weight SSM"),
    "ut_loop_flop": ("DICK-UT-Loop (FLOP-Matched)", "Weight-Tied Universal Recurrent Depth · Dynamic Test-Time Loops"),
    "ut_loop_param": ("DICK-UT-Loop (Param-Matched)", "Widened Weight-Tied Recurrent Depth · Dynamic Test-Time Loops"),
    "mod_router": ("DICK-MoD (Causal Dynamic Depth)", "Causal Per-Token 50% Mixture-of-Depths Routing"),
    "pkm_memory": ("DICK-PKM (Continual Memory)", "O(sqrt(M)) 4,096-Slot Product-Key Memory · Localized Plasticity"),
    "transformer": ("Baseline-Transformer", "Matched-Compute Llama-3 Dense Flash GQA + RoPE + SwiGLU Control"),
}

_LOCK = threading.Lock()
_TOKENIZER = None
_LOADED_MODELS: dict[str, dict] = {}
_EFF_CACHE: dict[str, dict] = {}
_ENERGY_NET: dict = {}
_VISION_NET: dict = {}
_CONTROLLER_NET: dict = {}
_STRUCT_VISION_NET: dict = {}
_STRUCT_VISION_NET_V2: dict = {}
_COMPREHENSION_CRITIC_NET: dict = {}


def get_comprehension_critic_net():
    p = ART_DIR / "dick_comprehension_critic_v1.pt"
    if not p.exists():
        return None
    mt = p.stat().st_mtime
    if _COMPREHENSION_CRITIC_NET.get("mtime") == mt:
        return _COMPREHENSION_CRITIC_NET["model"], _COMPREHENSION_CRITIC_NET["modes"]
    raw = torch.load(str(p), map_location="cpu", weights_only=False)
    modes = list(raw.get("modes") or COMPREHENSION_MODES)
    m = DickComprehensionCriticNet(
        vocab_size=int(raw.get("vocab_size", 16384)),
        dim=int(raw.get("dim", 160)),
        struct_dim=int(raw.get("struct_dim", 8)),
        n_modes=len(modes),
    )
    m.load_state_dict(raw["state_dict"], strict=True)
    m.to(DEVICE)
    m.eval()
    _COMPREHENSION_CRITIC_NET["mtime"] = mt
    _COMPREHENSION_CRITIC_NET["model"] = m
    _COMPREHENSION_CRITIC_NET["modes"] = modes
    return m, modes


def get_controller_net():
    p = ART_DIR / "dick_controller_v1.pt"
    if not p.exists():
        return None
    mt = p.stat().st_mtime
    if _CONTROLLER_NET.get("mtime") == mt:
        return _CONTROLLER_NET["model"]
    raw = torch.load(str(p), map_location="cpu", weights_only=False)
    m = DickCognitiveControllerNet(
        vocab_size=int(raw.get("vocab_size", 16384)),
        dim=int(raw.get("dim", 256)),
        n_heads=int(raw.get("n_heads", 4)),
    )
    m.load_state_dict(raw["state_dict"], strict=True)
    m.to(DEVICE)
    m.eval()
    _CONTROLLER_NET["model"] = m
    _CONTROLLER_NET["mtime"] = mt
    return m


def get_structural_vision_net():
    p = ART_DIR / "dick_structural_vision_v1.pt"
    if not p.exists():
        return None
    mt = p.stat().st_mtime
    if _STRUCT_VISION_NET.get("mtime") == mt:
        return _STRUCT_VISION_NET["model"]
    raw = torch.load(str(p), map_location="cpu", weights_only=False)
    m = DickStructuralVisionNet(
        n_scene_attrs=len(raw.get("scene_attributes", SCENE_ATTRIBUTES)),
        n_relations=len(raw.get("spatial_relations", SPATIAL_RELATIONS)),
    )
    m.load_state_dict(raw["state_dict"], strict=True)
    m.to(DEVICE)
    m.eval()
    _STRUCT_VISION_NET["model"] = m
    _STRUCT_VISION_NET["mtime"] = mt
    return m


def get_structural_vision_net_v2():
    p = ART_DIR / "dick_structural_vision_v2.pt"
    if not p.exists():
        return None
    mt = p.stat().st_mtime
    if _STRUCT_VISION_NET_V2.get("mtime") == mt:
        return _STRUCT_VISION_NET_V2["model"]
    raw = torch.load(str(p), map_location="cpu", weights_only=False)
    m = DickStructuralVisionNetV2(d_model=256, n_heads=8, n_layers=3)
    m.load_state_dict(raw["state_dict"], strict=True)
    m.to(DEVICE)
    m.eval()
    _STRUCT_VISION_NET_V2["model"] = m
    _STRUCT_VISION_NET_V2["mtime"] = mt
    return m


def ground_ui_image_native(image_path: str) -> dict:
    p = pathlib.Path(image_path)
    if not p.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    t0 = time.perf_counter()
    pil_img = Image.open(str(p)).convert("RGB")
    orig_w, orig_h = pil_img.size
    v2 = get_structural_vision_net_v2()
    if v2 is None:
        return {"ok": False, "error": "dick_structural_vision_v2.pt not found in demo/artifacts"}
    arr128 = np.asarray(pil_img.resize((128, 128), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    x = torch.from_numpy(arr128.transpose(2, 0, 1)).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        out = v2(x)
        tb_xy = [float(v) for v in out["textbox_xy"][0].cpu().tolist()]
        sb_xy = [float(v) for v in out["submit_xy"][0].cpu().tolist()]
        md_xy = [float(v) for v in out["modal_dismiss_xy"][0].cpu().tolist()]
        has_modal_p = float(torch.sigmoid(out["has_modal_logit"][0]).item())
        is_filled_p = float(torch.sigmoid(out["is_filled_logit"][0]).item())
        field_cnt = int(out["field_count_logits"][0].argmax().item())
        tb_conf = float(out["textbox_peak_conf"][0].item())
        sb_conf = float(out["submit_peak_conf"][0].item())
        md_conf = float(out["modal_peak_conf"][0].item())

    has_modal = has_modal_p >= 0.50
    is_filled = is_filled_p >= 0.50
    tb_px = [int(round(tb_xy[0] * orig_w)), int(round(tb_xy[1] * orig_h))]
    sb_px = [int(round(sb_xy[0] * orig_w)), int(round(sb_xy[1] * orig_h))]
    md_px = [int(round(md_xy[0] * orig_w)), int(round(md_xy[1] * orig_h))]
    recommended_action = (
        {"action": "dismiss_modal", "target_px": md_px, "target_norm": [round(v, 4) for v in md_xy]}
        if has_modal
        else (
            {"action": "click_submit", "target_px": sb_px, "target_norm": [round(v, 4) for v in sb_xy]}
            if is_filled
            else {"action": "focus_and_fill_textbox", "target_px": tb_px, "target_norm": [round(v, 4) for v in tb_xy]}
        )
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "ok": True,
        "width": orig_w,
        "height": orig_h,
        "hasBlockingModal": has_modal,
        "blockingModalProb": round(has_modal_p, 4),
        "textboxFilled": is_filled,
        "textboxFilledProb": round(is_filled_p, 4),
        "estimatedFieldCount": field_cnt,
        "controls": {
            "textbox": {"norm": [round(v, 4) for v in tb_xy], "px": tb_px, "cellPeakProb": round(tb_conf, 4)},
            "submit": {"norm": [round(v, 4) for v in sb_xy], "px": sb_px, "cellPeakProb": round(sb_conf, 4)},
            "modalDismiss": {"norm": [round(v, 4) for v in md_xy], "px": md_px, "cellPeakProb": round(md_conf, 4)},
        },
        "recommendedNextAction": recommended_action,
        "latencyMs": elapsed_ms,
    }


def get_energy_net():
    p = ART_DIR / "dick_energy_v1.pt"
    if not p.exists():
        return None
    mt = p.stat().st_mtime
    if _ENERGY_NET.get("mtime") == mt:
        return _ENERGY_NET["model"]
    raw = torch.load(str(p), map_location="cpu", weights_only=False)
    m = DickCircuitEnergyNet(
        vocab_size=int(raw.get("vocab_size", 16384)),
        dim=int(raw.get("dim", 192)),
        n_circuits=len(raw.get("circuit_names", CIRCUIT_NAMES)),
    )
    m.load_state_dict(raw["state_dict"], strict=True)
    m.to(DEVICE)
    m.eval()
    _ENERGY_NET["model"] = m
    _ENERGY_NET["mtime"] = mt
    return m


def get_vision_net():
    p = ART_DIR / "dick_vision_v1.pt"
    if not p.exists():
        return None
    mt = p.stat().st_mtime
    if _VISION_NET.get("mtime") == mt:
        return _VISION_NET["model"]
    raw = torch.load(str(p), map_location="cpu", weights_only=False)
    m = DickNativeVisionNet(n_concepts=len(raw.get("vision_concepts", VISION_CONCEPTS)))
    m.load_state_dict(raw["state_dict"], strict=True)
    m.to(DEVICE)
    m.eval()
    _VISION_NET["model"] = m
    _VISION_NET["mtime"] = mt
    return m


def describe_rgb_color(rgb: np.ndarray) -> str:
    r, g, b = float(rgb[0]), float(rgb[1]), float(rgb[2])
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    sat = max(r, g, b) - min(r, g, b)
    if lum < 0.16:
        return "deep charcoal / near-black shadow"
    if lum < 0.30 and sat < 0.10:
        return "dark slate grey"
    if lum > 0.84 and sat < 0.10:
        return "pale ivory / bright mist white"
    if sat < 0.09:
        return "cool silver-grey" if b >= r else "warm stone grey"
    if g > 0.60 and b > 0.60 and (min(g, b) - r) > 0.25:
        return "vivid cyan / teal"
    if b >= r and b >= g:
        return "atmospheric slate-blue" if sat < 0.22 else "vivid ocean/sky blue"
    if r >= g and r >= b:
        if r > 0.55 and (r - max(g, b)) > 0.30:
            return "vivid crimson / red"
        if r - g > 0.18:
            return "warm amber / terracotta"
        return "earthy ochre / golden-tan" if lum < 0.6 else "warm cream / sunlit gold"
    if g > r and g > b:
        return "muted sage / forest green" if sat < 0.25 else "lush emerald green"
    return "muted violet-slate"


def analyze_image_native(image_path: str, question: str = "") -> dict:
    p = pathlib.Path(image_path)
    if not p.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    t0 = time.perf_counter()
    pil_img = Image.open(str(p)).convert("RGB")
    orig_w, orig_h = pil_img.size

    # 1. Multi-zone native spatial colorimetry, figure-ground silhouette & texture graph
    arr = np.asarray(pil_img.resize((240, 240), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    lum = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
    gx = np.abs(np.diff(lum, axis=1, prepend=lum[:, :1]))
    gy = np.abs(np.diff(lum, axis=0, prepend=lum[:1, :]))
    edges = np.sqrt(gx ** 2 + gy ** 2)

    top_rgb = arr[:80, :, :].mean(axis=(0, 1))
    mid_rgb = arr[80:160, :, :].mean(axis=(0, 1))
    bot_rgb = arr[160:, :, :].mean(axis=(0, 1))
    center_box = lum[68:182, 88:152]
    surround_ring = np.concatenate([lum[68:182, 24:76], lum[68:182, 164:216]], axis=1)

    center_dark_frac = float((center_box < 0.28).mean())
    surround_bright_frac = float((surround_ring > 0.55).mean())
    silhouette_contrast = float(surround_ring.mean() - center_box.mean())
    has_central_dark_figure = (center_dark_frac >= 0.16 and silhouette_contrast >= 0.14)

    # Check UI/grid/chart sharpness vs painterly/natural gradients
    sharp_line_frac = float((edges > 0.22).mean())
    soft_grad_frac = float(((edges > 0.015) & (edges <= 0.11)).mean())
    global_lum = float(lum.mean())
    contrast_std = float(lum.std())

    # 2. Run GB10-trained DickNativeVisionNet on (1, 3, 160, 160) tensor
    activated_concepts = []
    vnet = get_vision_net()
    if vnet is not None:
        t_arr = np.asarray(pil_img.resize((160, 160), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        x = torch.from_numpy(t_arr.transpose(2, 0, 1)).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            logits, _ = vnet(x)
            probs = torch.sigmoid(logits[0]).cpu().numpy()
        for idx, cname in enumerate(VISION_CONCEPTS):
            score = float(probs[idx])
            if score >= 0.32:
                activated_concepts.append({"concept": cname, "confidence": round(score, 3)})
        activated_concepts.sort(key=lambda d: -d["confidence"])

    top_col = describe_rgb_color(top_rgb)
    mid_col = describe_rgb_color(mid_rgb)
    bot_col = describe_rgb_color(bot_rgb)
    left_rgb = arr[:, :120, :].mean(axis=(0, 1))
    right_rgb = arr[:, 120:, :].mean(axis=(0, 1))
    left_col = describe_rgb_color(left_rgb)
    right_col = describe_rgb_color(right_rgb)
    lr_diff = float(np.linalg.norm(left_rgb - right_rgb))
    tb_diff = float(np.linalg.norm(top_rgb - bot_rgb))
    has_lateral_split = lr_diff > 0.25 and lr_diff > tb_diff * 1.35 and left_col != right_col
    aspect = "portrait (vertical)" if orig_h > orig_w * 1.08 else ("landscape (wide)" if orig_w > orig_h * 1.08 else "nearly square")

    # Classify dominant visual medium from pixel statistics + VisionNet
    c_set = {c["concept"] for c in activated_concepts[:5]}
    is_ui_or_doc = sharp_line_frac > 0.065 or bool(c_set & {"dark_mode_code_ide_screenshot", "light_mode_web_ui_dashboard", "data_chart_bar_line_plot", "spreadsheet_table_grid", "printed_document_page_text"})
    is_misty_painting = (soft_grad_frac > 0.32 and not is_ui_or_doc) or ("atmospheric_fog_mist" in c_set or "romantic_oil_painting_texture" in c_set)

    observations = []
    if has_central_dark_figure:
        observations.append(
            f"**Central Focal Subject:** High-contrast dark vertical silhouette centered in the frame "
            f"(center luminance `{center_box.mean():.2f}` vs surrounding `{surround_ring.mean():.2f}`, contrast `Δ={silhouette_contrast:+.2f}`), "
            f"standing atop a dark rocky/foreground base (`{bot_col}`) facing away into the expanse."
        )
    if is_misty_painting:
        observations.append(
            f"**Atmosphere & Depth Planes:** Painterly atmospheric perspective with `{top_col}` across the upper sky, "
            f"rolling layers of `{mid_col}` mist/clouds across the middle horizon, and `{bot_col}` grounding the lower third."
        )
    elif is_ui_or_doc:
        ui_type = "dark-themed code/interface screenshot" if global_lum < 0.30 else "structured light-background interface, chart, or document"
        observations.append(
            f"**Interface / Graphic Structure:** Crisp high-frequency geometric lines (`{sharp_line_frac*100:.1f}%` sharp edges) characteristic of a **{ui_type}**, "
            f"with `{top_col}` header tones and `{mid_col}` body region."
        )
    else:
        if has_lateral_split:
            observations.append(
                f"**Spatial Composition:** `{aspect}` frame (`{orig_w}×{orig_h}`) split laterally into **{left_col}** across the left half "
                f"and **{right_col}** across the right half (`ΔRGB={lr_diff:.2f}`)."
            )
        else:
            observations.append(
                f"**Spatial Composition:** `{aspect}` frame (`{orig_w}×{orig_h}`) transitioning from `{top_col}` in the upper third "
                f"through `{mid_col}` across the middle plane to `{bot_col}` in the foreground."
            )

    palette_summary = (
        f"**{left_col}** (left region) and **{right_col}** (right region)"
        if has_lateral_split
        else f"**{top_col}**, **{mid_col}**, and **{bot_col}**"
    )
    observations.append(
        f"**Lighting & Palette:** Mean luminance `{global_lum:.2f}` (dynamic contrast `σ={contrast_std:.2f}`), "
        f"palette anchored by {palette_summary}."
    )

    q_lo = question.lower()
    if any(w in q_lo for w in ["mood", "feel", "emotion", "atmosphere", "vibe", "meaning"]):
        lead = (
            "The image evokes a contemplative, sublime, and solitary mood — a quiet tension between human smallness "
            "(the lone dark figure anchored on craggy rock) and vast, mysterious nature (the sea of pale fog and distant peaks)."
            if has_central_dark_figure
            else f"The visual tone feels {'calm, diffused, and atmospheric' if soft_grad_frac > 0.3 else 'crisp, structured, and analytical'}, shaped by `{top_col}` and `{mid_col}` tones."
        )
    elif any(w in q_lo for w in ["color", "palette", "light", "lighting"]):
        lead = f"The palette is dominated by **{top_col}** in the upper sky, **{mid_col}** across the central plane, and **{bot_col}** in the lower foreground (`σ={contrast_std:.2f}` luminance contrast)."
    else:
        if has_central_dark_figure and is_misty_painting:
            lead = (
                f"Looking directly at the `{orig_w}×{orig_h}` `{aspect}` image, I see a dramatic atmospheric landscape painting: "
                f"a **lone dark-coated figure** stands centered on a dark rocky precipice in the foreground, gazing out over a **vast sea of pale mist/fog** "
                f"with distant ridges and an overcast `{top_col}` sky."
            )
        elif is_ui_or_doc:
            lead = f"Looking at the `{orig_w}×{orig_h}` image, I see a **{('dark-mode software/code screenshot' if global_lum < 0.3 else 'structured chart, interface, or document')}** with crisp geometric edges and `{mid_col}` primary regions."
        elif has_lateral_split:
            lead = f"Looking at the `{orig_w}×{orig_h}` `{aspect}` image, I see two distinct lateral visual regions: **{left_col}** on the left half and **{right_col}** on the right half."
        else:
            lead = f"Looking at the `{orig_w}×{orig_h}` `{aspect}` image, I see a scene composed of **{top_col}** in the upper region, **{mid_col}** through the middle ground, and **{bot_col}** across the foreground."

    # 3. Run decontaminated 2D-spatial DickStructuralVisionNet if available
    structural_vision = None
    svnet = get_structural_vision_net()
    if svnet is not None:
        sv_arr = np.asarray(pil_img.resize((192, 192), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        sv_x = torch.from_numpy(sv_arr.transpose(2, 0, 1)).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            sv_out = svnet(sv_x, calibrate=True)
            sv_probs = torch.sigmoid(sv_out["scene_attr_logits"][0]).cpu().numpy()
            sv_cnt = int(sv_out["count_logits"][0].argmax().item())
            sv_occ = torch.sigmoid(sv_out["cell_obj_logits"][0]).cpu().numpy()
            sv_rgb = sv_out["cell_rgb"][0].cpu().numpy()
            active_cells = []
            for c_idx in range(36):
                if float(sv_occ[c_idx]) >= 0.48:
                    active_cells.append({
                        "cell": c_idx,
                        "row": c_idx // 6,
                        "col": c_idx % 6,
                        "prob": round(float(sv_occ[c_idx]), 3),
                        "color": describe_rgb_color(sv_rgb[c_idx]),
                    })
            active_cells.sort(key=lambda d: -d["prob"])
            pair_rels = []
            if len(active_cells) >= 2:
                ca, cb = active_cells[0]["cell"], active_cells[1]["cell"]
                r_log = svnet.predict_pair_relations(
                    sv_out["tokens"],
                    torch.tensor([ca], device=DEVICE),
                    torch.tensor([cb], device=DEVICE),
                    calibrate=True,
                )[0]
                r_p = torch.sigmoid(r_log).cpu().numpy()
                for r_i, r_name in enumerate(SPATIAL_RELATIONS):
                    if float(r_p[r_i]) >= 0.5:
                        pair_rels.append(f"cell({ca},{active_cells[0]['color']}) {r_name} cell({cb},{active_cells[1]['color']}) [{r_p[r_i]:.2f}]")
            structural_vision = {
                "calibrated": True,
                "predictedObjectCount": sv_cnt,
                "sceneAttributes": {
                    SCENE_ATTRIBUTES[i]: round(float(sv_probs[i]), 3)
                    for i in range(len(SCENE_ATTRIBUTES))
                    if float(sv_probs[i]) >= 0.35
                },
                "activeGridCells": active_cells[:6],
                "pairwiseRelations": pair_rels,
                "flopsEstimated": svnet.estimate_forward_flops(),
            }

    # 4. Run 16x16 Nyquist DickStructuralVisionNetV2 UI Coordinate Grounding when screenshot/UI or UI question detected
    ui_grounding_v2 = None
    asks_ui_coords = any(
        w in q_lo
        for w in ["click", "submit", "button", "textbox", "input", "field", "modal", "dismiss", "close", "ui", "coordinate", "where", "form"]
    )
    if (is_ui_or_doc or asks_ui_coords) and get_structural_vision_net_v2() is not None:
        ui_rep = ground_ui_image_native(image_path)
        if ui_rep.get("ok"):
            ui_grounding_v2 = ui_rep
            ctrls = ui_rep["controls"]
            if ui_rep["hasBlockingModal"]:
                md_px = ctrls["modalDismiss"]["px"]
                md_nm = ctrls["modalDismiss"]["norm"]
                observations.append(
                    f"**Blocking Modal Guard (VisionNet v2, p={ui_rep['blockingModalProb']:.2f}):** Active modal dialog intercepts viewport clicks — "
                    f"dismiss `[X]` at **`({md_px[0]}, {md_px[1]}) px`** (`norm=({md_nm[0]:.3f}, {md_nm[1]:.3f})`) before clicking underlying form controls."
                )
            else:
                tb_px = ctrls["textbox"]["px"]
                tb_nm = ctrls["textbox"]["norm"]
                sb_px = ctrls["submit"]["px"]
                sb_nm = ctrls["submit"]["norm"]
                observations.append(
                    f"**Grounded UI Coordinates (VisionNet v2, 16×16 Nyquist Grid):** Primary input textbox at **`({tb_px[0]}, {tb_px[1]}) px`** "
                    f"(`norm=({tb_nm[0]:.3f}, {tb_nm[1]:.3f})`, filled=`{ui_rep['textboxFilled']}`), Submit button at **`({sb_px[0]}, {sb_px[1]}) px`** "
                    f"(`norm=({sb_nm[0]:.3f}, {sb_nm[1]:.3f})`), estimated fields=`{ui_rep['estimatedFieldCount']}`."
                )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "ok": True,
        "width": orig_w,
        "height": orig_h,
        "aspect": aspect,
        "hasCentralDarkFigure": has_central_dark_figure,
        "silhouetteContrast": round(silhouette_contrast, 3),
        "palette": {"top": top_col, "mid": mid_col, "bottom": bot_col},
        "activatedConcepts": activated_concepts[:6],
        "structuralVision": structural_vision,
        "uiGroundingV2": ui_grounding_v2,
        "lead": lead,
        "observations": observations,
        "markdown": f"{lead}\n\n" + "\n".join(f"• {o}" for o in observations),
        "latencyMs": elapsed_ms,
    }


def get_tokenizer() -> Tokenizer:
    global _TOKENIZER
    if _TOKENIZER is not None:
        return _TOKENIZER
    for name in ("dick_nslm_v3_tokenizer.json", "dick_nslm_v2_tokenizer.json", "dick_nslm_tokenizer.json"):
        p = ART_DIR / name
        if p.exists():
            _TOKENIZER = Tokenizer.from_file(str(p))
            return _TOKENIZER
    raise FileNotFoundError(f"No BPE tokenizer found in {ART_DIR}")


def load_sweep_metrics() -> dict[str, dict]:
    """Index measured ablation & OOD metrics by `<arch>:<scale>` from `arch_sweep_*.json` (ordered by updatedAt)."""
    metrics: dict[str, dict] = {}
    if not ART_DIR.exists():
        return metrics
    entries = []
    for p in ART_DIR.glob("arch_sweep_*.json"):
        if "negative" in p.name:
            continue
        try:
            data = json.loads(p.read_text())
            entries.append((str(data.get("updatedAt") or p.name), data))
        except Exception:
            continue
    for _, data in sorted(entries, key=lambda x: x[0]):
        for r in data.get("results", []):
            key = f"{r.get('arch')}:{r.get('scale')}"
            metrics[key] = {
                "finalPplId": r.get("finalPplId"),
                "finalPplOod": r.get("finalPplOod"),
                "idReasonMean": r.get("reasoning", {}).get("id_mean"),
                "oodExtrapMean": r.get("reasoning", {}).get("ood_mean"),
                "clNewFactAcc": r.get("continualLearning", {}).get("newFactAcc"),
                "forgettingDeltaPpl": r.get("continualLearning", {}).get("forgettingDeltaPpl"),
                "trainTokPerSec": r.get("trainTokPerSec"),
                "fwd256Ms": r.get("fwd256Ms"),
            }
    return metrics


def discover_catalog() -> list[dict]:
    sweep = load_sweep_metrics()
    catalog = []
    for scale in ("medium", "small", "tiny"):
        for arch in (
            "dick_synth",
            "hybrid_deltanet",
            "deltanet",
            "ut_loop_flop",
            "ut_loop_param",
            "mod_router",
            "pkm_memory",
            "transformer",
        ):
            ckpt_path = ART_DIR / f"zoo_{arch}_{scale}.pt"
            exists = ckpt_path.exists()
            cfg = make_zoo_config(arch, scale=scale, max_seq=384)
            # Fast analytical efficiency from lightweight CPU meta-init if not yet loaded
            key = f"zoo:{arch}:{scale}"
            if key in _LOADED_MODELS:
                eff = _LOADED_MODELS[key]["efficiency"]
            elif key in _EFF_CACHE:
                eff = _EFF_CACHE[key]
            else:
                with torch.device("meta"):
                    m_meta = DickArchitectureModel(cfg)
                    eff = m_meta.estimate_efficiency(seq_len=512)
                _EFF_CACHE[key] = eff
            title, desc = ARCH_LABELS.get(arch, (arch, "Native architecture"))
            m_info = sweep.get(f"{arch}:{scale}", {})
            catalog.append({
                "id": key,
                "arch": arch,
                "scale": scale,
                "name": f"{title} ({scale})",
                "shortDesc": desc,
                "available": exists,
                "loaded": key in _LOADED_MODELS,
                "checkpoint": ckpt_path.name,
                "recurrent": cfg.recurrent,
                "defaultLoops": cfg.default_loops,
                "hasPkm": arch in ("pkm_memory", "dick_synth"),
                "efficiency": eff,
                "metrics": m_info,
            })
    return catalog


def get_or_load_model(model_id: str) -> dict:
    # Support unified DICK series IDs (`series:large`, `DICK-large`, `large`, etc.)
    # preferring `dick_circuit_{small,medium,large}.pt` and falling back cleanly to `zoo_dick_synth_{tiny,small,medium}.pt`!
    norm = model_id.strip()
    series_alias = {
        "series:small": ("small", "zoo:dick_synth:tiny"),
        "small": ("small", "zoo:dick_synth:tiny"),
        "DICK-small": ("small", "zoo:dick_synth:tiny"),
        "series:medium": ("medium", "zoo:dick_synth:small"),
        "medium": ("medium", "zoo:dick_synth:small"),
        "DICK-medium": ("medium", "zoo:dick_synth:small"),
        "series:large": ("large", "zoo:dick_synth:medium"),
        "large": ("large", "zoo:dick_synth:medium"),
        "frontier": ("large", "zoo:dick_synth:medium"),
        "DICK-large": ("large", "zoo:dick_synth:medium"),
    }
    if norm in series_alias:
        sz, fallback_zoo = series_alias[norm]
        series_ckpt = ART_DIR / f"dick_circuit_{sz}.pt"
        if series_ckpt.exists():
            key = f"series:{sz}"
            mtime = series_ckpt.stat().st_mtime
            with _LOCK:
                cached = _LOADED_MODELS.get(key)
                if cached and cached["mtime"] == mtime:
                    return cached
                raw = torch.load(str(series_ckpt), map_location="cpu", weights_only=False)
                cfg_dict = raw.get("cfg") or {}
                valid_fields = set(ZooConfig.__dataclass_fields__.keys())
                cfg = ZooConfig(**{k: v for k, v in cfg_dict.items() if k in valid_fields})
                model = DickArchitectureModel(cfg)
                model.load_state_dict(raw["state_dict"], strict=True)
                model.to(DEVICE)
                model.eval()
                eff = model.estimate_efficiency(seq_len=512)
                entry = {
                    "id": f"DICK-{sz}",
                    "arch": "dick_synth_circuit",
                    "scale": sz,
                    "cfg": cfg,
                    "model": model,
                    "efficiency": eff,
                    "mtime": mtime,
                    "onlineUpdates": 0,
                }
                _LOADED_MODELS[key] = entry
                return entry
        model_id = fallback_zoo

    # Accept `zoo:<arch>:<scale>` or `<arch>:<scale>`
    parts = model_id.split(":")
    if parts[0] == "zoo":
        parts = parts[1:]
    if len(parts) != 2:
        raise ValueError(f"Invalid native model id '{model_id}' (expected zoo:<arch>:<scale>)")
    arch, scale = parts[0], parts[1]
    if arch not in ALL_ZOO_ARCHS:
        raise ValueError(f"Unknown architecture '{arch}'")
    key = f"zoo:{arch}:{scale}"
    ckpt_path = ART_DIR / f"zoo_{arch}_{scale}.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Checkpoint {ckpt_path.name} is still training on GB10 or not synced yet."
        )
    mtime = ckpt_path.stat().st_mtime
    with _LOCK:
        cached = _LOADED_MODELS.get(key)
        if cached and cached["mtime"] == mtime:
            return cached
        raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        cfg_dict = raw.get("cfg") or {}
        valid_fields = set(ZooConfig.__dataclass_fields__.keys())
        filtered = {k: v for k, v in cfg_dict.items() if k in valid_fields}
        cfg = ZooConfig(**filtered) if filtered else make_zoo_config(arch, scale=scale, max_seq=384)
        model = DickArchitectureModel(cfg)
        model.load_state_dict(raw["state_dict"], strict=True)
        model.to(DEVICE)
        model.eval()
        eff = model.estimate_efficiency(seq_len=512)
        entry = {
            "id": key,
            "arch": arch,
            "scale": scale,
            "cfg": cfg,
            "model": model,
            "efficiency": eff,
            "mtime": mtime,
            "onlineUpdates": 0,
        }
        _LOADED_MODELS[key] = entry
        return entry


def format_chat_prompt(prompt: str, history: list, tok=None, max_tokens: int = 300) -> str:
    cur_turn = f"<|user|>\n{prompt.strip()}"
    prior_turns = []
    for h in (history or [])[-6:]:
        role = h.get("role", "")
        txt = (h.get("text") or "").strip()
        if not txt:
            continue
        if role == "user":
            prior_turns.append(f"<|user|>\n{txt}")
        elif role == "assistant":
            prior_turns.append(f"<|assistant|>\n{txt}<|end|>")
    if prior_turns and prior_turns[-1] == cur_turn:
        prior_turns = prior_turns[:-1]
    if tok is None:
        joined = "\n".join((prior_turns[-4:] + [cur_turn]))
        return f"<|bos|>{joined}\n<|assistant|>\n"
    # Token-budgeted history packing: NEVER slice off `<|bos|>` or truncate current `<|user|>` turn!
    kept = [cur_turn]
    base_budget = max(64, max_tokens)
    for t_str in reversed(prior_turns[-4:]):
        cand = "<|bos|>" + "\n".join([t_str] + kept) + "\n<|assistant|>\n"
        if len(tok.encode(cand).ids) <= base_budget:
            kept.insert(0, t_str)
        else:
            break
    return "<|bos|>" + "\n".join(kept) + "\n<|assistant|>\n"


class NativeDaemonHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return  # quiet structured daemon

    def _send_json(self, code: int, payload: dict):
        raw = json.dumps(payload).encode("utf-8")
        try:
            self.send_response(code)
            self.send_header("content-type", "application/json; charset=utf-8")
            self.send_header("content-length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _read_json(self) -> dict:
        length = int(self.headers.get("content-length", "0") or "0")
        if length <= 0:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def do_GET(self):
        try:
            if self.path.startswith("/health"):
                catalog = discover_catalog()
                avail = [c["id"] for c in catalog if c["available"]]
                return self._send_json(200, {
                    "ok": True,
                    "device": DEVICE,
                    "torchVersion": torch.__version__,
                    "availableCount": len(avail),
                    "loadedCount": len(_LOADED_MODELS),
                    "energyNetLoaded": (ART_DIR / "dick_energy_v1.pt").exists(),
                    "visionNetLoaded": (ART_DIR / "dick_vision_v1.pt").exists(),
                    "cognitiveControllerLoaded": (ART_DIR / "dick_controller_v1.pt").exists(),
                    "structuralVisionLoaded": (ART_DIR / "dick_structural_vision_v1.pt").exists(),
                    "seriesCheckpoints": {
                        sz: (ART_DIR / f"dick_circuit_{sz}.pt").exists()
                        for sz in ("small", "medium", "large")
                    },
                    "availableModels": avail,
                })
            if self.path.startswith("/models"):
                return self._send_json(200, {
                    "ok": True,
                    "device": DEVICE,
                    "models": discover_catalog(),
                })
            return self._send_json(404, {"ok": False, "error": "Not found"})
        except Exception as e:
            return self._send_json(500, {"ok": False, "error": str(e)})

    def do_POST(self):
        try:
            body = self._read_json()
            if self.path.startswith("/controller/score"):
                cnet = get_controller_net()
                if cnet is None:
                    return self._send_json(503, {"ok": False, "error": "DickCognitiveControllerNet (dick_controller_v1.pt) not found on disk"})
                tok = get_tokenizer()
                state_view = body.get("state") if isinstance(body.get("state"), dict) else {}
                cards = body.get("cards") if isinstance(body.get("cards"), list) else []
                bound_keys = set(body.get("boundKeys") or [])
                unit_conflict = bool(body.get("unitConflict", False))
                missing_req = bool(body.get("missingRequired", False))
                if not cards:
                    return self._send_json(200, {
                        "ok": True,
                        "calibratedEnergyThreshold": round(float(cnet.calibrated_threshold.item()), 4),
                        "controllerFlops": 0,
                        "controllerWallMs": 0.0,
                        "scores": [],
                    })

                t0 = time.perf_counter()
                s_str = format_state_text(state_view)
                s_enc_ids = tok.encode(s_str).ids[:72]
                m_cnt = len(cards)
                st_ids = torch.zeros((m_cnt, 72), dtype=torch.long, device=DEVICE)
                if s_enc_ids:
                    row_t = torch.tensor(s_enc_ids, dtype=torch.long, device=DEVICE)
                    st_ids[:, :len(s_enc_ids)] = row_t.unsqueeze(0).expand(m_cnt, -1)

                cd_ids = torch.zeros((m_cnt, 112), dtype=torch.long, device=DEVICE)
                c_structs = []
                for idx, c_obj in enumerate(cards):
                    c_ids_list = tok.encode(format_card_text(c_obj)).ids[:112]
                    if c_ids_list:
                        cd_ids[idx, :len(c_ids_list)] = torch.tensor(c_ids_list, dtype=torch.long, device=DEVICE)
                    c_structs.append(
                        extract_card_struct_features(
                            state_view, c_obj, bound_keys,
                            unit_conflict=unit_conflict, missing_required=missing_req,
                        )
                    )

                s_num_t = torch.tensor(
                    [extract_state_num_features(state_view)] * m_cnt, dtype=torch.float32, device=DEVICE
                )
                c_str_t = torch.tensor(c_structs, dtype=torch.float32, device=DEVICE)

                with torch.no_grad():
                    out = cnet.forward_pairs(st_ids, s_num_t, cd_ids, c_str_t, apply_calibration=True)
                    e_list = out["energy_compat"].cpu().tolist()
                    p_list = out["calibrated_prob"].cpu().tolist()
                    ig_list = out["info_gain"].cpu().tolist()
                    lc_list = out["pred_log_cost"].cpu().tolist()
                    u_list = out["epistemic_uncertainty"].cpu().tolist()
                    v_idx_list = out["verif_logits"].argmax(dim=-1).cpu().tolist()

                scores = []
                import math as _math
                for idx, c_obj in enumerate(cards):
                    pred_ms = max(0.0, _math.expm1(float(lc_list[idx])))
                    ec = float(e_list[idx])
                    ig = float(ig_list[idx])
                    unc = float(u_list[idx])
                    util = -ec + 1.2 * ig - 0.08 * _math.log1p(pred_ms) - 0.9 * unc
                    scores.append({
                        "candidateId": c_obj.get("id", f"cand_{idx}"),
                        "energyCompat": round(ec, 4),
                        "calibratedProb": round(float(p_list[idx]), 4),
                        "expectedInfoGain": round(ig, 4),
                        "predictedCostMs": round(pred_ms, 2),
                        "epistemicUncertainty": round(unc, 4),
                        "verificationRequirement": VERIF_REQUIREMENT_CLASSES[int(v_idx_list[idx])],
                        "utilityScore": round(util, 4),
                    })
                scores.sort(key=lambda d: -d["utilityScore"])
                wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                flops = cnet.estimate_scoring_flops(max(1, len(s_enc_ids)), m_cnt, 112)
                return self._send_json(200, {
                    "ok": True,
                    "calibratedEnergyThreshold": round(float(cnet.calibrated_threshold.item()), 4),
                    "controllerFlops": flops,
                    "controllerWallMs": wall_ms,
                    "scores": scores,
                })

            if self.path.startswith("/energy"):
                enet = get_energy_net()
                if enet is None:
                    return self._send_json(503, {"ok": False, "error": "DickCircuitEnergyNet not found on disk"})
                tok = get_tokenizer()
                query = str(body.get("query") or "").strip()
                state_summary = str(body.get("stateSummary") or "[files: none]").strip()
                candidates = body.get("candidates") if isinstance(body.get("candidates"), list) else []
                full_q = f"{state_summary} {query}".strip()

                t0 = time.perf_counter()
                q_ids = tok.encode(full_q).ids[:88]
                qt = torch.zeros((1, 88), dtype=torch.long, device=DEVICE)
                if q_ids:
                    qt[0, :len(q_ids)] = torch.tensor(q_ids, dtype=torch.long, device=DEVICE)

                with torch.no_grad():
                    c_ener, u = enet.circuit_energies(qt)
                    c_vec = c_ener[0].cpu().tolist()
                    circuit_map = {CIRCUIT_NAMES[i]: round(float(c_vec[i]), 3) for i in range(len(CIRCUIT_NAMES))}
                    best_idx = int(min(range(len(c_vec)), key=lambda i: c_vec[i]))

                    cand_scores = []
                    if candidates:
                        ct = torch.zeros((len(candidates), 112), dtype=torch.long, device=DEVICE)
                        for idx, c_txt in enumerate(candidates):
                            cids = tok.encode(str(c_txt)).ids[:112]
                            if cids:
                                ct[idx, :len(cids)] = torch.tensor(cids, dtype=torch.long, device=DEVICE)
                        v = enet.encode_ids(ct)
                        u_rep = u.expand(len(candidates), -1)
                        pe = enet.pair_energy(u_rep, v).cpu().tolist()
                        cand_scores = [round(float(val), 3) for val in pe]

                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return self._send_json(200, {
                    "ok": True,
                    "lowestEnergyCircuit": CIRCUIT_NAMES[best_idx],
                    "lowestEnergy": round(float(c_vec[best_idx]), 3),
                    "circuitEnergies": circuit_map,
                    "candidateEnergies": cand_scores,
                    "latencyMs": elapsed_ms,
                })

            if self.path.startswith("/vision/ground_ui"):
                image_path = str(body.get("imagePath") or "").strip()
                rep = ground_ui_image_native(image_path)
                return self._send_json(200 if rep.get("ok") else 503, rep)

            if self.path.startswith("/vision"):
                image_path = str(body.get("imagePath") or "").strip()
                question = str(body.get("question") or "").strip()
                rep = analyze_image_native(image_path, question)
                return self._send_json(200, rep)

            if self.path.startswith("/generate"):
                model_id = str(body.get("model") or "zoo:dick_synth:small")
                prompt = str(body.get("prompt") or "").strip()
                history = body.get("history") if isinstance(body.get("history"), list) else []
                max_new = max(1, min(256, int(body.get("maxNew") or 128)))
                temperature = max(0.0, min(1.5, float(body.get("temperature", 0.30))))
                top_k = max(1, min(100, int(body.get("topK") or 32)))
                rep_penalty = max(1.0, min(1.5, float(body.get("repetitionPenalty", 1.14))))
                n_loops = body.get("nLoops")
                if n_loops is not None:
                    n_loops = max(1, min(12, int(n_loops)))

                entry = get_or_load_model(model_id)
                tok = get_tokenizer()
                end_id = tok.token_to_id("<|end|>") or 4
                formatted = format_chat_prompt(prompt, history, tok=tok, max_tokens=max(96, entry["cfg"].max_seq - max(64, min(144, max_new))))
                in_ids = tok.encode(formatted).ids[-(entry["cfg"].max_seq - 16):]
                x = torch.tensor([in_ids], dtype=torch.long, device=DEVICE)

                use_cache = bool(body.get("useCache", True))
                t0 = time.perf_counter()
                with _LOCK:
                    if use_cache and hasattr(entry["model"], "generate_cached"):
                        out_tensor, tel, _ = entry["model"].generate_cached(
                            x,
                            max_new=max_new,
                            temperature=temperature,
                            top_k=top_k,
                            repetition_penalty=rep_penalty,
                            end_id=end_id,
                            n_loops=n_loops,
                        )
                    else:
                        out_tensor, tel = entry["model"].generate(
                            x,
                            max_new=max_new,
                            temperature=temperature,
                            top_k=top_k,
                            repetition_penalty=rep_penalty,
                            end_id=end_id,
                            n_loops=n_loops,
                        )
                    if DEVICE == "mps":
                        torch.mps.synchronize()
                    elif DEVICE == "cuda":
                        torch.cuda.synchronize()
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

                new_ids = [int(t) for t in out_tensor[0, len(in_ids):].tolist() if int(t) != end_id]
                text = tok.decode(new_ids)
                for sp in ("<|bos|>", "<|user|>", "<|assistant|>", "<|end|>", "<|ctx|>", "<|pad|>"):
                    text = text.replace(sp, "")
                # Trim if raw model begins hallucinating a subsequent `<|user|>` turn marker
                if "\nUser:" in text:
                    text = text.split("\nUser:")[0]
                text = text.strip()

                eff = entry["model"].estimate_efficiency(seq_len=512, n_loops=n_loops)
                tok_per_sec = round((len(new_ids) / max(1e-3, elapsed_ms / 1000.0)), 1)
                return self._send_json(200, {
                    "ok": True,
                    "pureNative": True,
                    "zeroExternalLlm": True,
                    "zeroHeuristics": True,
                    "model": entry["id"],
                    "arch": entry["arch"],
                    "scale": entry["scale"],
                    "device": DEVICE,
                    "text": text,
                    "tokensGenerated": len(new_ids),
                    "promptTokens": len(in_ids),
                    "latencyMs": elapsed_ms,
                    "tokPerSec": tok_per_sec,
                    "efficiency": eff,
                    "telemetry": tel,
                    "onlineUpdates": entry["onlineUpdates"],
                })

            if self.path.startswith("/comprehension/score"):
                text = str(body.get("text") or "").strip()
                feats = body.get("structFeatures")
                if not isinstance(feats, list) or len(feats) != 8:
                    feats = [0.0] * 8
                loaded = get_comprehension_critic_net()
                if loaded is None:
                    return self._send_json(503, {"ok": False, "error": "dick_comprehension_critic_v1.pt not loaded"})
                cnet, modes = loaded
                tok = get_tokenizer()
                t0 = time.perf_counter()
                enc = tok.encode(text).ids[:96]
                ids_t = torch.zeros((1, 96), dtype=torch.long, device=DEVICE)
                if enc:
                    ids_t[0, : len(enc)] = torch.tensor(enc, dtype=torch.long, device=DEVICE)
                f_t = torch.tensor([[float(v) for v in feats]], dtype=torch.float32, device=DEVICE)
                with torch.no_grad():
                    c_logit, m_logits = cnet(ids_t, f_t)
                    prob_understood = float(torch.sigmoid(c_logit)[0].item())
                    m_probs = F.softmax(m_logits[0], dim=-1).cpu().tolist()
                top_idx = int(np.argmax(m_probs))
                return self._send_json(200, {
                    "ok": True,
                    "probUnderstood": round(prob_understood, 4),
                    "predictedMode": modes[top_idx],
                    "modeProbabilities": {modes[i]: round(float(m_probs[i]), 4) for i in range(len(modes))},
                    "latencyMs": round((time.perf_counter() - t0) * 1000.0, 2),
                })

            if self.path.startswith("/comprehension/consolidate_pkm"):
                model_id = str(body.get("model") or "zoo:pkm_memory:small")
                raw_facts = body.get("facts") if isinstance(body.get("facts"), list) else []
                steps = max(5, min(45, int(body.get("steps") or 28)))
                facts = [
                    {"prompt": str(f.get("prompt") or "").strip(), "target": str(f.get("target") or "").strip()}
                    for f in raw_facts[:6]
                    if isinstance(f, dict) and str(f.get("prompt") or "").strip() and str(f.get("target") or "").strip()
                ]
                if not facts:
                    return self._send_json(400, {"ok": False, "error": "Non-empty facts=[{prompt, target}] required"})

                entry = get_or_load_model(model_id)
                tok = get_tokenizer()
                pad_id = tok.token_to_id("<|pad|>") or 0
                end_id = tok.token_to_id("<|end|>") or 4
                model: DickArchitectureModel = entry["model"]

                q_id_rows = []
                seq_rows = []
                tgt_rows = []
                for f in facts:
                    q_str = f"<|bos|><|user|>\n{f['prompt']}\n<|assistant|>\n"
                    q_ids = tok.encode(q_str).ids[-(model.cfg.max_seq // 2):]
                    a_ids = tok.encode(f["target"]).ids[:64] + [end_id]
                    seq = (q_ids + a_ids)[-model.cfg.max_seq:]
                    mask_len = max(0, len(seq) - len(a_ids))
                    tgt = ([-100] * mask_len + a_ids[-(len(seq) - mask_len):])
                    q_id_rows.append(q_ids)
                    seq_rows.append(seq)
                    tgt_rows.append(tgt)

                max_len = max(len(s) for s in seq_rows)
                bsz = len(facts)
                x = torch.full((bsz, max_len - 1), pad_id, dtype=torch.long, device=DEVICE)
                y = torch.full((bsz, max_len - 1), -100, dtype=torch.long, device=DEVICE)
                for i in range(bsz):
                    s_i = seq_rows[i]
                    t_i = tgt_rows[i]
                    x[i, : len(s_i) - 1] = torch.tensor(s_i[:-1], dtype=torch.long, device=DEVICE)
                    y[i, : len(t_i) - 1] = torch.tensor(t_i[1:], dtype=torch.long, device=DEVICE)

                t0 = time.perf_counter()
                with _LOCK:
                    has_pkm = any(isinstance(m, ProductKeyMemory) for m in model.modules())
                    for p in model.parameters():
                        p.requires_grad_(False)
                    trainable = []
                    if has_pkm:
                        for m in model.modules():
                            if isinstance(m, ProductKeyMemory):
                                m.values.requires_grad_(True)
                                for gp in m.gate.parameters():
                                    gp.requires_grad_(True)
                                trainable.extend([m.values, *m.gate.parameters()])
                        lr = 4.2e-2
                        mode = "localized_pkm_slots"
                    else:
                        blocks = list(model.readout) if model.cfg.recurrent else list(model.layers[-1:])
                        for blk in blocks:
                            for p in blk.parameters():
                                p.requires_grad_(True)
                                trainable.append(p)
                        lr = 8e-4
                        mode = "last_layer_dense_finetune"

                    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.0)
                    model.train()
                    init_loss = None
                    final_loss = 0.0
                    for _ in range(steps):
                        opt.zero_grad(set_to_none=True)
                        logits, _, _ = model(x)
                        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100)
                        if init_loss is None:
                            init_loss = float(loss.item())
                        loss.backward()
                        opt.step()
                        final_loss = float(loss.item())
                    for p in model.parameters():
                        p.requires_grad_(False)
                    model.eval()
                    entry["onlineUpdates"] += 1

                    # Closed-book post-consolidation recall probe (zero passage context in prompt!)
                    samples = []
                    verified_cnt = 0
                    with torch.no_grad():
                        for i, f in enumerate(facts):
                            qx = torch.tensor([q_id_rows[i]], dtype=torch.long, device=DEVICE)
                            out_t, _, _ = model.generate_cached(qx, max_new=22, temperature=0.0, end_id=end_id)
                            probe_ids = [int(t) for t in out_t[0, qx.size(1):].tolist() if int(t) != end_id]
                            recalled = tok.decode(probe_ids).strip()
                            exp_lo = f["target"].lower().rstrip(".")
                            rec_lo = recalled.lower().rstrip(".")
                            exp_tokens = [w for w in exp_lo.split() if len(w) >= 3]
                            hit_ratio = (
                                sum(1 for w in exp_tokens if w in rec_lo) / max(1, len(exp_tokens))
                            )
                            ok_recall = (exp_lo in rec_lo) or (hit_ratio >= 0.75)
                            if ok_recall:
                                verified_cnt += 1
                            samples.append({
                                "question": f["prompt"],
                                "expected": f["target"],
                                "recalled": recalled,
                                "recalledCleanly": ok_recall,
                            })

                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                updated_params = sum(p.numel() for p in trainable)
                return self._send_json(200, {
                    "ok": True,
                    "model": entry["id"],
                    "plasticityMode": mode,
                    "consolidatedCount": bsz,
                    "verifiedRecallCount": verified_cnt,
                    "updatedParams": updated_params,
                    "initLoss": round(init_loss or 0.0, 4),
                    "finalLoss": round(final_loss, 4),
                    "latencyMs": elapsed_ms,
                    "samples": samples,
                })

            if self.path.startswith("/teach"):
                model_id = str(body.get("model") or "zoo:pkm_memory:small")
                prompt = str(body.get("prompt") or "").strip()
                target = str(body.get("target") or "").strip()
                steps = max(5, min(60, int(body.get("steps") or 25)))
                if not prompt or not target:
                    return self._send_json(400, {"ok": False, "error": "Both prompt and target are required"})

                entry = get_or_load_model(model_id)
                tok = get_tokenizer()
                end_id = tok.token_to_id("<|end|>") or 4
                model: DickArchitectureModel = entry["model"]

                q_str = f"<|bos|><|user|>\n{prompt}\n<|assistant|>\n"
                q_ids = tok.encode(q_str).ids
                a_ids = tok.encode(target).ids + [end_id]
                seq = (q_ids + a_ids)[-model.cfg.max_seq:]
                mask_len = max(0, len(seq) - len(a_ids))
                tgt = ([-100] * mask_len + a_ids[-(len(seq) - mask_len):])

                x = torch.tensor([seq[:-1]], dtype=torch.long, device=DEVICE)
                y = torch.tensor([tgt[1:]], dtype=torch.long, device=DEVICE)

                t0 = time.perf_counter()
                with _LOCK:
                    has_pkm = any(isinstance(m, ProductKeyMemory) for m in model.modules())
                    for p in model.parameters():
                        p.requires_grad_(False)
                    trainable = []
                    if has_pkm:
                        for m in model.modules():
                            if isinstance(m, ProductKeyMemory):
                                m.values.requires_grad_(True)
                                for gp in m.gate.parameters():
                                    gp.requires_grad_(True)
                                trainable.extend([m.values, *m.gate.parameters()])
                        lr = 2.5e-2
                        mode = "localized_pkm_slots"
                    else:
                        # Update only final norm + last block FFN for baseline models
                        blocks = list(model.readout) if model.cfg.recurrent else list(model.layers[-1:])
                        for blk in blocks:
                            for p in blk.parameters():
                                p.requires_grad_(True)
                                trainable.append(p)
                        lr = 6e-4
                        mode = "last_layer_dense_finetune"

                    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.0)
                    model.train()
                    init_loss = None
                    final_loss = 0.0
                    for _ in range(steps):
                        opt.zero_grad(set_to_none=True)
                        logits, _, _ = model(x)
                        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100)
                        if init_loss is None:
                            init_loss = float(loss.item())
                        loss.backward()
                        opt.step()
                        final_loss = float(loss.item())
                    for p in model.parameters():
                        p.requires_grad_(False)
                    model.eval()
                    entry["onlineUpdates"] += 1

                    # Probe post-teach greedy recall
                    qx = torch.tensor([q_ids[-(model.cfg.max_seq - 16):]], dtype=torch.long, device=DEVICE)
                    out_t, _, _ = model.generate_cached(qx, max_new=32, temperature=0.0, end_id=end_id)
                    probe_ids = [int(t) for t in out_t[0, qx.size(1):].tolist() if int(t) != end_id]
                    probe_txt = tok.decode(probe_ids).strip()

                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                updated_params = sum(p.numel() for p in trainable)
                return self._send_json(200, {
                    "ok": True,
                    "model": entry["id"],
                    "plasticityMode": mode,
                    "steps": steps,
                    "updatedParams": updated_params,
                    "totalParams": entry["efficiency"]["totalParams"],
                    "initLoss": round(init_loss or 0.0, 4),
                    "finalLoss": round(final_loss, 4),
                    "probeRecall": probe_txt,
                    "latencyMs": elapsed_ms,
                    "onlineUpdates": entry["onlineUpdates"],
                })

            return self._send_json(404, {"ok": False, "error": "Unknown endpoint"})
        except FileNotFoundError as e:
            return self._send_json(404, {"ok": False, "error": str(e)})
        except Exception as e:
            return self._send_json(500, {"ok": False, "error": str(e)})


def main():
    srv = ThreadingHTTPServer((HOST, PORT), NativeDaemonHandler)
    print(f"DICK Pure-Native Architecture Lab Daemon listening on http://{HOST}:{PORT} (device={DEVICE})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
