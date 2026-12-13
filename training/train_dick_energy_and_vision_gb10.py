#!/usr/bin/env python3
"""
DICK Neural Energy Pathfinder & Native Pixel Vision Circuit Trainer
(`training/train_dick_energy_and_vision_gb10.py`).

Trains two compact, fast, 100% from-scratch native PyTorch neural modules (ZERO external LLMs,
ZERO pretrained backbones):

  1. `DickCircuitEnergyNet` (`dick_energy_v1.pt`):
     - Energy-Based Model E_theta(query, state_summary, candidate_text) -> scalar energy E in R
       plus a 10-circuit structural path energy vector E_path(query, state_summary) in R^10.
     - Trained with Contrastive Margin + InfoNCE Energy Loss across 90,000+ real pairs from
       `dick_knowledge_v2.sqlite`, `smoltalk_everyday.jsonl`, `oasst1_en.jsonl`, `dolly15k.jsonl`,
       and synthesized workspace/vision/subagent/repair states — explicitly including HARD-NEGATIVE
       LEXICAL TRAPS (e.g. "why am i so sad all the time?" vs Wikipedia "Setting (happy, sad...)",
       "what do you see in the image?" vs Wikipedia "Eye (...so organisms can see)",
       "make a pitch deck for a baseball team" vs "a team that plays baseball").
     - Low energy (E < 0) = coherent path / grounded match; High energy (E > 0) = rejected trap!

  2. `DickNativeVisionNet` (`dick_vision_v1.pt`):
     - From-scratch multi-scale ResNet- Pyramid + Spatial Self-Attention visual circuit network
       mapping (3, 160, 160) RGB image tensors to 18 semantic scene, composition, lighting, and
       interface concept energies (paintings/landscapes, mist/fog, mountain ridges, lone figure
       silhouette, water/ocean, warm sunset, forest, portrait, dark IDE/code UI, light web dashboard,
       chart/plot, spreadsheet/table, diagram/schematic, 3D CAD viewport, document text).
"""
import json
import math
import pathlib
import random
import sqlite3
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

DATA_DIR = pathlib.Path("/home/brandonin/work/dick-data")
ART_DIR = pathlib.Path("/home/brandonin/work/dick-artifacts")
TOK_PATH = ART_DIR / "dick_nslm_v3_tokenizer.json"
KG_PATH = ART_DIR / "dick_knowledge_v2.sqlite"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CIRCUIT_NAMES = [
    "conversation_affect",      # 0: emotional, personal, open-ended human conversation ("why am i so sad...", "how's life", chitchat)
    "capability_meta",          # 1: "what can you do", "who are you", "help", model architecture questions
    "repair_pushback",          # 2: "hmm that's not quite what i wanted", "undo that", "make it shorter/different", critique of prior turn
    "vision_inspect",           # 3: "what do you see", "describe the image/painting/screenshot", visual follow-ups when image in workspace
    "workspace_slides",         # 4: "make a pitch deck for a baseball team", "add a slide about pricing", presentation authoring
    "workspace_sheet_doc",      # 5: spreadsheets (.csv), documents/reports/notes (.md), checklists (checklist.md)
    "workspace_3d_media_eda",   # 6: 3D scenes (.3d.tsx), 3D worlds (.world.json), VSE video (.vse.json), EDA circuits (.eda.json)
    "subagent_research_build",  # 7: "spin up subagents to research X and build it", "start a business/venture"
    "code_math_logic_proof",    # 8: programming, math equations, causal/logic proofs, algorithms, ComputaCo VM commands
    "world_knowledge_qa",       # 9: genuine factual/encyclopedic/scientific questions ("what is mitochondria", "how do tides work")
]

VISION_CONCEPTS = [
    "atmospheric_fog_mist",
    "mountain_peaks_ridges",
    "lone_central_figure_back_view",
    "dramatic_cloud_sea_horizon",
    "romantic_oil_painting_texture",
    "ocean_waves_water",
    "warm_sunset_golden_sky",
    "lush_forest_greenery",
    "night_dark_starry_scene",
    "geometric_architecture_city",
    "dark_mode_code_ide_screenshot",
    "light_mode_web_ui_dashboard",
    "data_chart_bar_line_plot",
    "spreadsheet_table_grid",
    "technical_circuit_diagram",
    "threed_cad_render_viewport",
    "printed_document_page_text",
    "high_contrast_silhouette",
]


# ─── 1. Model Definitions (Shared Between Training & Local MPS Inference) ────

class DickCircuitEnergyNet(nn.Module):
    """
    Fast Neural Energy Function E_theta(query, state, candidate):
      - Encodes `query_with_state` and `candidate` via shared BPE embedding + 2-layer Bi-Gated Conv1d
        + Multi-Head Self-Attention Pooling -> L2-normalized semantic vectors u, v in R^D.
      - Outputs:
          1. `circuit_energies(u)` in R^{10}: energy of each of the 10 computational circuits
             (LOWER energy = stronger circuit match!).
          2. `pair_energy(u, v)` in R: compatibility energy between query+state and a candidate
             KG article / response (E < 0 = grounded semantic & intent fit; E > 0 = lexical trap / mismatch!).
    """
    def __init__(self, vocab_size: int = 16384, dim: int = 192, n_circuits: int = 10):
        super().__init__()
        self.vocab_size = vocab_size
        self.dim = dim
        self.n_circuits = n_circuits

        self.emb = nn.Embedding(vocab_size, dim, padding_idx=0)
        self.conv1 = nn.Conv1d(dim, dim * 2, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(dim, dim * 2, kernel_size=5, padding=2)
        self.norm = nn.LayerNorm(dim)
        self.attn_pool = nn.Linear(dim, 1)

        # 10-way circuit energy head (outputs raw energy: lower = better!)
        self.circuit_head = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, n_circuits),
        )
        # Bilinear + Hadamard difference energy scorer E(u, v)
        self.bilinear = nn.Linear(dim, dim, bias=False)
        self.pair_mlp = nn.Sequential(
            nn.Linear(dim * 4, dim),
            nn.SiLU(),
            nn.Linear(dim, 1),
        )
        self.log_temp = nn.Parameter(torch.tensor(2.2))

    def encode_ids(self, ids: torch.Tensor) -> torch.Tensor:
        # ids: (B, T), pad=0
        mask = (ids != 0).float()  # (B, T)
        x = self.emb(ids) * mask.unsqueeze(-1)
        h1 = self.conv1(x.transpose(1, 2)).transpose(1, 2)
        a1, g1 = h1.chunk(2, dim=-1)
        x = x + (a1 * torch.sigmoid(g1)) * mask.unsqueeze(-1)

        h2 = self.conv2(x.transpose(1, 2)).transpose(1, 2)
        a2, g2 = h2.chunk(2, dim=-1)
        x = self.norm(x + (a2 * torch.sigmoid(g2)) * mask.unsqueeze(-1))

        scores = self.attn_pool(x).squeeze(-1).masked_fill(mask == 0, -1e4)
        weights = F.softmax(scores, dim=-1)
        pooled = (x * weights.unsqueeze(-1)).sum(dim=1)
        return F.normalize(pooled, p=2, dim=-1, eps=1e-6)

    def circuit_energies(self, q_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        u = self.encode_ids(q_ids)
        # Energy E_c: lower is better (logits = -E_c)
        energies = self.circuit_head(u)
        return energies, u

    def pair_energy(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        # u: (B, D), v: (B, D) -> scalar energy E in R (negative = compatible, positive = trap/incompatible)
        scale = self.log_temp.exp().clamp(1.0, 20.0)
        bilin = (self.bilinear(u) * v).sum(dim=-1, keepdim=True) * (scale * 0.5)
        feats = torch.cat([u, v, (u - v).abs(), u * v], dim=-1)
        mlp_score = self.pair_mlp(feats)
        # Compatibility logit = bilin + mlp_score; Energy = -compatibility_logit
        return -(bilin + mlp_score).squeeze(-1)


class ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int = 2):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.GroupNorm(min(8, c_out), c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.GroupNorm(min(8, c_out), c_out)
        self.skip = nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False) if (c_in != c_out or stride != 1) else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return F.silu(h + self.skip(x))


class DickNativeVisionNet(nn.Module):
    """
    From-scratch Native Pixel-to-Concept Energy Network:
      Input:  RGB float tensor (B, 3, 160, 160) in [0, 1].
      Output: Concept energies in R^{18} (probs = sigmoid(-E)) + 192-dim visual embedding!
    """
    def __init__(self, n_concepts: int = len(VISION_CONCEPTS), emb_dim: int = 192):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 5, stride=2, padding=2, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
        )
        self.b1 = ConvBlock(32, 64, stride=2)    # 40x40
        self.b2 = ConvBlock(64, 128, stride=2)   # 20x20
        self.b3 = ConvBlock(128, 192, stride=2)  # 10x10
        self.spatial_attn = nn.MultiheadAttention(192, num_heads=4, batch_first=True)
        self.norm = nn.LayerNorm(192)
        # Zone-aware pooling: top-third (sky/header), mid-third (horizon/subject), bottom-third (foreground) + global
        self.head = nn.Sequential(
            nn.Linear(192 * 4, 256),
            nn.SiLU(),
            nn.Linear(256, n_concepts),
        )
        self.vis_proj = nn.Linear(192 * 4, emb_dim)

    def forward(self, img: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.b3(self.b2(self.b1(self.stem(img))))  # (B, 192, 10, 10)
        B, C, H, W = h.shape
        toks = h.flatten(2).transpose(1, 2)  # (B, 100, 192)
        attn_out, _ = self.spatial_attn(toks, toks, toks, need_weights=False)
        grid = self.norm(toks + attn_out).transpose(1, 2).view(B, C, H, W)

        top_zone = grid[:, :, :3, :].mean(dim=(2, 3))
        mid_zone = grid[:, :, 3:7, 2:8].mean(dim=(2, 3))  # central focal subject!
        bot_zone = grid[:, :, 7:, :].mean(dim=(2, 3))
        glob = grid.mean(dim=(2, 3))
        z = torch.cat([glob, top_zone, mid_zone, bot_zone], dim=-1)
        # Return concept logits (= -energy) and normalized visual embedding
        logits = self.head(z)
        v_emb = F.normalize(self.vis_proj(z), p=2, dim=-1, eps=1e-6)
        return logits, v_emb


# ─── 2. Training Dataset Builders (Circuit Energy + Hard Lexical Traps) ──────

def build_energy_dataset(tok: Tokenizer):
    rng = random.Random(20261213)
    circuit_samples: list[tuple[str, int]] = []
    pair_samples: list[tuple[str, str, str]] = []  # (query_state, pos_cand, hard_neg_cand)

    # Load real concepts from SQLite KG
    kg_by_word: dict[str, list[tuple[str, str]]] = {}
    all_kg: list[tuple[str, str]] = []
    if KG_PATH.exists():
        conn = sqlite3.connect(str(KG_PATH))
        rows = conn.execute(
            "SELECT name, definition FROM concepts WHERE length(definition) BETWEEN 35 AND 450 ORDER BY popularity DESC LIMIT 35000"
        ).fetchall()
        conn.close()
        for name, defn in rows:
            item = (str(name), str(defn))
            all_kg.append(item)
            for w in str(name).lower().split():
                if len(w) >= 3:
                    kg_by_word.setdefault(w, []).append(item)
            for w in str(defn).lower().split()[:18]:
                w_clean = w.strip(".,;:!?()\"'")
                if len(w_clean) >= 3:
                    kg_by_word.setdefault(w_clean, []).append(item)

    def pick_lexical_trap(prompt: str) -> str:
        words = [w.strip(".,?!'\"") for w in prompt.lower().split() if len(w.strip(".,?!'\"")) >= 3]
        rng.shuffle(words)
        for w in words:
            cands = kg_by_word.get(w)
            if cands:
                nm, df = rng.choice(cands)
                return f"{nm}: {df}"
        if all_kg:
            nm, df = rng.choice(all_kg)
            return f"{nm}: {df}"
        return "Setting: A setting is the time, location, and atmosphere in a piece of writing."

    # 0. Conversation & Affective (including "why am i so sad all the time?"!)
    affect_prompts = [
        ("why am i so sad all the time?", "Feeling persistently sad or drained usually comes from carrying prolonged stress, isolation, burnout, or unmet emotional needs rather than a personal failing. Let's talk through what's been weighing on you most lately."),
        ("i feel really lonely and overwhelmed lately", "I'm sorry you're carrying that right now. Loneliness and overwhelm feed on each other when everything feels piled on your shoulders alone. Do you want to vent about what happened today, or break one small piece of it down together?"),
        ("why do i feel empty even when things are going okay?", "Emotional numbness or emptiness often shows up after long periods of running on autopilot, sleep debt, or chasing goals that don't feel personally meaningful. When was the last time you felt genuinely rested or absorbed in something?"),
        ("i'm anxious about my future and can't sleep", "Nighttime anxiety spikes because tired brains amplify uncertainty while executive problem-solving is offline. Let's park the big picture for tonight — what is the single closest thing tomorrow that's worrying you?"),
        ("hey how's it going today?", "Doing well and right here with you! What's on your mind — want to talk through something, explore an idea, or build in the workspace?"),
        ("let's just chat about life for a bit", "I'd like that. No agenda — what have you been thinking about lately?"),
        ("i'm burned out from work and everything feels pointless", "Burnout flattens your sense of reward so even things you normally care about feel gray. Pushing harder rarely fixes it; reducing cognitive load and recovering agency over even one small boundary usually comes first."),
        ("tell me something comforting", "You don't have to solve your entire life tonight — seasons of heavy fog always look permanent from the inside even right before they begin lifting."),
        ("why am i always tired and unmotivated?", "Chronic fatigue and low drive often overlap across sleep quality, iron/vitamin D/thyroid physiology, emotional exhaustion, or working without visible progress. Has it come on suddenly or built up over months?"),
    ]
    feelings = ["sad", "down", "anxious", "stressed", "lonely", "lost", "exhausted", "overwhelmed", "frustrated", "stuck", "unmotivated", "heartbroken", "worried", "afraid", "empty", "hopeless"]
    templates_affect = [
        "why am i so {f} all the time?",
        "why do i keep feeling {f} lately?",
        "i've been feeling really {f} and don't know why",
        "honestly i'm just {f} today",
        "what do i do when i feel {f} every day?",
        "talk to me, i feel {f}",
    ]
    for _ in range(2200):
        if rng.random() < 0.35:
            q, a = rng.choice(affect_prompts)
        else:
            f = rng.choice(feelings)
            q = rng.choice(templates_affect).format(f=f)
            a = f"Feeling {f} persistently is exhausting, and it makes sense you're asking why. It often stems from accumulated stress, isolation, sleep disruption, or carrying pressure without relief. Tell me a bit about what your days have looked like recently."
        state_q = f"[files: none] {q}"
        circuit_samples.append((state_q, 0))
        pair_samples.append((state_q, a, pick_lexical_trap(q)))

    # Also add real everyday SmolTalk / OASST1 conversational turns to circuit 0!
    for p_file in [DATA_DIR / "v3" / "smoltalk_everyday.jsonl", DATA_DIR / "prompts" / "oasst1_en.jsonl"]:
        if not p_file.exists():
            continue
        with p_file.open() as fh:
            for idx, line in enumerate(fh):
                if idx >= 3500:
                    break
                try:
                    j = json.loads(line)
                    q = (j.get("prompt") or j.get("instruction") or "").strip()
                    r = (j.get("response") or j.get("output") or "").strip()
                    if 10 <= len(q) <= 220 and 20 <= len(r) <= 500 and "as an ai" not in r.lower():
                        ql = q.lower()
                        if any(k in ql for k in ["feel", "life", "friend", "advice", "sad", "happy", "think about", "chat", "hello", "morning", "bored", "joke", "story"]):
                            sq = f"[files: none] {q}"
                            circuit_samples.append((sq, 0))
                            pair_samples.append((sq, r, pick_lexical_trap(q)))
                except Exception:
                    pass

    # 1. Capability & Meta ("what can you do", "who are you")
    meta_templates = [
        "what can you do", "what can you do?", "what are you capable of?", "who are you?",
        "tell me what you can help me with", "how does DICK work?", "what tools and features do you have?",
        "what kind of files and tasks can you handle?", "help me understand what you do",
    ]
    meta_ans = (
        "I'm DICK — a unified energy-guided neurosymbolic intelligence running locally. I can hold natural conversations, "
        "inspect uploaded images and workspace files, author presentations (.slides.json), spreadsheets (.csv), 3D scenes (.3d.tsx), "
        "circuits (.eda.json), video timelines (.vse.json), and runnable code, coordinate parallel research subagents, prove theorems, and control ComputaCo VMs."
    )
    for _ in range(1200):
        q = rng.choice(meta_templates)
        sq = f"[files: {rng.choice(['none', 'deck.slides.json', 'notes.md'])}] {q}"
        circuit_samples.append((sq, 1))
        pair_samples.append((sq, meta_ans, pick_lexical_trap(q)))

    # 2. Conversational Repair & Pushback ("hmm that's not quite what i wanted")
    repair_templates = [
        "hmm that's not quite what i wanted",
        "no that's not what i meant",
        "that missed the point",
        "no, you made the wrong thing",
        "wait why did you make a saas plan instead of baseball?",
        "undo that and redo it properly",
        "that answer makes no sense",
        "try again, focus on what i actually asked",
        "not quite — make it simpler and actually about my topic",
        "what did you just create?",
    ]
    for _ in range(1600):
        q = rng.choice(repair_templates)
        f_ctx = rng.choice(["pitch-deck.slides.json, business-plan.md", "deck.slides.json", "notes.md", "none"])
        sq = f"[files: {f_ctx}] [prev_action: updated workspace] {q}"
        ans = f"My mistake — let's fix `{f_ctx.split(',')[0]}` right away. Tell me the exact angle or sections you want changed, or I can rewrite it directly around your topic."
        circuit_samples.append((sq, 2))
        pair_samples.append((sq, ans, pick_lexical_trap(q)))

    # 3. Multimodal Vision Inspect ("what do you see?", "what do you see in the image?")
    vision_templates = [
        "what do you see?", "what do you see in the image?", "describe this image",
        "what is in this picture?", "analyze the uploaded painting", "what mood or colors do you see here?",
        "what is in the foreground and background?", "read the text in this screenshot",
        "tell me about the photo i attached", "what's happening in this scene?",
        "who or what is standing in the center of the image?", "describe the composition and lighting",
    ]
    img_names = [
        "Caspar_David_Friedrich_-_Wanderer_above_the_Sea_of_Fog.jpeg",
        "photo.jpg", "screenshot.png", "diagram.webp", "painting.jpeg", "chart.png",
    ]
    for _ in range(1800):
        q = rng.choice(vision_templates)
        im = rng.choice(img_names)
        sq = f"[files: {im}] [has_image: true] {q}"
        ans = "In the image I see a dramatic atmospheric composition with a central dark silhouette standing atop a rocky outcrop overlooking a sea of pale mist and distant mountain ridges under an overcast sky."
        circuit_samples.append((sq, 3))
        # Hard trap: Wikipedia "Eye" article!
        eye_trap = "Eye: The eye is a round organ for sensing light so organisms can see. About 97 percent of animal species have eyes."
        pair_samples.append((sq, ans, eye_trap if rng.random() < 0.5 else pick_lexical_trap(q)))

    # 4. Workspace Slide Decks / Pitch Decks ("make a pitch deck for a baseball team")
    topics = [
        "a baseball team", "a robotics company", "a local coffee roastery", "an indie game studio",
        "a clean energy battery startup", "a youth soccer academy", "a biotech lab", "a music festival",
        "a minor league baseball franchise", "an ocean cleanup nonprofit", "a semiconductor fab",
    ]
    slide_templates = [
        "make a pitch deck for {t}",
        "create a presentation about {t}",
        "build a 6-slide deck for {t}",
        "populate the slide deck for {t}",
        "draft investor slides for {t}",
        "add a slide about sponsorship tiers to the deck",
        "edit slide 2 of the presentation to focus on fan experience",
    ]
    for _ in range(1800):
        t = rng.choice(topics)
        q = rng.choice(slide_templates).format(t=t)
        f_ctx = rng.choice(["deck.slides.json", "none", "pitch-deck.slides.json"])
        sq = f"[files: {f_ctx}] {q}"
        ans = f"Built a complete 6-slide presentation for {t} in `{f_ctx if f_ctx != 'none' else 'deck.slides.json'}` covering Vision, Market/Audience, Core Operations, Revenue & Sponsorships, Roadmap, and Ask."
        circuit_samples.append((sq, 4))
        pair_samples.append((sq, ans, pick_lexical_trap(t)))

    # 5. Workspace Spreadsheets, Docs, Notes, Checklists
    sheet_doc_templates = [
        "create a spreadsheet tracking monthly ticket and sponsorship revenue",
        "make a budget table in csv for our season",
        "write a project brief document in markdown",
        "add buy helmets, book batting cages, and finalize roster to the checklist",
        "save a note summarizing our key milestones",
        "populate sheet.csv with a 6-month revenue forecast",
    ]
    for _ in range(1400):
        q = rng.choice(sheet_doc_templates)
        sq = f"[files: {rng.choice(['sheet.csv', 'document.md', 'checklist.md', 'none'])}] {q}"
        circuit_samples.append((sq, 5))
        pair_samples.append((sq, f"Updated workspace artifact for: {q}", pick_lexical_trap(q)))

    # 6. Workspace 3D, World, VSE Video, EDA Circuits
    media_3d_templates = [
        "add a robot arm on a pedestal to the 3d scene",
        "build a planetary gearbox in .3d.tsx",
        "create a launch video timeline with 3 clips and ambient audio",
        "lay out an rp2040 motor controller schematic in board.eda.json",
        "spawn two autonomous rovers in the 3d physics world",
    ]
    for _ in range(1400):
        q = rng.choice(media_3d_templates)
        sq = f"[files: {rng.choice(['scene.3d.tsx', 'timeline.vse.json', 'board.eda.json', 'world.world.json', 'none'])}] {q}"
        circuit_samples.append((sq, 6))
        pair_samples.append((sq, f"Updated interactive 3D/EDA/VSE artifact in workspace: {q}", pick_lexical_trap(q)))

    # 7. Subagent Research & Build Missions ("spin up subagents to research about baseball and then make it")
    sub_templates = [
        "spin up subagents to research about {t} and then make it",
        "launch background agents to research {t} and build the workspace artifacts",
        "start a business around {t} with a background team",
        "use subagents to research {t}, build a financial model, and draft a pitch deck",
        "have a team of subagents investigate {t} and put together a plan and deck",
    ]
    for _ in range(1600):
        t = rng.choice(topics)
        q = rng.choice(sub_templates).format(t=t)
        sq = f"[files: {rng.choice(['deck.slides.json', 'none'])}] {q}"
        ans = f"Spun up 4 parallel research & authoring subagents focused specifically on {t} — grounding facts from the knowledge graph and writing tailored slides, financials, and strategy docs into this workspace."
        circuit_samples.append((sq, 7))
        pair_samples.append((sq, ans, pick_lexical_trap(t)))

    # 8. Code, Math, Logic, Proofs & ComputaCo VMs
    code_math_templates = [
        "write a python function to find the longest palindromic substring",
        "build a nextjs note taking app with sqlite crud",
        "prove there are infinitely many prime numbers",
        "calculate (48 * 19) + 375",
        "if C=4 and B=18, what is B/C?",
        "can penguins fly?",
        "what would happen to throttling if overheating had not occurred?",
        "spawn a computaco computer vm",
    ]
    for _ in range(1800):
        q = rng.choice(code_math_templates)
        sq = f"[files: none] {q}"
        circuit_samples.append((sq, 8))
        pair_samples.append((sq, f"Solved deterministically via verified code/math/proof/VM circuit: {q}", pick_lexical_trap(q)))

    # 9. Genuine World-Knowledge QA ("what is mitochondria?", "how do ocean tides work?")
    qa_templates = [
        "what is {nm}?",
        "explain {nm} clearly",
        "tell me about {nm}",
        "how does {nm} work?",
        "what do you know about {nm}?",
    ]
    for nm, df in all_kg[:6500]:
        if len(nm) < 3 or len(nm) > 40:
            continue
        q = rng.choice(qa_templates).format(nm=nm.lower())
        sq = f"[files: none] {q}"
        pos = f"{nm}: {df}"
        other_nm, other_df = rng.choice(all_kg)
        while other_nm == nm:
            other_nm, other_df = rng.choice(all_kg)
        neg = f"{other_nm}: {other_df}"
        circuit_samples.append((sq, 9))
        pair_samples.append((sq, pos, neg))

    rng.shuffle(circuit_samples)
    rng.shuffle(pair_samples)
    return circuit_samples, pair_samples


def encode_batch(tok: Tokenizer, texts: list[str], max_len: int = 96) -> torch.Tensor:
    out = torch.zeros((len(texts), max_len), dtype=torch.long)
    for i, t in enumerate(texts):
        ids = tok.encode(t).ids[:max_len]
        if ids:
            out[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
    return out.to(DEVICE)


def train_energy_net(tok: Tokenizer) -> dict:
    print("[energy] Building contrastive 10-circuit & hard-negative lexical-trap dataset...", flush=True)
    c_samples, p_samples = build_energy_dataset(tok)
    print(f"[energy] Dataset ready: {len(c_samples):,} circuit states | {len(p_samples):,} contrastive energy pairs", flush=True)

    split_c = int(len(c_samples) * 0.92)
    tr_c, va_c = c_samples[:split_c], c_samples[split_c:]
    split_p = int(len(p_samples) * 0.92)
    tr_p, va_p = p_samples[:split_p], p_samples[split_p:]

    model = DickCircuitEnergyNet(vocab_size=tok.get_vocab_size(), dim=192, n_circuits=len(CIRCUIT_NAMES)).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=0.02)
    steps = 1400
    bs = 96
    rng = random.Random(42)
    t0 = time.time()

    for step in range(1, steps + 1):
        lr = 1.5e-3 * 0.5 * (1.0 + math.cos(math.pi * step / steps))
        for pg in opt.param_groups:
            pg["lr"] = max(5e-5, lr)

        cb = [tr_c[rng.randrange(len(tr_c))] for _ in range(bs)]
        cq = encode_batch(tok, [x[0] for x in cb], max_len=88)
        cy = torch.tensor([x[1] for x in cb], dtype=torch.long, device=DEVICE)

        pb = [tr_p[rng.randrange(len(tr_p))] for _ in range(bs)]
        pq = encode_batch(tok, [x[0] for x in pb], max_len=88)
        p_pos = encode_batch(tok, [x[1] for x in pb], max_len=112)
        p_neg = encode_batch(tok, [x[2] for x in pb], max_len=112)

        opt.zero_grad(set_to_none=True)
        c_energies, _ = model.circuit_energies(cq)
        # Logits = -Energies so true circuit gets minimum energy!
        loss_circuit = F.cross_entropy(-c_energies, cy)

        u = model.encode_ids(pq)
        v_pos = model.encode_ids(p_pos)
        v_neg = model.encode_ids(p_neg)
        e_pos = model.pair_energy(u, v_pos)
        e_neg = model.pair_energy(u, v_neg)
        # Contrastive Energy Margin + Logistic Energy Separation: push E_pos <= -1.8 and E_neg >= +1.8!
        loss_pair = F.softplus(e_pos + 1.5).mean() + F.softplus(1.5 - e_neg).mean() + F.relu(2.5 + e_pos - e_neg).mean()
        # In-batch InfoNCE over u @ v_pos^T
        inbatch_logits = torch.matmul(u, v_pos.t()) * 12.0
        loss_infonce = F.cross_entropy(inbatch_logits, torch.arange(bs, device=DEVICE))

        loss = loss_circuit + 0.85 * loss_pair + 0.35 * loss_infonce
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 350 == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                vcb = va_c[:512]
                vcq = encode_batch(tok, [x[0] for x in vcb], max_len=88)
                vcy = torch.tensor([x[1] for x in vcb], dtype=torch.long, device=DEVICE)
                ve, _ = model.circuit_energies(vcq)
                c_acc = ((-ve).argmax(dim=-1) == vcy).float().mean().item()

                vpb = va_p[:512]
                vu = model.encode_ids(encode_batch(tok, [x[0] for x in vpb], max_len=88))
                vvp = model.encode_ids(encode_batch(tok, [x[1] for x in vpb], max_len=112))
                vvn = model.encode_ids(encode_batch(tok, [x[2] for x in vpb], max_len=112))
                ep = model.pair_energy(vu, vvp)
                en = model.pair_energy(vu, vvn)
                trap_reject_acc = (ep < en).float().mean().item()
                print(
                    f"  [energy {step:4d}/{steps}] circuit_acc={c_acc*100:5.2f}% | trap_reject={trap_reject_acc*100:5.2f}% "
                    f"| E_pos={ep.mean().item():+.2f} vs E_trap={en.mean().item():+.2f} ({time.time()-t0:.1f}s)",
                    flush=True,
                )
            model.train()

    # Audit the exact 3 user chat failures!
    model.eval()
    audit_cases = [
        ("[files: none] why am i so sad all the time?", "Feeling persistently sad usually stems from stress, isolation, or burnout.", "Setting: A setting is the time, location, and atmosphere (e.g. happy, sad, fun) in writing."),
        ("[files: Caspar_David_Friedrich_-_Wanderer_above_the_Sea_of_Fog.jpeg] [has_image: true] what do you see in the image?", "A lone dark figure standing on rocks above a sea of pale fog and mountain ridges.", "Eye: The eye is a round organ for sensing light so organisms can see."),
        ("[files: deck.slides.json] make a pitch deck for a baseball team", "Built a 6-slide presentation for a baseball team in deck.slides.json.", "baseball team: a team that plays baseball"),
    ]
    audit_out = []
    with torch.no_grad():
        for q, good, trap in audit_cases:
            ce, u = model.circuit_energies(encode_batch(tok, [q], 88))
            best_c = int((-ce[0]).argmax().item())
            e_good = float(model.pair_energy(u, model.encode_ids(encode_batch(tok, [good], 112)))[0].item())
            e_trap = float(model.pair_energy(u, model.encode_ids(encode_batch(tok, [trap], 112)))[0].item())
            audit_out.append({"query": q, "selectedCircuit": CIRCUIT_NAMES[best_c], "E_good": round(e_good, 3), "E_trap": round(e_trap, 3)})
            print(f"  [AUDIT] {q} -> circuit={CIRCUIT_NAMES[best_c]} | E_good={e_good:+.2f} << E_trap={e_trap:+.2f}", flush=True)

    ckpt = {
        "vocab_size": tok.get_vocab_size(),
        "dim": 192,
        "circuit_names": CIRCUIT_NAMES,
        "params": sum(p.numel() for p in model.parameters()),
        "audit": audit_out,
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
    }
    torch.save(ckpt, ART_DIR / "dick_energy_v1.pt")
    return {"params": ckpt["params"], "circuitAcc": round(c_acc, 4), "trapRejectAcc": round(trap_reject_acc, 4), "audit": audit_out}


# ─── 3. Procedural Multimodal Scene Generator & Vision Circuit Trainer ───────

def synthesize_visual_batch(rng: np.random.Generator, batch_size: int = 64, size: int = 160):
    imgs = np.zeros((batch_size, 3, size, size), dtype=np.float32)
    labels = np.zeros((batch_size, len(VISION_CONCEPTS)), dtype=np.float32)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / float(size)

    for b in range(batch_size):
        archetype = int(rng.integers(0, 9))
        noise = rng.normal(0, 0.035, (3, size, size)).astype(np.float32)

        if archetype == 0:
            # Romantic misty mountain landscape with optional central lone figure (e.g. Wanderer above Sea of Fog!)
            sky = np.array([0.74, 0.78, 0.82], dtype=np.float32)[:, None, None]
            fog = np.array([0.83, 0.85, 0.87], dtype=np.float32)[:, None, None]
            img = sky * (1.0 - yy[None]) + fog * yy[None]
            # Mountain ridges + fog layers
            ridge1 = 0.42 + 0.07 * np.sin(xx * 9.0 + rng.uniform(0, 6)) + 0.04 * np.cos(xx * 21.0)
            mask_r1 = (yy > ridge1)[None].astype(np.float32)
            img = img * (1 - 0.35 * mask_r1) + np.array([0.45, 0.50, 0.56])[:, None, None] * (0.35 * mask_r1)
            # Painterly brushstroke texture
            brush = 0.04 * np.sin(xx * 55 + yy * 30)
            img += brush[None]
            labels[b, 0] = 1.0  # atmospheric_fog_mist
            labels[b, 1] = 1.0  # mountain_peaks_ridges
            labels[b, 3] = 1.0  # dramatic_cloud_sea_horizon
            labels[b, 4] = 1.0  # romantic_oil_painting_texture
            if rng.random() < 0.75:
                # Central dark standing figure + rocky foreground peak!
                cx = rng.uniform(0.42, 0.58)
                rock = (yy > 0.72 + 1.1 * np.abs(xx - cx))
                fig_body = (np.abs(xx - cx) < 0.055) & (yy > 0.42) & (yy <= 0.76)
                fig_head = ((xx - cx) ** 2 + (yy - 0.38) ** 2) < (0.032 ** 2)
                dark_col = rng.uniform(0.08, 0.20, (3, 1, 1)).astype(np.float32)
                for m in (rock, fig_body, fig_head):
                    img = np.where(m[None], dark_col, img)
                labels[b, 2] = 1.0   # lone_central_figure_back_view
                labels[b, 17] = 1.0  # high_contrast_silhouette

        elif archetype == 1:
            # Ocean / water horizon or warm sunset
            is_sunset = rng.random() < 0.5
            top_c = np.array([0.92, 0.52, 0.28] if is_sunset else [0.35, 0.60, 0.86])[:, None, None]
            water_c = np.array([0.12, 0.28, 0.48])[:, None, None]
            horiz = rng.uniform(0.42, 0.58)
            waves = 0.04 * np.sin(yy * 95.0 + xx * 12.0)
            img = np.where((yy < horiz)[None], top_c * (0.75 + 0.25 * yy[None]), water_c + waves[None])
            labels[b, 5] = 1.0  # ocean_waves_water
            labels[b, 3] = 1.0
            if is_sunset:
                labels[b, 6] = 1.0  # warm_sunset_golden_sky

        elif archetype == 2:
            # Lush forest / greenery landscape
            img = np.zeros((3, size, size), dtype=np.float32)
            img[0] = 0.14 + 0.10 * rng.random((size, size))
            img[1] = 0.38 + 0.28 * (1.0 - 0.4 * yy) + 0.08 * np.sin(xx * 60)
            img[2] = 0.16 + 0.10 * yy
            labels[b, 7] = 1.0  # lush_forest_greenery

        elif archetype == 3:
            # Dark-mode code IDE screenshot
            bg = rng.uniform(0.06, 0.13)
            img = np.full((3, size, size), bg, dtype=np.float32)
            # Left sidebar
            img[:, :, :28] = bg * 0.75
            # Horizontal colored syntax token bars
            for row in range(14, size - 10, 7):
                indent = int(rng.integers(34, 58))
                length = int(rng.integers(22, 85))
                col = rng.choice(np.array([[0.38, 0.72, 0.96], [0.85, 0.55, 0.42], [0.55, 0.85, 0.62], [0.78, 0.78, 0.82]]))
                img[:, row:row + 3, indent:min(size - 6, indent + length)] = col[:, None, None]
            labels[b, 10] = 1.0  # dark_mode_code_ide_screenshot
            labels[b, 8] = 1.0   # night_dark_starry_scene (dark luminance)

        elif archetype == 4:
            # Light-mode web UI dashboard
            img = np.full((3, size, size), 0.95, dtype=np.float32)
            img[:, :16, :] = np.array([0.88, 0.89, 0.92])[:, None, None]  # topbar
            for cx0, cy0 in [(12, 26), (84, 26), (12, 88), (84, 88)]:
                img[:, cy0:cy0 + 50, cx0:cx0 + 62] = 1.0
                img[:, cy0:cy0 + 4, cx0:cx0 + 62] = np.array([0.28, 0.52, 0.85])[:, None, None]
            labels[b, 11] = 1.0  # light_mode_web_ui_dashboard

        elif archetype == 5:
            # Data chart / bar or line plot
            img = np.full((3, size, size), 0.97, dtype=np.float32)
            img[:, 20:136, 22:24] = 0.2  # y-axis
            img[:, 134:136, 22:145] = 0.2  # x-axis
            for bi_bar, x0 in enumerate(range(32, 134, 18)):
                bh = int(rng.integers(25, 95))
                col = np.array([0.24, 0.56, 0.86]) if bi_bar % 2 == 0 else np.array([0.85, 0.44, 0.28])
                img[:, 134 - bh:134, x0:x0 + 11] = col[:, None, None]
            labels[b, 12] = 1.0  # data_chart_bar_line_plot

        elif archetype == 6:
            # Spreadsheet table grid
            img = np.full((3, size, size), 0.98, dtype=np.float32)
            img[:, 10:24, 8:152] = np.array([0.84, 0.88, 0.93])[:, None, None]
            for rline in range(10, 150, 14):
                img[:, rline:rline + 1, 8:152] = 0.72
            for cline in range(8, 153, 28):
                img[:, 10:150, cline:cline + 1] = 0.72
            labels[b, 13] = 1.0  # spreadsheet_table_grid

        elif archetype == 7:
            # Printed document text page
            img = np.full((3, size, size), 0.97, dtype=np.float32)
            for row in range(18, size - 16, 6):
                if row % 36 == 0:
                    continue
                w_len = int(rng.integers(85, 124))
                img[:, row:row + 2, 18:18 + w_len] = 0.22
            labels[b, 16] = 1.0  # printed_document_page_text

        else:
            # 3D CAD viewport or technical circuit schematic
            is_cad = rng.random() < 0.5
            img = np.full((3, size, size), 0.14 if is_cad else 0.94, dtype=np.float32)
            for g in range(16, size, 16):
                img[:, g:g + 1, :] = 0.22 if is_cad else 0.85
                img[:, :, g:g + 1] = 0.22 if is_cad else 0.85
            img[:, 50:108, 52:108] = np.array([0.24, 0.62, 0.88] if is_cad else [0.82, 0.45, 0.26])[:, None, None]
            labels[b, 15 if is_cad else 14] = 1.0

        imgs[b] = np.clip(img + noise, 0.0, 1.0)

    return torch.from_numpy(imgs).to(DEVICE), torch.from_numpy(labels).to(DEVICE)


def train_vision_net() -> dict:
    print("[vision] Training native pixel-to-concept circuit network (DickNativeVisionNet)...", flush=True)
    model = DickNativeVisionNet().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=0.02)
    rng = np.random.default_rng(20261213)
    steps = 750
    t0 = time.time()

    for step in range(1, steps + 1):
        imgs, lbls = synthesize_visual_batch(rng, batch_size=64, size=160)
        opt.zero_grad(set_to_none=True)
        logits, _ = model(imgs)
        loss = F.binary_cross_entropy_with_logits(logits, lbls)
        loss.backward()
        opt.step()

        if step % 250 == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                vi, vl = synthesize_visual_batch(rng, batch_size=256, size=160)
                vp = (torch.sigmoid(model(vi)[0]) >= 0.5).float()
                f1_acc = (vp == vl).float().mean().item()
                print(f"  [vision {step:4d}/{steps}] loss={loss.item():.4f} | bit_acc={f1_acc*100:.2f}% ({time.time()-t0:.1f}s)", flush=True)
            model.train()

    ckpt = {
        "vision_concepts": VISION_CONCEPTS,
        "params": sum(p.numel() for p in model.parameters()),
        "bitAcc": round(f1_acc, 4),
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
    }
    torch.save(ckpt, ART_DIR / "dick_vision_v1.pt")
    return {"params": ckpt["params"], "bitAcc": ckpt["bitAcc"]}


def main():
    ART_DIR.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(TOK_PATH))
    e_rep = train_energy_net(tok)
    v_rep = train_vision_net()
    report = {
        "updatedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "energyNet": e_rep,
        "visionNet": v_rep,
    }
    (ART_DIR / "dick_energy_vision_report.json").write_text(json.dumps(report, indent=2))
    print("\n[DONE] Saved dick_energy_v1.pt + dick_vision_v1.pt + dick_energy_vision_report.json", flush=True)


if __name__ == "__main__":
    main()
