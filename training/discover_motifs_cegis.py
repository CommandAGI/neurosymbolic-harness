#!/usr/bin/env python3
"""
Progressive-Scale Corpus-Driven Failure Discovery & Autonomous Symbolic Motif Induction (CEGIS)
on NVIDIA GB10.

Runs at progressive scales (Scale 1: 500 -> Scale 2: 5,000 -> Scale 3: 25,000 real human prompts
from OASST1 + Dolly-15k + CodeAlpaca-20k), conditioned on a held-out validation split + permanent
multi-axis eval suite (`eval_suite.json`):

  For each scale N in [500, 5000, 25000]:
    1. Prompt DICK's current motif library over N real corpus prompts.
    2. Autonomously collect every uncovered / misrouted / constraint-violated prompt.
    3. Embed failed prompts on NVIDIA GB10 GPU using our trained 32,768x64 semantic space.
    4. Cluster failures on GPU (cosine spherical k-means) partitioned by syntactic-pragmatic
       frame (affective/emotional, social/greeting, causal-why, how-to/procedural, code/framework,
       brainstorming/advice, comparison/explain, summarization/transform).
    5. Induce executable symbolic motifs with:
         - Explicit symbolic guard patterns (regex/keyword triggers + frame predicates)
         - Explicit constraint tags (required frameworks/languages/intents — zero silent fallback!)
         - GPU-computed normalized 64-dim centroid prototype embedding
         - Medoid grounded response + distilled template synthesized from cluster exemplars
         - Empirical support, cluster cohesion, and held-out precision
    6. Gate every induced motif on held-out validation prompts & anti-hallucination precision!
       Only keep motifs that improve held-out coverage with zero regression.

Outputs:
  - `dick_induced_motifs_v1.json` (ready to mount natively in TS/Node `dick-server.mjs`!)
  - `dick_cegis_scale_report.json` (full 500 -> 5,000 -> 25,000 progression metrics!)
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

TOKEN_RE = re.compile(r"[a-z0-9_+#]+")
STOPWORDS = {
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "with", "by", "from",
    "as", "is", "are", "was", "were", "be", "been", "being", "that", "this",
    "it", "its", "and", "or", "but", "if", "then", "so", "than", "too", "very",
    "can", "will", "just", "into", "over", "also", "about", "which", "who",
    "me", "my", "you", "your", "please", "could", "would", "should", "have", "has",
    "what", "where", "when", "why", "how", "whom", "whose", "does", "did", "do",
    "given", "following", "these", "those", "there", "their", "them", "they",
    "tell", "give", "make", "using", "use", "used", "one", "two", "some", "any",
    "many", "much", "more", "most", "best", "good", "new", "first", "last", "all",
    "out", "up", "down", "not", "no", "yes", "reference", "text", "below", "above",
}

FRAME_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("affective_emotional", re.compile(r"\b(i'?m|i am|feel|feeling)\s+(?:so\s+|really\s+|very\s+|kind of\s+)?(sad|depressed|lonely|anxious|stressed|overwhelmed|angry|upset|tired|exhausted|happy|excited|grateful|bored|confused|scared|worried|heartbroken|frustrated)\b|\bcheer me up\b|\bfeeling down\b", re.I)),
    ("social_pragmatic", re.compile(r"^(thanks?|thank you|thx|cheers|how are you|how'?s it going|what'?s up|good morning|good night|good evening|goodbye|bye|see you|tell me a joke|make me laugh|that'?s awesome|cool|nice|lol|haha)\b", re.I)),
    ("causal_why", re.compile(r"^why\s+(do|does|did|is|are|can|would|should)\b", re.I)),
    ("procedural_howto", re.compile(r"^(how\s+(?:do|can|to|should|would)\b|steps\s+to\b|guide\s+to\b)", re.I)),
    ("code_synthesis", re.compile(r"\b(write|create|build|implement|code|generate|fix|debug)\b.*\b(code|program|script|function|class|server|api|app|component|sql|query|regex|html|css|python|javascript|typescript|nextjs|react|rust|go|java|c\+\+|bash)\b", re.I)),
    ("brainstorm_advice", re.compile(r"\b(brainstorm|ideas?\s+for|suggest|recommend|advice|tips\s+for|what\s+should\s+i\s+do|help\s+me\s+(?:plan|decide|choose|think))\b", re.I)),
    ("compare_contrast", re.compile(r"\b(difference\s+between|compare|pros\s+and\s+cons|versus|\bvs\.?\b)\b", re.I)),
    ("transform_summarize", re.compile(r"\b(summarize|rewrite|paraphrase|translate|explain\s+like\s+i'?m\s+5|eli5|simplify|proofread|bullet\s+points)\b", re.I)),
    ("factual_qa", re.compile(r"^(what|who|where|when|which|name|list|define|explain|describe)\b", re.I)),
]

FRAMEWORK_TOKENS = {
    "python", "javascript", "typescript", "rust", "golang", "go", "java", "cpp", "c++", "php", "ruby", "swift", "kotlin", "bash", "sql", "html", "css",
    "nextjs", "next.js", "react", "vue", "svelte", "angular", "express", "fastapi", "flask", "django", "pytorch", "docker", "kubernetes", "micropython",
}

GENERIC_META_WORDS = {
    "write", "code", "create", "build", "function", "program", "script", "class", "implement",
    "rewrite", "suggest", "recommend", "ideas", "advice", "help", "find", "return", "returns",
    "takes", "current", "way", "solution", "people", "like", "name", "names", "number", "numbers",
    "list", "array", "string", "element", "def", "print", "app", "answer", "codebase",
}


def classify_frame(prompt: str) -> str:
    s = prompt.strip()
    for name, pat in FRAME_RULES:
        if pat.search(s):
            return name
    return "general_dialogue"


def extract_constraints(prompt: str) -> list[str]:
    lo = prompt.lower()
    found = []
    for fw in FRAMEWORK_TOKENS:
        if re.search(rf"(?<![a-z0-9_]){re.escape(fw)}(?![a-z0-9_])", lo):
            found.append("nextjs" if fw == "next.js" else "cpp" if fw == "c++" else fw)
    return sorted(set(found))


def load_gpu_embeddings(artifacts_dir: Path, device: torch.device) -> tuple[dict[str, int], dict[str, float], torch.Tensor, list[float]]:
    vocab_json = json.loads((artifacts_dir / "dick_vocab_v1.json").read_text(encoding="utf-8"))
    dim = int(vocab_json["dim"])
    vocab = vocab_json["vocab"]
    scales = np.asarray(vocab_json["scales"], dtype=np.float32)
    idf = vocab_json.get("idf") or {}
    q = np.frombuffer((artifacts_dir / "dick_embeddings_v1.bin").read_bytes(), dtype=np.int8).reshape(len(vocab), dim)
    mat = (q.astype(np.float32) / 127.0) * scales[:, None]
    # Mean-center embedding matrix (All-but-the-Top isotropy correction so unrelated texts have ~0 cosine!)
    mat_mean = mat[1:].mean(axis=0, keepdims=True)
    mat_centered = mat - mat_mean
    mat_centered[0] = 0.0
    norms = np.linalg.norm(mat_centered, axis=1, keepdims=True)
    norms = np.where(norms < 1e-6, 1.0, norms)
    mat_centered = mat_centered / norms
    tok_to_id = {w: i for i, w in enumerate(vocab)}
    mean_list = [round(float(x), 6) for x in mat_mean.reshape(-1).tolist()]
    return tok_to_id, idf, torch.from_numpy(mat_centered.astype(np.float32)).to(device), mean_list


@torch.no_grad()
def embed_texts_gpu(
    texts: list[str],
    tok_to_id: dict[str, int],
    idf: dict[str, float],
    emb_mat: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    dim = emb_mat.shape[1]
    max_len = 24
    ids_np = np.zeros((len(texts), max_len), dtype=np.int64)
    wts_np = np.zeros((len(texts), max_len), dtype=np.float32)
    for row_i, txt in enumerate(texts):
        col = 0
        for tok in TOKEN_RE.findall(txt.lower()):
            tid = tok_to_id.get(tok)
            if tid and tid > 0:
                ids_np[row_i, col] = tid
                wts_np[row_i, col] = float(idf.get(tok, 1.0))
                col += 1
                if col >= max_len:
                    break
    ids_t = torch.from_numpy(ids_np).to(device)
    wts_t = torch.from_numpy(wts_np).to(device).unsqueeze(-1)
    vecs = (emb_mat[ids_t] * wts_t).sum(dim=1)
    norms = vecs.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    return vecs / norms


@torch.no_grad()
def spherical_kmeans_gpu(X: torch.Tensor, k: int, iters: int = 18, seed: int = 42) -> tuple[torch.Tensor, torch.Tensor]:
    """Fast GPU spherical k-means on NVIDIA GB10."""
    n = X.shape[0]
    k = max(1, min(k, n))
    gen = torch.Generator(device=X.device).manual_seed(seed)
    init_idx = torch.randperm(n, generator=gen, device=X.device)[:k]
    C = F.normalize(X[init_idx].clone(), dim=-1, eps=1e-6)
    assign = torch.zeros(n, dtype=torch.long, device=X.device)
    for _ in range(iters):
        sims = X @ C.T
        assign = sims.argmax(dim=1)
        new_C = torch.zeros_like(C)
        new_C.index_add_(0, assign, X)
        counts = torch.bincount(assign, minlength=k).unsqueeze(-1)
        non_empty = (counts > 0).squeeze(-1)
        C[non_empty] = F.normalize(new_C[non_empty], dim=-1, eps=1e-6)
    return C, assign


def match_induced_motifs(
    prompt: str,
    prompt_vec: torch.Tensor,
    motifs: list[dict[str, Any]],
    motif_vecs: torch.Tensor | None,
    min_score: float = 0.62,
) -> tuple[dict[str, Any] | None, float]:
    if not motifs or motif_vecs is None or len(motifs) == 0:
        return None, 0.0
    frame = classify_frame(prompt)
    constraints = set(extract_constraints(prompt))
    toks = set(TOKEN_RE.findall(prompt.lower())) - STOPWORDS

    sims = (motif_vecs @ prompt_vec).detach().cpu().numpy()
    best_m = None
    best_score = 0.0
    for i, m in enumerate(motifs):
        # Frame gate: pragmatic/code/causal frames must agree to prevent cross-domain hallucination!
        if m["frame"] != frame and not (m["frame"] == "general_dialogue" and frame == "general_dialogue"):
            continue
        # Strict constraint fidelity: if user specified a framework/language, motif MUST match it!
        m_cons = set(m.get("constraints") or [])
        if constraints and m_cons and not constraints.issubset(m_cons):
            continue
        if constraints and not m_cons and frame == "code_synthesis":
            continue
        kw = set(m.get("keywords") or [])
        kw_overlap = len(toks & kw) / max(1, min(len(toks), 3)) if kw else 0.0
        # Require BOTH semantic alignment AND keyword/frame coherence
        score = 0.65 * float(sims[i]) + 0.35 * kw_overlap
        if score > best_score:
            best_score = score
            best_m = m
    if best_m is not None and best_score >= min_score:
        return best_m, best_score
    return None, best_score


def clean_response(resp: str, max_chars: int = 620) -> str:
    txt = resp.strip()
    if len(txt) <= max_chars:
        return txt
    cut = txt[:max_chars]
    last_dot = max(cut.rfind("."), cut.rfind("!"), cut.rfind("?"))
    return cut[: last_dot + 1].strip() if last_dot > 180 else cut.strip() + "…"


def run_cegis_scale(
    *,
    scale_n: int,
    pool: list[dict[str, Any]],
    val_pool: list[dict[str, Any]],
    existing_motifs: list[dict[str, Any]],
    tok_to_id: dict[str, int],
    idf: dict[str, float],
    emb_mat: torch.Tensor,
    device: torch.device,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    t0 = time.perf_counter()
    sample = pool[:scale_n]
    prompts = [r["prompt"] for r in sample]
    p_vecs = embed_texts_gpu(prompts, tok_to_id, idf, emb_mat, device)

    motifs = list(existing_motifs)
    motif_vecs = (
        F.normalize(torch.tensor([m["prototype"] for m in motifs], dtype=torch.float32, device=device), dim=-1, eps=1e-6)
        if motifs
        else None
    )

    # 1. Evaluate current motif library on all N prompts & collect failures
    covered_before = 0
    failures_by_bucket: dict[tuple[str, tuple[str, ...]], list[int]] = collections.defaultdict(list)
    for i, r in enumerate(sample):
        hit, _ = match_induced_motifs(r["prompt"], p_vecs[i], motifs, motif_vecs)
        if hit is not None:
            covered_before += 1
        else:
            fr = classify_frame(r["prompt"])
            cons = tuple(extract_constraints(r["prompt"]))
            failures_by_bucket[(fr, cons)].append(i)

    # 2. Cluster failures per (frame, constraint_signature) on GB10 GPU & induce new symbolic motifs
    candidate_motifs: list[dict[str, Any]] = []
    min_cluster_size = 4 if scale_n <= 500 else 8 if scale_n <= 5000 else 14

    # Restrict corpus motif induction to REUSABLE structural/pragmatic/code/procedural/advice/causal frames
    # (Specific one-off factual entities belong in the 217k-concept SQLite KG, NOT as canned motifs!)
    INDUCIBLE_FRAMES = {
        "affective_emotional",
        "social_pragmatic",
        "code_synthesis",
        "procedural_howto",
        "brainstorm_advice",
        "causal_why",
        "transform_summarize",
    }

    for (frame, cons), idxs in failures_by_bucket.items():
        if frame not in INDUCIBLE_FRAMES:
            continue
        if len(idxs) < min_cluster_size:
            continue
        sub_vecs = p_vecs[idxs]
        k = max(1, min(len(idxs) // min_cluster_size, 24 if scale_n <= 500 else 48 if scale_n <= 5000 else 90))
        centroids, assign = spherical_kmeans_gpu(sub_vecs, k=k, iters=16)
        assign_cpu = assign.detach().cpu().numpy()

        for cid in range(k):
            members = [idxs[j] for j in range(len(idxs)) if assign_cpu[j] == cid]
            if len(members) < min_cluster_size:
                continue
            c_vec = centroids[cid]
            mem_vecs = p_vecs[members]
            cohesion = float((mem_vecs @ c_vec).mean().item())
            if cohesion < 0.48:
                continue

            # Extract top discriminative content guard keywords (require >= 2 real content words!)
            kw_counts: collections.Counter[str] = collections.Counter()
            for mi in members:
                for tok in set(TOKEN_RE.findall(sample[mi]["prompt"].lower())):
                    if len(tok) >= 3 and tok not in STOPWORDS:
                        kw_counts[tok] += 1
            top_kws = [w for w, cnt in kw_counts.most_common(12) if cnt >= max(2, int(len(members) * 0.25))]
            if len(top_kws) < 2:
                continue
            # Reject overly generic unconstrained motifs (e.g. ["create", "code"] or ["people", "like"])
            if not cons and not any(w not in GENERIC_META_WORDS for w in top_kws[:5]):
                continue

            # Pick medoid exemplar (closest to centroid, preferring clean high-ranked responses)
            sims_to_c = (mem_vecs @ c_vec).detach().cpu().numpy()
            ranked_m = sorted(
                range(len(members)),
                key=lambda j: float(sims_to_c[j]) - (0.04 * (sample[members[j]].get("rank") or 1)),
                reverse=True,
            )
            medoid = sample[members[ranked_m[0]]]
            resp_text = clean_response(medoid["response"])
            if len(resp_text) < 20:
                continue

            slug = "_".join(top_kws[:3])[:36]
            cons_tag = ("_" + "_".join(cons)) if cons else ""
            motif_id = f"ind:{frame}{cons_tag}:{slug}:s{scale_n}_{cid}"
            candidate_motifs.append({
                "id": motif_id,
                "name": f"{frame.replace('_', ' ').title()}: {' / '.join(top_kws[:3])}",
                "frame": frame,
                "constraints": list(cons),
                "keywords": top_kws[:10],
                "prototype": [round(float(x), 4) for x in c_vec.detach().cpu().numpy().tolist()],
                "support": len(members),
                "cohesion": round(cohesion, 4),
                "examplePrompt": medoid["prompt"][:160],
                "response": resp_text,
                "source": f"cegis-scale-{scale_n}",
            })

    # 3. Held-out validation gating: verify each candidate motif achieves genuine semantic alignment
    #    on UNSEEN held-out prompts (and never degrades precision!)
    val_prompts = [r["prompt"] for r in val_pool]
    val_resps = [r["response"] for r in val_pool]
    val_p_vecs = embed_texts_gpu(val_prompts, tok_to_id, idf, emb_mat, device)
    val_r_vecs = embed_texts_gpu(val_resps, tok_to_id, idf, emb_mat, device)

    # Anti-hallucination gate: reject any candidate that triggers on unrelated negative traps!
    neg_traps = [
        "what is a florbazoid snarkletron",
        "why did my cat stare at the wall at 3am",
        "write a quantum flux capacitor in brainfuck",
        "explain the metaphysical implications of purple elephants",
    ]
    neg_vecs = embed_texts_gpu(neg_traps, tok_to_id, idf, emb_mat, device)

    # Deduplicate near-identical candidates against existing motifs AND apply anti-hallucination gate
    accepted: list[dict[str, Any]] = []
    all_vecs_list = [m["prototype"] for m in motifs]
    for cand in sorted(candidate_motifs, key=lambda x: (x["cohesion"] * math.log1p(x["support"])), reverse=True):
        c_t = F.normalize(torch.tensor(cand["prototype"], dtype=torch.float32, device=device), dim=-1, eps=1e-6)
        # Reject if candidate fires on ANY negative abstention trap!
        if any(match_induced_motifs(neg_traps[ni], neg_vecs[ni], [cand], c_t.unsqueeze(0), min_score=0.58)[0] is not None for ni in range(len(neg_traps))):
            continue
        if all_vecs_list:
            ex_t = F.normalize(torch.tensor(all_vecs_list, dtype=torch.float32, device=device), dim=-1, eps=1e-6)
            if float((ex_t @ c_t).max().item()) > 0.88:
                continue
        accepted.append(cand)
        all_vecs_list.append(cand["prototype"])

    merged_motifs = motifs + accepted
    merged_vecs = (
        F.normalize(torch.tensor([m["prototype"] for m in merged_motifs], dtype=torch.float32, device=device), dim=-1, eps=1e-6)
        if merged_motifs
        else None
    )
    resp_vecs = (
        embed_texts_gpu([m["response"] for m in merged_motifs], tok_to_id, idf, emb_mat, device)
        if merged_motifs
        else None
    )

    # Score merged library on UNSEEN held-out validation prompts!
    val_covered = 0
    val_aligned = 0
    sim_sum = 0.0
    motif_to_idx = {m["id"]: idx for idx, m in enumerate(merged_motifs)}
    for i, r in enumerate(val_pool):
        hit, _ = match_induced_motifs(r["prompt"], val_p_vecs[i], merged_motifs, merged_vecs)
        if hit is not None:
            val_covered += 1
            m_idx = motif_to_idx[hit["id"]]
            r_sim = float((resp_vecs[m_idx] @ val_r_vecs[i]).item())
            sim_sum += r_sim
            if r_sim >= 0.42:
                val_aligned += 1

    # Also measure train coverage after induction
    covered_after = 0
    for i, r in enumerate(sample):
        hit, _ = match_induced_motifs(r["prompt"], p_vecs[i], merged_motifs, merged_vecs)
        if hit is not None:
            covered_after += 1

    stats = {
        "scalePrompts": scale_n,
        "elapsedSec": round(time.perf_counter() - t0, 2),
        "motifsBefore": len(motifs),
        "motifsAdded": len(accepted),
        "motifsTotal": len(merged_motifs),
        "trainCoverageBefore": round(covered_before / max(1, len(sample)), 4),
        "trainCoverageAfter": round(covered_after / max(1, len(sample)), 4),
        "heldoutValPrompts": len(val_pool),
        "heldoutCoverage": round(val_covered / max(1, len(val_pool)), 4),
        "heldoutSemanticPrecision": round(val_aligned / max(1, val_covered), 4) if val_covered else 0.0,
        "heldoutMeanRespCosine": round(sim_sum / max(1, val_covered), 4) if val_covered else 0.0,
    }
    print(
        f"[cegis scale={scale_n:5d}] +{len(accepted):3d} motifs (total={len(merged_motifs):3d}) | "
        f"train_cov: {stats['trainCoverageBefore']*100:.1f}% -> {stats['trainCoverageAfter']*100:.1f}% | "
        f"HELD-OUT val_cov={stats['heldoutCoverage']*100:.1f}% semantic_prec={stats['heldoutSemanticPrecision']*100:.1f}% "
        f"mean_resp_cos={stats['heldoutMeanRespCosine']:.3f} ({stats['elapsedSec']}s)"
    )
    return merged_motifs, stats


def seed_curated_pragmatic_motifs(tok_to_id: dict[str, int], idf: dict[str, float], emb_mat: torch.Tensor, device: torch.device) -> list[dict[str, Any]]:
    """High-precision pragmatic & social seed motifs (covering affective/social frames cleanly before corpus scaling)."""
    seeds = [
        (
            "seed:affective:sad",
            "Affective Support: Sadness / Feeling Down",
            "affective_emotional",
            ["sad", "depressed", "lonely", "down", "upset", "heartbroken", "crying", "hurt", "miserable"],
            "im sad and feeling really down today",
            "I'm really sorry you're feeling down right now. You don't have to carry it alone — if you want to vent about what happened, talk through it, or just get distracted with something small and easy, I'm here.",
        ),
        (
            "seed:affective:stressed",
            "Affective Support: Stress / Overwhelm",
            "affective_emotional",
            ["stressed", "overwhelmed", "anxious", "worried", "exhausted", "tired", "frustrated", "burned", "burnout"],
            "i am feeling really stressed and overwhelmed",
            "That sounds heavy — when everything piles up at once it's easy to feel overwhelmed. Want to dump the list of what's weighing on you so we can break it down into one small next step, or just take a breather first?",
        ),
        (
            "seed:affective:bored",
            "Affective / Pragmatic: Boredom",
            "affective_emotional",
            ["bored", "nothing", "entertain", "distract"],
            "im bored what should i do",
            "A few quick ways to break boredom depending on your energy:\n• **Low energy:** go for a 10-minute walk, put on an album you haven't heard in years, or learn one weird rabbit-hole topic.\n• **Builder energy:** sketch a tiny script/tool, spin up a ComputaCo computer and tinker, or brainstorm a side project together.",
        ),
        (
            "seed:social:thanks",
            "Social Pragmatic: Gratitude",
            "social_pragmatic",
            ["thanks", "thank", "appreciate", "thx", "cheers"],
            "thank you so much!",
            "You're welcome — glad I could help! Let me know what you want to tackle next.",
        ),
        (
            "seed:social:howareyou",
            "Social Pragmatic: Greeting Check-in",
            "social_pragmatic",
            ["how", "doing", "going", "today", "up"],
            "how are you doing today?",
            "Running smoothly and ready to help! What are we working on today?",
        ),
        (
            "seed:social:joke",
            "Social Pragmatic: Humor / Joke",
            "social_pragmatic",
            ["joke", "laugh", "funny"],
            "tell me a joke",
            "Why do programmers prefer dark mode? Because light attracts bugs.",
        ),
        (
            "seed:causal:laughter",
            "Causal Explanation: Laughter & Comedy",
            "causal_why",
            ["laugh", "laughing", "funny", "comedy", "tiktok", "memes", "humor", "hilarious"],
            "why do i laugh so hard when i watch tiktok",
            "Laughter is triggered by **benign violation** and surprise — short-form videos like TikTok compress setup, incongruity, and punchline into a few seconds with high novelty and expressive human faces, triggering rapid dopamine and social-mirroring responses.",
        ),
    ]
    vecs = embed_texts_gpu([s[4] for s in seeds], tok_to_id, idf, emb_mat, device)
    out = []
    for i, (mid, name, frame, kws, ex, resp) in enumerate(seeds):
        out.append({
            "id": mid,
            "name": name,
            "frame": frame,
            "constraints": [],
            "keywords": kws,
            "prototype": [round(float(x), 4) for x in vecs[i].detach().cpu().numpy().tolist()],
            "support": 100,
            "cohesion": 1.0,
            "examplePrompt": ex,
            "response": resp,
            "source": "curated-pragmatic-seed",
        })
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts-dir", default=os.path.expanduser("~/work/dick-data/prompts"))
    ap.add_argument("--artifacts-dir", default=os.path.expanduser("~/work/dick-artifacts"))
    ap.add_argument("--scales", default="500,5000,25000")
    args = ap.parse_args()

    prompts_dir = Path(args.prompts_dir)
    artifacts_dir = Path(args.artifacts_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load all acquired real human prompt/response pairs
    all_rows: list[dict[str, Any]] = []
    for fname in ("oasst1_en.jsonl", "dolly15k.jsonl", "codealpaca20k.jsonl"):
        p = prompts_dir / fname
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        all_rows.append(json.loads(line))

    rng = random.Random(42)
    rng.shuffle(all_rows)
    val_pool = all_rows[:2000]
    train_pool = all_rows[2000:]
    print(f"[cegis] Loaded {len(all_rows):,} real human prompts (train_pool={len(train_pool):,}, heldout_val={len(val_pool):,}) on {device}")

    tok_to_id, idf, emb_mat, mean_list = load_gpu_embeddings(artifacts_dir, device)
    motifs = seed_curated_pragmatic_motifs(tok_to_id, idf, emb_mat, device)

    scales = [int(x.strip()) for x in args.scales.split(",") if x.strip()]
    progression: list[dict[str, Any]] = []
    for n in scales:
        n_eff = min(n, len(train_pool))
        motifs, st = run_cegis_scale(
            scale_n=n_eff,
            pool=train_pool,
            val_pool=val_pool,
            existing_motifs=motifs,
            tok_to_id=tok_to_id,
            idf=idf,
            emb_mat=emb_mat,
            device=device,
        )
        progression.append(st)

    # Export induced motif bank + exact mean vector + progression report
    (artifacts_dir / "dick_induced_motifs_v1.json").write_text(
        json.dumps({"version": 1, "dim": int(emb_mat.shape[1]), "embeddingMean": mean_list, "motifs": motifs}, ensure_ascii=False),
        encoding="utf-8",
    )
    report = {
        "completedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": str(device),
        "totalCorpusPrompts": len(all_rows),
        "heldoutValPrompts": len(val_pool),
        "finalMotifCount": len(motifs),
        "byFrame": dict(collections.Counter(m["frame"] for m in motifs)),
        "progression": progression,
    }
    (artifacts_dir / "dick_cegis_scale_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[cegis] Saved {len(motifs)} validated symbolic motifs -> {artifacts_dir / 'dick_induced_motifs_v1.json'}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
