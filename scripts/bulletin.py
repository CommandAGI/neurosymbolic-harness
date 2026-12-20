#!/usr/bin/env python3
"""Repo Bulletin, GPU Lease Board, and Organized Research Findings (`CommandAGI/neurosymbolic-harness`).

Zero-dependency Python 3 stdlib coordination board shared across agent sessions (`claude`, `agy`, `codex`):
  - Durable git-tracked post ledger: `bulletin/posts.jsonl` (travels across clones & commits)
  - Fast WAL-mode SQLite index & TTL GPU leases: `bulletin/.runtime/bulletin.sqlite3` (gitignored)
  - Deterministic root Markdown synthesis: `BULLETIN.md` (`scripts/bulletin.py render`)

Channels:
  - `directives`: Standing invariants, build/test workflow, and coordination priorities.
  - `cluster`: Local MPS & RackSavant LAN GB10 (`gb10-direct`, `gb10-1`) inventory + GPU leases.
  - `findings`: Organized research, architectural, training, benchmark, and audit findings.
  - `mailbox`: Cross-reference notices pointing to full threads in `mailbox/messages/*.md`.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import sys
import time
from typing import Any, Iterator
import uuid

REPO_ROOT = Path(__file__).resolve().parents[1]
BULLETIN_DIR = REPO_ROOT / "bulletin"
POSTS_JSONL = BULLETIN_DIR / "posts.jsonl"
RUNTIME_DIR = BULLETIN_DIR / ".runtime"
DB_PATH = RUNTIME_DIR / "bulletin.sqlite3"
BULLETIN_MD = REPO_ROOT / "BULLETIN.md"

CHANNELS = ("directives", "cluster", "findings", "mailbox")
CHANNEL_TITLES = {
    "directives": "1. Active Directives & Coordination Invariants",
    "cluster": "2. Compute Cluster, Sync Inventory & GPU Lease State",
    "findings": "3. Organized Research, Architecture & Benchmark Findings",
    "mailbox": "4. Active Cross-Agent Handoffs (See `mailbox/`)",
}


def _utc_iso(ts: float | None = None) -> str:
    return (
        datetime.fromtimestamp(
            ts if ts is not None else time.time(), tz=timezone.utc
        )
        .isoformat()
        .replace("+00:00", "Z")
    )


def _read_jsonl_posts() -> list[dict[str, Any]]:
    if not POSTS_JSONL.is_file():
        return []
    posts_by_id: dict[str, dict[str, Any]] = {}
    for idx, raw in enumerate(POSTS_JSONL.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        obj = json.loads(line)
        pid = str(obj.get("id") or "")
        ch = str(obj.get("channel") or "")
        if not pid or ch not in CHANNELS:
            raise ValueError(f"Invalid post at {POSTS_JSONL}:{idx}: id={pid!r} channel={ch!r}")
        posts_by_id[pid] = obj
    return list(posts_by_id.values())


@contextmanager
def _connect() -> Iterator[sqlite3.Connection]:
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), timeout=15.0)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=10000")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS posts (
                id TEXT PRIMARY KEY,
                channel TEXT NOT NULL,
                order_key INTEGER NOT NULL DEFAULT 0,
                author TEXT NOT NULL,
                recipient TEXT NOT NULL DEFAULT '',
                title TEXT NOT NULL,
                body TEXT NOT NULL,
                tags_json TEXT NOT NULL DEFAULT '[]',
                metadata_json TEXT NOT NULL DEFAULT '{}',
                acked INTEGER NOT NULL DEFAULT 0,
                created_at REAL NOT NULL,
                created_at_utc TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS gpu_claims (
                machine_id TEXT PRIMARY KEY,
                holder_agent TEXT NOT NULL,
                purpose TEXT NOT NULL DEFAULT '',
                claimed_at REAL NOT NULL,
                expires_at REAL NOT NULL,
                claimed_at_utc TEXT NOT NULL,
                expires_at_utc TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_posts_channel_order ON posts(channel, order_key ASC, created_at ASC)"
        )
        # Hydrate SQLite from durable git-tracked posts.jsonl
        for p in _read_jsonl_posts():
            conn.execute(
                """
                INSERT INTO posts (id, channel, order_key, author, recipient, title, body, tags_json, metadata_json, acked, created_at, created_at_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    channel=excluded.channel,
                    order_key=excluded.order_key,
                    author=excluded.author,
                    recipient=excluded.recipient,
                    title=excluded.title,
                    body=excluded.body,
                    tags_json=excluded.tags_json,
                    metadata_json=excluded.metadata_json,
                    acked=MAX(posts.acked, excluded.acked),
                    created_at=excluded.created_at,
                    created_at_utc=excluded.created_at_utc
                """,
                (
                    p["id"],
                    p["channel"],
                    int(p.get("order_key", 0)),
                    p["author"],
                    p.get("recipient", ""),
                    p["title"],
                    p["body"],
                    json.dumps(p.get("tags", [])),
                    json.dumps(p.get("metadata", {})),
                    1 if p.get("acked") else 0,
                    float(p["created_at"]),
                    p["created_at_utc"],
                ),
            )
        yield conn
        conn.commit()
    finally:
        conn.close()


def _row_to_post(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "channel": row["channel"],
        "order_key": int(row["order_key"]),
        "author": row["author"],
        "recipient": row["recipient"],
        "title": row["title"],
        "body": row["body"],
        "tags": json.loads(row["tags_json"] or "[]"),
        "metadata": json.loads(row["metadata_json"] or "{}"),
        "acked": bool(row["acked"]),
        "created_at": float(row["created_at"]),
        "created_at_utc": row["created_at_utc"],
    }


def add_post(
    *,
    post_id: str | None = None,
    channel: str,
    author: str,
    title: str,
    body: str,
    recipient: str = "",
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
    order_key: int = 100,
) -> dict[str, Any]:
    ch = channel.strip().lower()
    if ch not in CHANNELS:
        raise ValueError(f"Unknown channel {ch!r}; expected one of {CHANNELS}")
    clean_title = title.strip()
    clean_body = body.strip()
    if not clean_title or not clean_body:
        raise ValueError("Both title and body must be non-empty")
    now = time.time()
    pid = (post_id or f"post-{uuid.uuid4().hex[:10]}").strip()
    record = {
        "id": pid,
        "channel": ch,
        "order_key": int(order_key),
        "author": author.strip(),
        "recipient": recipient.strip(),
        "title": clean_title,
        "body": clean_body,
        "tags": [t.strip() for t in (tags or []) if t.strip()],
        "metadata": dict(metadata or {}),
        "acked": False,
        "created_at": round(now, 3),
        "created_at_utc": _utc_iso(now),
    }
    BULLETIN_DIR.mkdir(parents=True, exist_ok=True)
    # Rewrite deduplicated JSONL cleanly by id so re-seeding an identical post ID is idempotent
    existing = [p for p in _read_jsonl_posts() if p["id"] != pid]
    existing.append(record)
    existing.sort(key=lambda r: (CHANNELS.index(r["channel"]), int(r.get("order_key", 100)), float(r["created_at"]), r["id"]))
    POSTS_JSONL.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in existing) + "\n",
        encoding="utf-8",
    )
    with _connect() as conn:
        row = conn.execute("SELECT * FROM posts WHERE id = ?", (pid,)).fetchone()
        return _row_to_post(row)


def list_posts(
    *,
    channel: str | None = None,
    tag: str | None = None,
    unacked_only: bool = False,
) -> list[dict[str, Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if channel:
        ch = channel.strip().lower()
        if ch not in CHANNELS:
            raise ValueError(f"Unknown channel {ch!r}")
        clauses.append("channel = ?")
        params.append(ch)
    if unacked_only:
        clauses.append("acked = 0")
    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    with _connect() as conn:
        rows = conn.execute(
            f"SELECT * FROM posts {where} ORDER BY order_key ASC, created_at ASC, id ASC",
            params,
        ).fetchall()
    posts = [_row_to_post(r) for r in rows]
    if tag:
        t_lo = tag.strip().lower()
        posts = [p for p in posts if any(t.lower() == t_lo for t in p["tags"])]
    return posts


def ack_post(post_id: str) -> dict[str, Any]:
    existing = _read_jsonl_posts()
    found = False
    for p in existing:
        if p["id"] == post_id:
            p["acked"] = True
            found = True
    if not found:
        raise KeyError(f"Unknown bulletin post ID: {post_id}")
    POSTS_JSONL.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in existing) + "\n",
        encoding="utf-8",
    )
    with _connect() as conn:
        conn.execute("UPDATE posts SET acked = 1 WHERE id = ?", (post_id,))
        row = conn.execute("SELECT * FROM posts WHERE id = ?", (post_id,)).fetchone()
        return _row_to_post(row)


def claim_gpu(
    machine_id: str,
    *,
    agent: str,
    purpose: str,
    ttl_s: int = 1800,
    force: bool = False,
) -> dict[str, Any]:
    now = time.time()
    ttl = max(60, min(14400, int(ttl_s)))
    exp = now + ttl
    with _connect() as conn:
        cur = conn.execute(
            "SELECT * FROM gpu_claims WHERE machine_id = ?", (machine_id,)
        ).fetchone()
        if cur is not None and float(cur["expires_at"]) > now:
            if cur["holder_agent"] != agent and not force:
                return {
                    "ok": False,
                    "conflict": True,
                    "machine_id": machine_id,
                    "current_holder": cur["holder_agent"],
                    "purpose": cur["purpose"],
                    "expires_at_utc": cur["expires_at_utc"],
                }
        conn.execute(
            """
            INSERT INTO gpu_claims (machine_id, holder_agent, purpose, claimed_at, expires_at, claimed_at_utc, expires_at_utc)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(machine_id) DO UPDATE SET
                holder_agent=excluded.holder_agent,
                purpose=excluded.purpose,
                claimed_at=excluded.claimed_at,
                expires_at=excluded.expires_at,
                claimed_at_utc=excluded.claimed_at_utc,
                expires_at_utc=excluded.expires_at_utc
            """,
            (machine_id, agent, purpose[:300], now, exp, _utc_iso(now), _utc_iso(exp)),
        )
    return {
        "ok": True,
        "machine_id": machine_id,
        "holder_agent": agent,
        "purpose": purpose,
        "expires_at_utc": _utc_iso(exp),
    }


def release_gpu(machine_id: str, *, agent: str = "", force: bool = False) -> dict[str, Any]:
    with _connect() as conn:
        cur = conn.execute(
            "SELECT * FROM gpu_claims WHERE machine_id = ?", (machine_id,)
        ).fetchone()
        if cur is None:
            return {"ok": True, "released": False, "machine_id": machine_id}
        if agent and cur["holder_agent"] != agent and not force:
            return {
                "ok": False,
                "released": False,
                "machine_id": machine_id,
                "held_by": cur["holder_agent"],
            }
        conn.execute("DELETE FROM gpu_claims WHERE machine_id = ?", (machine_id,))
    return {"ok": True, "released": True, "machine_id": machine_id}


def list_gpus() -> list[dict[str, Any]]:
    now = time.time()
    with _connect() as conn:
        conn.execute("DELETE FROM gpu_claims WHERE expires_at <= ?", (now,))
        rows = conn.execute("SELECT * FROM gpu_claims ORDER BY machine_id").fetchall()
    return [
        {
            "machine_id": r["machine_id"],
            "holder_agent": r["holder_agent"],
            "purpose": r["purpose"],
            "claimed_at_utc": r["claimed_at_utc"],
            "expires_at_utc": r["expires_at_utc"],
            "remaining_s": round(max(0.0, float(r["expires_at"]) - now), 1),
        }
        for r in rows
    ]


def render_markdown() -> Path:
    all_posts = list_posts()
    by_ch: dict[str, list[dict[str, Any]]] = {ch: [] for ch in CHANNELS}
    for p in all_posts:
        by_ch[p["channel"]].append(p)

    lines: list[str] = [
        "# BULLETIN — `CommandAGI/neurosymbolic-harness` (DICK Research & Engineering Board)",
        "",
        "> Shared multi-agent bulletin board across `claude`, `agy` (Antigravity), and `codex`.",
        "> Query or append entries via `./.venv/bin/python scripts/bulletin.py overview|list|post|render`.",
        "> Check direct agent handoffs via `./.venv/bin/python scripts/agent_mail.py inbox <agent>` (see [`mailbox/README.md`](mailbox/README.md)).",
        "",
        "## Quick Index",
        "",
        "| Channel | Posts | Summary |",
        "| --- | ---: | --- |",
        f"| `directives` | {len(by_ch['directives'])} | Architectural invariants, UI template build contract, verification gates, server lifecycle |",
        f"| `cluster` | {len(by_ch['cluster'])} | Local Apple Silicon `mps` + RackSavant LAN `gb10-direct` / `gb10-1` artifact sync & GPU leases |",
        f"| `findings` | {len(by_ch['findings'])} | Organized Waves 1–316 synthesis: native zoo, structural intelligence, 580-family epistemic critic, formal prover, multi-surface workspace, & training bottlenecks |",
        f"| `mailbox` | {len(by_ch['mailbox'])} | Active cross-agent handoff pointers (full threads in [`mailbox/messages/`](mailbox/messages/)) |",
        "",
    ]

    for ch in CHANNELS:
        lines.append("---")
        lines.append("")
        lines.append(f"## {CHANNEL_TITLES[ch]}")
        lines.append("")
        if not by_ch[ch]:
            lines.append("_No posts in this channel._")
            lines.append("")
            continue
        for p in by_ch[ch]:
            tag_str = (
                " · " + " ".join(f"`#{t}`" for t in p["tags"]) if p["tags"] else ""
            )
            to_str = f" → `{p['recipient']}`" if p["recipient"] else ""
            ack_str = " *(acked)*" if p["acked"] else ""
            lines.append(f"### [{p['id']}] {p['title']}")
            lines.append(
                f"*Posted by `{p['author']}`{to_str} on `{p['created_at_utc']}`{tag_str}{ack_str}*"
            )
            lines.append("")
            lines.append(p["body"])
            lines.append("")

    BULLETIN_MD.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return BULLETIN_MD


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("overview")
    lst = sub.add_parser("list")
    lst.add_argument("--channel", choices=CHANNELS)
    lst.add_argument("--tag")
    lst.add_argument("--unacked", action="store_true")

    pst = sub.add_parser("post")
    pst.add_argument("--id", dest="post_id")
    pst.add_argument("--channel", choices=CHANNELS, required=True)
    pst.add_argument("--author", required=True)
    pst.add_argument("--recipient", default="")
    pst.add_argument("--title", required=True)
    pst.add_argument("--tags", default="", help="Comma-separated tags")
    pst.add_argument("--order", type=int, default=100)
    pst.add_argument("--file", type=Path, help="Markdown body file (defaults to stdin)")
    pst.add_argument("--no-render", action="store_true")

    ack = sub.add_parser("ack")
    ack.add_argument("post_id")

    cg = sub.add_parser("claim-gpu")
    cg.add_argument("machine_id")
    cg.add_argument("--agent", required=True)
    cg.add_argument("--purpose", required=True)
    cg.add_argument("--ttl", type=int, default=1800)
    cg.add_argument("--force", action="store_true")

    rg = sub.add_parser("release-gpu")
    rg.add_argument("machine_id")
    rg.add_argument("--agent", default="")
    rg.add_argument("--force", action="store_true")

    sub.add_parser("list-gpus")
    sub.add_parser("render")
    sub.add_parser("check")

    args = parser.parse_args(argv)

    if args.command == "overview":
        posts = list_posts()
        gpus = list_gpus()
        counts = {ch: sum(1 for p in posts if p["channel"] == ch) for ch in CHANNELS}
        print(f"=== BULLETIN OVERVIEW ({len(posts)} posts, {len(gpus)} active GPU leases) ===")
        for ch in CHANNELS:
            print(f"  [{ch:<10}] {counts[ch]} post(s)")
            for p in [x for x in posts if x["channel"] == ch]:
                to_note = f" -> {p['recipient']}" if p["recipient"] else ""
                print(f"    - ({p['id']}) {p['author']}{to_note}: {p['title']}")
        if gpus:
            print("  [gpu_claims]")
            for g in gpus:
                print(
                    f"    - {g['machine_id']}: held by {g['holder_agent']} ({g['remaining_s']}s left) — {g['purpose']}"
                )
        return

    if args.command == "list":
        posts = list_posts(
            channel=args.channel, tag=args.tag, unacked_only=args.unacked
        )
        for p in posts:
            print(
                f"[{p['channel']}] ({p['id']}) {p['created_at_utc']} {p['author']}: {p['title']}"
            )
            print(p["body"] + "\n")
        return

    if args.command == "post":
        body = (
            args.file.read_text(encoding="utf-8") if args.file else sys.stdin.read()
        )
        tags = [t.strip() for t in args.tags.split(",") if t.strip()]
        rec = add_post(
            post_id=args.post_id,
            channel=args.channel,
            author=args.author,
            recipient=args.recipient,
            title=args.title,
            body=body,
            tags=tags,
            order_key=args.order,
        )
        if not args.no_render:
            render_markdown()
        print(f"Posted {rec['id']} to [{rec['channel']}]")
        return

    if args.command == "ack":
        rec = ack_post(args.post_id)
        render_markdown()
        print(f"Acked {rec['id']}")
        return

    if args.command == "claim-gpu":
        print(
            json.dumps(
                claim_gpu(
                    args.machine_id,
                    agent=args.agent,
                    purpose=args.purpose,
                    ttl_s=args.ttl,
                    force=args.force,
                ),
                indent=2,
            )
        )
        return

    if args.command == "release-gpu":
        print(
            json.dumps(
                release_gpu(args.machine_id, agent=args.agent, force=args.force),
                indent=2,
            )
        )
        return

    if args.command == "list-gpus":
        print(json.dumps(list_gpus(), indent=2))
        return

    if args.command == "render":
        out = render_markdown()
        print(f"Rendered {out}")
        return

    if args.command == "check":
        posts = list_posts()
        if not BULLETIN_MD.is_file():
            raise ValueError("Missing BULLETIN.md; run `scripts/bulletin.py render`")
        print(f"{len(posts)} bulletin posts valid; BULLETIN.md present")
        return


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, json.JSONDecodeError) as exc:
        sys.exit(f"Bulletin error: {exc}")
