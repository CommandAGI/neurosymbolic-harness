#!/usr/bin/env python3
"""Repo-local Markdown mailbox between agent sessions (zero external pip dependencies).

Compatible with the YAML-frontmatter message format and CLI verbs used across sibling
repositories (`inbox`, `thread`, `new`, `reply`, `check`, `schema`), implemented purely
with the Python 3 standard library so `.venv/bin/python` and system `python3` both work
out of the box.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1] / "mailbox"
SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,79}$")
KINDS = (
    "task",
    "ack",
    "question",
    "answer",
    "update",
    "blocked",
    "handoff",
    "done",
    "closed",
)
HEADER_FIELDS = (
    "version",
    "id",
    "thread",
    "parent",
    "sender",
    "to",
    "kind",
    "subject",
    "created",
    "archived",
)

SCHEMA_DOC = {
    "title": "Header",
    "type": "object",
    "additionalProperties": False,
    "required": [
        "version",
        "id",
        "thread",
        "parent",
        "sender",
        "to",
        "kind",
        "subject",
        "created",
    ],
    "properties": {
        "version": {"const": 1, "type": "integer"},
        "id": {"pattern": SLUG_RE.pattern, "type": "string"},
        "thread": {"pattern": SLUG_RE.pattern, "type": "string"},
        "parent": {
            "anyOf": [
                {"pattern": SLUG_RE.pattern, "type": "string"},
                {"type": "null"},
            ]
        },
        "sender": {"pattern": SLUG_RE.pattern, "type": "string"},
        "to": {"pattern": SLUG_RE.pattern, "type": "string"},
        "kind": {"enum": list(KINDS), "type": "string"},
        "subject": {
            "maxLength": 160,
            "minLength": 1,
            "pattern": r"^[^\r\n]+$",
            "type": "string",
        },
        "created": {"format": "date-time", "type": "string"},
        "archived": {"default": False, "type": "boolean"},
    },
}


@dataclass(frozen=True)
class Header:
    version: int
    id: str
    thread: str
    parent: str | None
    sender: str
    to: str
    kind: str
    subject: str
    created: datetime
    archived: bool = False

    def validate(self) -> "Header":
        if self.version != 1:
            raise ValueError(f"Unsupported version {self.version!r} (expected 1)")
        for label, val in (
            ("id", self.id),
            ("thread", self.thread),
            ("sender", self.sender),
            ("to", self.to),
        ):
            if not isinstance(val, str) or not SLUG_RE.match(val):
                raise ValueError(f"Invalid {label} slug: {val!r}")
        if self.parent is not None and (
            not isinstance(self.parent, str) or not SLUG_RE.match(self.parent)
        ):
            raise ValueError(f"Invalid parent slug: {self.parent!r}")
        if self.kind not in KINDS:
            raise ValueError(f"Invalid kind {self.kind!r}; expected one of {KINDS}")
        if (
            not isinstance(self.subject, str)
            or not (1 <= len(self.subject) <= 160)
            or "\n" in self.subject
            or "\r" in self.subject
        ):
            raise ValueError(f"Invalid subject: {self.subject!r}")
        if not isinstance(self.created, datetime) or self.created.tzinfo is None:
            raise ValueError("created timestamp must be timezone-aware")
        if not isinstance(self.archived, bool):
            raise ValueError("archived must be boolean")
        return self


def _parse_scalar(raw: str):
    s = raw.strip()
    if s in ("null", "~", ""):
        return None
    if s == "true":
        return True
    if s == "false":
        return False
    if re.fullmatch(r"-?\d+", s):
        return int(s)
    if (s.startswith("'") and s.endswith("'")) and len(s) >= 2:
        return s[1:-1].replace("''", "'")
    if (s.startswith('"') and s.endswith('"')) and len(s) >= 2:
        return json.loads(s)
    return s


def _parse_yaml_header(text: str) -> Header:
    data: dict[str, object] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if ":" not in raw_line:
            raise ValueError(f"Malformed frontmatter line: {raw_line!r}")
        key, _, rest = raw_line.partition(":")
        k = key.strip()
        if k not in HEADER_FIELDS:
            raise ValueError(f"Unexpected frontmatter field: {k!r}")
        if k in data:
            raise ValueError(f"Duplicate frontmatter field: {k!r}")
        data[k] = _parse_scalar(rest)

    missing = [
        req
        for req in (
            "version",
            "id",
            "thread",
            "parent",
            "sender",
            "to",
            "kind",
            "subject",
            "created",
        )
        if req not in data
    ]
    if missing:
        raise ValueError(f"Missing frontmatter fields: {missing}")

    created_raw = str(data["created"])
    if created_raw.endswith("Z"):
        created_raw = created_raw[:-1] + "+00:00"
    created_dt = datetime.fromisoformat(created_raw)

    return Header(
        version=int(data["version"]),  # type: ignore[arg-type]
        id=str(data["id"]),
        thread=str(data["thread"]),
        parent=None if data["parent"] is None else str(data["parent"]),
        sender=str(data["sender"]),
        to=str(data["to"]),
        kind=str(data["kind"]),
        subject=str(data["subject"]),
        created=created_dt,
        archived=bool(data.get("archived", False)),
    ).validate()


def _format_yaml_scalar(val: object) -> str:
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, int):
        return str(val)
    s = str(val)
    if SLUG_RE.match(s):
        return s
    return "'" + s.replace("'", "''") + "'"


def _dump_yaml_header(h: Header) -> str:
    iso = h.created.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    pairs = [
        ("version", h.version),
        ("id", h.id),
        ("thread", h.thread),
        ("parent", h.parent),
        ("sender", h.sender),
        ("to", h.to),
        ("kind", h.kind),
        ("subject", h.subject),
        ("created", iso),
        ("archived", h.archived),
    ]
    return "\n".join(f"{k}: {_format_yaml_scalar(v)}" for k, v in pairs) + "\n"


def read_messages(root: Path = ROOT) -> dict[str, tuple[Header, str]]:
    messages: dict[str, tuple[Header, str]] = {}
    msg_dir = root / "messages"
    if not msg_dir.exists():
        return messages
    for path in sorted(msg_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        if not text.startswith("---\n"):
            raise ValueError(f"Invalid message {path.name}: missing opening ---")
        head, sep, body = text[4:].partition("\n---\n")
        if not sep or not body.strip():
            raise ValueError(f"Invalid message {path.name}: missing closing --- or empty body")
        m = _parse_yaml_header(head)
        if path.stem != m.id:
            raise ValueError(f"Wrong filename {path.name} for id={m.id}")
        messages[m.id] = (m, body.strip())

    depths: dict[str, int] = {}
    for m, _ in messages.values():
        seen: set[str] = set()
        cur = m
        while cur.parent:
            if cur.id in seen or cur.parent not in messages:
                raise ValueError(f"Broken reply chain at {cur.id}")
            seen.add(cur.id)
            cur = messages[cur.parent][0]
        if cur.id != m.thread:
            raise ValueError(f"Wrong thread root for {m.id}: expected {cur.id}, got {m.thread}")
        depths[m.id] = len(seen)

    return dict(
        sorted(
            messages.items(),
            key=lambda pair: (depths[pair[0]], pair[1][0].created, pair[0]),
        )
    )


def post(root: Path, m: Header, body: str) -> Path:
    m.validate()
    if not body.strip():
        raise ValueError("Empty message body")
    directory = root / "messages"
    directory.mkdir(exist_ok=True, parents=True)
    path = directory / f"{m.id}.md"
    content = "---\n" + _dump_yaml_header(m) + "---\n\n" + body.strip() + "\n"
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=directory, delete=False
    ) as f:
        f.write(content)
        tmp_name = f.name
    try:
        try:
            os.link(tmp_name, path)
        except FileExistsError:
            existing, old_body = read_messages(root)[m.id]
            same_meta = (
                existing.version == m.version
                and existing.id == m.id
                and existing.thread == m.thread
                and existing.parent == m.parent
                and existing.sender == m.sender
                and existing.to == m.to
                and existing.kind == m.kind
                and existing.subject == m.subject
                and existing.archived == m.archived
            )
            if old_body != body.strip() or not same_meta:
                raise ValueError(
                    f"Message ID {m.id!r} already used with different content"
                ) from None
    finally:
        Path(tmp_name).unlink(missing_ok=True)
    return path


def main(argv: list[str] | None = None, root: Path = ROOT) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="command", required=True)
    for op in ("new", "reply"):
        cmd = cmds.add_parser(op)
        cmd.add_argument("--from", dest="sender", required=True)
        cmd.add_argument("--to", required=op == "new")
        cmd.add_argument(
            "--kind", choices=KINDS, default="task" if op == "new" else "update"
        )
        cmd.add_argument("--id", required=op == "new")
        cmd.add_argument("--file", type=Path, help="Markdown body, defaults to stdin")
        if op == "new":
            cmd.add_argument("--subject", required=True)
        else:
            cmd.add_argument("parent")
    inbox = cmds.add_parser("inbox")
    inbox.add_argument("agent")
    inbox.add_argument("--all", action="store_true")
    cmds.add_parser("thread").add_argument("message")
    cmds.add_parser("check")
    cmds.add_parser("schema")
    args = parser.parse_args(argv)

    if args.command == "schema":
        print(json.dumps(SCHEMA_DOC, indent=2))
        return

    messages = read_messages(root)
    if args.command == "check":
        schema_path = root / "schema.json"
        if not schema_path.is_file() or json.loads(schema_path.read_text(encoding="utf-8")) != SCHEMA_DOC:
            raise ValueError("Missing or stale mailbox/schema.json")
        print(f"{len(messages)} messages valid")
        return

    if args.command in {"inbox", "thread"}:
        thread = messages[args.message][0].thread if args.command == "thread" else None
        answered = {(m.parent, m.sender) for m, _ in messages.values() if m.parent}
        closed = {
            m.thread
            for m, _ in messages.values()
            if m.kind == "closed" and m.sender == messages[m.thread][0].sender
        }
        ordered = (
            messages.values()
            if thread
            else sorted(messages.values(), key=lambda x: (x[0].created, x[0].id))
        )
        for m, body in ordered:
            if thread:
                if m.thread != thread:
                    continue
            elif m.to != args.agent or (
                not args.all
                and (m.archived or m.thread in closed or (m.id, m.to) in answered)
            ):
                continue
            print(
                f"{m.created.isoformat()} [{m.kind}] {m.sender} -> {m.to}  {m.subject}  ({m.id})"
            )
            if thread:
                print(body + "\n")
        return

    parent = messages[args.parent][0] if args.command == "reply" else None
    identifier = args.id or uuid4().hex
    header = Header(
        version=1,
        id=identifier,
        thread=parent.thread if parent else identifier,
        parent=parent.id if parent else None,
        sender=args.sender,
        to=args.to or (parent.sender if parent else ""),
        kind=args.kind,
        subject=parent.subject if parent else args.subject,
        created=datetime.now(timezone.utc),
    )
    body_text = (
        args.file.read_text(encoding="utf-8") if args.file else sys.stdin.read()
    )
    print(post(root, header, body_text))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError) as exc:
        sys.exit(f"Mailbox error: {exc}")
