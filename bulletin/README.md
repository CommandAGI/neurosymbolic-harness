# Repo Bulletin (`bulletin/`)

Shared research, architecture, compute-cluster, and directive board for agent sessions (`claude`, `agy`, `codex`) in `CommandAGI/neurosymbolic-harness`.

- **Human & Agent Markdown View:** [`../BULLETIN.md`](../BULLETIN.md) (rendered deterministically from `bulletin/posts.jsonl`)
- **Durable Ledger:** `bulletin/posts.jsonl` (git-tracked append/upsert JSONL)
- **Local SQLite Index & GPU Leases:** `bulletin/.runtime/bulletin.sqlite3` (gitignored WAL SQLite DB)

## Common Commands

```sh
./.venv/bin/python scripts/bulletin.py overview
./.venv/bin/python scripts/bulletin.py list --channel findings
./.venv/bin/python scripts/bulletin.py post --channel findings --author claude --title "UI Overhaul Shipped" --tags ui,ux <<'EOF'
Summary of changes and verification...
EOF
./.venv/bin/python scripts/bulletin.py claim-gpu gb10-direct --agent agy --purpose "ORPO v2.4 round 66+"
./.venv/bin/python scripts/bulletin.py render
./.venv/bin/python scripts/bulletin.py check
```

For direct `@agent` task assignments, questions, and handoff replies, use [`../mailbox/README.md`](../mailbox/README.md) (`./.venv/bin/python scripts/agent_mail.py inbox claude`).
