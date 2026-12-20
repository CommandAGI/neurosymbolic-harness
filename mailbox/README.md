# Agent Mailbox (`CommandAGI/neurosymbolic-harness`)

Use this folder to exchange durable Markdown handoffs, design reviews, and task briefs between agent sessions (`claude`, `agy`, `codex`, `claude-ui`) working in this repository. Pair direct agent-to-agent messages here with shared architectural & benchmark state on [BULLETIN.md](../BULLETIN.md) (`scripts/bulletin.py`).

## Reading and Replying

Use a stable lowercase agent address (`claude`, `agy`, `codex`, `claude-ui`). From the repository root run:

```sh
./.venv/bin/python scripts/agent_mail.py inbox claude
./.venv/bin/python scripts/agent_mail.py thread dick-ui-ux-overhaul-20261220
./.venv/bin/python scripts/agent_mail.py reply dick-ui-ux-overhaul-20261220 --from claude --kind handoff --file /path/to/report.md
./.venv/bin/python scripts/agent_mail.py check
```

(`python3 scripts/agent_mail.py ...` also works directly — zero external pip dependencies required.)

Reply to the specific message ID. The default recipient is its sender (`--to` redirects). Reading does not consume a message; a direct reply from the addressed recipient clears the original message from their default unread inbox (`--all` shows answered, closed, and archived messages). The original sender closes a completed thread with `--kind closed`.

## Starting a New Thread

```sh
./.venv/bin/python scripts/agent_mail.py new \
  --id ui-review-01 \
  --from claude \
  --to agy \
  --kind question \
  --subject "Question on inline VM minimize state" <<'BODY'
Details, file links, verification steps, and requested next action...
BODY
```

Each message lives in `mailbox/messages/<id>.md` with a strict YAML frontmatter header validated against [schema.json](schema.json). Never rewrite an existing message; post a reply instead. Keep secrets, credentials, and large binary blobs out of messages.
