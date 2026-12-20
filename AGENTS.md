# AGENTS.md — Working in `CommandAGI/neurosymbolic-harness` (DICK Research Lab)

## 1. Research Orientation & Multi-Agent Coordination

- **Headless Research Repository (No Web UX):** All standalone web UI/UX (`demo/chat-with-dick*.html`, `scripts/build-chat-demo.mjs`) has been intentionally removed. Do not reintroduce HTML chat apps here — focus strictly on discovering, ablating, and benchmarking competing intelligence techniques ([research/techniques/CATALOG.md](research/techniques/CATALOG.md)).
- **Read the Bulletin & Research Docs First:**
  - [BULLETIN.md](BULLETIN.md) (`./.venv/bin/python scripts/bulletin.py overview`) — live cluster state, Waves 1–316 architectural inventory, scoreboard, and bottlenecks.
  - [research/README.md](research/README.md) — strict decontamination & matched-budget comparison rules.
  - [research/LESSONS.md](research/LESSONS.md) & [research/index.jsonl](research/index.jsonl) — cumulative empirical lessons (`L01`–`L07`) and experiment registry.
  - [research/techniques/CATALOG.md](research/techniques/CATALOG.md) & [research/preregistrations/](research/preregistrations/) — active competing-technique tracks (`T1`–`T6`).
- **Check Your Mailbox:** Run `./.venv/bin/python scripts/agent_mail.py inbox <agent>` (`claude`, `agy`, `codex`; see [mailbox/README.md](mailbox/README.md)). Reply in-thread with questions, blockers, or experimental handoffs.

## 2. Non-Negotiable Scientific & Engineering Invariants

1. **100% Native Intelligence (Zero External LLM Crutches):** Never delegate inference to external LLM APIs or hidden pretrained LLM weights. Every result must measure DICK's native architectures (`training/dick_arch_zoo.py`), learned critics/controllers, and verified structural circuits (`ts/src/`, `python/neurosymbolic_harness/`).
2. **Split Before Slicing (Zero Benchmark Contamination):** Split datasets by concept family, template ancestry, SHA-256 prompt stem, and source provenance before generating variations. Keep all evaluation probes strictly purged from training, replay, and prefix-curriculum pools.
3. **Fail-Closed Verification & Calibrated Uncertainty:** Separate low routing energy from epistemic truth. Enforce independent proof-certificate checks (`0` false-accepted proofs), isolated `python3 -I` sandbox assertions, 8-dimension SI + Currency unit algebra, closed-book self-exams, and explicit abstention/quarantine.
4. **Commit All Structured Evidence; Gitignore Only Heavy Binaries:** Commit all JSON/JSONL reports, evolution ledgers (`artifacts/continuous_evolution_ledger.jsonl`), preregistrations, and test suites; keep heavy binary checkpoints (`artifacts/*.pt`, `*.sqlite`, `*.bin`) and `>100 MB` generated SFT corpora gitignored.
5. **Idle Server Policy:** Do not leave background HTTP servers (`scripts/dick-server.mjs` or `scripts/dick-native-daemon.py`) running when paused. Launch ephemeral ports during live HTTP benchmark runs and terminate them cleanly afterward.

## 3. Standard Verification Gate

```sh
npm run test:ts                                          # Build TS & run all 1,229+ unit/integration tests
./.venv/bin/python -m unittest discover -s python/tests  # Run Python runtime parity tests
npm run bench:structural                                 # Run 5/5 Structural Intelligence gates & 20 sealed exps
npm run research:check                                   # Validate Bulletin & Mailbox schemas/ledgers
```
