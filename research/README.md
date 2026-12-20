# Research Program — `CommandAGI/neurosymbolic-harness` (DICK)

This repository is a headless foundational intelligence research lab investigating computational substrates, symbolic–neural coupling, post-training algorithms, continual memory, and fail-closed verification across the **DICK** model family (`DICK-large` `40.89M`, `DICK-medium` `21.43M`, `DICK-small` `11.75M`) and competing baselines.

There is **no standalone web UI/UX** in this repository. User-facing interfaces live in CommandAGI and ComputaCo; this repository focuses strictly on **discovering, ablating, and benchmarking computational techniques** that advance the quality-adjusted intelligence–compute Pareto frontier.

---

## 1. Research Directory Structure

```
research/
├── README.md                 # Methodology, decontamination rules, and experiment lifecycle
├── LESSONS.md                # Cumulative empirical & engineering lessons (L01..L15, append-only)
├── index.jsonl               # Machine-readable registry of completed & active studies
├── references/
│   ├── PORTFOLIO_INDEX.md    # 59-work cross-portfolio symbolic & neurosymbolic atlas (2016-2026)
│   └── portfolio_index.jsonl # Machine-readable JSONL index across jvboid.dev, TensaCo, CommandAGI & 9 orgs
├── techniques/
│   └── CATALOG.md            # Competing-technique matrix (Tracks T1..T6) & portfolio-harvested arms
└── preregistrations/
    └── PREREG-*.md           # Preregistered hypotheses, matched budgets, & Falsification criteria
```

Companion directories at the repository root:
- [`training/`](../training/) — From-scratch PyTorch architecture zoo (`dick_arch_zoo.py`), GB10/MPS trainers, RLVR environments, and 24/7 Expert-Iteration/ORPO daemon (`continuous_dick_research_daemon_gb10.py`).
- [`ts/src/`](../ts/src/) & [`python/neurosymbolic_harness/`](../python/neurosymbolic_harness/) — Dual TypeScript & Python neurosymbolic runtimes, 4-graph Structural Intelligence controller (`ts/src/structural/`), 580-family epistemic comprehension engine, formal theorem prover/falsifier, and exact combinatorial/symbolic solvers.
- [`contracts/`](../contracts/) — Draft 2020-12 JSON Schemas (`operator.schema.json`, `bridge.schema.json`, `knowledge.schema.json`, `experiment.schema.json`) & hardware-normalized cost model (`cost_model.py`).
- [`benchmarks/`](../benchmarks/) — Reproducible evaluation harnesses (`structural_intelligence_bench.mjs`, `pareto_matrix.mjs`, `compositional_eval.mjs`, `dick_eval_suite.mjs`, `redteam_dick.mjs`, `adversarial_persona_fuzzer.mjs`, `live_audits/`).
- [`artifacts/`](../artifacts/) — Committed JSON/JSONL experimental reports, 65-round GB10 evolution ledger (`continuous_evolution_ledger.jsonl`), tokenizers/vocabs, and 20 schema-sealed experiment bundles (`structural_experiments/E*.json`). Heavy binary weights (`*.pt`, `*.sqlite`, `*.bin`) are gitignored and synced via `scripts/sync-gb10-live.sh`.
- [`BULLETIN.md`](../BULLETIN.md) & [`mailbox/`](../mailbox/) — Multi-agent coordination board (`scripts/bulletin.py`) and session handoff mailbox (`scripts/agent_mail.py`).

---

## 2. Experimental Methodology Rules (Non-Negotiable)

1. **Split Before Slicing (Zero Contamination):**
   - Split all training and evaluation corpora by **semantic concept family, template ancestry, SHA-256 prompt stem, and source provenance** before generating variants (`is_eval_contaminated`, `is_heldout_epistemic_family`, `family_bucket >= 80`).
   - Never split repeated templates randomly. Permanently purge held-out benchmarks (`UNSEEN_CLEAN_CODING_BENCH`, held-out MBPP slice, stem-disjoint GSM/MetaMath slice, and held-out epistemic law families) from every training and replay buffer.
2. **Matched-Budget Head-to-Head Comparisons:**
   - Compare competing architectures and post-training techniques at **matched parameter count, matched training FLOPs/tokens, matched data splits, and matched total inference cost** (counting all routers, critics, retrieval lookups, and sandbox verifiers!).
3. **Separate Semantic Compatibility from Epistemic Truth:**
   - Evaluate absolute energy-threshold / probability calibration (`ECE`, `Brier`, `AUROC`, false-accept rate), never mere positive-vs-negative ranking.
   - Zero fail-open verification paths: require independent certificate checking (`0` false-accepted proofs), isolated `python3 -I` execution, 8-dimension SI + Currency unit algebra, or calibrated abstention (`OPEN_OBLIGATION` / `NOT_UNDERSTOOD` quarantine).
4. **No Hidden Frontier-Model Crutches:**
   - Never delegate inference to external LLM APIs or hidden pretrained LLM weights. If removing a heuristic or external component collapses capability, measure and report that collapse honestly in `LESSONS.md`.
5. **Preregister → Execute → Seal → Log:**
   - Preregister substantial multi-technique comparisons in `research/preregistrations/`, emit schema-validated JSON receipts in `artifacts/` (validated against `contracts/specs/experiment.schema.json`), append a row to `research/index.jsonl`, and record negative results alongside winners in `research/LESSONS.md`.
