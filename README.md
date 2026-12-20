# `@commandagi/neurosymbolic-harness` — DICK Foundational Intelligence Research Lab

Open-source research repository (`MIT`) investigating neurosymbolic architectures, compositional Structural Intelligence, epistemic metacognition, formal proof/falsification search, and sample-efficient post-training across the **DICK** unified model family (`DICK-large` `40.89M`, `DICK-medium` `21.43M`, `DICK-small` `11.75M`) and competing baselines.

> **Headless Research Scope:** This repository contains **zero standalone web UI/UX**. Product interfaces live in CommandAGI and ComputaCo; this repository is structured strictly for exploring, ablating, and benchmarking competing computational techniques (`research/techniques/CATALOG.md`).

---

## Repository Map

```
neurosymbolic-harness/
├── BULLETIN.md               # Organized multi-agent research, cluster, & benchmark board
├── AGENTS.md / CLAUDE.md     # Agent workflow, invariants, & mailbox coordination guide
├── research/                 # Research methodology, technique catalog, lessons, & cross-portfolio index
│   ├── README.md             # Decontamination & matched-compute experimental rules
│   ├── LESSONS.md            # Empirical findings & negative results (L01..L15)
│   ├── index.jsonl           # Machine-readable registry of completed & active studies
│   ├── references/           # PORTFOLIO_INDEX.md + portfolio_index.jsonl (59 works across jvboid.dev, TensaCo, CommandAGI & orgs)
│   ├── techniques/CATALOG.md # Competing-technique design space (Tracks T1..T6)
│   └── preregistrations/     # Preregistered multi-arm experimental protocols
├── training/                 # PyTorch from-scratch architecture zoo, RLVR envs, & GB10/MPS trainers
│   ├── dick_arch_zoo.py      # 8-backbone zoo (Transformer, UT-Loop, DeltaNet, MoD, PKM, DICK-Synth)
│   ├── continuous_dick_research_daemon_gb10.py  # 24/7 execution-verified Expert Iteration + ORPO
│   └── train_dick_comprehension_critic_gb10.py  # 580-family BPE + structural epistemic critic trainer
├── ts/                       # Zero-dependency TypeScript runtime & 1,229+ integration test suite
│   └── src/
│       ├── structural/       # 4-Graph CognitiveController, SI+Currency unit algebra, schema-checked packs
│       ├── epistemic-comprehension.ts  # 580-family claim lifting, closed-book exams, Socratic quarantine
│       ├── proof-planner.ts  # Formal theorem prover (HARD_VERIFIED) & counterexample falsifier (FALSIFIED)
│       ├── systems-and-life.ts         # Exact symbolic math, ODE/PDE, LP/QP, & combinatorial/DP solvers
│       ├── multiturn-discourse.ts      # python3 -I sandbox-verified algorithmic synthesis & systems guides
│       ├── unified-world.ts / trace2world.ts    # GUI === API === MCP (<100 µs snapshot/fork) worlds
│       └── graph.ts / neural.ts / library.ts / materialize.ts  # OmniGraph, low-rank GNN, code compiler
├── python/                   # Zero-dependency Python runtime (`neurosymbolic_harness`) & parity tests
├── contracts/                # Draft 2020-12 JSON Schemas & hardware-normalized cost model
├── benchmarks/               # Reproducible Pareto, Structural Intelligence, Red-Team, Fuzzer, & Live Audits
├── artifacts/                # Committed experiment JSON/JSONL reports & ledgers (binary .pt/.sqlite gitignored)
├── scripts/                  # Headless evaluation API, native MPS/C daemons, SFT generator, Bulletin & Mailbox CLIs
├── bulletin/                 # Durable JSONL ledger backing BULLETIN.md (`scripts/bulletin.py`)
└── mailbox/                  # Cross-session Markdown agent handoffs (`scripts/agent_mail.py`)
```

---

## Quickstart & Verification Suites

```sh
# 1. Compile TypeScript runtime & run the full 1,229+ test suite
npm run test:ts

# 2. Run Python cross-runtime canonical parity & motif induction tests
./.venv/bin/python -m unittest discover -s python/tests

# 3. Run full-system Structural Intelligence & 20 schema-sealed experiments
npm run bench:structural

# 4. Run Pareto compute/quality matrix, compositional generalization, & adversarial red-team
npm run bench:pareto
npm run eval
npm run redteam:dick

# 5. Inspect multi-agent research bulletin & session mailbox
./.venv/bin/python scripts/bulletin.py overview
./.venv/bin/python scripts/agent_mail.py inbox claude
```

---

## Active Technique Exploration Tracks ([`research/techniques/CATALOG.md`](research/techniques/CATALOG.md))

1. **Track T1 — Sequence, Recurrence & Memory Backbones:** Dense Transformer vs. Weight-Tied Universal Transformer (`ut_loop_*`) vs. Gated DeltaNet (`deltanet`, `hybrid_deltanet`) vs. Mixture-of-Depths (`mod_router`) vs. Contractive Looped Recurrence + `ProductKeyMemory` (`dick_synth`) vs. Continuous-Latent / Block-Diffusion rollouts.
2. **Track T2 — Post-Training & Sparse-Reward Credit Assignment:** Scratch `pass@K` Expert Iteration + Monolithic `ORPO` vs. Annealed Partial-Prefix Completion Curriculum (`PREREG-20261220`) vs. Step-Verified `GRPO` vs. Verified Solver/Prover Execution-Trace Distillation.
3. **Track T3 — Symbolic–Neural Coupling:** Fixed Circuit Classification vs. Calibrated Energy Routing (`DickCircuitEnergyNet`) vs. Compositional 4-Graph `CognitiveController` + Wake–Compile–Sleep Macros + Neural Sketch CEGIS.
4. **Track T4 — Continual Knowledge, Metacognition & Surgical Unlearning:** Dense SGD (`60.7%` forgetting) vs. Localized `PKM` Slot Plasticity vs. Typed `ClaimGraph` + Defeasible `ProbabilisticLogicTMS` (`100%` retention & `3.1 ms` revocation) + `DickComprehensionCriticNet` (`100.0%` unseen-family quarantine accuracy).
5. **Track T5 — Long-Horizon Proof & World-Model Search:** Dual Proof/Counterexample Falsification (`0` false-accepted proofs) + Value-Guided Best-First / MCTS Search over `< 100 µs` forked states.
6. **Track T6 — Grounded Environment Execution:** `Trace2World` (`GUI === API === MCP` semantic state parity) + Real `unkernel-{linux,macos,windows}` Micro-VM Postcondition Verification.

---

## License

MIT (`LICENSE`).
