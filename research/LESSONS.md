# Research Lessons (`research/LESSONS.md`)

Append-only empirical and architectural findings learned across **Waves 1–316**, the **8-architecture PyTorch Zoo sweeps**, **20 schema-sealed Structural Intelligence experiments**, and **65 rounds of GB10 24/7 Expert Iteration + ORPO**.

---

## L01 — Contractive Looped Recurrence + `ProductKeyMemory` Beats Parameter-Matched Dense Transformers on State Tracking, Not Brute Encyclopedic Recall Alone
- **Evidence:** `artifacts/arch_sweep_shardA.json`, `artifacts/arch_sweep_shardB.json`, `artifacts/arch_sweep_phase2_*.json`, `ts/test/arch-zoo.test.mjs`.
- **Finding:** Across 8 from-scratch PyTorch backbones (`transformer`, `ut_loop_param`, `ut_loop_flop`, `deltanet`, `hybrid_deltanet`, `mod_router`, `pkm_memory`, `dick_synth`), weight-tied contractive latent recurrence combined with sparse `ProductKeyMemory` (`dick_synth`) improved multi-step state tracking and memory capacity per active FLOP while preserving strict causal prefix invariance (`< 1e-4` future perturbation delta). However, sub-50M pure neural weights remain inefficient as static encyclopedias compared to coupling them with typed `ClaimGraph` + SQLite/int8 associative retrieval.

## L02 — Dense Fine-Tuning Suffers `60.7%` Catastrophic Forgetting and `0%` Surgical Unlearning; Typed `ClaimGraph` + Defeasible `TMS` Achieves `100%` in `3.1 ms`
- **Evidence:** `artifacts/structural_experiments/E05-CONTINUAL-RETENTION-AND-REVOCATION.json`, `training/run_multiscale_and_continual_gb10.py`.
- **Finding:** Updating dense neural weights on sequential domain packs destroyed `60.7%` of prior domain accuracy and provided zero mechanism to surgically revoke a single falsified premise and its downstream entailments. Storing discrete factual/law updates in a provenance-tagged `ClaimGraph` coupled to a defeasible `ProbabilisticLogicTMS` + localized `ProductKeyMemory` slot updates achieved `100%` continual retention, `100%` contradiction handling, and `100%` dependency-directed revocation cascade in `3.1 ms`.

## L03 — Pure Temperature `pass@k` Expert Iteration Hits a Sparse-Reward Wall (`stallStreak: 17`) on Multi-Step Unseen Code & Math at 41M Scale
- **Evidence:** `artifacts/continuous_evolution_ledger.jsonl` (Rounds 1–65 on `gb10-direct`, `DICK-large` `40.89M`).
- **Finding:** Monolithic reference-free `ORPO` + verified self-play drove `mbppHeldoutPassAt1` to **`70.0%`**, `heldoutEpistemicPassAt1` to **`93.33%`**, and `valPpl` to **`2.28`**, **then stalled for 17 consecutive rounds** (`Rounds 48–65`) at `unseenCodePassAt1 = 5.56%` and `heldoutMathPassAt1 = 6.67%`.
- **Root Cause:** When a 15-line algorithm or 4-step symbolic derivation has `< 10^-4` random completion probability under temperature sampling, `K = 8..16` rollouts return `0/K` passing candidates — producing **zero `(winner, loser)` ORPO preference pairs** on the exact frontier tasks that carry the highest information gain.
- **Implication for Track T2:** Replace blind `0%-prefix` self-play on `0/K`-solved tasks with **annealed partial-prefix completion rollouts (`50% → 25% → 0%` verified structural prefixes)**, **step-level verifier credit (`RLVR`/`GRPO`)**, and **execution-trace distillation** from verified symbolic solvers/provers.

## L04 — `55%` Structural-Feature Dropout Forces `DickComprehensionCriticNet` to Learn Genuine BPE Cross-Sentence Semantics (`97.6%` Zero-Feature Held-Out Accuracy)
- **Evidence:** `training/train_dick_comprehension_critic_gb10.py`, `artifacts/dick_comprehension_critic_report.json` (Critic v77, `580` concept families, `7,050` unseen-family validation samples).
- **Finding:** Without structural-feature dropout, a hybrid neural+symbolic critic lazily relies 100% on the 8 scalar symbolic summary features and ignores the BPE token sequence. Applying `55%` Bernoulli dropout to the structural feature vector during AdamW training forced the `3.41M`-parameter BPE cross-sentence encoder to achieve **`97.62%` binary and `97.60%` 5-way failure-mode accuracy from raw BPE tokens alone** (and **`100.0%` / `0.0001` ECE** when fused with structural features) on strictly held-out concept families.

## L05 — Pairwise Ranking Margin Alone Leaves Absolute Energy Thresholds Uncalibrated (`E-CALIBRATION-01`)
- **Evidence:** `artifacts/structural_experiments/E-CALIBRATION-01.json`, `training/recalibrate_energy_pair_head.py`.
- **Finding:** Contrastive ranking loss (`E(x, y+) < E(x, y-)`) separates positive from negative routes *within* a prompt while allowing global energy drift across prompt lengths and domains — causing fail-open misfires on out-of-distribution inputs. Adding explicit absolute-threshold margin calibration + out-of-scope abstention anchors is mandatory for calibrated fail-closed routing.

## L06 — Sequential `python3 -I` Subprocess Spawning Starves GPU Duty Cycle During RLVR / Expert-Iteration Harvesting
- **Evidence:** `artifacts/continuous_evolution_ledger.jsonl` (`durationSec ≈ 1350s` per round on `gb10-direct`).
- **Finding:** Spawning hundreds of short-lived `python3 -I` verification subprocesses serially between GPU rollout batches dominates wall-clock round duration. Verification harnesses on 20-core Grace-ARM / multi-core hosts must batch assertions into a persistent pre-forked worker pool with strict timeouts.

## L07 — `GUI === API === MCP` Shared State Mutation (`Trace2World`) Eliminates Multi-Modal Simulator Drift at `< 100 µs` Snapshot Cost
- **Evidence:** `ts/src/unified-world.ts`, `ts/src/trace2world.ts`, `artifacts/structural_experiments/E11-THREE-TRACK-COMPUTER-GROUNDING.json`.
- **Finding:** Maintaining separate mock backends for GUI clicks vs. REST API calls vs. MCP tool calls inevitably creates reward-hacking discrepancies. Compiling application contracts *before* transition synthesis so GUI, API, and MCP actions mutate one canonical deterministic state achieves `< 100 µs` copy-on-write branching for tree search while reserving real micro-VMs (`unkernel-{linux,macos,windows}`) for full-OS integration fidelity.
