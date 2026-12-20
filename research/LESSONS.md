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


---

## Cross-Portfolio Compounded Lessons (`L08–L15`, Harvested from [`research/references/PORTFOLIO_INDEX.md`](references/PORTFOLIO_INDEX.md))

## L08 — Readout Representation Outweighs Backbone Architecture Choice by `> 4×` (`symbolic-ai-models`)
- **Evidence:** `JacobFV/symbolic-ai-models` (`jvboid.dev/work/symbolic-ai-models`), `research/references/portfolio_index.jsonl` (`P2-symbolic-ai-models`).
- **Finding:** Across 20+ symbolic, neurosymbolic, and neural models (`74`-param rule/`CTW`/`ILP` learners up to `~1M`-param Transformers, `TPR`, `HRR`, `NDR`, and Copycat workspaces) evaluated on dual next-token + masked-term-node prediction, changing **only** the readout interface of a single trained backbone from serialized text tokens (`0.085`) to typed graph moves (`0.508`) produced a **`+0.423` accuracy gain** — exceeding the `~0.10` spread across all 20 architectures combined by more than `4×`.
- **Implication for DICK (`T1`, `T2`, `T3`):** Directly explains why `40.89M` `DICK-large` reaches `93.3%` on structured epistemic judgements yet stalls when serializing 15-line unseen algorithms character-by-character (`L03`). Emit **typed AST / `SkillGraph` operator moves** first and lower deterministically through `ts/src/materialize.ts`.

## L09 — Enforce Type & Role Legality Before Softmax, Crystallize via End-of-Training `argmax`, and Compile to SSA (`TCN`)
- **Evidence:** `JacobFV/typed-crystallization-networks` (`jvboid.dev/work/typed-crystallization-networks`), `P1-typed-crystallization-networks`.
- **Finding:** Masking type- and role-illegal `(operator, binding)` pairs out of the softmax *before* optimization enabled `TCN` to recover machine-precision physical laws (`≤ 1e-7` vs `1.8e-2` MLP) and `12/12` GUI parse trees from 6 screens (`0/12` for 9 CNNs on 192 screens). Conversely, **four progressive node-freezing schedules all lost to plain equal-compute end-of-training `argmax`** (`2.53–2.94` vs `3.63–3.78`), and interpreting crystallized graphs in uncompiled Python was **`300–556×` slower** (`18,375 ms` vs `31–61 ms`).
- **Implication for DICK (`T3`):** Never use progressive irreversible node freezing during sketch induction, and always lower crystallized `SkillGraph` macros to compiled SSA/native TS/C circuits rather than interpreted AST walkers.

## L10 — Tri-Substrate `ALG.0/1/2` Equivalence, `alg2_bias` QK Projection, and Off-Path `45 µs` Micro-Programs (`TensorCode`)
- **Evidence:** `TensaCo/tensacode` (`tensorcode.program`, `tensorcode.algorithm`, `jvboid.dev/work/tensacode`), `P1-tensacode`.
- **Finding:** Authoring bounded SSA circuits *off* the live request path produced a **`1,770`-byte** artifact running in **`~45 µs/call` on CPU** with **`0` errors on claimed hidden inputs** plus clean escalation and repair on unclaimed traffic. Furthermore, `alg2_bias` ($\text{bias}[h] = \sum_r s_{h,r} P_q A_r P_k^\top$, zero-initialized at step 0) injects symbolic role-adjacency matrices directly into multi-head attention QK logits while failing closed against `ALG.2 → ALG.0` symbolic export whenever routing remains soft.
- **Implication for DICK (`T1`, `T3`):** Test `T1.alg2_structural_bias` in `training/dick_arch_zoo.py` and wrap compiled `SkillGraph` macros in domain-checked `45 µs` fast-paths with explicit escalation to full search.

## L11 — Weight-Tied Looping Confers `1.73×` Parameter Efficiency, Not Automatic Multi-Hop Deduction; Post-Bootstrap RL Needs Admissibility Gates (`ROAM` & `Tensegra`)
- **Evidence:** `JacobFV/recursive-omnimodal-video-action-model` (`26` exps / `236` runs), `JacobFV/recursive-kimi-linear`, `JacobFV/tensegra` (`570` runs / `225` checkpoints), `P3-roam`, `P3-tensegra`.
- **Finding:** In `ROAM`, `3`-block $\times$ `4`-loop recurrence beat a parameter-matched `12`-block baseline by `1.73×` lower loss (`0.996` DEQ cosine convergence) and `350K` per-loop LoRA beat unfrozen 1-loop, **but did not automatically unlock multi-hop physical/logical reasoning** (and naive joint obs+action degraded actions by `19%`). In `Tensegra`, imitation-bootstrapped 6-boundary symbolic lowering reached `0.93–0.98` IID accuracy, whereas **unconstrained follow-on RL degraded admissibility discipline** and free recurrent policies failed at the `return encoding → policy consumption` boundary.
- **Implication for DICK (`T1`, `T2`, `T3`):** Pair contractive loops + `Recursive Kimi-Linear` chunked commit-boundary heads with explicit `WorkingTaskFrame` state transitions, typed return-encoding slots, and admissibility-penalized RLVR updates.

## L12 — Declared Marginal-Independence Masks (`19.6%` Edges), Block-Retrieval Attention (`BSBR`), and Event-Sparse Laplacian Evolution (`ESGS`) Eliminate Dense Quadratic Waste
- **Evidence:** `CommandAGI/canvas-engineering`, `JacobFV/bsbr`, `JacobFV/laplaccian-sparse-graph-event-embedddings`, `P3-canvas-engineering`, `P3-bsbr`, `P3-esgs-laplacian-events`.
- **Finding:** Declarative region/clock causal masks matched dense accuracy with **`19.6%` of connections (`~5×` faster training)**; native `BSBR` ran **`5.6×` faster than linear attention and `30×` faster than DeltaNet at `L = 1024`** (while zero-shot dense-weight conversion gave `0%` agreement without adaptation); and `ESGS` evolved quiescent graphs in $O(K)$ Laplacian spectral coordinates between asynchronous innovation events with lazy spatial binding on query.
- **Implication for DICK (`T1`, `ts/src/neural.ts`):** Train `BSBR` + `Canvas Engineering` masks natively from scratch (`T1.bsbr_esgs`) and replace synchronous `OmniGraph` polling with `ESGS` event-sparse spectral state updates.

## L13 — Compact Shared Implicit Substrates (`IBM-1` `+324%` Ablation), Budgeted `L0..L5` Query Apertures, and Disagreement-Preserving Rival-Hypothesis Ledgers
- **Evidence:** `Super-Cognition-Labs/IBM-1` (`3.84M` kernel $\to$ 16 heads), `JacobFV/win`, `JacobFV/belief-graph-orchestrator`, `JacobFV/dynagraph`, `JacobFV/world-model`, `JacobFV/the-shape-of-experience`, `TensaCo/tensacode` (`Investigator`).
- **Finding:** Bypassing `IBM-1`'s shared `3.84M` dynamical kernel for isolated modality heads worsened loss by **`+324%`**. Across `belief-graph-orchestrator`, `world-model`, `lexsims.com`, and `the-shape-of-experience`, reliable long-horizon cognition required: (a) immutable `Evidence` strictly type-separated from revisable `Belief`/`Hypothesis` nodes, (b) **source-stratified `L0..L5` query apertures** preventing whole-graph context thrashing, (c) multi-source disagreement preservation, and (d) pairing every uncertain claim with its **strongest rival hypothesis** (`rivalHypothesis`).
- **Implication for DICK (`T4`, `T5`):** Enforce budgeted query apertures + mandatory `rivalHypothesis` slots over DICK's `ClaimGraph` and CommandAGI's `38.26 GiB` 6-source unified KG (`T4.aperture_belief_sourcing`).

## L14 — Compact `JEV` Accessibility Symbol Tables Beat Raw Pixel Loops (`35/38` vs `23/38`, `132 ms` Chooser) Under Target-State-Only Verdicts
- **Evidence:** `/Users/jacob/Code/commandagi/docs/research/computer-use-harnesses.md` (`126+` live Xvfb desktop runs), `core/packages/domain/world/symbolic/{expr.js, skills.js}`, `P6-commandagi-jev-bakeoff`.
- **Finding:** Projecting OS/browser accessibility state into a deterministic numbered `jev-table` achieved **`35/38` (`92.1%`) vs. `23/38` (`60.5%`)** for pixel-coordinate baselines. The compact target chooser consumed just **`132 ms` (`11%` of wall time)** while external frontier LLM writers consumed `77–85%` of latency/cost — and self-reported agent `"done"` claims produced false passes whenever unchecked against actual post-action target state.
- **Implication for DICK (`T6`):** Standardize `jev-table` as DICK's primary structured GUI observation encoding (`T6.jev_and_lazy_world`) and enforce post-action target-environment verdicts with zero credit for self-reported completion.

## L15 — Low-Rank Evolution Strategies (`EGGROLL`) and Verifier-Gated Substrate Self-Mutation (`FieldRatchet`) Optimize Cleanly Across Non-Differentiable Symbolic Boundaries
- **Evidence:** `JacobFV/eggroll-trainer` (`~100×` low-rank ES speedup), `JacobFV/fieldratchet` (`+78%` over SA, `+24%` zero-shot transfer), `JacobFV/tensor-computer`, `JacobFV/my-little-brain` (`106 → 42` gates).
- **Finding:** While unrolled assembly-level backpropagation hits severe gradient vanishing and discretization cliffs (`Tensor Computer`), **`EGGROLL` low-rank perturbations** ($\Delta W = \frac{\sigma}{\sqrt{r}} A B^\top$, $O(r(m+n))$) and **`FieldRatchet` verifier-ratcheted rule self-mutation** optimize hybrid continuous-discrete pipelines directly against exact external physics/execution verifiers without requiring differentiable operators.
- **Implication for DICK (`T2`, `T3`, `T5`):** Pair gradient-based prefix-curriculum `ORPO`/`GRPO` on differentiable backbones with `T2.eggroll_hybrid_es` and `T5.rsi_verifier_ratchet` across discrete retrieval, `argmax` crystallization, and sandbox verification boundaries.
