# Competing Techniques Catalog (`research/techniques/CATALOG.md`)

Structured design-space matrix for exploring, ablating, and comparing competing intelligence mechanisms in `CommandAGI/neurosymbolic-harness`. Every candidate technique is evaluated against existing champions under matched parameter, training-compute, data-decontamination, and total inference-cost budgets (`research/README.md` §2).

---

## Track T1 — Sequence, Recurrence & Associative Memory Backbones (`training/dick_arch_zoo.py`)

| Technique ID | Mechanism | Status | Primary Hypothesis / Trade-off |
| --- | --- | --- | --- |
| `T1.transformer` | Standard causal Pre-RMSNorm + RoPE + SwiGLU dense Transformer | **Baseline (`artifacts/zoo_transformer_*.pt`)** | Strong parallel pretraining throughput; fixed O(1) sequential reasoning depth per token and O(L) KV cache. |
| `T1.ut_loop` | Weight-tied Universal Transformer (`ut_loop_param`, `ut_loop_flop`) | **Implemented (`artifacts/zoo_ut_loop_*.pt`)** | Shares parameters across recurrent depth steps; tests adaptive test-time compute vs. static layer count. |
| `T1.deltanet` | Gated Delta-Rule Linear Attention & Hybrid Local+Delta (`deltanet`, `hybrid_deltanet`) | **Implemented (`artifacts/zoo_*deltanet_*.pt`)** | Fast associative key-value erasure/overwrite in O(d^2) recurrent state; compare multi-hop recall fidelity vs. softmax attention. |
| `T1.mod_router` | Mixture-of-Depths dynamic token-skipping router (`mod_router`) | **Implemented (`artifacts/zoo_mod_router_*.pt`)** | Allocates FLOPs conditionally to high-entropy tokens; measure quality-per-FLOP vs. router instability. |
| `T1.dick_synth` | Contractive Looped Latent Recurrence + Sparse `ProductKeyMemory` (`DICK-small/medium/large`) | **Champion (`artifacts/dick_circuit_*.pt`)** | Decouples procedural reasoning depth (contractive loops) from factual slot capacity (`PKM`); supports localized online slot plasticity. |
| `T1.latent_thought` | Continuous-latent recurrent rollout (`Coconut`-style `<bot>..<eot>`), `Recursive Kimi-Linear` `K`-step chunked latent refinement + commit-boundary head, & Block Discrete Diffusion (`BD3-LM`) | **Next Exploration (`P3-recursive-kimi-linear`)** | Tests whether refining 64–128 token chunks across `K` contractive latent loops before discrete commitment beats immediate token emission on multi-step planning. |
| `T1.alg2_structural_bias` | `TensorCode` `alg2_bias` ($P_q A_{\text{role}} P_k^\top$), `Tensegra` $B\times R\times N\times N$ relation QK bias, & `Canvas Engineering` block-sparse marginal-independence masks (`19.6%` edges) | **Portfolio Harvest (`P1-tensacode`, `P3-tensegra`, `P3-canvas-engineering`)** | Zero-initialized symbolic role-adjacency QK biases + hard region/clock masks inject `WorkingTaskFrame` graph topology directly into attention geometry (`~5×` mask speedup). |
| `T1.bsbr_esgs` | Native `BSBR` chunk-local + block-retrieval attention (`5.6–30×` faster at `L=1024`) coupled with `ESGS` Laplacian-eigenbasis asynchronous event evolution & lazy node binding | **Portfolio Harvest (`P3-bsbr`, `P3-esgs-laplacian-events`)** | Eliminates quadratic long-context KV and idle background world-graph polling; must be trained natively from scratch rather than zero-shot weight converted (`L12`). |

---

## Track T2 — Post-Training, Credit Assignment & Sparse-Reward Exploration (`training/continuous_dick_research_daemon_gb10.py`)

| Technique ID | Mechanism | Status | Primary Hypothesis / Trade-off |
| --- | --- | --- | --- |
| `T2.ei_orpo` | Execution-verified temperature `pass@k` Expert Iteration + Reference-Free Monolithic `ORPO` | **Baseline (`Rounds 1–65`, `continuous_evolution_ledger.jsonl`)** | Reached `70.0%` held-out MBPP & `93.3%` held-out Epistemic at zero reference-model VRAM, but stalled (`stallStreak: 17`) at `5.56%` unseen code / `6.67%` math due to `0/K` sparse rewards. |
| `T2.prefix_curriculum` | **Annealed Partial-Prefix Completion Rollouts (`50% → 25% → 0%` verified prefixes on `0/K` tasks)** | **Preregistered (`PREREG-20261220`)** | Guarantees non-zero verified `(winner, hard_negative)` pairs on multi-step tasks where scratch `pass@k = 0`, smoothly annealing prefix hints to `0%` as competence rises. |
| `T2.trace_distill` | Paraphrased Execution-Trace Distillation from Waves 1–316 Verified Solvers & Provers | **Next Exploration** | Converts deterministic symbolic proof trees, exact DP/graph certificates, and `python3 -I` programs into diverse natural-language reasoning trajectories without external LLM teachers. |
| `T2.step_grpo` | Strict On-Policy Step-Verified `GRPO` with Asymmetric Clipping (`DAPO` clip-higher), `Tensegra` 6-Boundary Admissibility Penalties, & Parallel Worker Pool | **Next Exploration (`P3-tensegra`)** | Prevents policy entropy collapse and prevents post-bootstrap RL from eroding typed tool admissibility discipline (`L11`). |
| `T2.eggroll_hybrid_es` | `EGGROLL` Low-Rank Antithetic Evolution Strategies ($\Delta W = \frac{\sigma}{\sqrt{r}} A B^\top$, $O(r(m+n))$) + `langcurriculum` Seed-Pure Zero-Contamination Episodes (`180` generators, analytical floor, symbol-renaming control) | **Portfolio Harvest (`P7-eggroll-trainer`, `P2-formal-language-curriculum`)** | Optimizes energy routers and per-loop adapters (`~100×` ES speedup) directly across non-differentiable SQLite retrieval, `argmax` crystallization, and `python3 -I` execution boundaries (`L15`). |

---

## Track T3 — Symbolic–Neural Coupling & Compositional Routing (`ts/src/structural/`, `training/dick_cognitive_controller.py`)

| Technique ID | Mechanism | Status | Primary Hypothesis / Trade-off |
| --- | --- | --- | --- |
| `T3.fixed_10circuit` | Fixed 10-way softmax/energy circuit classifier | **Superseded Baseline** | Fast dispatch, but non-extensible without retraining when new operators or domain packs arrive. |
| `T3.calibrated_energy` | Margin-calibrated pairwise + abstention-anchored `DickCircuitEnergyNet` | **Implemented (`artifacts/dick_energy_v1.pt`)** | Calibrated energy threshold rejects out-of-distribution misfires (`E-CALIBRATION-01`). |
| `T3.four_graph_controller` | Compositional 4-Graph `CognitiveController` (`DefinitionGraph`, `ClaimGraph`, `SkillGraph`, `WorkingTaskFrame`) + Wake–Compile–Sleep Macros | **Champion (`ts/src/structural/`)** | Zero-retrain test-time operator pack injection (`E02`), dimensional unit algebra, and automatic compilation of repeated verified multi-step chains into reusable macros (`E04`). |
| `T3.neural_program_inducer` | Neural Sketch Proposer + Deterministic CEGIS / E-Graph Equivalence Saturation | **Next Exploration** | Let small neural policy propose compact operator DAG sketches over `DefinitionGraph` while symbolic unification + unit/test verifiers synthesize exact parameters. |
| `T3.tcn_typed_crystallizer` | `TCN` Type/Role-Legal Softmax Program Graph + Graph-Move Readout Head (`symbolic-ai-models` `+0.423` lift) $\to$ End-of-Training `argmax` Crystallization into `TensorCode` `~45 µs` SSA Micro-Circuits | **Portfolio Harvest (`P1-typed-crystallization-networks`, `P1-tensacode`, `P2-symbolic-ai-models`)** | Masks illegal `(operator, role-binding)` pairs before softmax, avoids progressive freezing (`L09`), emits typed AST/operator moves (`L08`), and compiles verified skills to `45 µs` SSA fast-paths with fail-closed escalation (`L10`). |

---

## Track T4 — Continual Knowledge, Metacognitive Calibration & Surgical Revocation (`ts/src/epistemic-comprehension.ts`)

| Technique ID | Mechanism | Status | Primary Hypothesis / Trade-off |
| --- | --- | --- | --- |
| `T4.dense_sgd` | Sequential dense AdamW fine-tuning on new facts | **Falsified Baseline (`E05`)** | `60.7%` catastrophic forgetting on prior domains and `0%` surgical unlearning of revoked premises. |
| `T4.pkm_slot_plasticity` | Localized `ProductKeyMemory` sparse slot updates on verified facts | **Implemented (`epistemic-comprehension.ts`)** | High-locality sub-millisecond weight consolidation gated strictly on closed-book self-exam pass. |
| `T4.tms_quarantine_critic` | Structural Claim Lifting + Closed-Book Self-Exams + Defeasible `ProbabilisticLogicTMS` + `DickComprehensionCriticNet` (`55%` feature dropout) | **Champion (`580` families, Critic v77)** | `100%` retention & `3.1 ms` dependency-directed revocation (`E05`); `100.0%` unseen-family binary/5-mode detection (`97.6%` pure-BPE zero-feature accuracy). |
| `T4.unstructured_open_ie` | Neural Open-Relation Lifting on Freeform Wild Corpora + Closed-Book Consistency Probing | **Next Exploration** | Extend epistemic comprehension beyond structured constitutive/causal prose to arbitrary noisy research papers and multi-file codebases without hand-authored law extractors. |
| `T4.aperture_belief_sourcing` | `Belief-Graph-Orchestrator` `L0..L5` Source-Stratified Query Apertures + `Dynagraph` `K=4` SI Physical `BeliefRefiner` + `world-model` Disagreement Preservation & `The Shape of Experience` Mandatory `rivalHypothesis` Slots over CommandAGI's `38.26 GiB` 6-Source Unified KG | **Portfolio Harvest (`P4-belief-graph-orchestrator`, `P4-dynagraph`, `P5-world-model-disagreement`, `P5-commandagi-6source-unified-kg`, `P8-the-shape-of-experience`)** | Keeps retrieval $O(1)$ at `10^7+` claims via bounded apertures, tracks calibrated SI physical margins (`AUC 0.851`), preserves conflicting primary sources, and pairs every uncertain claim with its strongest rival explanation (`L13`). |

---

## Track T5 — Long-Horizon Proof, Causal & World-Model Search (`ts/src/proof-planner.ts`, `ts/src/planner.ts`, `ts/src/causal.ts`)

| Technique ID | Mechanism | Status | Primary Hypothesis / Trade-off |
| --- | --- | --- | --- |
| `T5.greedy_coarse` | 1-step greedy motif/operator scoring | **Superseded Baseline** | Fails when actions have preconditions, non-monotonic side effects, or greedy traps (e.g. Coin-Change `[1,3,4]->6`, Set Cover, LPT Partition). |
| `T5.dual_proof_falsifier` | Bidirectional Proof-Tree Decomposition (`HARD_VERIFIED`) + Constructive Counterexample Search (`FALSIFIED`) + Open-Problem Honesty (`OPEN_OBLIGATION`) | **Champion (`ts/src/proof-planner.ts`)** | `0` false-accepted proofs across adversarial dropped-hypothesis traps; separates provable goals from falsifiable overclaims before spending deep search budget. |
| `T5.mcts_value_critic` | Learned Proof/World Value Critic + PUCT / Best-First Lemma & Transition Search over `UnifiedWorkspaceWorld` `<100 µs` Forks + `The Shape of Inquiry` Expected-Information-Gain (`EIG`) Discriminating Probe Synthesis | **Next Exploration (`P8-the-shape-of-inquiry`)** | Scales compositional multi-step synthesis beyond discounted horizons and actively constructs discriminating experiments when two `rivalHypothesis` claims overlap. |
| `T5.rsi_verifier_ratchet` | `FieldRatchet` & `My Little Brain` Verifier-Gated Recursive Self-Improvement (`RSI`) over `SkillGraph` Macros, MDL Gate Count, & Routing Heuristics | **Portfolio Harvest (`P7-fieldratchet`, `P7-my-little-brain`)** | Allows DICK's sleep compiler to mutate and compress (`MDL`) its own symbolic rule/macro library, accepting edits *only* when independent non-gameable formal/physics/sandbox verifiers strictly improve (`L15`). |

---

## Track T6 — Grounded Environment Execution & Sim-to-Real Parity (`ts/src/unified-world.ts`, `ts/src/trace2world.ts`, `scripts/unkernel-driver.mjs`)

| Technique ID | Mechanism | Status | Primary Hypothesis / Trade-off |
| --- | --- | --- | --- |
| `T6.trace2world_fast` | `Trace2World` semantic contract compiler + `UnifiedWorkspaceWorld` (`GUI === API === MCP`) | **Implemented (`<100 µs` fork)** | High-throughput (`>10k` steps/sec/core) deterministic RL rollouts with zero modality state drift. |
| `T6.unkernel_microvm` | Closed-loop postcondition-verified execution on real `unkernel-{linux,macos,windows}` micro-VMs | **Implemented (`51` Live Audits)** | True kernel/filesystem/process execution ground truth for validating transfer from fast semantic worlds. |
| `T6.jev_and_lazy_world` | CommandAGI `jev-table` Symbolic Accessibility Projection (`35/38`, `132 ms` chooser) + `IBM-1`/`WIN` Lazy Forward-Operator Materialization + `Vector-Edit-Gym` Collateral-Damage Preservation & `LabRat` Digital-Twin Dry-Run Gate | **Portfolio Harvest (`P6-commandagi-jev-bakeoff`, `P5-ibm1`, `P7-vector-edit-gym`, `P8-labrat`)** | Replaces `85%`-wall-time LLM GUI writers with compact structured `jev-table` selection (`L14`), lazily materializes CAD/`PlaneGCS`/`WorldSim` modalities from one shared implicit core (`L13`), and dry-runs actions in `<100 µs` forks with non-interference checks before live execution. |
