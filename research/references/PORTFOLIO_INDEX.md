# Cross-Portfolio Symbolic & Neurosymbolic Research Index (`2016–2026`)

Canonical reference atlas indexing **59 symbolic AI, neurosymbolic AI, typed program-crystallization, differentiable-machine, programmable-attention, belief-graph, implicit-substrate, and verifier-gated self-improvement works** authored across **`jvboid.dev`**, **`JacobFV/*`**, **`TensaCo/*`**, **`CommandAGI/*`**, **`ComputaCo/*`**, **`Super-Cognition-Labs/*`**, **`Limboid/*`**, **`BrainChainAI/*`**, **`ExocortexAI/*`**, **`FrameChainAI/*`**, and **`PrincipleAI/*`** (`825` audited repositories + `37` technical essays and project reports).

Every entry preserves **both measured positive results and negative/null boundary findings** so **`@commandagi/neurosymbolic-harness` (`DICK`)** compounds hard-won empirical truth rather than repeating falsified detours.

- **Machine-readable companion ledger:** [`research/references/portfolio_index.jsonl`](portfolio_index.jsonl) (`59` structured JSONL records across Pillars `P1..P8`, mapped to DICK Exploration Tracks `T1..T6`).
- **Compounded empirical rules:** [`research/LESSONS.md`](../LESSONS.md) (`L01..L15`).
- **Runnable technique design space:** [`research/techniques/CATALOG.md`](../techniques/CATALOG.md).

---

## Lineage Overview: Eight Convergent Pillars

| Pillar | Theme | Representative Works | Core Primitive Harvested for DICK |
| --- | --- | --- | --- |
| **P1** | Executable Neurosymbolic Programs, Typed Crystallization & Differentiable Machines | `TensaCo/tensacode`, `typed-crystallization-networks`, `tensor-computer`, `phaser-design`, `treeops`, `gym` | Type/role-legal softmax operator graphs crystallized via plain `argmax` into SSA/bytecode micro-circuits (`~45 µs`), tri-substrate `ALG.0/1/2` equivalence, and `P_q @ A_role @ P_k^T` structural QK bias. |
| **P2** | Procedural Zero-Contamination Curricula & Readout-Invariant Symbolic-vs-Neural Evaluation | `formal-language-cirriculum` (`langcurriculum`), `symbolic-ai-models`, `symbolic-ai-old-A`, `symbolic-ai`, `structured-language-modeling` | Seed-pure zero-contamination episode generators with analytical floors, symbol-renaming controls, and **graph-move readout heads** (`+0.423` accuracy jump over text-token readout on identical backbones). |
| **P3** | Programmable Attention Geometry, Declared Causal Canvases & Looped Latent Recurrence | `tensegra` (`Topoformer`), `CommandAGI/canvas-engineering`, `ROAM`, `recursive-kimi-linear`, `RRP` (`structured-psi0`), `psi-0.1`, `vla-action-pretraining`, `bsbr`, `ESGS` | Declared marginal-independence masks (`19.6%` edges), `B×R×N×N` relation-biased QK logits, 6-stage symbolic lowering admissibility gates, chunked `K`-loop latent refinement with commit boundary heads, and Laplacian-eigenbasis lazy event binding. |
| **P4** | Typed Physical/Belief Graphs, Event-Sourced Multi-Scale Cognitive Control & Graph-Recurrent Lineage | `dynagraph`, `belief-graph-orchestrator`, `activegraph`, `builderbrain`, `AutoNode`, `me`, `ctai`, `multi-graph-former`, `multigraph-nn`, `Limboid/mpnets`, `BrainChainAI/braingraph`, `FrameChain`, `LMUniverse` | Append-only evidence journal $\neq$ revisable belief projections, `L0..L5` budgeted **source-stratified query apertures**, `BeliefRefiner K=4` typed SI slots, dual-rail skill-DAG planning, and multi-timescale graph rewrite dynamics. |
| **P5** | Implicit-State Lazy Materialization & Whole-Brain / Whole-World Ontologies | `Super-Cognition-Labs/IBM-1`, `IHM-1`, `sc-wbd`, `win`, `IBM-2`, `general-unified-world-modeling`, `world-model`, `strategic-world-modeling`, CommandAGI 6-Source Unified KG | Compact shared implicit kernel lazily materializing task heads via physics/domain forward operators (`+324%` loss when bypassed), multi-rate coupling without homogenization (`WIN`), and disagreement-preserving world evidence (`38+ GiB` 6-source KG). |
| **P6** | CommandAGI Core Symbolic Skills, JEV Accessibility Tables & Deterministic Worlds | CommandAGI `world/symbolic/*`, Computer-Use Harness Bake-Off, `ComputaCo/computerworld`, `CommandAGI/worldsim`, `commandagi-gcs-core`, `synthux`, `Limboid/node-tree` | Total non-coercing typed `OPS` + `<skill>` static unbound-arg inference, compact **JEV accessibility symbol tables** (`35/38` vs `23/38` pixel baseline; `132 ms` chooser), `<100 µs` CoW `GUI === API === MCP` worlds, and target-state-only verdicts. |
| **P7** | Verifier-Gated Recursive Self-Improvement (`RSI`), Low-Rank ES & Governance Compilers | `fieldratchet`, `eggroll-trainer`, `my-little-brain`, `runlaw`, `lexsims.com`, `vector-edit-gym`, `agentgym`, `Labatron` | Low-rank $\Delta W = A B^\top$ Evolution Strategies (`O(r(m+n))`, `~100×` speedup across non-differentiable discrete boundaries) and self-mutating dynamical/rule substrates strictly gated by independent formal or physics verifiers. |
| **P8** | Epistemic Agency, Rival-Hypothesis Claim Registers & Measurement Construction | `the-shape-of-experience`, `the-shape-of-inquiry`, `chem-0` / `phys-0`, `labrat` | Structured conjecture ledgers pairing every empirical claim against its **strongest rival explanation**, digital-twin dry-run gating before actuation, and active construction of discriminating measurements when reality is underdetermined. |

---

## Pillar P1 — Executable Neurosymbolic Programs, Typed Crystallization & Differentiable Machines

### P1.1 `TensaCo/tensacode` (`tensacode-py`, `tensacode-ts`, `tensorcode.dev`)
- **Locations:** `https://github.com/TensaCo/tensacode`, `https://github.com/TensaCo/tensacode-py`, `https://github.com/TensaCo/tensacode-ts` | `jvboid.dev/work/tensacode` | Local: `/Users/jacob/Code/commandagi/working/home+org-tensaco/repos/tensaco/tensacode` (`2023–2026`).
- **Core Symbolic / Neurosymbolic Mechanisms:**
  1. **`tensorcode.program` (Bounded SSA Numerical Circuits):** Compiles bounded Python/TypeScript scalar functions (`if/else`, bounded loops, arithmetic, `Parameter`) into portable Static Single Assignment (`SSA`) JSON circuits (`tc.program.v1`). Exhaustively verifies programs over declared integer domains (`int32(-128..127)` checks all `256` inputs with zero sampling error), trains *only* marked scalar `Parameter` thresholds via surrogate/hybrid gradients while keeping authored control flow immutable, and executes stateful transitions inside a transactional `Runtime` with deterministic snapshots.
  2. **`tensorcode.algorithm` (`ALG.0` / `ALG.1` / `ALG.2` Tri-Substrate Equivalence & `alg2_bias`):** Compiles one typed tensor algorithm across three execution substrates:
     - `ALG.0` — exact symbolic NumPy reference interpreter;
     - `ALG.1` — native differentiable PyTorch autograd graph;
     - `ALG.2` — scheduled scaled-dot-product attention machine over operand registers. Under **hard routing**, `ALG.2` round-trips back to symbolic Python/NumPy source (`convert(attention, "alg0")`, `to_python()`); under **soft routing**, exact symbolic export **fails closed** rather than silently emitting an approximate program.
     - **`alg2_bias` (`StructuralBias` / `BiasedMultiheadAttention`):** Projects authored algorithm role-adjacency matrices $A_{\text{role}}$ into pretrained or from-scratch multi-head attention QK logits via $\text{bias}[h] = \sum_{r} s_{h,r}\, P_q A_r P_k^\top$, zero-initialized at step 0 so base model behavior is preserved until gradient evidence justifies structural routing.
  3. **Off-Path Teacher-Compiled Micro-Programs (`Author → Compile → Verify → Serve → Escalate → Repair`):** Frontier or heavy reasoning runs *off* the live request path to author a bounded circuit; live traffic runs the compiled artifact in microseconds, escalates out-of-contract inputs cleanly, and repairs the circuit from accumulated escalations.
  4. **Grammar-Parsed Hash-Pinned Weight Patches & Provenance-Separated Tools (`Investigator`, `Decision`, `Planner`):** Weight patches use a tiny non-Turing-complete JSON expression grammar + `safetensors` (`sha256`-pinned, zero `pickle`/`eval`). `Investigator` enforces a hard type boundary separating `Evidence` (named external source), `Hypothesis` (explicitly prohibited from being cited as evidence), and `Assessment` (auditable model receipt).
- **Measured Findings & Boundary Lessons:**
  - On a customer-ticket routing benchmark, off-path compilation emitted a **`1,770`-byte** data-only program executing in **`~45 µs/call` on CPU** with **`0` wrong answers on claimed hidden test cases**, while cleanly escalating the `30%` unclaimed distribution and repairing coverage from escalations.
  - Soft attention routing cannot be treated as equivalent to discrete symbolic code unless verified at `temperature → 0` (`ALG.2 → ALG.0` fail-closed invariant).
- **Direct Bridge to DICK (`T1`, `T3`, `T4`):** Drop `alg2_bias` ($P_q A_r P_k^\top$) directly into `training/dick_arch_zoo.py` to bias `dick_synth` attention heads with `WorkingTaskFrame` / `DefinitionGraph` adjacency; compile induced `SkillGraph` macros (`ts/src/materialize.ts`) into `tc.program.v1`-style SSA micro-circuits with explicit domain contracts and escalation gates.

### P1.2 `JacobFV/typed-crystallization-networks` (`TCN`)
- **Locations:** `https://github.com/JacobFV/typed-crystallization-networks` | `jvboid.dev/work/typed-crystallization-networks` (`Sep 2026`).
- **Core Mechanism:** A soft typed program graph in which every node chooses *only* among **type- and role-legal `(operator, input-binding)` pairs** — illegal wiring (such as adding a discrete entity identifier to a continuous physical magnitude) is masked out of the softmax **before** training begins. Trained jointly across 14 procedural transition-system generators using next-state prediction, latent probes, `REINFORCE` control rollouts, and Minimum Description Length (`MDL`) + entropy/discreteness regularizers; then **crystallized** via plain `argmax`, dead-node pruning, and SHA content-addressing into standalone zero-dependency `.pyz` Python modules **re-registered back into the operator library** so subsequent training composes learned programs recursively.
- **Measured Findings & Negative/Boundary Lessons:**
  - **Wins:** Held-out physical law prediction error **`≤ 1e-7`** (machine precision) vs. **`1.8e-2`** for parameter-matched MLPs; **`12/12` exact hierarchical GUI parse trees induced from just `6` screens** vs. **`0/12` for `9` matched CNNs trained on `192` screens**; **`1.000`** accuracy across `859` held-out raw-byte structured-language episodes.
  - **Negative Finding 1 (Progressive Freezing Refuted `4×`):** Four separate schedules that progressively froze confident nodes during training **underperformed plain equal-compute end-of-training `argmax`** (`2.53–2.94` vs. `3.63–3.78`), because early local commitment traps upstream wiring in suboptimal basins.
  - **Negative Finding 2 (AST Interpreter Overhead):** Executing crystallized graphs through an uncompiled Python interpreter loop ran **`300–556×` slower** (`18,375 ms` vs. `31–61 ms` vectorized tensor batch), proving crystallized programs must lower to compiled SSA/bytecode/C/TS (`TensorCode` / native kernels).
- **Direct Bridge to DICK (`T3`):** Implement `T3.tcn_typed_crystallizer` over DICK's `DefinitionGraph` (`contracts/specs/operator.schema.json` SI+role types): enforce legality-by-construction in the soft sketch distribution, crystallize via end-of-epoch `argmax` (never progressive freezing), compile to native TS/C SSA circuits, and publish verified macros back into `DefinitionGraph`.

### P1.3 `JacobFV/tensor-computer` & `Tensor-OS`
- **Locations:** `https://github.com/JacobFV/tensor-computer` | `jvboid.dev/work/tensor-computer` | `jvboid.dev/writings/tensor-computer-paper` (`Jan–Feb 2026`).
- **Core Mechanism:** Complete 32-instruction, `16 × 32-bit` register von Neumann computer (ALU with differentiable ripple-carry adder, L1 cache, two-level virtual memory, block disk, framebuffer GPU, preemptive multitasking windowing OS `Tensor-OS`, and self-hosting C compiler) implemented entirely as differentiable JAX tensor operations (softmax over 32 ALU opcodes, probability-distribution program counter, attention-addressed RAM, 5-phase temperature annealing $\tau: 2.0 \to 0.01$), verified **bit-for-bit across 4 independent backends (JAX, C, Rust, batched C++) on 59 shared hardware conformance vectors**.
- **Measured Findings & Negative/Boundary Lessons:**
  - Proves exact mathematical continuity between discrete general-purpose software execution ($\tau \to 0$) and continuous tensor graphs ($\tau > 0$).
  - **Negative/Boundary Finding:** Differentiating directly through hundreds of unrolled bitwise/register clock cycles suffers severe gradient vanishing/explosion and discretization cliffs on long-horizon program synthesis — motivating **coarse typed operator graphs (`TCN` / DICK `SkillGraph`)** or **non-gradient low-rank ES (`EGGROLL`)** above the instruction level.
- **Direct Bridge to DICK (`T1`, `T3`):** Confirms DICK's architectural thesis ("programs and models lie on one continuum") while explaining why differentiability should live at the **typed operator / skill level**, not raw assembly clock ticks.

### P1.4 `TensaCo/phaser-design` (`PHASER`)
- **Locations:** `https://github.com/TensaCo/phaser-design` | `jvboid.dev/work/tensaco-phaser` | `jvboid.dev/posts/phaser` (`Sep–Oct 2026`).
- **Core Mechanism:** Differentiable angular-spectrum wave-optics simulator and physical cavity architecture for recurrent free-space optical computing (`4` etched `64×64` fused-silica phase plates, `65,000` simulated optical modes, electro-optic saturable nonlinearity).
- **Measured Findings & Negative/Boundary Lessons:**
  - Models `200–3,000×` lower energy per recurrent step at `10^6` optical modes (`~10^10` steps/s) for contractive recurrent operator evaluation.
  - **Negative/Boundary Finding:** Linear wave propagation + weak intensity nonlinearities hit explicit expressivity walls on multi-bit **XOR / parity** without sharper saturating/electronic thresholding — matching DICK Wave 316's finding that exact parity/syndrome tasks benefit from explicit algebraic GF(2) operators rather than soft continuous layers alone.
- **Direct Bridge to DICK (`T1`, `contracts/cost_model.py`):** Contractive looped recurrence (`T1.dick_synth`) is naturally compatible with physical fixed-point / optical recurrent substrates when paired with discrete symbolic parity/logic units.

### P1.5 `TensaCo/treeops` & `JacobFV/gym` (Ivy Differentiable RL)
- **Locations:** `https://github.com/TensaCo/treeops` (`2023`) | `https://github.com/JacobFV/gym` (`2024`).
- **Core Mechanism:** Zero-dependency compositional `Tree` functor algebra (`tree.map` over arbitrary heterogeneous nested structures) and end-to-end differentiable reinforcement-learning physics environments in Ivy.
- **Direct Bridge to DICK (`T5`, `T6`):** Differentiable world rollouts are useful for short-horizon continuous control gradients, whereas discrete multi-step tool/OS transitions require `<100 µs` branching search (`UnifiedWorkspaceWorld`) or low-rank ES (`EGGROLL`).

---

## Pillar P2 — Procedural Zero-Contamination Curricula & Readout-Invariant Evaluation

### P2.1 `JacobFV/formal-language-cirriculum` (`langcurriculum`)
- **Locations:** `https://github.com/JacobFV/formal-language-cirriculum` | `jvboid.dev/work/langcurriculum` (`Aug 2026`).
- **Core Mechanism:** **180 zero-dependency procedural lesson generators** (`4,026` unit tests) parameterized by seed and continuous difficulty dial $d \in [0, 1]$, spanning regular/context-free/context-sensitive grammars, term unification, lambda reduction, first-order proof steps, causal DAG interventions, compositional table transforms, and state machines — rendered identically across **411 natural/constructed surface vocabularies, 5 sensory modalities (text, bitmap raster, APNG animation, synthesized speech audio, typed graph), and 8 answer formats**, with an exact analytical **zero-knowledge floor** computed per episode.
- **Measured Findings & Boundary Lessons:**
  - Because every episode invents a fresh ontology, grammar, or transition graph purely from `seed`, **benchmark memorization and pretraining contamination are mathematically `0.0%`**.
  - Built-in **symbol-renaming invariance tests** expose models that rely on surface lexical priors instead of relational structure.
- **Direct Bridge to DICK (`T2`, `benchmarks/`):** Import `langcurriculum`'s seed-pure episode + analytical-floor + symbol-renaming protocol into DICK's Track `T2` RLVR / prefix-curriculum generator so `DICK-small/medium/large` train on inexhaustible zero-leakage structural reasoning tasks.

### P2.2 `JacobFV/symbolic-ai-models` (and predecessors `symbolic-ai-old-A`, `symbolic-ai`, `structured-language-modeling`)
- **Locations:** `https://github.com/JacobFV/symbolic-ai-models`, `https://github.com/JacobFV/symbolic-ai-old-A`, `https://github.com/JacobFV/symbolic-ai`, `https://github.com/JacobFV/structured-language-modeling` | `jvboid.dev/work/symbolic-ai-models` (`2025–Oct 2026`).
- **Core Mechanism:** Head-to-head benchmark training **20+ symbolic, neurosymbolic, and neural architectures** under a single vocabulary and dual objective (**next-token text prediction** + **masked term-graph node prediction**):
  - *Neural / Neurosymbolic:* Dense Transformer, GRU, Relational Graph Transformer, Tensor-Product Representations (`TPR`), Holographic Reduced Representations (`HRR` / VSA), Neural Data Router (`NDR`), differentiable CFG/Regex automata;
  - *Symbolic / Algorithmic:* Context-Tree Weighting (`CTW`), n-gram backoff, Inductive Logic Programming (`ILP`), term-rewriting transformation learners, structural analogy (SME-style), and a **Copycat-style stochastic codelet workspace**.
- **Landmark Empirical Finding (The Readout Bottleneck Law):**
  1. Compact `74–6,000`-parameter rule, `CTW`, and transformation-graph learners outperformed `~1M`-parameter dense neural networks on out-of-distribution masked structural node accuracy and symbol-renaming invariance.
  2. **Changing *only* the readout interface on the *exact same trained backbone* moved accuracy from `0.085` (emitting serialized text tokens) to `0.508` (selecting a typed graph move) — a `+0.423` gain that is `> 4×` larger than the entire `~0.10` accuracy spread across all 20 architectures combined!**
- **Direct Bridge to DICK (`T1`, `T2`, `T3`):** Directly diagnoses why `40.89M` `DICK-large` hits `93.3%` on structured epistemic/graph decisions yet stalls at `5.56%` when forced to serialize 15-line unseen Python algorithms character-by-character as flat BPE text (`L03`). Emitting **typed AST / `SkillGraph` operator moves** first and deterministically pretty-printing (`ts/src/materialize.ts`) recovers the `+0.42` structural readout advantage.

---

## Pillar P3 — Programmable Attention Geometry, Declared Causal Canvases & Looped Recurrence

### P3.1 `JacobFV/tensegra` *(formerly `Topoformer`)*
- **Locations:** `https://github.com/JacobFV/tensegra` | `jvboid.dev/work/tensegra` (`Sep–Oct 2026`).
- **Core Mechanism:**
  1. **Relation-Tensor-Biased Attention:** Injects an explicit typed relation tensor $A \in \mathbb{R}^{B \times R \times N \times N}$ directly into multi-head QK attention geometry alongside value-pathway relational message passing.
  2. **6-Boundary Protected Symbolic Lowering & Dependency-Aware Cache Reuse:** Decomposes neural-to-tool execution into six separately instrumented boundaries: `perception → variable binding → admissibility check → protected symbolic execution → return encoding → downstream policy consumption`, tracking formal data dependencies so cached symbolic results are reused when valid and invalidated when upstream premises mutate.
- **Measured Findings & Negative/Boundary Lessons (`570` runs / `225` checkpoints):**
  - Imitation-bootstrapped dependency-aware policies achieved **`0.93–0.98` sealed IID task success** with near-zero stale-cache reuse errors.
  - **Negative Finding 1 (Unconstrained Post-Bootstrap RL Degradation):** Running unconstrained policy-gradient RL *after* imitation bootstrap **degraded** symbolic lowering discipline and increased inadmissible tool calls when intermediate admissibility boundaries were unpenalized.
  - **Negative Finding 2 (Return-Reintegration Bottleneck):** Free recurrent policies without typed return-encoding slots frequently computed the right symbolic tool call and **ignored or misbound the returned value** on the next step.
- **Direct Bridge to DICK (`T2`, `T3`):** Instrument DICK's `CognitiveController` (`ts/src/structural/`) across all 6 `Tensegra` boundaries (especially `return encoding → policy consumption`), and constrain Track `T2` `GRPO`/`ORPO` updates with explicit admissibility-gate penalties so RL never erodes typed operator discipline.

### P3.2 `CommandAGI/canvas-engineering`
- **Locations:** `https://github.com/CommandAGI/canvas-engineering` | `jvboid.dev/work/canvas-engineering` | `jvboid.dev/writings/canvas-engineering-paper` (`2026`).
- **Core Mechanism:** Declarative compiler lowering typed specifications of latent regions, multi-rate update clocks, directed causal dependencies, and per-region loss roles into **hard block-sparse attention masks** over Transformer/DiT token canvases — where an absent edge enforces **exact conditional/marginal independence** rather than a soft learned weight.
- **Measured Findings:** Matched dense CogVideoX-2B and 23-region cortical dynamics accuracy using only **`19.6%` of attention connections (`~5×` faster training wall-clock)** across 236 runs while preventing spurious cross-modality shortcut leakage.
- **Direct Bridge to DICK (`T1`, `T3`):** Compile `WorkingTaskFrame` + `OmniGraph` modality/region schemas into block-sparse `Canvas Engineering` masks inside `training/dick_arch_zoo.py`.

### P3.3 `JacobFV/recursive-omnimodal-video-action-model` (`ROAM`) & `JacobFV/recursive-kimi-linear`
- **Locations:** `https://github.com/JacobFV/recursive-omnimodal-video-action-model`, `https://github.com/JacobFV/recursive-kimi-linear` | `jvboid.dev/writings/roam-cortical-canvas` | `jvboid.dev/writings/roam-looped-attention-video-diffusion-transformers` (`Nov 2025–Oct 2026`).
- **Core Mechanisms:**
  - **`ROAM` (`26` experiments / `236` runs):** Weight-tied looped attention blocks over multimodal video-action canvases + tiny per-loop LoRA adapters (`350K` params).
  - **`Recursive Kimi-Linear`:** Chunked sequence generation (`64–128` tokens/chunk) with **`K` inner TRM-style latent recursive refinement steps before committing discrete tokens**, governed by a learned **commit boundary head** on top of linear attention.
- **Measured Findings & Negative/Boundary Lessons:**
  - **Wins:** A **`3`-block $\times$ `4`-loop** model beat a parameter-matched **`12`-block** baseline by **`1.73×` lower validation loss**; hidden states converged monotonically (`cosine 0.926 → 0.996`, Deep Equilibrium `DEQ` fixed-point regime); a `350K`-parameter per-loop LoRA adapter beat an unfrozen 1-loop model.
  - **Negative Finding 1 (Looping $\neq$ Automatic Multi-Hop Reasoning):** Weight-tied looping substantially improved **parameter efficiency and iterative denoising refinement**, *not* out-of-distribution multi-hop physical/logical deduction without explicit intermediate state transitions or verifiers (and `4` loops regressed over `3` loops on CogVideoX without per-step adaptation).
  - **Negative Finding 2 (Joint Obs+Action Interference):** Naive joint observation + action prediction on shared unmasked tokens degraded action accuracy by **`19%`** unless causal region masks (`Canvas Engineering`) separated perception from control readout.
- **Direct Bridge to DICK (`T1`):** Directly informs `T1.dick_synth` and `T1.latent_thought`: pair per-loop lightweight adapters + `Recursive Kimi-Linear`'s chunked latent refinement & commit-boundary head with explicit symbolic state updates rather than expecting raw weight-tied loops alone to do multi-step proof search.

### P3.4 `JacobFV/structured-psi0-latent-diffusion-dynamics` (`RRP`), `psi-0.1`, & `vla-action-pretraining`
- **Locations:** `https://github.com/JacobFV/structured-psi0-latent-diffusion-dynamics`, `https://github.com/JacobFV/psi-0.1`, `https://github.com/JacobFV/vla-action-pretraining` | `jvboid.dev/writings/rrp-report` | `jvboid.dev/writings/dissecting-egocentric-action-pretraining` (`Oct–Nov 2026`).
- **Core Mechanisms & Mechanistic Findings:**
  - **Relational Robot Policy (`RRP` / $\Psi_{0.1}$):** Decouples a morphology-agnostic **System 1** rectified-flow planner emitting structured semantic latent packets $z \in \mathbb{R}^{K \times M \times D}$ from a per-embodiment **System 0** joint controller whose QK attention logits are biased by a weighted sum over **75 declared geometric, kinematic, and contact relation factors**.
  - **Mechanistic VLA Audit (`vla-action-pretraining`, NeurIPS 2026 UniReps):** Proved via causal patching that naive egocentric action fine-tuning pushes visual token reading into the final `25%` of VLM layers and **strips language instructions of causal control over actions** unless structural bottleneck routing preserves instruction grounding.
- **Direct Bridge to DICK (`T3`, `T6`):** Validates DICK's separation of abstract `WorkingTaskFrame` planning packets (System 1) from embodiment-specific `UnifiedWorkspaceWorld` / robot joint controllers (System 0) via explicit relational QK factors.

### P3.5 `JacobFV/bsbr`, `JacobFV/laplaccian-sparse-graph-event-embedddings` (`ESGS`), & `exploring-structured-latent-dynamic-constraints`
- **Locations:** `https://github.com/JacobFV/bsbr`, `https://github.com/JacobFV/laplaccian-sparse-graph-event-embedddings`, `https://github.com/JacobFV/exploring-structured-latent-dynamic-constraints` | `jvboid.dev/work/bsbr` | `jvboid.dev/posts/block-sparse-attention-with-block-retrieval` (`Apr 2025–Aug 2026`).
- **Core Mechanisms & Findings:**
  - **`BSBR` (Block-Sparse Attention with Block Retrieval):** Exact dense intra-chunk causal attention + top-$k$ compressed landmark block retrieval across long contexts — **`5.6×` faster than linear attention** and **`30×` faster than gated DeltaNet at `L = 1024`** on wall-clock throughput. **Negative Finding:** Zero-shot converting pretrained dense GPT-2 weights to BSBR yields `0%` token agreement without block-retrieval fine-tuning; must be trained natively or adapted.
  - **`ESGS` (Event-Sparse Graph Spectral State):** Compresses high-frequency multivariate streams into sparse asynchronous innovation events ($\|\Delta x\| > \epsilon$), evolves state analytically in a truncated **graph-Laplacian eigenbasis** $\hat{h}(t+\Delta) = \exp((A - \lambda_k C)\Delta)\hat{h}(t)$ in $O(K)$ closed form between events, and performs **lazy spatial binding** onto specific graph nodes/edges *only* when queried.
- **Direct Bridge to DICK (`T1`, `ts/src/neural.ts`):** `BSBR` provides a high-throughput long-context backbone arm (`T1.bsbr_esgs`) in `dick_arch_zoo.py`; `ESGS` replaces quadratic continuous world polling in `OmniGraph` with event-driven Laplacian spectral state + lazy node materialization.

---

## Pillar P4 — Typed Physical/Belief Graphs, Multi-Scale Cognitive Control & Graph-Recurrent Lineage

### P4.1 `JacobFV/dynagraph` (`PhysMemV2-XL` + `Inkling-2-Mini`)
- **Locations:** `https://github.com/JacobFV/dynagraph` (`Dec 2026`).
- **Core Mechanism:** Versioned typed physical property-graph memory (`MASS`, `FRICTION`, `STIFFNESS`, `DAMPING`, `POSE`, `FORCE`, `CONTACT`, `AGENCY` in explicit SI slots with physical positivity/stability margins and privileged-label leakage rejection) updated across closed-loop interactions via `BeliefRefiner` ($K=4$ recurrent message-passing iterations), coupling **System I** (fast mode-token looped hyperdimensional physics updater) with an intact **System II** symbolic/language reasoner (`rtol=0, atol=0` zero degradation when System I is bypassed).
- **Measured Findings:** Evaluated across **35 MuJoCo robot/manipulation families and `2,688` rollouts in a 7-rung ablation ladder**, lifting latent physical belief `VAL AUC` from **`0.540 → 0.851`** and slashing calibration `Brier` error from **`0.258 → 0.158`**.
- **Direct Bridge to DICK (`T4`, `T6`):** Directly extends DICK's SI unit-checked `ClaimGraph` (`ts/src/structural/`) to continuous physical affordance estimation with calibrated `Brier` uncertainty margins and `rtol=0` System II non-interference.

### P4.2 `JacobFV/belief-graph-orchestrator`, `activegraph`, `builderbrain`, `AutoNode`, & `me`
- **Locations:** `https://github.com/JacobFV/belief-graph-orchestrator` (`jvboid.dev/work/belief-graph-orchestrator`), `https://github.com/JacobFV/activegraph`, `https://github.com/JacobFV/builderbrain`, `https://github.com/JacobFV/AutoNode`, `https://github.com/JacobFV/me` (`2024–May 2026`).
- **Core Cognitive Primitives:**
  1. **Event-Sourced Evidence Journal vs. Revisable Belief Projections (`belief-graph-orchestrator`):** Raw observations enter an immutable append-only evidence log; beliefs are versioned, defeasible projections with explicit provenance, TTL/staleness decay, and supersession edges.
  2. **8 Cognitive Complexes Across Scale Bands `L0..L5` with Budgeted Source-Stratified Query Apertures:** Rather than dumping the entire graph into every prompt or GNN pass, each module receives a **strictly budgeted, source-stratified subgraph aperture** tailored to its timescale (`L0` reflex/Kalman pointer tracking up to `L5` strategic goal decomposition).
  3. **Verifier-First Expected-Outcome Branching & Dual-Rail Skill DAGs (`builderbrain`):** Every action commits an explicit **predicted postcondition** *before* execution so surprise (`observed != predicted`) immediately triggers localized belief revision and skill-DAG repair.
  4. **Daemon Background Consolidation (`me`) & Self-Learnable GUI Transition Graphs (`AutoNode`, `activegraph`):** Background consolidation daemons compress episodic traces into semantic graph indices during idle cycles (the direct architectural precursor to DICK's Wake–Compile–Sleep macro compiler `E04`).
- **Direct Bridge to DICK (`T3`, `T4`, `T5`):** Add **budgeted source-stratified query apertures** (`T4.aperture_belief_sourcing`) to DICK's `ClaimGraph` + `OmniGraph` retrieval so latency remains $O(1)$ as the persistent knowledge base scales past `10^7` claims, and require pre-execution predicted-postcondition commitments on every `UnifiedWorkspaceWorld` step.

### P4.3 Foundational Graph-Recurrent & Fractal-Update Lineage (`2020–2024`)
- **Locations:**
  - `JacobFV/ctai` (*Cognitive Theoretic AI*, `Oct 2023`) & `JacobFV/ruliad` / `type-categories` (`2023`);
  - `jvboid.dev/posts/llms-are-the-update-rules-of-intelligent-fractals` (`2023`) & `jvboid.dev/posts/the-node-neural-network` (`2021`);
  - `BrainChainAI/braingraph`, `braingraphjs`, `brainchain` (`Mar 2024`), `FrameChainAI/FrameChain` (`Mar 2024`), `PrincipleAI/LMUniverse` (`Apr 2024`);
  - `Limboid/mpnets`, `Limboid/modalities`, `Limboid/man` (`Mar 2022`);
  - `JacobFV/multigraph-nn` (`2021`) & `JacobFV/multi-graph-former` (`2020/2023`).
- **Core Mechanisms Across the Early Lineage:**
  - **`multi-graph-former` & `multigraph-nn`:** Generalized `seq2seq` attention into `graph2graph` transformation (`Edge_Update`, gated `Smart_Update`, cross-graph alignment tensor) over persistent recurrent multigraph state.
  - **`Limboid/mpnets` (`SOMP`):** Multi-objective nodes combining supervised gradients, self-supervised prediction, RL reward, and local Hebbian/STDP plasticity.
  - **`ctai` & *Intelligent Fractals*:** Formulated intelligence not as a fixed-window monolithic pass, but as a **local graph-rewrite operator** applied recursively over a growing fractal concept/operator graph with **free vs. bound variable matching across multi-hop neighbor rings** and **multi-timescale node persistence** — the exact 2023 conceptual ancestor of `@commandagi/neurosymbolic-harness`!

---

## Pillar P5 — Implicit-State Lazy Materialization & Whole-Brain / Whole-World Ontologies

### P5.1 `Super-Cognition-Labs/IBM-1`, `IHM-1`, `sc-wbd`, `JacobFV/win` (`WIN`), & `IBM-2`
- **Locations:** `https://github.com/Super-Cognition-Labs/IBM-1` (`jvboid.dev/work/ibm-1`, `jvboid.dev/posts/ibm-1-and-metas-universal-brain-model`), `https://github.com/Super-Cognition-Labs/IHM-1`, `https://github.com/Super-Cognition-Labs/sc-wbd`, `https://github.com/JacobFV/win`, `https://github.com/JacobFV/IBM-2` | Local: `/Users/jacob/Code/IBM-1` (`Sep–Dec 2026`).
- **Core Mechanism (`ibm = (fields, anatomy, topologies, processes)`):**
  - Declares **one compact shared implicit dynamical substrate** (`3.84M`-parameter `IBM-1` kernel; `26.3M` in `sc-wbd`) and **lazily materializes 16 heterogeneous observation/control models** (EEG at `2048 Hz`, MEG, fMRI BOLD at `0.7 s` TR, visual cortex retrieval, and `IHM-1` musculoskeletal whole-body balance) through explicit **physics/measurement forward operators** rather than training separate task trunks or destructively resampling all modalities onto one clock (`WIN`: World Interaction Network).
- **Measured Findings & Ablation Lesson:**
  - Achieved **`127×` chance** visual-cortical retrieval and **`0.17 mm` musculoskeletal CoM drift** from the shared `3.84M` implicit substrate.
  - **Crucial Ablation:** Bypassing the shared recurrent cortical dynamics kernel increased cross-modal prediction loss by **`+324%`**, proving that a compact shared dynamical state projected through typed forward operators vastly outperforms isolated per-modality heads.
- **Direct Bridge to DICK (`T1`, `T6`):** Treat DICK's `WorkingTaskFrame` + `dick_synth` latent core (`11.75M–40.89M`) as an **`IBM-1`-style implicit cognitive kernel** that **lazily materializes** modality projections (BPE text, JEV GUI tables, CAD `.3d.tsx` scene graphs, MuJoCo joints, SQLite KG queries) on demand through typed forward/readout operators (`contracts/specs/bridge.schema.json`).

### P5.2 `general-unified-world-modeling`, `world-model`, `strategic-world-modeling`, & CommandAGI's 6-Source Streaming Knowledge Graph
- **Locations:** `https://github.com/JacobFV/general-unified-world-modeling`, `https://github.com/JacobFV/world-model`, `https://github.com/JacobFV/strategic-world-modeling`, and `/Users/jacob/Code/commandagi/scripts/drive/research/graphify-bulk.mjs` + `packages/domain/world/unified-graph.js` (`2026`).
- **Core Mechanisms:**
  - **`general-unified-world-modeling`:** `857`-field typed causal ontology of macro-civilization dynamics compiled onto `canvas-engineering` multi-rate causal masks.
  - **`world-model`:** Strict architectural separation between **immutable timestamped source evidence** and **derived assertions**, explicitly preserving **multi-source disagreement and conflicting claims** instead of overwriting with last-write-wins.
  - **CommandAGI 6-Source Unified KG (`38.26 GiB` `world-model-import` + streaming ETL):** Unified entity/relation projection spanning **OpenAlex** (papers/authors/citations), **Crossref**, **DataCite**, **Wikidata**, **GLEIF** (global corporate LEI ownership trees), **SEC EDGAR** (XBRL financial fundamentals), **Companies House UK**, and **UN Comtrade** trade panels.
- **Direct Bridge to DICK (`T4`):** Feed CommandAGI's 6-source unified KG slices into DICK's SQLite/int8 `ClaimGraph` index using `world-model`'s **disagreement-preserving multi-provenance schema** so `ProbabilisticLogicTMS` reasons explicitly over conflicting primary sources rather than flattening them.

---

## Pillar P6 — CommandAGI Symbolic Skills, JEV Accessibility Tables & Deterministic Worlds

### P6.1 CommandAGI Core Symbolic Engine (`world/symbolic/*`) & Computer-Use Harness Bake-Off
- **Locations:** `/Users/jacob/Code/commandagi/core/packages/domain/world/symbolic/{expr.js, skills.js, vision.js, neurosymbolic.js}` and `/Users/jacob/Code/commandagi/docs/research/computer-use-harnesses.md` (`Late 2026`).
- **Core Mechanisms:**
  1. **Total Non-Coercing Typed Expression Calculus (`expr.js`):** Pure, total functional `OPS` over `num`, `str`, `bool`, `nums`, `strs` with bounded higher-order `map`/`filter`/`all`/`any` lambdas — zero runtime exceptions, zero implicit JS type coercion, deterministic decidability.
  2. **Generator-Driven `<skill>` Runtime & Static Unbound-Argument Inference (`skills.js`):** Composable step kinds (`expr`, `tool`, `script`, `skill`, `see`) where `argsOf(steps)` statically computes free vs. bound variables across arbitrary nested skill DAGs, bridged directly to `@commandagi/neurosymbolic-harness` motifs via `skillToMotif` (`neurosymbolic.js`).
  3. **JEV Accessibility Table Projection (`jev-table` / `jev-table-vision`):** Projects raw OS/DOM accessibility trees into a compact, deterministic, numbered symbolic element table (`id | role | label | state | bounds`) paired with optional localized crop verification.
- **Measured Bake-Off Findings (`126+` live Xvfb desktop runs across Thunar, Blender, forms, browser):**
  - **`jev-table` / `jev-table-vision` scored `35/38` (`92.1%`) vs. `23/38` (`60.5%`) for raw pixel-coordinate baselines.**
  - Latency decomposition showed the compact symbolic/small target chooser took only **`132 ms` (`11%` of wall time)** while frontier text/vision LLM writers consumed **`77–85%` of total wall-clock and dollar cost** — proving that replacing the slow LLM writer with a fast local neurosymbolic chooser (`DICK`) over `jev-table` targets the exact `85%` bottleneck!
  - **Iron Evaluation Rule:** **Only the target environment's post-action state verdict counts — an agent's self-reported `"done"` claim is never trusted.**
- **Direct Bridge to DICK (`T3`, `T6`):** Make `jev-table` the native structured perception encoding for `DICK-small/medium/large` across `UnifiedWorkspaceWorld` and `unkernel-*` VMs (`T6.jev_and_lazy_world`), and unify `expr.js` total typed guards with DICK's `SkillGraph` preconditions.

### P6.2 `ComputaCo/computerworld`, `CommandAGI/worldsim`, `commandagi-gcs-core`, `synthux`, & `Limboid/node-tree`
- **Locations:** `https://github.com/ComputaCo/computerworld`, `https://github.com/ComputaCo/computaco-core-public`, `https://github.com/CommandAGI/worldsim` (`/Users/jacob/Code/worldsim`), `https://github.com/CommandAGI/commandagi-gcs-core`, `https://github.com/JacobFV/synthux`, `https://github.com/Limboid/node-tree` (`2022–Dec 2026`).
- **Core Mechanisms & Findings:**
  - **`ComputaCo/computerworld` (`computaco-core-public`):** Rust/WASM deterministic OS + browser + Python + 36 professional synthetic-internet apps with `<100 µs` copy-on-write `snapshot`/`restore` and cleanly decoupled `ScriptedHarness`, `CompiledHarness`, and `EnergyHarness` subclasses over one shared harness contract.
  - **`CommandAGI/worldsim` & `commandagi-gcs-core`:** Offline deterministic 3D multiphysics simulator (rigid, soft-tissue, acoustic, thermal, fluid) + FreeCAD `PlaneGCS` WASM geometric constraint solver for exact parametric `.3d.tsx` sketch solving.
  - **`synthux` + `Limboid/node-tree`:** Context-sensitive hierarchical grammar compiler generating **`1,949` zero-error synthetic GUI trajectories** at near-zero compute cost.

---

## Pillar P7 — Verifier-Gated Recursive Self-Improvement (`RSI`), Low-Rank ES & Governance Compilers

### P7.1 `JacobFV/fieldratchet` (Verifier-Gated Substrate & Rule Self-Modification)
- **Locations:** `https://github.com/JacobFV/fieldratchet` | `jvboid.dev/work/fieldratchet` (`Nov 2026`).
- **Core Mechanism:** Coupled-oscillator (Kuramoto-style) continuous PCB placement substrate (`OscSubstrate`) paired with an autonomous mutation loop that **edits its own dynamical coupling rules and synthesizes new symbolic layout heuristics**, strictly ratcheted by an **independent multi-scale (`4 mm → 10 µm`) 2.5D damped-wave Maxwell/EMI voxel physics verifier** (mutations that do not improve verified physical score are unconditionally reverted).
- **Measured Findings:** Beat simulated annealing by **`+78%`** on a real 187-component KiCad board and transferred **`+24%` zero-shot** to unseen board topologies without re-tuning, proving that **recursive self-improvement works reliably when (and only when) gated by a non-gameable external physics/formal verifier**.
- **Direct Bridge to DICK (`T3`, `T5`):** Prototype `T5.rsi_verifier_ratchet` — allow DICK's Wake–Compile–Sleep loop to propose structural edits to its own heuristic scoring rules and macro compositions, ratcheted strictly by held-out `python3 -I`, `PlaneGCS`, or `proof-planner` certificate improvements.

### P7.2 `JacobFV/eggroll-trainer` (Low-Rank Evolution Strategies Across Discrete Boundaries)
- **Locations:** `https://github.com/JacobFV/eggroll-trainer` | `jvboid.dev/work/eggroll-trainer` (`Dec 2026`).
- **Core Mechanism:** PyTorch Evolution Strategies (`ES`) trainer using **low-rank antithetic weight perturbations** $\Delta W_i = \frac{\sigma}{\sqrt{r}} A_i B_i^\top$ ($A_i \in \mathbb{R}^{m \times r}, B_i \in \mathbb{R}^{n \times r}$ regenerated deterministically from worker PRNG seeds), slashing memory and communication from $O(mn)$ to $O(r(m+n))$ and delivering **`~100×` throughput speedups** over full-rank ES — **requiring zero backpropagation through discrete execution steps!**
- **Direct Bridge to DICK (`T2`, `T3`):** High-leverage unlock for `T2.eggroll_hybrid_es`: when DICK routes through discrete non-differentiable operators (`ClaimGraph` SQLite queries, `argmax` crystallized `SkillGraph` macros, `python3 -I` execution, `proof-planner` search), `EGGROLL` low-rank perturbations optimize `DickCircuitEnergyNet` and `dick_synth` loop adapters directly on end-to-end verified task reward minus compute cost!

### P7.3 `JacobFV/my-little-brain`, `ExocortexAI/exocortex-devices`, `runlaw`, `lexsims.com`, `vector-edit-gym`, `agentgym`, & `Labatron`
- **Locations:**
  - `JacobFV/my-little-brain` (`jvboid.dev/work/my-little-brain`, `Oct 2026`): Formulates inverse Wilson–Cowan neural-mass EEG parameter identification as a `256`-hypothesis `QUBO` where the agent **rewrites and compresses its own QAOA quantum/variational circuits (`106 → 42` gates)**.
  - `ExocortexAI/exocortex-devices` (`Nov 2026`): Unifies OpenBCI, EEG, ECG, IMU, and wearable physiology sensors under one SI-typed device-channel ontology compatible with CommandAGI worlds.
  - `JacobFV/runlaw` (`jvboid.dev/work/runlaw`, `Oct 2026`): Versioned declarative rule + semantic-classifier policy gateway emitting full rule-firing audit receipts (`79/79` deterministic compliance eval).
  - `JacobFV/lexsims.com` (`/Users/jacob/Code/lexsims.com`, `Nov 2026`): Forking legal decision-graph simulator enforcing hard separation between **unverified investigation claims** and **admissible executable facts**.
  - `JacobFV/vector-edit-gym` (`Jul 2026`): Preservation-aware natural-language SVG program-repair benchmark with deterministic binary structural + pixel diff rewards (penalizing collateral edits to untouched scene elements).
  - `JacobFV/agentgym` (`Nov 2026`): Self-evolving coding-agent benchmark optimizing harness strategies over verified repository tasks.
  - `JacobFV/Labatron` (`2016`, C#): Deterministic step-by-step chemical stoichiometry and conservation-of-mass work-shown solver — the earliest (`10`-year!) symbolic ancestor of DICK's chemistry/SI conservation domain pack.

---

## Pillar P8 — Epistemic Agency, Rival-Hypothesis Claim Registers & Measurement Construction

### P8.1 `JacobFV/the-shape-of-experience` & `shaping-experience`
- **Locations:** `https://github.com/JacobFV/the-shape-of-experience` (`/Users/jacob/Code/the-shape-of-experience`), `https://github.com/JacobFV/shaping-experience` | `jvboid.dev/writings/the-shape-of-experience` (`2025–Dec 2026`).
- **Core Epistemic Mechanism:** Models affect and cognitive valence geometrically over latent belief dynamics while maintaining a **machine-validated structured conjecture ledger (`conjectures/claims.json`, claims `c001`–`c037` + `experiments/program_studies/accepted/*.json`)** where every theoretical claim explicitly records its operational mathematical observable, current empirical status (`tested_supported`, `tested_mixed`, `tested_refuted`, `untested`), **and its strongest non-trivial rival hypothesis** that must be ruled out.
- **Direct Bridge to DICK (`T4`, `research/`):** Upgrade DICK's `ClaimGraph` and `epistemic-comprehension.ts` Socratic quarantine so uncertain scientific/diagnostic claims automatically track a **`rivalHypothesis`** slot alongside supporting evidence, preventing confirmation-bias lock-in.

### P8.2 `JacobFV/the-shape-of-inquiry`, `chem-0` / `phys-0`, & `labrat`
- **Locations:** `https://github.com/JacobFV/the-shape-of-inquiry` (`jvboid.dev/writings/the-shape-of-inquiry`), `https://github.com/JacobFV/chem-0`, `https://github.com/JacobFV/phys-0`, `https://github.com/JacobFV/labrat` (`May–Nov 2026`).
- **Core Epistemic Mechanism:** Defines frontier scientific agency not as passive QA over pre-tokenized benchmarks, but as **measurement construction** — *converting an understructured, ambiguous environment into an answerable domain by designing discriminating experiments*, paired with **digital-twin dry-run verification** (`labrat` / `chem-0`) before committing irreversible physical actions.
- **Direct Bridge to DICK (`T4`, `T5`, `T6`):** Directly motivates active **Expected-Information-Gain (`EIG`) probe actions** in `CognitiveController`: when two `rivalHypothesis` nodes in `ClaimGraph` have overlapping energy/likelihood, DICK synthesizes the minimal discriminating probe (`python3 -I` test, file inspection, or world fork) before answering.

---

## Compounded Meta-Laws & Concrete New Approaches for DICK (`Tracks T1–T6`)

Synthesizing all 60 works across `2016–2026` reveals **eight repeatable engineering laws** and **seven concrete new technique arms** now registered in [`research/LESSONS.md`](../LESSONS.md) (`L08..L15`) and [`research/techniques/CATALOG.md`](../techniques/CATALOG.md):

1. **Readout Representation Outweighs Backbone Tweaks by `4×` (`symbolic-ai-models`, `L08`):** Stop forcing small models to emit brittle raw syntax characters when a typed operator/AST/graph-move readout + deterministic code materializer (`ts/src/materialize.ts`) is available (`0.085 → 0.508`).
2. **Enforce Type/Role Legality Before Softmax, Crystallize via End-of-Training `argmax`, and Compile to SSA (`TCN` + `TensorCode`, `L09`–`L10`):** Never rely on progressive node freezing (`4×` loser in `TCN`) or uncompiled AST interpreters (`300×` overhead); lower crystallized skills into `45 µs` `TensorCode`-style SSA circuits with fail-closed escalation.
3. **Inject Symbolic Topology Directly into Attention Geometry (`TensorCode alg2_bias`, `Tensegra`, `RRP`, `Canvas Engineering`, `L10`–`L12`):** Project `WorkingTaskFrame` and `DefinitionGraph` role-adjacency matrices directly into QK logits ($P_q A_r P_k^\top$) and block-sparse marginal-independence masks (`19.6%` edges, `5×` speedup).
4. **Weight-Tied Recurrence Gives Parameter Efficiency, Not Multi-Hop Proof Search (`ROAM` + `Recursive Kimi-Linear` + `Tensegra`, `L11`):** Pair `3–4` contractive latent refinement loops + chunk commit-boundary heads with explicit symbolic intermediate states and 6-boundary admissibility/return-encoding gates.
5. **Optimize Across Non-Differentiable Symbolic Boundaries with Low-Rank ES + Seed-Pure Procedural Curricula (`EGGROLL` + `langcurriculum`, `L15`):** Combine annealed prefix-completion `ORPO`/`GRPO` with `EGGROLL` $\Delta W = A B^\top$ low-rank ES over end-to-end discrete pipeline rewards on zero-contamination `langcurriculum` episodes.
6. **Scale Persistent Memory via Budgeted Query Apertures & Disagreement-Preserving Evidence Journals (`belief-graph-orchestrator`, `world-model`, `dynagraph`, `the-shape-of-experience`, `L13`):** Keep raw `Evidence` immutable, store competing `rivalHypothesis` nodes explicitly, and feed reasoning modules bounded `L0..L5` source-stratified subgraph apertures.
7. **Compact Shared Implicit Kernel + Lazy Forward-Operator Materialization (`IBM-1`, `WIN`, `ESGS`, `L12`–`L13`):** Maintain one shared recurrent cognitive state (`dick_synth`) evolved lazily on innovation events (`ESGS`) and projected into text, `jev-table` GUI (`35/38`, `132 ms`), CAD, or robotics heads through typed forward bridges.
8. **Recursive Self-Improvement Works When Gated by Independent Non-Gameable Verifiers (`fieldratchet`, `my-little-brain`, CommandAGI JEV Bake-Off, `L14`–`L15`):** Allow DICK to mutate its own macro library and routing rules, accepting mutations *only* when external postcondition/certificate verifiers strictly improve on held-out checks.
