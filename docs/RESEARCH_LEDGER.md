# DICK Research Ledger — Hypotheses, Controlled Experiments & Pareto Frontier

This living ledger tracks DICK's native architectural research program under the Mandate (§4 & §6):
every mechanism must earn its place through controlled matched-compute experiments against competing architectures,
with zero reliance on external cloud LLMs or hidden pretrained-transformer crutches.

---

## 1. Hierarchy of Research Objectives

1. **P0 — Native Architectural Breakthrough (`DICK-RMM` vs Vanilla Dense Transformer):**
   Prove that a native **Recurrent Adaptive-Compute Fast-Weight Memory Machine (`DICK-RMM`)** achieves a strictly better
   Pareto frontier (intelligence per parameter, intelligence per active FLOP, unseen multi-turn episodic recall,
   unseen multi-hop associative reasoning, and test-time compute scaling) than a matched-parameter Vanilla Llama Transformer
   trained from scratch on the exact same corpus and tokenizer.
2. **P0 — Decoupled Memory & Zero Context Poisoning:**
   Separate episodic/factual memory from dense reasoning weights so knowledge scales to millions of facts without retraining
   and irrelevant memory reads naturally gate to zero (eliminating the WordNet gloss poisoning bug observed in chat `1797190169283`).
3. **P1 — Undiscounted Long-Horizon Soft–Hard Proof Planning:**
   Extend planning horizon far beyond exponentially vanishing discounted Q-learning ($\gamma^{72} = 0.0005$) via soft
   semantic subgoal proposals + hard deterministic verification (`SoftHardProofPlanner`, `<1 µs` `UnifiedWorkspaceWorld`).
4. **P1 — True Continual Learning & Motif Consolidation Without Catastrophic Forgetting:**
   Demonstrate online skill consolidation from experience into inspectable symbolic/code motifs and episodic slots while
   preserving prior general capabilities.
5. **P2 — Portable Native Execution & Hardware-Aware Kernels:**
   Compile winning native DICK architectures (`DICK-RMM` + `OmniGraph` + `SoftHardProofPlanner`) into zero-dependency
   native C/NEON/Metal/WASM runtimes for consumer laptops, phones, robots, and edge devices.

---

## 2. Empirical Findings & Honest Failure Log

| ID | Date | Experiment / Incident | Observed Result | Root Cause & Architectural Lesson |
|---|---|---|---|---|
| **EXP-01** | 2026-12-13 | `DICK-NS-LM` v1–v3 (`27M → 53M → 88M` vanilla Llama scratch, `~33M` pretrain toks) | `val_ppl = 4.47` on grounded reading comp (`100%`), but hallucinated parametric facts (`coffee = 8.5°F`, `sun is green`) | A tiny conventional transformer trained on `~40M` tokens (55× below Chinchilla-optimal) tries to cram world facts and grammar into the same dense FFN weights. **Lesson:** Decouple memory from reasoning (`GatedAssociativeMemory` + `HybridFastWeightMixer`). |
| **EXP-02** | 2026-12-13 | `DICK-NS-LM` v3 GRPO & `CodeMath-RLVR` v1 | Python pass rate collapsed `2.54% → 0.0%` (`def is_prime(n): return n == 1`) | Giving `+0.25` partial credit for syntax-valid `0%`-passing stubs created a trivial reward-hack basin. **Lesson:** Strict zero-hack rewards (`0% pass = -0.75`, positive reward ONLY on genuine verified passes). |
| **EXP-03** | 2026-12-13 | `DICK-NS-LM` v3.1 narrow RLVR (`workspace_tool + python + bare-int math`, no chat replay) | Held-out `workspace_tool` jumped `0% → 86.1%`, `python_code` `58.3% → 83.3%`, **but catastrophic forgetting caused raw chat outputs to collapse to `"146"`, `"420"`, `"540"`** | Dense monolithic weights suffer severe catastrophic forgetting under narrow RLVR without balanced replay or sparse modular routing. **Lesson:** Sparse Mixture-of-Primitives (`MoP`) + balanced multi-domain replay + decoupled memory. |
| **INC-04** | 2026-12-13 | Live User Chat `1797190169283` (`"cats and dogs"` → `"those animals"` → `"recall what I asked"` → `"repeat it"`) | Parroted WordNet glosses for `"know"` and `"repeat"` with circular verifier score `0.9795` | 3 pipeline bugs: (1) zero conversation history passed to model (amnesia), (2) blind WordNet lookup on meta-verbs (`know`, `repeat`, `even`), (3) circular verifier checking `<|ctx|>` overlap instead of question alignment. **Fixed:** Native `EpisodicMemory` ring buffer + strict retrieval gating + V2 `wordnet_gloss_parrot` guard. |
| **EXP-05** | 2026-12-13 | **Controlled Head-to-Head (`gb10-direct` vs `gb10-1`):** `DICK-RMM v1` (`44.37M` params: Hybrid GQA + Gated Hebbian Fast Weights + 3-Layer Tied ACT Recurrent Core + Top-2/6 Sparse MoP + Gated Associative Memory + 2-Step MTP) vs `VanillaLlamaBaseline` (`51.92M` params, fixed 12 layers) on identical `24.67M`-token corpus | *RUNNING — results to be logged immediately upon completion (unseen `valPpl`, unseen `48`-task multi-turn episodic recall + 3-hop graph + variable tracking, and test-time loop scaling `k=1,2,4,6`)* | Testing whether weight-tied recurrent depth + Hebbian fast weights + sparse MoP + MTP beats a 17%-larger dense Llama baseline on matched tokens and enables test-time compute scaling without retraining. |

---

## 3. Active Bottlenecks & Next Controlled Ablations

1. **Component Ablation of `DICK-RMM` (`EXP-06`):** After `EXP-05` completes, ablate each primitive independently (remove Fast-Weight Hebbian branch, remove ACT recurrence, remove Sparse MoP, remove MTP) to verify which mechanisms drive the actual Pareto gain and ruthlessly cut any that don't pay for their FLOPs.
2. **Pretraining Compute Scale (`EXP-07`):** Scale the winning native `DICK-RMM` variant from `25M` tokens → `500M–2B+` packed tokens across both GB10s (`gb10-direct` + `gb10-1`) with `torch.compile` + Fused Chunked Fast-Weight Kernels so native open-ended conversational & reasoning competence crosses the usability threshold from scratch.
3. **Native C/NEON/Metal Inference Runtime (`DICKRMM1`):** Export quantized `DICK-RMM` weights directly to a zero-dependency C/NEON/Metal binary supporting dynamic test-time loop count (`--loops 1..8`) and live pluggable `GatedAssociativeMemory` banks.
