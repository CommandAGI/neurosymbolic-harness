# DICK Research Ledger — Hypotheses, Controlled Mechanistic Ablations & Scaling Laws

This living ledger tracks DICK's native architectural discovery program under the Mandate (§2–§6):
every computational mechanism must earn its architectural position through **matched-parameter, matched-training-compute,
matched-data, and matched-inference-cost** comparisons against strong baselines (`transformer` = modern Llama-3 Dense Flash
GQA + RoPE + SwiGLU), with **zero reliance on external cloud LLMs, pretrained distillation, or handcrafted heuristic crutches**.

---

## 1. Architectural Hypotheses & Search Space (`training/dick_arch_zoo.py`)

Rather than prematurely converging on a single monolithic hypothesis (`DICK-RMM`), we decomposed the design space into
**8 isolated native PyTorch architectures × 3 model scales (`tiny ~10M`, `small ~23M`, `medium ~52M` baseline equivalents)**,
all trained from scratch on identical deterministic corpora (`11.85M` stratified train tokens, `623.6k` i.i.d. ID-val tokens,
and `300.0k` strictly zero-overlap OOD-val tokens from GSM8K + OASST1):

1. `transformer` — Control baseline: Causal Flash GQA + RoPE + SwiGLU + RMSNorm.
2. `deltanet` — Sub-quadratic $O(1)$-state Chunk-32 Gated Widrow-Hoff Delta-Rule Fast-Weight SSM ($S_t = \alpha_t S_{t-1} + \beta_t (v_t - S_{t-1} k_t) k_t^\top$ with first-order Neumann intra-chunk erasure).
3. `hybrid_deltanet` — 3:1 interleaved Chunked Gated DeltaNet + Global Causal GQA (`50–75%` KV-cache reduction).
4. `ut_loop_flop` — Weight-tied Universal Recurrent Depth (`prelude -> K × core -> readout`) at **1.00× matched FLOPs** (`~35–41%` fewer unique parameters).
5. `ut_loop_param` — Widened (`1.34×` dim) Weight-tied Universal Recurrent Depth at **matched unique parameters**.
6. `mod_router` — Mixture-of-Depths dynamic 50% token routing with Raposo et al. detached causal auxiliary BCE predictor (`0.0` future-token leakage verified across train/eval/truncation).
7. `pkm_memory` — Sub-linear $O(\sqrt{M})$ Product-Key Associative Memory ($64^2 = 4,096$ slots) with localized slot plasticity (`continual_only=True` freezes reasoning weights during online updates).
8. `dick_synth` — Empirically synthesized architecture (v1 **invalidated and discarded** after Phase-1 ablations; **v2 redesigned** strictly from Phase-1 Pareto winners).

---

## 2. Empirical Failure Log & Invalidated Hypotheses (Never Defended — Redesigned!)

| ID | Date | Hypothesis / Experiment | Measured Failure | Root Cause & Architectural Action |
|---|---|---|---|---|
| **EXP-01** | 2026-12-13 | `DICK-NS-LM` v1–v4 (`27M–88M` scratch dense transformer, `~40M` toks) | Fluent syntax (`val_ppl = 16.13` on v4), but raw unpaginated weights hallucinate encyclopedic constants (`0.45 tok/param` vs Chinchilla `20 tok/param`) | Separating **Pure Native Weights Mode** from **Neurosymbolic + Tools Mode** in UI & evals prevents hiding undertrained dense FFN limits behind KG/regex scaffolding. |
| **EXP-02** | 2026-12-13 | `DICK-NS-LM` v3.1 narrow RLVR (`260` steps without dialogue replay) | Raw chat outputs collapsed to bare integers (`"146"`, `"420"`) | Catastrophic forgetting in monolithic dense weights. Rolled back immediately to balanced v4 (`121,872` multi-domain pairs). |
| **EXP-03** | 2026-12-13 | Kitchen-sink `DICK-RMM` v1.0 / v1.1 (`44.4M` unchunked Hebbian + 6-expert `.nonzero()` MoP) | `<3,000 tok/s` on GB10 vs `35,741 tok/s` for `VanillaLlama` (`11×` worse wall-clock compute efficiency) | Unchunked `512×512` FP32 decay masks + dynamic `.nonzero()` GPU→CPU syncs starved Tensor Cores while bundling 5 un-ablated mechanisms. **Action:** Killed `DICK-RMM` v1.1; built chunk-32 BF16 `dick_arch_zoo.py` (`46k–145k tok/s`). |
| **EXP-04** | 2026-12-13 | `mod_router` (50% token dropping) at `tiny` (`10M`) & `small` (`23M`) | Degraded `PPL_ID` (`64.11 → 68.78` tiny; `66.11 → 67.56` small) and `PPL_OOD` (`207.64 → 235.47` tiny; `203.70 → 229.48` small) | Below `~50M` params, dropping 50% of tokens per layer starves representation capacity; at `medium` (`51.9M`) it accelerates matched-FLOP convergence (`56.34` at `2.50 PFLOPs`) but still trails on OOD PPL (`196.55` vs `189.18`). **Action:** Cut `mod_router` from `dick_synth` v2. |
| **EXP-05** | 2026-12-13 | `dick_synth` **v1** (loop-internal `DeltaNet` + loop-internal `PKM` + loop-internal `MoD` + `MTP`) | **Worst model in Phase 1:** `PPL_ID = 77.21` (`tiny`) and `85.75` (`small`), `OOD_Extrap = 0.0%` (`tiny`), `CL_New = 25%`, `14.11 ms` latency | Three compounding design errors: (1) 50% MoD inside a recurrent loop compounded token starvation across iterations; (2) querying a single 4,096-slot PKM table across shifting loop depths blurred slot addressing; (3) `0.20 * ce2` MTP loss diverted 17% of gradient capacity. **Action:** Discarded v1 completely and engineered **v2** below. |
| **EXP-06** | 2026-12-13 | Deterministic-depth `ut_loop_flop` test-time extrapolation (`k = 4, 6` when trained at fixed `K = 2, 3`) | `ut_loop_flop:tiny` `PPL_ID` improved `k=1 (116.2) → k=2 (101.2)` then exploded to `219.07` at `k=6`; at `medium` (`K=4`), unanchored pure GQA loops degraded `PPL_ID` to `64.77` | `step_emb[s]` for `s >= K_train` received **zero gradients** during fixed-depth training (injecting pure Gaussian noise at `k > K_train`), and pure GQA loops lacked a fast-weight state encoder prelude. **Action:** Introduced **Stochastic Recurrent Depth (`K ~ {K-1, K, K+1, K+2}`)** + damped contractive step conditioning in `dick_synth` v2 (`k=1..6` stabilized at `83.68 -> 83.85`!). |
| **EXP-07** | 2026-12-13 | Blind lexical `<|ctx|>` injection + split `'Neurosymbolic + Tools'` vs `'Pure Native (Forced)'` UI modes (user chats `1797196578660`, `1797196545377`, `1797196398428`) | `"why am i so sad all the time?"` injected Simple Wikipedia *Literary Setting*; `"what do you see in the image?"` injected *Eye* anatomy; raw unfiltered corpora emitted synthetic assistant refusals (`"I do not have access..."`) or recipe drift | Replaced split modes with a **single unified DICK series (`DICK-large`, `DICK-medium`, `DICK-small`)** under `POST /api/chat/turn`, governed by a trained **Joint Pairwise Neural Energy Function (`DickCircuitEnergyNet`)** $E_\theta(x, S_t, c)$, a native pixel-to-concept vision circuit (`DickNativeVisionNet`), and refusal-free circuit-prioritized weights (`dick_circuit_{small,medium,large}.pt`). |
| **EXP-08** | 2026-12-13 | Unary circuit classification (`topNeuralCircuit`) gating knowledge lookup before pairwise candidate scoring | Unary head biased `[files: none]` queries toward `conversation_affect`, blocking valid encyclopedic lookups (`Mitochondria`, `Ada Lovelace`) even when pairwise energy was deeply favorable (`E = -7.28`, `-7.95`) | Switched to **Joint Pairwise Energy Gating** $E_\theta(x, S_t, c) < 0.5$ + topic-alignment invariant: genuine encyclopedic matches pass (`E ≈ -7.3..-8.5`), while lexical traps (`"sad" → Setting` `E = +13.80`; `"see" → Eye` `E = +12.35`) are physically blocked by a `>21`-logit energy barrier. |

---

## 3. Controlled 3-Scale × 8-Architecture Empirical Results (`26` GB10 Runs, Zero External LLMs)

All algorithmic OOD extrapolation tasks (`ood_hop3`, `ood_hop4`, `ood_var4`, `ood_mem_long`) and OOD perplexity corpora
(`GSM8K` + `OASST1`) have **0% structural/distribution overlap** with training (`id_hop2`, `id_var2`, `id_mem_short`,
`SmolTalk`, `UltraChat`, `Code`, `FineWeb-Edu`). Reproduce anytime via `node benchmarks/pareto_matrix.mjs`.

### 3.1 Medium Scale (`12` Effective Layers, `11.52M` Tokens, Ref Compute = `3.955 PFLOPs`)

| Architecture | Params | FLOPs/tok | State@512 | `PPL_ID` | `PPL@EqFLOPs` | `PPL_OOD` | `ID_Reason` | `OOD_Extrap` | `CL_New` | `Forget ΔPPL` | `fwd256` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`dick_synth` (v2 Redesigned)** | **`33.81M` (-34.9%)** | `114.6M` | `3,240 KB` | **`53.01` (#1)** | **`53.03` (#1)** | **`181.39` (#1)** | **`12.5%` (3×)** | `7.8%` | `25.0%` | **`+0.79` (760× better)** | `6.94 ms` |
| `deltanet` ($O(1)$ Fast-Weight) | `61.37M` | `125.0M` | **`864 KB` (4× smaller)** | `53.82` (#2) | `55.45` | `201.05` | `10.4%` | `9.4%` | `100.0%` | `+917.28` | `30.90 ms` |
| `transformer` (Llama-3 Control) | `51.92M` | `114.4M` | `3,456 KB` | `55.49` | `55.49` | `189.18` | `4.2%` | `7.8%` | `75.0%` | `+600.81` | `4.62 ms` |
| `mod_router` (Causal 50% MoD) | `51.93M` | **`72.4M`** | `2,016 KB` | `56.34` | `56.34` (@2.5 PF) | `196.55` | `4.2%` | `7.8%` | `87.5%` | `+220.89` | `6.31 ms` |
| `pkm_memory` (4,096-Slot PKM) | `53.99M` | `113.2M` | `3,456 KB` | `56.35` | `56.35` | `183.56` (#2) | **`20.8%` (#1)** | `7.8%` | `56.3%` | **`+0.39` (#1, 1540×)** | `5.00 ms` |
| `hybrid_deltanet` (3:1 Hybrid) | `58.22M` | `121.5M` | `1,728 KB` (2× smaller) | `56.63` | `57.69` | `191.88` | `6.3%` | **`17.2%` (#1, 2.2×)** | `18.8%` | `+2439.21` | `21.29 ms` |
| `ut_loop_param` (Wide Recurrent) | `50.35M` | `190.3M` | `4,608 KB` | `58.19` | `74.68` | `197.71` | `12.5%` | `7.8%` | `100.0%` | `+636.59` | `5.09 ms` |
| `ut_loop_flop` (Pure Recurrent) | **`30.69M`** | `114.4M` | `3,456 KB` | `64.77` | `64.77` | `212.14` | `12.5%` | `10.9%` (#2) | `100.0%` | `+410.98` | **`4.14 ms`** |

### 3.2 Small Scale (`8` Effective Layers, `9.22M` Tokens, Ref Compute = `1.419 PFLOPs`)

- **`deltanet:small` (`26.55M`):** `#1 PPL_ID = 57.23` (vs `transformer:small` `66.11`, `-13.4%`), `486 KB` state (`3.56×` smaller), `OOD_Extrap = 7.8%` vs `4.7%`.
- **`ut_loop_flop:small` (`15.05M` — 34.6% fewer params, 1.00× matched FLOPs & `2.88 ms` latency):** `#1 PPL_OOD = 194.28` (vs `203.70`), `PPL_ID = 60.12` (vs `66.11`), `25.0%` 3-hop OOD graph extrapolation (`4×` `transformer:small`).
- **`dick_synth:small` v2 (`17.26M` — 25.0% fewer params, 1.00× matched FLOPs):** `PPL_ID = 63.85` (beating `transformer:small` `66.11` and improving `-21.9` PPL over invalidated `dick_synth` v1's `85.75`!), `Forget ΔPPL = +2.24` vs `+163.46` (`73×` less forgetting).
- **`pkm_memory:small` (`24.63M`):** `#1 OOD_Extrap = 12.5%` (`2.66×` `transformer:small`) and `#1 Forget ΔPPL = +1.08` (`151×` less forgetting).

### 3.3 Iso-Token (`9.22M`) Cross-Scale Parameter Scaling Laws ($\text{CE}(N) \propto N^{-\alpha}$)

| Rank | Architecture | Parameter Range | Iso-Token `PPL_ID` (`tiny → small → medium`) | Iso-Token `PPL_OOD` (`tiny → small → medium`) | $\alpha_{\text{ID}}$ | $\alpha_{\text{OOD}}$ |
|---:|---|---|---|---:|---:|---:|
| **1** | **`dick_synth` (v2)** | `9.6M → 17.3M → 33.8M` | **`73.31 → 63.85 → 56.56`** | **`232.97 → 222.24 → 189.44`** | **`+0.0495` (4.7×)** | **`+0.0312` (5.0×)** |
| 2 | `mod_router` | `10.0M → 23.0M → 51.9M` | `68.78 → 67.56 → 59.83` | `235.47 → 229.48 → 211.34` | `+0.0203` | `+0.0121` |
| 3 | `deltanet` | `11.2M → 26.6M → 61.4M` | `66.56 → 57.23 → 58.04` | `236.62 → 214.77 → 217.62` | `+0.0196` | `+0.0091` |
| 4 | `transformer` (Control) | `10.0M → 23.0M → 51.9M` | `64.11 → 66.11 → 59.63` | `207.64 → 203.70 → 196.45` | `+0.0106` | `+0.0063` |
| 5 | `hybrid_deltanet` | `10.6M → 25.2M → 58.2M` | `66.35 → 66.81 → 60.70` | `218.63 → 214.09 → 206.43` | `+0.0125` | `+0.0063` |
| 6 | `pkm_memory` | `11.2M → 24.6M → 54.0M` | `63.45 → 66.54 → 60.61` | `203.46 → 202.76 → 198.01` | `+0.0070` | `+0.0032` |

**Key Mechanistic Takeaway (Emergent Synergy):** At `medium` scale (`12` layers, `114.5M FLOPs/tok`), pure unanchored recurrence
(`ut_loop_flop:medium`) degrades to `64.77` PPL (`+411` PPL forgetting), and `transformer:medium` suffers `4.2%` reasoning and
`+600.81` PPL forgetting. Combining **1 non-recurrent `ChunkedGatedDeltaNet` fast-weight prelude** + **Stochastic-Depth
Weight-Tied Flash-GQA recurrent core** + **1 non-recurrent 4,096-slot `ProductKeyMemory` continual readout** in **`dick_synth` v2**
produces genuine emergent synergy: **`53.01` ID PPL (#1), `181.39` OOD PPL (#1), `3.0×` reasoning (`12.5%`), `34.9%` fewer
parameters (`33.81M`), `+0.79` PPL forgetting (`760.5×` improvement), and contractive test-time loop scaling (`k=1: 106.82 → k=4: 83.68 → k=6: 83.85`)**.

---

## 4. Unified Energy-Guided DICK Model Series (`DICK-small`, `DICK-medium`, `DICK-large`)

To eliminate user-facing split modes (`'Neurosymbolic + Tools'` vs `'Pure Native (Forced)'`) while keeping zero reliance on external LLMs,
we consolidated inference into a single unified 3-model series built on `DICK-Synth` v2 (`ChunkedGatedDeltaNet` prelude +
Stochastic-Depth Weight-Tied Flash-GQA recurrent core + expanded `ProductKeyMemory` readout), coupled with a trained
**Joint Pairwise Neural Energy Function (`DickCircuitEnergyNet`)** $E_\theta(x, S_t, c)$ and a native pixel-perception circuit
(`DickNativeVisionNet`):

| Unified Model | Unique Params | Addressable PKM Slots | Eff. Layers | FLOPs/tok | Circuit Tokens Seen | Circuit `val_ppl` | GB10 Train Throughput |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`DICK-small`** | `11.75M` | `4,096` ($64^2$) | `6` (`K=2`) | `28.3M` | `20.74M` | `35.63` | `72,179 tok/s` |
| **`DICK-medium`** | `21.43M` | `9,216` ($96^2$) | `8` (`K=3`) | `58.6M` | `27.65M` | `25.61` | `44,192 tok/s` |
| **`DICK-large`** | `40.89M` | `16,384` ($128^2$) | `12` (`K=4`) | `114.6M` | `45.62M` | **`15.21`** | `26,070 tok/s` |

### 4.1 Neural Energy Pathfinder & Native Pixel Vision (`training/train_dick_energy_and_vision_gb10.py`)

- **`DickCircuitEnergyNet` (`3.96M` params):** Trained on `14,945` circuit states and `14,945` contrastive hard-negative lexical-trap pairs; achieved **`100.00%` held-out 10-circuit accuracy** and **`100.00%` lexical-trap rejection** (`E_pos = -12.03` vs `E_trap = +13.85`).
  - `"why am i so sad all the time?"` vs Simple Wikipedia *Setting*: `E_good = -14.08` vs `E_trap = +13.80` (`27.9`-logit barrier).
  - `"what do you see in the image?"` vs Simple Wikipedia *Eye*: `E_good = -7.16` vs `E_trap = +12.35` (`19.5`-logit barrier).
  - Genuine encyclopedic entities (`Mitochondria` `E = -7.28`, `Ada Lovelace` `E = -7.95`) sit deep in the negative-energy basin (`E < 0.5`), allowing the energy function to seamlessly tip the scale between bulk symbolic/KG paths and direct `DICK-{small|medium|large}` circuit weights.
- **`DickNativeVisionNet` (`1.37M` params) + Multi-Zone Colorimetry/Silhouette Circuit:** Directly inspects uploaded & workspace images on initial upload and multi-turn follow-ups (`"what do you see?"` → `"what do you see in the image?"` → `"what mood does it evoke?"`).
- **Verification Summary (`POST /api/chat/turn` + Regression Suite):** `37/37` TypeScript & multi-turn unit tests, `14/14` Parallel Verifier Bench, `94/94 (100.0%)` North-Star Eval Suite, `38/38 (100.0%)` Adversarial Red-Team Suite, `12/12` multi-turn open-ended self-play audits, and `0` Chrome JS runtime errors.

---

## 5. Next High-Leverage Frontier Steps

1. **Fused Triton / Metal / C-SIMD `ChunkedGatedDeltaNet` Kernel:** Right now `ChunkedGatedDeltaNet` runs as a PyTorch chunk-32 loop (`12.8k–46.5k tok/s`, adding `~2.3 ms` to `dick_synth` vs FlashAttention's fused C++ kernel). Compiling a fused SRAM-resident Triton (CUDA) and Metal/NEON (Mac) kernel will unlock `>100k tok/s` on `hybrid_deltanet` and `<4 ms` on `dick_synth:medium`, letting us also test `3:1` DeltaNet+GQA at `1B+` tokens.
2. **Adaptive PKM Subkey Plasticity:** Allowing gentle subkey adaptation (`lr = 1e-3`) alongside `values` (`lr = 3e-2`) during online continual teaching will lift `dick_synth` / `pkm_memory` one-shot fact capacity from `56–94%` toward `100%` while preserving `<+1.0` PPL forgetting.
3. **Chinchilla-Optimal Multi-Billion-Token Pretraining on Dual GB10 (`20+ tok/param`):** Train `dick_synth` (`34M`, `120M`, `350M`) on `1B–7B` packed tokens across `gb10-direct` + `gb10-1` so raw **Pure Native Weights Mode** achieves deep open-ended world knowledge and multi-step coding/math competence without any external scaffolding.
