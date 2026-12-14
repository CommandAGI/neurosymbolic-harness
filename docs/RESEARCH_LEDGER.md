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

## 5. Structural Intelligence Program: Compositional Cognitive Controller, Decontaminated Fixed-Core Scaling (`E-FIXED-CORE-01`), & 5-Regime OOD Vision (`E-VISION-OOD-01`)

Building on the unified `DICK-{small,medium,large}` model series and architecture discovery zoo (`dick_arch_zoo.py`), we integrated the full **Structural Intelligence** architecture (`ts/src/structural/`, `contracts/`, `docs/structural-intelligence/`, `training/dick_cognitive_controller.py`, `training/dick_structural_vision.py`):

### 5.1 Architectural Separation: The Four-Graph Boundary & Compositional Controller

1. **Four-Graph Boundary (`ts/src/structural/four-graphs.ts`):**
   - **Definition Graph (`DefinitionGraph`):** Content-addressed immutable registry (`sha256` canonical JSON parity across TypeScript and Python) for typed `ExecutableOperator` and `AbstractionBridge` contracts validated against Draft 2020-12 JSON Schemas (`contracts/specs/*.schema.json`), supporting zero-retrain test-time pack injection.
   - **Claim Graph (`ClaimGraph`):** Tracks `epistemic_kind` (`axiom | definition | formal_theorem | conditional_model | empirical | contextual | hypothesis | refuted`) and `admission` (`candidate | quarantined | admitted | deprecated | revoked`). Enforces fail-closed admission (`formal_theorem` requires `formal_statement`, `formal_theory`, and `checked` `proof` evidence; speculative claims such as `hypothesis.poincare.em-ontology` and `hypothesis.rh.chebyshev-lcm-equivalence` remain strictly `quarantined` and are never asserted as established physical or unconditional mathematical facts) plus dependency-directed revocation cascades.
   - **Belief / World Graph (`BeliefWorldGraph`):** Session-isolated working state enforcing a strict policy-visible vs simulator-oracle boundary (automatically stripping `oracle_*`, `_hidden*`, `__evaluator*`, `reward_*` fields), multi-turn **Working Task Frames**, and base64-safe structured `ExtractedDocumentRecord` facts.
   - **Execution Graph (`ExecutionGraph`):** Budgeted typed plan executor with fail-closed 8-dimension SI + Currency `Quantity` port verification (`[L, M, T, I, Θ, N, J, USD]`), calibrated cross-resolution bridge guard evaluation + automatic refinement to high-fidelity reference solvers (e.g. linearized small-angle pendulum $\to$ exact AGM elliptic integral + RK4 damped/driven ODE outside $|\theta_0| \le 16.05^\circ$ or nonzero damping), and independent postcondition/proof verification (`0` fail-open paths).
2. **`DickCognitiveControllerNet` (`8,240,716` learned params, `training/dick_cognitive_controller.py`):**
   - Replaces the fixed 10-way output layer of `DickCircuitEnergyNet` with a **Dual-Tower BPE + 4-Head State-to-Signature Cross-Attention** controller that scores arbitrary dynamically supplied `ControllerCandidateCard` signatures across 5 factored heads: calibrated compatibility energy $E_{\mathrm{compat}}$, expected information gain $\widehat{\mathrm{IG}}$, predicted $\log(1 + \text{wall\_ms})$, **epistemic uncertainty** $\hat{U}_{\mathrm{epistemic}}$ (trained to separate domain similarity from missing premises, unit conflicts, and quarantined/OOD traps), and verification requirement (`formal_proof | numerical_reference | sandbox_test | source_attribution | abstain`), plus compositional multi-step transition energy $E_{\mathrm{trans}}(s, o_1 \to o_2)$.

### 5.2 Decontaminated Methodology & Post-Hoc Energy Calibration (`E-CALIBRATION-01`)

- All training, calibration (`dev`), `public_test`, and `sealed_ood_test` splits in `training/run_structural_experiments_gb10.py` were partitioned strictly by `(semantic_family, template_ancestry, concept_id, provenance)` with 72 evaluation probes purged via 4-gram Jaccard (`< 0.30`) and `pack.heldout.science` (`chemistry.stoichiometry`, `acoustics.modal`) 100% excluded from `train`, `dev`, and `public_test` (`max_4gram_jaccard_train_vs_sealed_ood = 0.0000`).
- **Diagnostic Finding & Fix on Post-Hoc Calibration:** Initial L-BFGS affine scaling with a hard `.clamp(0.1, 10.0)` and no Wolfe line search stepped into the zero-gradient clamp boundary (`scale = 0.1`), degrading `dev` ECE (`0.1425 -> 0.2092`). Re-parameterizing with smooth positive `scale = softplus(log_scale) + 0.02` + `strong_wolfe` line search + dev-NLL improvement guard reduced `public_test` ECE across all 3 seeds (`1337`: `0.0847 -> 0.0674`; `2345`: `0.1129 -> 0.0528`; `3456`: `0.0941 -> 0.0619`, `sealed_ood` ECE `0.0529 -> 0.0332`, `sealed_ood` AUROC `0.9924` 3-seed mean, epistemic missing-premise/bad-unit trap uncertainty detection **`100.0%`** across all 3 seeds).

### 5.3 3-Seed Fixed-Core Structural Scaling Experiment (`E-FIXED-CORE-01`, Seeds `1337, 2345, 3456`)

Holding the `8,240,716`-parameter `DickCognitiveControllerNet` weights **100% frozen** after base training on `gb10-direct` (NVIDIA GB10), we evaluated the 64-task compositional, adversarial-guard, and zero-retrain unseen-pack benchmark ladder:

| Regime | Description | Learned Params | Library Bytes | Overall Success (3-Seed Mean) | Unseen Injected Pack (`chem` + `acoustics`) | Epistemic Guard / Trap Abstention | False Accepted Proofs |
|---|---|---:|---:|---:|---:|---:|---:|
| **`B0`** | Symbolic-only static rules (no learned controller) | `0` | `13,840 B` | `50.0%` | `0.0%` | `100.0%` | `0` |
| **`B1`** | Scratch neural LM alone (`dick_circuit_medium.pt`, no verifiers/solvers) | `21,431,552` | `0 B` | `0.0%` | `0.0%` | `0.0%` | `0` |
| **`B3`** | Dense + raw text retrieval only (no executable solvers) | `21,431,552` | `13,840 B` | `0.0%` | `0.0%` | `0.0%` | `0` |
| **`B4`** | Frozen controller + raw text equations (no executable operators) | `8,240,716` | `13,840 B` | `24.5%` | `0.0%` | `97.9%` | `0` |
| **`B5_base`** | Frozen controller + base admitted executable packs | `8,240,716` | `13,840 B` | `60.4%` | `0.0%` | `97.9%` | `0` |
| **`B5_injected`** | **Same frozen controller (`0` weight updates)** + `+4.57 KB` unseen `pack.heldout.science` registered at test time | `8,240,716` | `18,412 B` | **`84.9%`** (`+24.5 pp`) | **`78.3%`** | `97.9%` | `0` |
| **`B6`** | `B5_injected` + Wake–Compile–Sleep induced UI macro-operator (`breakEven = 2` calls, `3 -> 1` pass on compiled traces) | `8,240,716` | `19,472 B` | **`84.9%`** | **`78.3%`** | `97.9%` | `0` |
| **`B7`** | `B6` + `+16`-scalar bounded domain-prior offset (`0%` base forgetting; `+93.3%` unseen pack under uncalibrated run, `84.9%` under Wolfe-calibrated run) | `8,240,732` | `19,472 B` | **`84.9%–89.6%`** | **`78.3%–93.3%`** | `97.9%–100.0%` | `0` |

### 5.4 Decontaminated 5-Regime OOD Structural Vision & Anti-Shortcut Ablation (`E-VISION-OOD-01`)

We replaced same-distribution synthetic patch evaluation with `DickStructuralVisionNet` (`3,611,103` from-scratch params: Conv pyramid $\to$ $6 \times 6$ tokens + 2D sinusoidal positional encoding + 2-layer Spatial Self-Attention + pairwise relational head) evaluated on `gb10-1` across 5 strictly held-out regimes (`0` perceptual dHash collisions against training):

- **Diagnostic Discovery (Single-Template Shortcut Failure vs Local 2D Token Generalization):** When trained on a single UI card layout and a single sky-blue 3D background, global image-level heads collapsed under distribution shift (`5.0%` on 5 unfamiliar UI apps; `2.5%` on dusk right/back-rim 3D scenes) **even while** 2D-positional token & relational heads generalized (`96.62%` zero-shot grid F1 on 5 unseen object topologies, `96.67%` 3D body count, `85.37%` 3D depth occlusion ordering, `96.36%` spatial relational predicates).
- **Multi-Grammar Anti-Shortcut Fix (Retaining 100% Decontaminated Held-Out Test Regimes):** Varying orthographic widget grammars and sky palettes during training (without exposing any held-out app family, held-out right/rim 3D lighting, held-out object shape, or real photograph) lifted **Regime 2 (5 unfamiliar UI apps)** from `5.0% -> 74.17%`, **Regime 3 (held-out 3D lighting)** from `2.5% -> 100.0%` (`depth_occlusion_order_acc = 87.28%`), **Regime 1 (27 real photographs & paintings including *Wanderer above the Sea of Fog*)** to `77.78%` medium / `92.59%` illumination accuracy (`ECE = 0.1083`), **Regime 4 (5 unseen object shapes)** to `97.08%` zero-shot grid F1 (`color MAE = 0.0298`, `ECE = 0.0055`), and **Regime 5 (`2,413` swapped multi-object pairs)** to `96.44%` per-predicate relational accuracy (`68.13%` strict simultaneous all-5 swapped-pair consistency, `ECE = 0.0257`).

### 5.5 Full-System End-to-End Cost & Live Multi-Turn Verification (`E-FULL-SYSTEM-COST-01`)

- Measured via `benchmarks/structural_intelligence_bench.mjs` on Apple Silicon MPS (`Node gateway + Python PyTorch daemon + SQLite KG + independent verifiers`):
  - **Static Artifacts Total:** `793.8 MB` (including `dick_controller_v1.pt` `66.5 MB`, `dick_structural_vision_v1.pt` `14.5 MB`, unified `DICK-{small,medium,large}` checkpoints, and `dick_knowledge_v2.sqlite`).
  - **Combined Resident Peak RSS:** `725.6 MB` (`Node + Python MPS daemon`).
  - **End-to-End Structural Turn Latency:** **`p50 = 17.65 ms`** (`p95 = 247.18 ms` including cold MPS compilation and `3.08 MB` HTML pitch-deck parsing; mean solver `1.08 ms`, mean independent verifier `0.01 ms`; `energy_j = null` in unprivileged user space).
  - **Live Multi-Turn Chat `1797199609391` Replay:** Verified 4-turn live execution (`"hi"` $\to$ `"model my financials for a bci hardware startup. you can estimate them"` creating accounting-verified `bci-financial-model.csv` + Working Task Frame $\to$ uploading `3.08 MB` `exocortex-pitch-deck-final.html` with base64 `@font-face` stripping preserving 100% of `<body>` $\to$ `"thats the data you need. now go"` re-grounding `bci-financial-model.csv` in ExoCortex2's `$5,000` retail ASP, `$2,024` fully loaded COGS, `$250k` Pre-Seed, and 5-year P&L to `$0.00` discrepancy).
- **Honest Remaining Limitations:**
  1. From-scratch `11.7M–40.9M` native language weights (`B1`) still cannot perform exact multi-step numerical/formal reasoning or broad open-vocabulary essay synthesis without executable operators or retrieved grounding; ungrounded extrinsic historical/named-entity factoid queries now fail-closed (`abstained_unknown`) rather than guessing dates or entities.
  2. `DickStructuralVisionNet` (`3.61M` params trained from scratch on `10,000` scenes) grounds spatial relations, depth order, illumination, and medium reliably, but does not provide open-vocabulary fine-grained object/species naming without larger real-image-caption pretraining.
  3. Current Wake–Compile–Sleep anti-unification (`AbstractionCompiler`) compiles sequential acyclic operator pipelines; conditional/looping macro synthesis remains an open next milestone.

### 5.6 Proactive Live Dogfooding Hardening, 8-Pack / 24-Card Expansion & Self-Play Degeneracy Critic

Unscripted multi-turn conversational playtesting off benchmark rails exposed five concrete usability and epistemic cracks that we systematically eliminated:

1. **Zero Sham Workspace Artifacts (`ts/src/structural/code-and-plan-synthesizer.ts`, `ts/src/agent-loop.ts`):**
   - Removed placeholder workspace Python stubs; `WorkspaceAgentLoop` now synthesizes and runtime-postcondition-verifies genuine stdlib implementations (`lif_neuron.py` Euler ODE spiking neuron with refractory period & ISI/firing-rate verification, `xor_nn.py` 2-layer backpropagation MLP converging on XOR in `<90 ms`, RK4 nonlinear pendulum, PID step response, Dijkstra, prime sieve, Fibonacci) and fails closed instead of writing dummy stubs when unsupported.
   - Replaced tail-chopped checklist extraction with goal-driven multi-week engineering milestone synthesis (`checklist.md`) and multi-item checkbox toggling (`"check off item 1 and 2"`).
2. **Ontological Affordance Grounding & Multi-Turn Perturbation / Invariance Engine (`ts/src/structural/role-grounder.ts`, `ts/src/structural/cognitive-controller.ts`):**
   - Removed keyword pre-gates (such as literal `"pendulum"` regex requirements). Colloquial physical descriptions (*"say i hang a 2kg sensor pod from a 1.8m cable on a crane and the wind gusts it out to like 50 degrees, how slow is it swinging?"*) ground directly via physical suspension/angle affordances to `mechanics.bridge.pendulum.linearized` (`T = 2.825890 s`), preserve multi-turn `WorkingTaskFrame` perturbations (*"what if we shorten the cable to 90 cm?"* $\to$ `1.998206 s`, `-29.29%`, factor `0.7071×`), and prove symbolic parameter invariance (*"wait does the 2kg mass change the period or nah?"* $\to$ $\partial T / \partial m = 0$ + aerodynamic wind-drag boundary condition $\gamma = c_{\text{drag}}/m$).
3. **Expanded Admitted Structural Library (8 Packs, 24 Typed Operators & Bridges, `32.5 KB` Draft 2020-12 Schema-Validated Contracts) + 3-Seed Retrained `DickCognitiveControllerNet`:**
   - Admitted `pack.thermodynamics.and.materials` (`thermodynamics.phase.immersion_and_calorimetry`), `pack.cs.and.decisions` (`cs.complexity.circuit_depth_and_carry_analysis`, `decision.triage.multi_criteria_matrix`), and `pack.engineering.and.debugging` (`engineering.power.battery_runtime`, `engineering.signal.adc_bandwidth_storage`, `finance.unit_economics.cohort_margin`, `software.debug.code_bug_doctor`, `physics.paradox.premise_and_domain_guard`).
   - Retrained `DickCognitiveControllerNet` (`8,240,716` params) across 3 paired seeds (`1337, 2345, 3456`) on decontaminated family-disjoint 24-card splits (`0.0000` train-vs-sealed-OOD 4-gram Jaccard): **3-seed mean `public_test` calibrated ECE = `0.0389`** (`0.0280` on seed `2345`), **3-seed mean `sealed_ood` AUROC = `0.9993`** (`1.0000` on seed `3456`), **`100.0%` epistemic trap detection**, and `72`-task frozen-controller scaling `0.0% (B1/B3) -> 20.4% (B4) -> 59.3% (B5_base) -> 77.8% (B5_injected) -> 78.2% (B7)`.
4. **Right-Headed Linguistic KG Grounding, Online TMS Species Inheritance, & Multi-Hop `do(X=0|1)` Causal Propagation:**
   - Enforced right-headed English compound filtering and exact WordNet `senses` lemma lookup in `lookupConceptOrWiki` (preventing 1-word queries like `"precision"` from drifting to modifier compounds like `"precision cookie"`), plus exact N-sentence / N-bullet format-constrained concept comparisons.
   - Generalized `ProbabilisticLogicTMS.prove()` to traverse live user-asserted `IsA` and `CapableOf` beliefs (`"all glorpions can teleport"` $\to$ `"blargs are glorpions"` $\to$ `"can blargs teleport?"` = `Yes, p=0.90` $\to$ `"blargs cannot teleport"` $\to$ `"can blargs teleport?"` = `No, p=0.98 non-monotonic override`) and extended `StructuralCausalModel.tryAnswerCausalQuery()` to transitive multi-hop `do(X=0)` / `do(X=1)` DAG propagation.
5. **Self-Play LM-Degeneracy Critic & Fail-Closed Extrinsic Factoid Guard (`training/train_degeneracy_critic_gb10.py`, `scripts/dick-server.mjs`):**
   - Harvested on-policy small-LM failure modes on `gb10-direct` and fine-tuned `DickCircuitEnergyNet` (`92.52%` held-out ranking accuracy, `E_pos = -3.99` vs `E_degen = +8.64`).
   - Enforced strict epistemic separation between syntactic fluency and factual truth: ungrounded extrinsic historical/named-entity/date factoid queries abstain fail-closed in `<20 ms`, and `isCoherentNativeGeneration` rejects unprompted fabricated years, calendar months, currencies, single-word stuttering loops, and ungrounded topic drift.

### 5.7 Full `E00..E13` Structural Intelligence Experimental Matrix, 14-Pack / 33-Card Library, Exact Triangular DeltaNet, VisionNet v2, & Dual 10-Verb Offline SDK

Executing all remaining workstreams (`W1..W8`, `P0-01..P6-01`) across dual NVIDIA GB10 GPUs (`gb10-direct`, `gb10-1`) and Apple Silicon MPS (`Apple M5`) completed all 14 dossier experiments (`E00..E13`, `20/20` records validated against Draft 2020-12 `contracts/specs/experiment.schema.json`):

1. **Expanded Admitted Structural Library (14 Packs, 33 Typed Operators & Guarded Bridges, 8 Governed Claims, Draft 2020-12 Schema-Validated):**
   - Added `pack.chemistry.and.biology` (`chemistry.reaction.balance_and_conservation` exact rational RREF nullspace stoichiometry + IUPAC mass/charge conservation & Lavoisier transmutation refusal; `biology.kinetics.enzyme_and_compartment_dynamics` Michaelis–Menten + competitive/noncompetitive inhibition + SIR compartment RK4 with stateful `WorkingTaskFrame` follow-ups).
   - Added `pack.software.ast_and_patch` (`software.patch.synthesize_and_verify` differential Python bug-to-fix patcher verified inside isolated `python3 -I` against immutable hidden tests across binary-search off-by-one, missing recursion base case, all-negative `max_subarray`, and CWE-89 SQL injection).
   - Added `pack.scientific.discovery` (`science.experiment.discriminating_design` Lindley/Bayesian Expected Information Gain selector in Shannon/KL bits across Markov-equivalent causal graphs, Stokes vs. Newton drag, and competitive vs. noncompetitive enzyme inhibition).
   - Added `pack.formal.logic_and_sat` (`logic.sat.dpll_and_unsat_core` DPLL Boolean SAT solver + Minimal Unsatisfiable Core conflict extractor verified for model truth & MUS minimality), `pack.probability.and.bayesian` (`probability.bayes.diagnostic_and_updating` exact base-rate PPV/NPV/Bayes-factor & multi-turn sequential test updater), and `pack.robotics.and.control` (`robotics.kinematics.planar_ik_and_jacobian` 2-DOF analytical IK + Yoshikawa manipulability + reachability guard; `control.lti.pid_routh_hurwitz_stability` Routh–Hurwitz array + Durand–Kerner complex poles + critical gain $K_{\text{crit}}$).
   - Added `synthesizeTypedOperatorChain` (`ts/src/structural/cognitive-controller.ts`) for bounded forward port-signature DAG composition (`depth <= 4`) across conjunctive goal postconditions, plus verified stdlib workspace synthesizers (`astar.py`, `fft_spectrum.py`, `lru_cache.py`).

2. **Exact Unit-Lower-Triangular Intra-Chunk Gated DeltaNet (`E06`), Stateful Incremental Decode Cache (`E07`), & Document-Aligned Series v2 Native Weights:**
   - **Discovery & Mathematical Repair (`training/dick_arch_zoo.py`):** First-order Neumann intra-chunk erasure produced `1.2082` max-abs drift (`1.3760` under 3-period key collisions) against exact sequential Widrow–Hoff recurrence at $T=512$, causing train-vs-cached-decode divergence whenever `exact_intra_chunk=False`. Solving the $32 \times 32$ unit-lower-triangular intra-chunk linear system $(I + \operatorname{diag}(\beta_c) K_{<\text{strict}}) u = \Delta_{\text{raw}}$ via `torch.linalg.solve_triangular` (`exact_intra_chunk=True` by default) restored **`3.28e-07` (`2.98e-07` under key collisions) FP32 parity** with exact sequential recurrence (`0`-token diff between `generate()` and `generate_cached()`).
   - **`DickRecurrentDecodeCache` (`E07`):** Per-effective-layer stateful prefill + $T=1$ decode cache (including independent slots per recurrent UT-loop iteration and `snapshot/restore/fork`) achieved **`100.0%` greedy token parity across 12 runs**, **`3.60×` batch-1 decode speedup** on `dick_synth` at $L=384+48$ (`201.0 tok/s`), and verified **constant $O(1)$ fast-weight cache footprint** (`1,824,768 B` at both $L=64$ and $L=384$ for `deltanet` vs. `7,944,192 B` linear KV growth for `transformer`).
   - **Unified Series v2 Pure-Native Weights (`training/train_dick_circuit_series_v2_gb10.py`):** Eliminated cross-document fast-weight $S_t$ bleed across random window slices by aligning every training sequence to `<|bos|>` ($S_0 = 0$) with strict `<|assistant|>`-only loss masking (`ignore_index=-100` on prompts & padding) and exact triangular DeltaNet across `18,948` curated encyclopedic, OpenAlex scientific, and reasoning sequences on `gb10-direct` and `gb10-1`, driving held-out assistant validation perplexity monotonically down across the scale ladder (`DICK-small` `11.75M`p `4,096` PKM slots: `val_ppl = 18.27`; `DICK-medium` `21.43M`p `9,216` PKM slots: `val_ppl = 10.27`; `DICK-large` `40.89M`p `16,384` PKM slots: **`val_ppl = 4.96`**). Repeatedly reinforced foundational concepts crystallize cleanly in pure weights-only cached decoding (`generate_cached`), while single-pass long-tail encyclopedic entries still exhibit nearest-concept blending (e.g. `Thermodynamics` $\leftrightarrow$ `Kinematics`) — empirically confirming why `ClaimGraph`/KG retrieval + fail-closed `DickCircuitEnergyNet` verification remains essential alongside small neural cores. Also retrained `DickCognitiveControllerNet` (`8,240,716`p) across all **33 admitted cards** (`public_test` calibrated `ECE = 0.0191`, `sealed_ood` `AUROC = 0.9840`).

3. **2D Controller-Scale $\times$ Library-Stage Iso-Capability Law (`E02`, `E04`), Continual Memory Governance (`E08`), & Sublinear Sparse Routing (`E09`):**
   - **3-Scale $\times$ 3-Seed $\times$ 5-Stage Surface (`E02`, `E04` on `gb10-direct`):**
     - `micro_1.3M` (`1,312,588` params, `ECE = 0.0254`, `OOD AUROC = 0.9964`): `0.0% (0 KB) -> 39.6% (stage 1) -> 54.6% (stage 2) -> 74.6% (stage 3) -> 91.25% (stage 4 + unseen science)`.
     - `small_8.2M` (`8,240,716` params, `ECE = 0.0152`, `OOD AUROC = 0.9936`): `0.0% (0 KB) -> 38.3% -> 53.3% -> 76.7% -> 96.67%`.
     - `medium_19.7M` (`19,666,252` params, `ECE = 0.0224`, `OOD AUROC = 0.9905`): `0.0% (0 KB) -> 40.0% -> 55.0% -> 74.6% -> 90.42%`.
   - **Continual Learning & Revocation Governance (`E08`):** Across `160` retained facts, `30` new acquisitions, `10` contradictions, and `5` surgical deletions, `ClaimGraph`/TMS achieved **`100.0%` new acquisition, `100.0%` contradiction revision, `100.0%` old retention, and `100.0%` deletion compliance in `3.15 ms`**. Localized `ProductKeyMemory` slot updates retained **`99.31%`** of old facts (`83.33%` new acquisition) vs. **`65.52%`** old retention for LoRA-$r16$ and **`39.31%`** (`60.69%` catastrophic forgetting) for un-replayed dense fine-tuning; all parametric-only methods scored `0.0%` on surgical unlearning without `ClaimGraph` revocation.
   - **Sublinear Inverted-Signature Sparse Routing (`E09`, `ts/src/structural/sparse-routing-index.ts`):** Combining `PackedCsrGraphIndex` (`Uint32Array`/`Float32Array` CSR+CSC store) with `SparseOperatorRoutingIndex` (typed port/unit bitmasks + 64-bit SimHash LSH + TF-IDF top-16 candidate pruning) cut `|C| = 2,048` routing latency on GB10 from **`265.02 ms` $\to$ `5.63 ms` (`47.09×` speedup)** while improving top-1 accuracy (`84.38% -> 87.50%`, `93.75%` recall@16).

4. **Guarded Bounded-Retry Wake–Compile–Sleep (`E05`), 3-Track Pixel Computer Grounding (`E11`), Physical Contact Embodiment (`E12`), & Offline 10-Verb SDK (`E13`):**
   - **Guarded Control-Flow IR Induction (`E05`, `ts/src/structural/abstraction-compiler.ts`):** Extended Wake–Compile–Sleep from linear chains to `TypedControlFlowNode` (`seq | branch_if | bounded_retry`) with algebraic `simplifyControlFlowIr` (`12 -> 6` AST nodes, `172.8` MDL bits saved, `breakEven = 5` calls), lifting mixed clean + modal-interrupted UI workflow transfer from `50.0%` (linear macro) to **`100.0%`** while rejecting `100.0%` of sticky authorization traps within bounded retry limits.
   - **Nyquist `16×16` `DickStructuralVisionNetV2` & 3-Track UI Isolation (`E11` on `gb10-1`, `2,549,519` params):** Replacing soft-argmax regression over occluded frames with stride-4 `16×16` discrete cell cross-entropy + sub-cell offset regression + strict modal-occlusion masking lifted zero-shot click grounding across **5 unseen app themes** (`240` episodes, `0` oracle leaks) to **`100.0%` textbox, `100.0%` submit button, and `100.0%` modal-dismiss `[X]` accuracy**, with **Track 2b (Pixel-Only + Incremental `BeliefWorldGraph`) achieving `91.67%` end-to-end episode success vs. `58.33%` (`+33.34 pp`) for Track 2a (Stateless Pixel Policy)**; wired live into `/vision/ground_ui` and `/api/vision/ground_ui`.
   - **3-DOF Physical Contact Keystroke Transduction (`E12` on `gb10-1`):** Under spring-damper key contact (`>= 2.0 mm` travel, `[0.45 N, 12.0 N]` safe window), camera-grounded compliant Jacobian impedance control achieved **`100.0%` valid keystroke transduction, `0.0%` force violations (`0.68 N` peak), and `0.80 J` mechanical work**, whereas an unconstrained end-to-end visuomotor torque MLP incurred **`15.83%` excessive-force violations (`18.24 N` peak) and `22.60 J` (`28.3×`) work** at `64.17%` success.
   - **Canonical 10-Verb Dual TS/Python Offline SDK (`E13`, `ts/src/structural/sdk.ts`, `python/neurosymbolic_harness/structural_sdk.py`):** Verified `openPack..inspect` under hard-blocked `globalThis.fetch` and monkeypatched `socket.socket` (`0` network attempts, `100.0%` offline task & permission-gate verification, `1.22 ms` cold open + first action, `0.31 ms` warm propose+execute, exact belief/world `snapshot` & `restore`).

---

## 6. Next High-Leverage Frontier Steps

1. **Fused Triton / Metal / C-SIMD `ChunkedGatedDeltaNet` Triangular Kernel:** Compile the $32 \times 32$ unit-lower-triangular intra-chunk solver and Widrow–Hoff state recurrence into a single SRAM-resident CUDA/Metal kernel to eliminate Python dispatch overhead during batch-1 generation.
2. **Real-Application Accessibility & Pixel Trace Pretraining (`Trace2World` Integration):** Train `DickStructuralVisionNetV2` and guarded `AbstractionCompiler` jointly on multi-resolution real desktop/web interaction traces while maintaining strict app-family holdouts.
3. **3D Multi-Finger Contact & Rigid-Body Simulator Integration:** Extend `pack.robotics.and.control` and `E12`'s compliant impedance controller from planar 3-DOF contact to full 6-DOF spatial SE(3) grasp and manipulation verification inside CommandAGI `.world.json` physics runs.
