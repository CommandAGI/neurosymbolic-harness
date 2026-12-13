# 02 — First principles: representation and computation economics

## 2.1 Separate the quantities

A representation has at least six relevant costs: (a) specifying a reusable language/algebra; (b) specifying a particular instance in that language; (c) storing factual and procedural knowledge; (d) mapping observations to representations; (e) executing transitions, search and verification; (f) updating and communicating state. None is measured by neural parameter count alone.

For a fixed interpreter and shared background B, an idealized description length K(x | B) is the length of the shortest program producing x given B. Kolmogorov complexity is uncomputable in general; approximate it using concrete codecs, grammar induction and actual serialized bytes. A short program can have extremely large execution time (or never halt). Conversely, a cached answer may use more storage but far less execution. There is no general computable optimal compression or universal efficient solver. The system is designed to navigate this tradeoff.

For stochastic environments, distinguish laws from boundary and initial conditions and from new observations. A small equation does not encode the realized state of a universe. For N independent uniform bits, any lossless code has expected length at least N bits; a compressed ontology cannot reconstruct contingent facts from no data. For deterministic evolution, description length of a finite prefix may be bounded by law + initial state + time index, conditional on computability, while runtime grows with simulated duration. For stochastic evolution add a noise realization or specify a distribution instead of an exact history.

## 2.2 Accounting objective

Let A be the foundational and acquired operator library, K nonparametric knowledge, θ neural parameters, B runtime/compiler, and T a target distribution of tasks. Track:

```
static_bytes = bytes(B) + bytes(A) + bytes(K) + bytes(theta) + indexes + auxiliary assets
peak_live_bytes = static resident subset + active graph + activation/state + caches + solver workspace
C(q) = encoding + retrieval + routing + neural passes + execution + search + verification + refinement + IO
R(q) = correctness / utility, calibrated uncertainty, task failure / safety risk
```

Optimize a vector (success ↑, latency ↓, energy ↓, peak memory ↓, training compute ↓, external knowledge bytes ↓), not a single arbitrary scalar. For an experiment, define explicit constraints and compare Pareto frontiers. An optional scalar objective is `L(A)+L(K|A)+L(θ)+λ E[C(q)]` subject to error ≤ ε, reliability constraints and fixed data exposure. Lengths measured in bits, costs normalized to compatible units or accompanied by explicit coefficients. Report total stored bytes and *resident* bytes separately; report amortized library construction/training cost over actual task counts rather than declaring retrieval free.

The indirect/task-conditioned rate-distortion problem is to minimize information transmitted from observations X to representation Z subject to expected task loss `E[d(Y, Yhat(Z))] ≤ D`. If interventions are relevant, include them in the task distribution and test counterfactual consistency. A sufficient statistic for one task may destroy information another task needs. Use lazy refinement and retained source references rather than universal irreversible compression.

## 2.3 Explicit lower bounds and opportunity estimates

For a vocabulary of V equally likely symbols, a fixed-width symbol ID costs ceil(log2 V) bits. 10,000 symbols need 14 bits; 100 binary state variables need 100 bits to represent one full assignment despite 2^100 possible states. A sequence of ten operator IDs from 1,000 choices requires ~100 bits before arguments. For a labeled simple directed graph with N vertices, choosing E edges from N(N-1) possibilities requires log2 binomial(N(N-1), E) bits under uniform choices, plus relation labels, node attributes and any ordering. Repeated structure can reduce this entropy; arbitrary graphs cannot be assumed sparse or low rank.

### Example packed payload budgets (not learned parameter estimates)

| Representation | Explicit accounting | Payload |
|---|---|---:|
| 100 binary propositions | 100 / 8 rounded up | 13 B |
| 1,000 operators at 1 KiB/operator | 1000 × 1024 | 1.024 MB |
| 1 million concept records | 32 B metadata + 128 B int8 embedding each | 160 MB |
| 20 million typed edges | 16 B/edge (packed local IDs/type/flags) | 320 MB |
| 100,000 procedures | 1024 B/program | 102.4 MB |
| Combined illustrative library | sum of previous three library rows | 582.4 MB |
| 10,000 active nodes + 50,000 edges | 32 B + 64 B/node state, 16 B/edge | 1.76 MB |
| 30M int8 learned weights | one byte/parameter, no scales | 30 MB |
| 300M bf16 weights | two bytes/parameter | 600 MB |

These omit proof objects, long strings, documents, vector indexes, checksums, quantization metadata, alignment, DB overhead, activations, and runtime dependencies. A 16 B edge is a *local packed* representation, not a sufficient encoding of a provenance-rich claim. Real claims likely require much more. Deduplicate metadata/evidence at the object-store layer, then actually measure compression and query costs.

### Domain-specific representative state

| Domain | Compact form | Sample payload (illustrative) | What is not included |
|---|---|---:|---|
| arithmetic | 20-node typed AST, 16 B/node | 320 B | arbitrary-precision operands and solver workspace |
| proof | 5k proof DAG nodes × 24 B | 120 kB | library theorem bodies, certificates, dependencies |
| chemistry | 100 atoms × 24 B + 120 bonds × 12 B | 3.84 kB | orbitals, solvent, vibrational modes |
| rigid mechanics | 100 bodies × 13 fp32 values | 5.2 kB | collision shapes, constraints and contact state |
| interface | 300 nodes × 80 B + 600 edges × 16 B | 33.6 kB | labels, screenshots, application DB |
| software | 10k symbol records × 48 B + 50k edges × 16 B | 1.28 MB | source code, build/test artifacts |
| robotics | 100 objects × 64 B + 64 joints × 4 fp32 | 7.424 kB | raw images, meshes, observations, belief particles |
| biology | 5k species × 8 B + 20k relations × 16 B | 360 kB | rate laws, datasets, stochastic trajectories |
| musical event | note, velocity, start/duration, articulation | 4–16 B | expressive audio waveform and physical model |
| institutional workflow | 200 steps × 64 B + 1k rules × 128 B | 140.8 kB | legal source text, individual facts, exceptions |

These are examples of *explicit instance representations*, not universal intrinsic dimensions. The payload must be judged by the tasks it supports. A 13-value rigid body pose/velocity representation includes a redundant quaternion; it is intentionally not a minimal coordinate chart.

## 2.4 Compute estimate and limits

A dense neural layer with P active weight parameters used once per token costs roughly 2P FLOPs for weight multiplications/additions; actual attention, activation, output, memory and overhead can add substantially. For 100M active weights, that is about 200M FLOPs/token, not an end-to-end task estimate. A low-rank relation transform W=UV^T, width d and rank r, costs approximately 4dr FLOPs/message (two matrix-vector products). With d=64, r=8, 100 active messages, the arithmetic cost is ~204,800 FLOPs. This is ~977× smaller than 200M, but performs a different operation. It excludes embeddings, aggregation, index probes, routing, data movement and verification. A fair comparison holds outcome quality fixed, includes all costs and compares complete tasks.

For dense transformer decoding, KV memory grows approximately `2 * layers * T * Hkv * Dh * bytes_per_element` per sequence. A recurrent fast-weight matrix may scale as `layers * H * Dh^2 * bytes_per_element`, independent of T for that state only. A hybrid still has KV growth in its attention layers; full-prefix recomputation is not incremental O(1) state. Measure actual allocated bytes and bandwidth at varying lengths, batch sizes and loops.

The supplied *Arithmetic tensor geometry* paper proves lower bounds for weighted shared-index wire capacity under particular tensor restrictions and approximation conditions (abstract, Thm 1.1, Cor. 1.2). It suggests taking communication topology seriously. It does **not** prove a FLOP lower bound for general AI, nor that arbitrary knowledge graphs are low rank. Use the paper's precise theorem conditions before transferring a mathematical claim. Candidate engineering proxy: bytes crossing partitions × measured transfer cost, plus computation and error; validate rather than call it the paper's theorem.

## 2.5 What the neural controller might need to learn

| Function | Exploratory range (parameters, not a lower bound) |
|---|---:|
| symbol grounding / entity binding | 1–20M |
| language parsing & realization | 5–50M |
| local graph processing | 1–20M |
| operator/program proposal | 1–30M |
| routing, planning and metacognition | 1–20M |
| vision/audio/control (each separately benchmarked) | 5–100M+ |

The ranges overlap and are not additive requirements. Architecture, data, generality, precision, and latency targets determine feasible capacities. Run a frozen-core series at 1M, 10M, 30M, 100M where feasible; keep encoder and external memory counts explicit. A 30M core connected to a large vision encoder is not a 30M total model. Record total and active weights, lookup table bytes, imported theories, and external compute separately. The hypothesis is that some capacities can grow primarily via library improvements, not that all general intelligence is achievable at these sizes.

## 2.6 Concrete experiment

Train a controller on tasks composed from a small algebra. Freeze it. Grow the library through independently verified imports and induced procedures while holding training exposure, search budgets and test split fixed. Compare fixed-core + empty library, fixed-core + raw facts, fixed-core + executable procedures, fixed-core + induced procedures, and parameter-scaled dense baselines. Plot quality against bytes, time, joules and training tokens. Estimate the crossover where library expansion pays for its own acquisition cost. See 09.
