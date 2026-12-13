# 08 — Efficient runtime, storage and deployment

## 8.1 Implementation strategy

Build one semantic contract with multiple execution backends. Python is the research/training environment; preserve the existing TypeScript/ESM interface for lightweight graph, rules and product adapters. Native Rust/C/C++ or WASM kernels are candidates for hot paths after profiling. Use optimized external libraries for numerical algorithms and kernels where permitted, rather than reimplementing everything. No backend is entitled to a win; test fidelity, portability, licensing and performance. A target deployment does not justify replacing native research with a pretrained transformer wrapper.

## 8.2 Graph and object storage

- Immutable content-addressed blob store for definitions, certificates, documents, meshes, checkpoints, arrays; local transactional metadata/index store (evaluate SQLite first, not an obligatory distributed database). Stable IDs map to compact local handles.
- Packed typed adjacency arrays (CSR/CSC or relation-specific storage); forward and reverse indexes, time/context filters, sparse hyperedge tables, vector indexes and exact lookup. Hot subgraphs materialize on demand. Separate large metadata from fast path. Avoid object-per-edge overhead and scanning all facts for a local query.
- Incremental delta stream with monotonic sequence, entity/field revision, dependency invalidation and deterministic replay. Concurrency uses versioned snapshots; concurrent edits resolve explicitly or conflict.
- Memory hierarchy: L0 active registers/graph/tensors; L1 session working state/cache; L2 episodic and procedural library; L3 source documents and assets; optional remote sources only when explicitly allowed. Track residency, read bytes, write amplification, cache misses and latency.

The semantic graph is not necessarily the optimal compute graph. Compile repeated typed plans to a compact execution schedule, fuse operators, batch independent invocations and hoist invariant lookups. Profile actual access locality and communication. Candidate ANN systems (LSH, HNSW or exact scan) should be benchmarked at equal recall and update cost; sparse retrieval is not necessarily cheap for small or poorly indexed sets.

## 8.3 Native neural kernels and incremental inference

The inspected repo's architecture zoo uses PyTorch and causal GQA plus a chunk-32 gated delta-rule fast-weight implementation. DICK-Synth v2 also uses repeated tied-depth layers and a product-key readout. It is useful as a reference, but verify exact recurrence semantics and full-sequence vs incremental equivalence. First-order within-chunk approximations need quantified error relative to exact recurrence, especially for repeated keys/collisions and long lengths. A forward implementation that reinitializes recurrent state each call is not a persistent stateful decoder. Audit `generate` for prefix recomputation and rolling truncation; build a true per-layer state/KV cache with reset, branch/fork and deterministic test parity. Recurrent depth needs separate cache semantics per effective layer/iteration.

- Reference path: FP32 small sequence reference; exact sequential delta updates; stable precision; compare chunk approximations, gradients and causality.
- Training path: BF16 where supported; use official Gated DeltaNet/FLA kernels as candidates [S06], fused attention and tensor cores; compare rather than assume. Profile GPU syncs, `.item()` telemetry, dispatch overhead, dtype casts and dynamic gathers. Move diagnostics off the hot path or sample.
- Decode path: incremental KV for GQA, compact fast weights where appropriate, efficient PKM top-k, preallocated buffers, bounded recurrent loops, prompt cache, streaming. Test batch size 1 first; training tokens/sec is not decode tokens/sec.
- Portability: CPU/SIMD reference and quantized kernels; CUDA/GB10 accelerated path; Metal/MPS or native Apple backend after correctness; WASM lightweight symbolic/graph components. Validate FP32 vs BF16/int8 quality degradation and device-specific kernels.

Do not claim all DICK configurations have constant-memory decoding: only specific recurrent state does not grow with length. Attention layers, active context, logs and caches may grow. Measure peak RSS/VRAM and actual resident state with length and batch. Include latency distribution and energy per correct task rather than only theoretical FLOPs.

## 8.4 Graph neural execution

Represent types/relations as compact IDs; use shared embeddings, relation-specific low-rank transforms, sparse segment aggregation, bounded neighborhoods and learned gating. Recompute only nodes affected by deltas when semantics permits; compare exact full recompute. Cache stable subgraph features by revision. For high-degree nodes, bound sampling and record recall; don't silently drop required facts. Dynamic operator allocation should expose which branch was executed and its cost. Evaluate sparse CPU vs GPU, kernel launch overhead and memory bandwidth crossover; dense may be faster for small graphs. Use hardware partitioning and locality-aware scheduling only if it improves real workloads.

## 8.5 Product interfaces and offline guarantees

Propose a core API for typed tasks and separate adapters for text UI, agents and robot policies:

```
open_pack(manifest, policy) -> pack_handle
open_session(pack_handle, permissions, seed) -> session_handle
observe(session_handle, typed_observation) -> graph_delta
propose(session_handle, goal, budget) -> plan / unknown
execute(session_handle, plan, budget) -> outcome + trace
verify(outcome, expected_contract) -> report
learn(session_handle, experience, policy) -> candidate_refs
snapshot(session_handle) / restore(snapshot)
inspect(session_handle, ref) -> provenance / evidence / measured cost
```

Run local HTTP/IPC service and direct library APIs; streaming text/action outputs must carry session IDs, cancellation and trace IDs. Distinguish pure native neural output from symbolic and tool-enabled output; display mode clearly. Ensure fully offline mode does not silently call cloud LLMs, analytics or remote retrieval. Use blocked-network integration tests and package dependencies locally. External model teachers or remote resources may be optional research comparators; log dependency and cost, never attribute their work to native DICK. Check licenses before distributing checkpoints or knowledge packs.

## 8.6 Resource targets and instrumentation

| Regime | Proposed engineering focus | Measure |
|---|---|---|
| micro | 0–1M learned parameters, small explicit pack | cold start, memory, p95 deterministic workflows |
| small | 1–30M control + selective packs | task latency, CPU/edge viability, learning transfer |
| medium | 30–300M mixed neural/graph | GB10 and laptop performance, quality-adjusted latency |
| large | 300M–3B+ with optional perception | broad transfer, memory and energy, distributed scaling |

These ranges are hypotheses, not existing variant semantics; preserve legacy variant labels or add new names to avoid confusion. Profile p50/p95/p99 wall time, cold/warm cache, first token/action, decode rate, peak memory, bytes moved, device power when measurable, energy per success, number of graph edges/materializations, verifier/search and fallback time. Mark unmeasured values unknown; do not synthesize performance. Use paired workload order and thermal/power controls. Store hardware details and kernel versions per run.

## 8.7 Deployment gates

1. Reproducible build and offline run on clean environment.
2. Shared schema/trace parity across Python and TS; golden cases and fuzzing.
3. Exact numeric/proof reference parity; approximation bounds for optimized paths.
4. Secure sandbox, memory isolation, cancellation and restart tests.
5. End-to-end benchmark with no unlogged cloud dependencies.
6. Packaging: pinned versions, artifact manifest, checksum, documented resource requirements, example usage, rollback. Do not expose experimental endpoints to production without safeguards.
