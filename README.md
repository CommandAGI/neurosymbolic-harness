# `neurosymbolic-harness`

**A unified, omni-modal neurosymbolic substrate for researchers and production systems.**  
Public MIT open-source work by [CommandAGI](https://github.com/CommandAGI), powering both **CommandAGI** and **ComputaCo**, and hosting the flagship **DICK** (`DICK-small`, `DICK-medium`, `DICK-large`) model family.

---

## Core Architectural Principle

> **Symbolic structure determines the topology over which neural computation occurs.**  
> **Graphs collapse the search space; low-rank neural associators + LSH ANN bridge subsymbolic relationships; symbolic motifs + counterfactual world dynamics $G_{t+1} = F_\theta(G_t, m)$ drive planning and compile directly into inspectable source code.**

---

## Architecture

```
  ANY INPUT MODALITY (single or fused multi-modal bundle)
  ├─ Solid wall of image tensors   (H×W×C pixels or Gh×Gw×D patch grid + quadtree)
  ├─ Saccade graph of embeddings   (foveated fixations + sparse k-NN gaze edges)
  ├─ String graph of tokens        (1D sequence + dilated skip-edges)
  ├─ Formally parsed sentence tree (constituency / dependency AST of token embeddings)
  ├─ Multi-turn conversation       (dialogue turn + speaker graph)
  ├─ Robot kinematics / sensors    (joint/link/actuator graph)
  ├─ Temporal video frames         (inter-frame motion delta graph)
  ├─ GUI / UX / DOM graph          (ComputaCo UxGraph, CommandAGI observe(), sparse k-NN)
  └─ World / Device / Skill graph  (tools, devices, entities, persistent recurrent state)
                   │
                   ▼  1. Omni-Modal Input Encoding  →  OmniGraph G = (V, E, τ_V, τ_E, X_V, X_E)
                         • Incremental `applyDelta()` updates & persistent recurrent world graph
                   │
                   ▼  2. Low-Rank Neural Subsymbolic Associator + Multi-Probe LSH ANN
                         • Cached per-(edgeType, src) low-rank message passing (W_r = U_r V_r^T)
                         • Multi-probe signed random-hyperplane LSH + lexical inverted index
                         • Incremental 1-hop refinement strictly along newly added `neural_assoc` edges
                         • Exact FLOP accounting + strict parameter provenance tracking
                   │
                   ▼  3. Compiled Subgraph Matching + O(sum|m|) Graph Coarsening
                         • Pre-parsed ExprAst guards, preconditions, effects, and Beta-variance uncertainty
                         • Runtime connectivity-aware indexed adjacency joins (O(degree) per bound edge)
                         • Honest Roy & Vetterli (2007) spectral effective rank + node compression ratio
                   │
                   ▼  4. Counterfactual World-Dynamics Planner F_theta(G_t, m) -> G_{t+1}
                         • Goal-conditioned multi-step beam search over motif preconditions & effects
                         • Strict credit assignment + autonomous causal subgraph induction from outcomes
                         • Graph-to-code compilation (`materializeToTypeScript` / `materializeToPython`)
                           emitting native `if (...)` guard functions + embedded numerical constants
```

---

## Flagship Model Family (`createVariant`)

All three variants share the exact same runtime, wire format, evaluation suite, and architectural introspection (`inspectArchitecture()`):

| Variant | Mode | Embedding / Rank | Neural Params (Init) | Planning & State |
| --- | --- | --- | --- | --- |
| **`DICK-small`** | Pure symbolic | `d=32, r=8` (`neuralWeight=0`) | `0` | Deterministic graph matching, explicit guards & preconditions, 1-step execution |
| **`DICK-medium`** | Neurosymbolic | `d=32, r=8` (`neuralWeight=1`) | `9,472` (untrained at init) | Low-rank GNN + LSH ANN + online reward updates + autonomous causal motif induction |
| **`DICK-large`** | Recurrent + Counterfactual | `d=48, r=12` (`neuralWeight=1`) | `20,736` (untrained at init) | Persistent recurrent world graph + $F_\theta(G_t, m)$ multi-step counterfactual beam search |

### Parameter Provenance (`inspectArchitecture`)

`inspectArchitecture()` never conflates randomly initialized weights with learned parameters. It reports independently:
- `handAuthoredConstants`: scalar motif priorities, thresholds, and structural constants
- `initializedUntrainedParameters`: neural matrix/prototype weights with zero gradient/EMA updates
- `empiricallyTrainedParameters`: neural weights & prototypes strictly updated via empirical experience
- `inducedSymbolicStructures`: pattern nodes/edges/effects autonomously induced from rollouts

---

## Measured Benchmarks (Reproducible)

### 1. Honest Compute, ANN Pruning & Spectral Effective Rank (`npm run bench`)

Measured locally on Node.js v22 (single-layer dense self-attention reference = $4|V|^2 d + 8|V|d^2$):

| Scenario | Fine → Coarse Nodes | Node Compression | Spectral Eff. Rank (Roy–Vetterli) | Total FLOPs | Dense Attn Ref FLOPs | ANN Pairs vs Exhaustive | Memory | Latency |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **16×16 Image Wall + Query** | `341 → 11` | `31x` | `4.50 → 2.83` | `3.06M` (`17.3%`) | `17.68M` | `48 / 340` (`85.9%` pruned) | `184.3 KB` | `24.5 ms` |
| **Sentence + 160-Node UX** | `168 → 3` | `56x` | `20.91 → 1.75` | `492.6K` (`9.9%`) | `4.99M` | `240 / 800` (`70.0%` pruned) | `78.8 KB` | `6.55 ms` |

### 2. Compositional Generalization & Architectural Ablation Suite (`npm run eval`)

Evaluates 8 held-out OOD tasks spanning 1-step GUI grounding, 80-fixation subsymbolic saccade localization (zero lexical overlap), unseen device transfer after 1-step autonomous induction, and 2-step compositional precondition→effect form workflows:

| Variant | Passed | Motifs | Trained Params | Untrained Params | FLOPs vs Dense | p50 Latency | Train Backstops | Explicit Failures |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **1. `DICK-small` (pure symbolic)** | `2/8` (`25%`) | `14 (0 ind)` | `0` | `0` | `0.0%` | `1.30 ms` | `0` | `saccade-subsymbolic-1/2`, `induced-sensor-ood-1/2`, `comp-2step-form-1/2` |
| **2. `DICK-medium` (untrained init)** | `4/8` (`50%`) | `14 (0 ind)` | `0` | `9,472` | `29.1%` | `1.17 ms` | `0` | `induced-sensor-ood-1/2`, `comp-2step-form-1/2` |
| **3. `DICK-medium` (+ autonomous induction)** | `6/8` (`75%`) | `15 (1 ind)` | `544` | `8,960` | `29.1%` | `0.97 ms` | `1` | `comp-2step-form-1/2` |
| **4. `DICK-large` (+ $F_\theta$ multi-step plan)** | `8/8` (`100%`) | `15 (1 ind)` | `1,200` | `19,968` | `34.2%` | `2.11 ms` | `1` | `none` |

---

## Unified Neurosymbolic Cognitive Architecture

Beyond low-rank GNN motif matching and $F_\theta$ counterfactual planning, `@commandagi/neurosymbolic-harness` integrates five bidirectionally coupled neurosymbolic cognitive engines (zero external LLM calls):

| Subsystem | Module | Computational Primitive |
| --- | --- | --- |
| **Probabilistic Defeasible Logic & Doyle TMS** | `ts/src/logic-tms.ts` | Robinson backward Horn-clause chaining + ProbLog Noisy-OR probability aggregation + Reiter/McCarthy non-monotonic exception overrides (`NotCapableOf(penguin, fly)` beats inherited `CapableOf(bird, fly)`) + dependency-directed belief revision (retracting derived `CapableOf(Tweety, fly)` when learning `Tweety is a penguin`) |
| **Pearl 3-Rung Structural Causal Model** | `ts/src/causal.ts` | Exact Bayesian inference across Rung 1 (Association `P(Y\|E)`), Rung 2 (Intervention `P(Y\|do(X=x))` via graph mutilation), and Rung 3 (Counterfactuals `P(Y_x\|E)` via Abduction → Action → Prediction) + live `"X causes Y"` learning |
| **ACT-R Spreading-Activation Memory & Multi-Sense WSD** | `ts/src/spreading-activation.ts` | Decaying activation radiating across `206,978` WordNet 3.1 senses & `1,056,883` typed KG triples (`dick_knowledge_v2.sqlite`) coupled with neural embedding resonance so ambiguous queries (`"what's a trunk"`) resolve to elephant proboscis vs tree stem vs car luggage compartment based on live discourse memory |
| **Fuzzy Symbol-Grounded Program IR + RLVR v3** | `ts/src/program-synth.ts`, `ts/src/rl-policy.ts` | Damerau-Levenshtein typo grounding (`"electorn"` → `"electron"`), honest out-of-scope target gating (never forcing unsupported frameworks into Next.js), multi-file Electron Desktop + 14-stack Web/ML/Systems synthesis, and Wake-Sleep `MetacognitiveTracker` telemetry |
| **Graph-Conditioned Neural-Symbolic LM (`DICK-NS-LM`)** | `scripts/dick-lm-infer.c`, `ts/src/bpe-tokenizer.ts` | Self-trained 25M-parameter GQA/RoPE/SwiGLU Int8 Transformer conditioned on verified `<\|ctx\|>` KG proofs & active spreading-activation senses, executed natively in C with an anti-hallucination grounding gate |

---

## Dual Runtime, One Wire Format

- **TypeScript / ESM** (`@commandagi/neurosymbolic-harness`): zero runtime dependencies; runs in Node.js, browsers, and **Cloudflare Workers** edge isolates.
- **Python 3.10+** (`neurosymbolic-harness`): zero required dependencies; optional `[numpy]` and `[torch]` GPU training bridge (`build_torch_associator`).
- **100% Cross-Runtime Compatible:** libraries and low-rank neural weights trained or induced in Python export to JSON and execute verbatim in TypeScript/edge isolates (verified by automated cross-runtime tests).

---

## Quick Start

### TypeScript / JavaScript

```bash
npm install github:CommandAGI/neurosymbolic-harness
```

```ts
import { createVariant, inspectArchitecture, materializeToTypeScript } from "@commandagi/neurosymbolic-harness";

const harness = createVariant("large");

// Multi-step compositional counterfactual planning (Type -> Submit)
const dec = await harness.decide(
  {
    sentence: 'Type "ops@computaco.ai" into the Contact Email field',
    ux: {
      nodes: [
        { id: "f_email", role: "textbox", label: "Contact Email", value: "", bounds: { x: 100, y: 100, width: 220, height: 32 } },
        { id: "b_sub", role: "button", label: "Submit Request", bounds: { x: 180, y: 155, width: 140, height: 32 } },
      ],
    },
  },
  {
    goalPredicate: (g) => g.getNode("ux:b_sub")?.attrs.submitted === true,
    horizon: 4,
  },
);

// Inspect strict parameter provenance & compile the process graph into native TypeScript code
console.log(inspectArchitecture(harness));
const { code } = materializeToTypeScript(harness);
```

### Python (+ Optional PyTorch GPU Training)

```bash
pip install "git+https://github.com/CommandAGI/neurosymbolic-harness.git"
# Optional GPU training bridge:
pip install "neurosymbolic-harness[torch]"
```

```python
from neurosymbolic_harness import create_variant, inspect_architecture, materialize_to_python

harness = create_variant("medium")
decision = harness.decide({
    "sentence": "Run deploy_service",
    "world": {"tools": [{"id": "t1", "name": "deploy_service", "description": "Deploy worker"}]},
})
print(decision["output"])
print(inspect_architecture(harness))
```

---

## Running Tests & Benchmarks

```bash
npm run test:ts   # TypeScript build + unit test suite
npm run test:py   # Python pytest suite + Python -> TypeScript cross-runtime interop test
npm run bench     # Honest compute, ANN pruning & Roy-Vetterli spectral effective rank benchmark
npm run eval      # Compositional generalization & architectural ablation suite
```

---

## License

MIT — © 2026 CommandAGI.
