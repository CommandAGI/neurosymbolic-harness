# `neurosymbolic-harness`

**A unified, omni-modal neurosymbolic harness for researchers and production systems.**  
Public MIT open-source work by [CommandAGI](https://github.com/CommandAGI), powering both **CommandAGI** and **ComputaCo**.

---

## Why This Exists

Pure neural agents run $O(N^2)$ attention over raw pixels and tokens on every step — expensive, high-variance, and hard to verify. Pure symbolic scripts are fast and verifiable, but brittle whenever layouts, phrasings, or modalities change.

`neurosymbolic-harness` unifies both halves around one core principle:

> **Graphs collapse the effective rank of the search space.**  
> **Neural networks model subsymbolic relationships and cross-modal associations.**  
> **Symbolic structure + a pre-provided & learnable subgraph motif library models coarse-grained planning and action.**

---

## Architecture

```
  ANY INPUT MODALITY (single or fused multi-modal bundle)
  ├─ Solid wall of image tensors   (H×W×C pixels or Gh×Gw×D patch grid + quadtree)
  ├─ Saccade graph of embeddings   (foveated fixations + spatial/temporal gaze edges)
  ├─ String graph of tokens        (1D sequence + dilated skip-edges)
  ├─ Formally parsed sentence tree (constituency / dependency AST of token embeddings)
  ├─ GUI / UX / DOM graph          (ComputaCo UxGraph, CommandAGI observe())
  └─ World / Device / Skill graph  (tools, robotics joints, custom typed graphs)
                   │
                   ▼  1. Omni-Modal Input Encoding  →  OmniGraph G = (V, E, τ_V, τ_E, X_V, X_E)
                   │
                   ▼  2. Low-Rank Neural Subsymbolic Associator  (O(|E|·d·r), rank r ≪ d)
                      • Edge-type-conditioned factorized message passing (W_r = U_r V_r^T)
                      • Cross-modal bilinear association discovery (`neural_assoc` edges)
                      • Online reward-weighted low-rank weight updates
                   │
                   ▼  3. Neurosymbolic Subgraph Matching + Graph Coarsening
                      • Pre-provided + learnable SubgraphLibrary of Motifs
                      • Collapses fine graph into compact Motif Supergraph G_coarse
                   │
                   ▼  4. Coarse-Grained Symbolic Planning + Omni-Modal Output Heads
  ANY OUTPUT MODALITY:
  ├─ action   (GUI/computer click, type, key, scroll, drag)
  ├─ tool     (CommandAGI tool / device / skill call with bound typed args)
  ├─ saccade  (active-vision next fixation target {x, y, scale})
  ├─ tensor   (continuous motor/control/embedding vector via neural readout head)
  ├─ tokens   (structured token sequence / symbolic reply)
  ├─ graph    (graph-to-graph structural rewrite / world delta)
  └─ backstop (optional neural/VLM escalation + automatic online motif induction!)
```

### Dual Runtime, One Wire Format

- **TypeScript / ESM** (`@commandagi/neurosymbolic-harness`): zero runtime dependencies; runs in Node.js, browsers, and **Cloudflare Workers** edge isolates.
- **Python 3.10+** (`neurosymbolic-harness`): zero required dependencies; optional `[numpy]` and `[torch]` GPU training bridge (`build_torch_associator`).
- **100% Cross-Runtime Compatible:** a motif library and low-rank neural weights trained or induced in Python export to JSON and execute verbatim in TypeScript/edge isolates (verified by automated cross-runtime tests).

---

## Quick Start

### TypeScript / JavaScript

```bash
npm install github:CommandAGI/neurosymbolic-harness
```

```ts
import { NeurosymbolicHarness } from "@commandagi/neurosymbolic-harness";

const harness = new NeurosymbolicHarness({ neural: { dim: 32, rank: 8 } });

// 1. Formally parsed sentence + GUI UX graph -> click / type action
const gui = await harness.decide({
  sentence: 'Type "hello world" into the Search field',
  ux: {
    nodes: [
      { id: "search", role: "textbox", label: "Search field", bounds: { x: 200, y: 80, width: 300, height: 36 } },
    ],
  },
});

// 2. Solid wall of image tensors -> active-vision saccade or query localization
const vis = await harness.decide({
  image: { height: 16, width: 16, channels: 3, data: rgbFloat32Array, pyramidLevels: 2 },
  queryEmbedding: targetPatchEmbedding,
});

// 3. Foveated saccade graph of image embeddings (zero UX tree required)
const sac = await harness.decide({
  saccades: [
    { id: "f0", x: 100, y: 120, scale: 1, t: 0, embedding: emb0, label: "header" },
    { id: "f1", x: 420, y: 310, scale: 2, t: 1, embedding: emb1, label: "checkout" },
  ],
  queryEmbedding: emb1,
});

// 4. Online learning & subgraph motif induction
harness.learn(gui.trace, { success: true, reward: 1.0 });
```

### Python (+ Optional PyTorch GPU Training)

```bash
pip install "git+https://github.com/CommandAGI/neurosymbolic-harness.git"
# Optional GPU training bridge:
pip install "neurosymbolic-harness[torch]"
```

```python
from neurosymbolic_harness import NeurosymbolicHarness, build_torch_associator

harness = NeurosymbolicHarness(dim=32, rank=8)

decision = harness.decide({
    "sentence": "Run deploy_service",
    "world": {"tools": [{"id": "t1", "name": "deploy_service", "description": "Deploy worker"}]},
})
print(decision["output"])  # {"kind": "tool", "payload": {"tool": "deploy_service", ...}}

# Optional: train the low-rank associator & readout head in PyTorch, then export back to JSON
# torch_mod = build_torch_associator(harness.associator)
# ... optimize with AdamW ...
# torch_mod.export_into(harness.associator)
```

---

## Running Tests & Benchmarks

```bash
npm run test:ts   # TypeScript build + unit test suite
npm run test:py   # Python pytest suite + Python -> TypeScript cross-runtime interop test
npm run bench     # Effective-rank compression & latency benchmark
```

---

## License

MIT — © 2026 CommandAGI.
