# 01 — Mandate, scope and definition of success

## North star

Build a generational computational architecture that improves quality-adjusted intelligence per unit of compute, memory, energy, training exposure and human engineering. DICK should be usable as infrastructure: a local assistant, an offline computer-use policy, a scientific reasoner, a code-producing system, a robot cognitive core, or a specialized component on constrained hardware. Not every variant must perform every task; the same principles and interoperable representation should support specialization.

Our central question is whether useful intelligence can continue increasing at a **fixed learned parameter budget** by accumulating reusable knowledge, abstractions, bridges, and skills. This is distinct from whether a small transformer can imitate a larger transformer. Test it by separating learned computation, nonparametric storage, executable libraries, inference search, and externally supplied knowledge.

## Research claims to test

| ID | Hypothesis | Falsifier / evidence required |
|---|---|---|
| H1 | Factorized executable representations reduce repeated inference cost. | No savings at equal success once grounding, search, retrieval and verification are counted. |
| H2 | Importing established domain knowledge improves sample efficiency. | Matched data/compute controls show no improvement, or improvement disappears outside directly imported examples. |
| H3 | Learned cross-resolution bridges preserve intervention-relevant outcomes at lower cost. | Held-out intervention errors exceed declared validity limits, or switching/refinement costs erase savings. |
| H4 | Reusable procedures compound competence without proportionate parameter growth. | Frozen-core capability saturates, library size grows linearly with cases, or transfer fails on compositions. |
| H5 | Sparse graph execution plus adaptive neural computation yields Pareto improvements. | Optimized dense or retrieval/tool-augmented baseline dominates all resource and quality regimes. |
| H6 | Localized memory consolidation permits acquisition with low interference. | New knowledge is not learned reliably, old skills degrade at matched acquisition, or contamination spreads. |
| H7 | Latent representation geometry can guide symbolic routing without making semantics opaque. | No improvement over explicit indexing, or inability to explain/certify relevant decisions. |

## What success means

The long-term ambition is frontier-class general capability on commodity hardware where feasible, not a guarantee. Prioritize a collection of independently reproducible successes:

1. **Representation:** portable, versioned, typed knowledge graph, program algebra, claim provenance, physical units, discrete/continuous values, executable semantics, proof/measurement interfaces.
2. **Knowledge:** independently checked import of formal and empirical knowledge with scoped validity, explicit unresolved links, incremental updates, licenses and reproducible source manifests. No requirement to reduce all domains to an invented physical axiom system.
3. **Discovery:** held-out compositional transfer from learned procedures; improvement with fixed core and bounded memory/search; explicit promotion and rollback of abstractions.
4. **Grounding:** perception-to-state and language-to-operator mappings tested under novel objects, interfaces and wording; correct rejection when ambiguous.
5. **Inference:** adaptively choose a sound solver, surrogate, retrieval, or learned operation. Return a typed result or an uncertainty/unsupported response; never fabricate certificates.
6. **Deployment:** native CPU/GPU execution, offline functionality, serializable checkpoints/state/knowledge packs, deterministic replay where supported, and embeddable APIs.
7. **Reliability:** verifiable mathematical reasoning, calibrated empirical predictions, isolated execution, least privilege, secure mutable memory, no hidden oracle access.
8. **Evidence:** published experimental configurations, train/eval partitions, code revisions, seeds, actual wall time, memory and energy, confidence intervals, negative results.

### Proposed engineering targets (aspirational, not proven)

| Stage | Target | Gate |
|---|---|---|
| A / first vertical slice | 1–30M learned controller; three domains; all outputs traceable | ≥95% correctness on exact small deterministic tests; 0 false accepted proofs on adversarial suite; benchmark reproducibility |
| B / transfer | 10–100M learned budget with external libraries | fixed-core held-out transfer above no-library and retrieval-only matched controls, positive confidence interval |
| C / efficiency | native incremental execution on local CPU and GB10-class GPU | ≥2× quality-matched end-to-end cost improvement in at least two domains; no regression outside stated guard; stretch goal 10× |
| D / scale | 30–500M+ grounding/controller regimes with larger packs | Pareto win across several task families, independently rerun; offline usable latency and reliability |
| E / broad generalization | multimodal and agentic real workloads | independent benchmark suite and real-system transfer, not just synthetic tests |

These thresholds are proposed promotion criteria and may be revised before evaluation with rationale. A failed hypothesis remains a useful result. Do not tune criteria after seeing sealed-test outcomes.

## Principles

- **Exact where possible, empirical where necessary.** A proof is conditional on a formal theory; physical evidence is conditional on measurements and models. Social/institutional facts are contextual and mutable.
- **Compile rather than relearn.** Use formal libraries, numerical methods and existing software. Keep calls and their costs visible; a solver's capability is not a learned model's unaided capability.
- **Pay for relevant structure.** Compute active subgraphs, incremental deltas and reusable skills. Dense computation is allowed when it wins.
- **Bound uncertainty and resource usage.** A missing premise, exhausted budget or unverified approximation is not a positive conclusion.
- **Discover and curate.** Import known knowledge and discover new knowledge; never confuse the proposal stage with admission to a trusted library.
- **Use multiple models, not metaphysical monism.** Competing or partially overlapping models can coexist in distinct contexts. A mathematical construction is not an empirical proof of a physical ontology.
- **Separate task-level metrics from substrate metrics.** Track raw learned-only, symbolic-only, tools-enabled, retrieval-enabled and hybrid modes independently.

## Out of scope for the first phases

Do not attempt a universal theory of everything, an exhaustive recreation of all scientific databases, a proof of the Riemann hypothesis, or a complete formalization of human consciousness. Do not build a dozen UIs before obtaining controlled core results. Do not make architecture search contingent on all knowledge ingestion being finished. Do not execute arbitrary code or operate real accounts/robots merely because a model proposed an action. Use safe sandboxes and explicit permissions.

## Autonomy contract

The implementing agent owns technical choices within the authorized repo and resource envelope. It may choose among viable architectures, run experiments and abandon losing hypotheses without requesting routine permission. It must not destroy unrelated work, exfiltrate data, incur unapproved costs, weaken security controls, or act outside authorized resources. Preserve checkpoints and branches; disclose blockers and unfinished work. When reaching an execution limit, leave a reproducible handoff rather than asserting completion.
