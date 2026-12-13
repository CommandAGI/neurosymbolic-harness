# 13 — Review agenda: unresolved decisions and falsification tests

Use this document during design review. These questions are deliberately uncomfortable: the research program should survive adversarial scrutiny or change direction.

| Issue | Decision / discriminating experiment |
|---|---|
| Representation choice | Which parts need typed IR, graph, tensor, symbolic expression, probabilistic state, or raw data? Compare data structures, not ideology. |
| Ontological reduction | Where are exact derivations known, where are effective models adequate, where do we lack grounding? Keep unresolved links explicit. |
| Minimal algebra | Can a small typed operator core express real workflows without enormous interpreter overhead? Compare vocabulary/description and execution cost against richer DSLs. |
| Knowledge vs learning | Does the system use newly injected operators without memorized IDs or retraining? Test new schemas and signatures at frozen checkpoint. |
| Control complexity | Is the hard part choosing relevant operators, not storing them? Scale distractors, library size, ambiguity, and search branching. |
| Compositionality | Does transfer persist when new operators have unfamiliar effects, argument types and ordering? Hold out compositions structurally. |
| Grounding | Does the controller robustly map raw observations to the right symbols or is it fed privileged labels? Compare raw/structured/oracle tracks. |
| Abstraction | Does a compressed representation preserve counterfactual/intervention outcomes? Introduce indistinguishable observations with different causal mechanisms. |
| Verification | Can the proposer exploit checker weaknesses or weakened goals? Generate invalid witnesses and independent negative fixtures. |
| Cost | Do retrieval, communication, indexing, parsing, graph construction, and validation erase neural FLOP savings? Measure real tasks. |
| Memory | Can knowledge be corrected/deleted without interfering with unrelated claims/skills? Test conflicts, scope, revocation, poisoning. |
| Search | Do hard problems still require exponential exploration? Measure resource exhaustion; reject unsupported claims of general efficiency. |
| Scaling | Do undertrained toy architecture wins survive matched larger datasets, seeds, optimized kernels and realistic tasks? Repeat. |
| Deployment | Are actual local checkpoint, assets, dependencies and permissions sufficient for no-network run? Test with network blocked. |
| Scientific novelty | What is novel relative to DreamCoder, causal abstraction, e-graphs, memory architectures, hierarchical RL, existing neuro-symbolic systems? Isolate and prove value of the differentiator. |

## Five high-value research questions

1. **What is the reusable algorithmic content of a domain?** Fit compression curves across task traces with and without induced library; measure total description cost and reuse, not count of symbols. Distinguish inherent regularity from regularities injected by generator design.
2. **What learned capacity is required for general routing?** Keep representation, tools and data constant; sweep controller size and candidate set size; estimate the minimum capacity for a specified task distribution and success threshold. It is not an intrinsic bound on intelligence.
3. **Which cross-resolution maps can be learned efficiently?** Compare explicit analytic bridge, learned surrogate, hybrid correction, and direct model. Test intervention error and route cost, with unknown-out-of-domain behavior.
4. **Does structural learning change scaling?** Freeze core, add verified knowledge/operators and measure held-out competence. Compare to parameter growth under equal total resource budgets and source exposure. Plot marginal gains and costs.
5. **Can the same core serve heterogeneous modalities?** Reuse exact execution and control semantics across math, code, visual computer use, and physical action. Identify modality-specific encoders and learned capacities rather than claiming all modalities are solved by the same representation.

## Architecture decisions to record before implementation

Use a lightweight ADR for each: context, options, evidence, choice, tradeoffs, test, rollback trigger. Initial ADRs: canonical serialization/hash; type/effect system; proof checker trust model; object/claim storage; model/bridge validity; learned controller interface; plan DSL; incremental state semantics; data rights; benchmark splits and cost accounting; offline API and action permission model. Prefer reversible decisions until evidence is strong.

## Stopping conditions

Reject a mechanism when it loses to a properly tuned matched baseline across meaningful budgets, increases risk without demonstrable benefit, or requires unverifiable assumptions. Retain it as a separate specialized option if it wins a distinct regime. Do not protect a favorite architecture from ablation. If all proposed structures fail to improve fixed-core generalization, revise the thesis: perhaps learned grounding/control dominates, or the library's structure is not useful. That would be a valuable result, not a reason to manipulate evaluation.

The success criterion remains reproducible improvements in real intelligence per unit of resource, not a larger architecture diagram, more source ingested, a clever acronym, or a compelling demo.
