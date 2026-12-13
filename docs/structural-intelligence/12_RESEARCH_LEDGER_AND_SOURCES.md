# 12 — Source grounding, prior art and research ledger

## 12.1 What is source-derived vs proposed

The dossier synthesizes the user's design discussion and earlier repository inspection. Its IR, budgets, phases, targets, schemas and algorithms are proposed engineering directions. Source papers inspire precise mechanisms; they do not demonstrate that this proposed architecture works. Treat references as starting points for implementation and reproduction. The external references marked checked were inspected via their public abstract/project page for this dossier, not independently reproduced or fully reviewed. Candidate data sources in the catalog require version/license/semantic review before ingestion.

## 12.2 Supplied papers (included verbatim in `sources/`)

**[S01] OpenAI, _Arithmetic tensor geometry_, December 9, 2026.** Local file `sources/arithmetic-tensor-geometry.pdf`.

- Abstract and §1, pp. 1–4: weighted capacity of shared indices at points of an auxiliary Euclidean plane, weighted by half-perimeter of the convex hull and log alphabet size. Local linear restrictions and tensor products have specific monotonicity/additivity properties. Theorem 1.1 and Corollary 1.2 establish a lower bound in the two-error dyadic approximation setting with specified denominator/congruence and norm conditions. A unit triangle shared by n bits requires at least 3n/2 − o(n) weighted wire capacity in a summand under those hypotheses.
- §2, pp. 6–7: flattening ranks and the limits of integrating cut ranks. §4, pp. 9–11: shared-label and Euclidean-flat formulas. §5, pp. 12–16: modular spectral comparison and flats. §8, pp. 26–33: detailed two-error bound, correlation and simultaneous tests. §9 onward: conditional compression construction used in dimension induction. §16–17: arithmetic approximation across number-field places and matrix-product certificates.
- Engineering connection: structured information is not arbitrarily compressible; topology, shared dependencies, error tolerance and communication matter. Investigate tensor decomposition, graph partitioning, locality, and lower-bound-aware scheduling. A practical graph cost model is a **new engineering hypothesis**; don't cite the theorem as proving general neural compute lower bounds. The paper's plane is auxiliary, not a derivation of physical spacetime. Do not conflate this paper with the second one.

**[S02] _The Intrinsic Geometry of Electromagnetism Is the Poincaré Homology Sphere_.** Local file `sources/poincare-electromagnetism.pdf` (29 pages; supplied by user; publication/review status not independently established).

- p. 1: explicit construction of a null source-free electromagnetic field on a round spatial quotient `S³/I*`, with prescribed energy and scale. The geometry and metric are chosen, and physical constants are inputs; this is a mathematical construction conditional on those choices. It does not show that every electromagnetic field or actual physical spacetime must have this topology.
- p. 3: cosmological extension assumes Einstein equations, a scale-energy identification and homogeneous isotropic perfect fluid with a particular equation of state. These are extra assumptions; an individual null EM field has anisotropic stress and does not automatically realize that fluid. The bounce solution is conditional on the model, not a verified cosmology.
- p. 5: the link of the isolated singularity `x²+y³+z⁵=0` is identified with the Poincaré sphere, with Milnor number 8 and E8 intersection structure. The distinction between nontrivial fundamental group and trivial first homology illustrates that a quotient can discard information while preserving selected invariants.
- pp. 8–12: distinction between deductive content and ordered event history, logical negation and a fair enumeration of finite proof certificates. This motivates separate claim/definition and event graphs. An effective enumeration of provable statements does not decide every sentence in a sufficiently expressive consistent theory; it also does not establish physical realization of the deductions.
- p. 2: energy values compared to nearest particle mass records; numerical matches with flexible input choices are not independent predictions or a derivation of the Standard Model. The input extension outside the theorem's integer domain needs distinct justification.
- pp. 13, 21–22: finite centered character zeros and equivalent formulations of RH. The p. 22 equivalence is not a proof of RH. Finite-factor zeros on a line do not by themselves establish the location of zeros of the analytically continued zeta function; no such result is assumed in this dossier.
- pp. 25–26: proposed spectral address transport and electromagnetic phase maps illustrate explicit maps between mathematical representations; physical significance requires empirical justification. p. 27 metaphysical identification of logical facts with physical evolution is speculative.

**Use in DICK:** import mathematical constructs and formally checked definitions into a theory namespace; import models with their assumptions; put conjectural physical identifications in a hypothesis namespace. Do not treat the entire ontological chain from axioms to human concepts as an established mathematical theorem. The research program does not depend on the truth of this particular cosmology. These notes are a targeted reading of relevant sections, not a peer-review verdict or complete proof audit.

## 12.3 External prior art (checked abstract/project pages)

| ID | Reference | Relevance to implementation |
|---|---|---|
| S03 | Ellis et al., **DreamCoder: Growing generalizable, interpretable knowledge with wake-sleep Bayesian program learning** (2020 preprint; 2021 PLDI version). https://arxiv.org/abs/2006.08381 ; https://doi.org/10.1145/3453483.3454080 | Library learning, compositional program induction, neural search policy; reproduce small domains first. |
| S04 | Beckers, Eberhardt & Halpern, **Approximate Causal Abstractions**, UAI/PMLR 115 (2020). https://proceedings.mlr.press/v115/beckers20a.html | Explicit intervention-preserving approximate abstraction; formalize bridges and validation. |
| S05 | Willsey et al., **egg: Fast and Extensible Equality Saturation**, POPL 2021. https://arxiv.org/abs/2004.03082 ; https://doi.org/10.1145/3434304 | Equality graphs, reusable rewrites, extraction of cheaper equivalent expressions. |
| S06 | Yang, Kautz & Hatamizadeh, **Gated Delta Networks: Improving Mamba2 with Delta Rule**, ICLR 2025. https://arxiv.org/abs/2412.06464 ; https://github.com/NVlabs/GatedDeltaNet | Candidate recurrence and optimized reference kernels; compare current implementation to official semantics. |
| S07 | Lample et al., **Large Memory Layers with Product Keys**, NeurIPS 2019. https://arxiv.org/abs/1907.05242 | Sparse addressable memory; test capacity, retrieval, localized learning and acquisition-matched forgetting. |
| S08 | Sutton, Precup & Singh, **Between MDPs and semi-MDPs: A framework for temporal abstraction in reinforcement learning**, 1999. https://doi.org/10.1016/S0004-3702(99)00052-1 | Skills/options with policies and termination; multi-timescale control. |
| S09 | Lean/mathlib project. https://mathlib.org/ ; https://github.com/leanprover-community/mathlib4 | Versioned formal definitions/theorems and checked proof infrastructure. |
| S10 | Wikidata licensing. https://www.wikidata.org/wiki/Wikidata:Licensing | Structured data CC0; other namespace text is differently licensed; preserve claim qualifiers and provenance. |
| S11 | Systems Biology Markup Language (SBML). https://sbml.org/ | Existing exchange format for executable biological models; preserve model-specific validity and licenses. |

These references cover central mechanisms, not an exhaustive literature review. Additional research tracks to investigate: causal representation learning and bisimulation, minimum-description-length learning, hierarchical RL, neuro-symbolic ILP, differentiable programming, proof-guided synthesis, program equivalence, sparse tensor compilation, calibrated selective prediction, world models, memory-augmented architectures, continual learning and efficient sensory grounding. For each, identify strong published baselines and use public implementations when appropriate. Do not claim novelty merely by combining known techniques; establish empirical/architectural distinction.

## 12.4 Repo snapshot (earlier connector inspection, Dec 13, 2026)

Repo: https://github.com/CommandAGI/neurosymbolic-harness . Earlier observed main commit: [`32789acd`](https://github.com/CommandAGI/neurosymbolic-harness/commit/32789acd3a36d6ac3f4565c70b2c7f84af982267), 13:11:24 PST. Earlier RMM commit: [`d6cb1f7`](https://github.com/CommandAGI/neurosymbolic-harness/commit/d6cb1f7df20063e347becef7624fe17a5bd1bb3d), 11:49:11 PST. The repo may have advanced since; check before implementation.

| File | Observed / documented role | Proposed audit / extension |
|---|---|---|
| `README.md` | original graph, low-rank associator, symbolic motifs, planner, cognitive subsystems, TS/Python | establish what actually runs; reconcile older names vs newer models |
| `docs/RESEARCH_LEDGER.md` | 8-architecture sweep, discarded RMM/Synth v1, v2 results and next steps | preserve negative results, preregister stronger confirmation |
| `training/dick_rmm.py` | earlier experimental RMM | historical baseline; not presumed winner |
| `training/dick_arch_zoo.py` | GQA, DeltaNet chunking, MoD, PKM, tied-depth Synth | inspect recurrence/caching, exact vs approximation, gradient/causality, telemetry cost |
| `training/run_arch_discovery_sweep_gb10.py` | training and evaluation generators; 16 examples/category default; fixed seed observed | independent larger held-out suites, paired seeds, source overlap checks |
| `scripts/dick-native-daemon.py` | local checkpoint catalog, generation/teach endpoints, CPU/CUDA/MPS | verify actual checkpoint availability, incremental generation, budgets/security |
| `scripts/dick-server.mjs` | gateway / chat runtime | mode isolation, trace/provenance, typed task API |
| `benchmarks/pareto_matrix.mjs` | reports and analytical estimates | measured end-to-end costs, matched acquisition, valid interpolation ranges |
| `ts/src/logic-tms.ts`, `causal.ts`, `spreading-activation.ts`, `program-synth.ts` | README-documented cognitive engines | audit semantics, map to explicit claim/operator/bridge objects; avoid circular verification |
| `ts/src/episodic-memory.ts`, `verifiers.ts` | memory / verifier changes | isolate trust boundaries, contradiction, revision, negative tests |
| `demo/artifacts/arch_sweep_*.json` | reported experimental metrics | verify provenance, seeds, raw outputs and checkpoints; do not assume each checkpoint is accessible |

Pinned source URLs can be formed as `https://github.com/CommandAGI/neurosymbolic-harness/blob/32789acd3a36d6ac3f4565c70b2c7f84af982267/<path>` for files at that revision. Not every README-documented feature was individually audited. The earlier source review did not run training, validate physics or execute checkpoints. No new repo changes were performed for this dossier.

## 12.5 Ledger format and initial entries

Record every new experiment using the machine-readable experiment schema plus a human-readable entry: ID, hypothesis, rationale, competing explanations, exact config/commit/data, metrics and resources, result, limitations, decision (retain/reject/revise), next test.

| Entry | Reported evidence / hypothesis | Current decision |
|---|---|---|
| R-01 | Earlier RMM v1.1 slow training relative to scratch Transformer, multiple confounded mechanisms (repo-reported) | retain negative evidence; isolate primitives rather than defend architecture |
| R-02 | Synth v2 better small-scale PPL and fewer parameters, but slower forward and weak reasoning (repo-reported) | candidate only; replicate at matched budgets and larger data |
| R-03 | PKM adaptation low forgetting but lower new fact acquisition (repo-reported) | require acquisition-matched test, compare dictionary/retrieval/replay |
| H1–H7 | structural intelligence hypotheses (01) | untested; execute planned matrix |
| T-01 | supplied topology/EM construction | conditional model/hypothesis namespace; no physical-truth promotion |
| T-02 | supplied tensor communication bound | mathematical source, not general compute bound; explore engineering proxy |

Update the ledger append-only. Do not delete negative runs. A theoretical promise is not a measurement; a measured result is not a universal theorem.
