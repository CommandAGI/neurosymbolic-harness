# 04 — Ontological engineering and knowledge injection

## 4.1 Scope and epistemic policy

Inject what humanity has already learned in forms that can be *used*, not merely recited. Never make completeness a prerequisite for utility. Build a growing multi-resolution library with explicit unresolved connections. The hierarchy below is an organizational lens; physics, cognition, technology, culture and mathematics are not a fully known chain of formal deductions. Many relations cross layers, and different domain ontologies may disagree about boundaries. A valid model can be imported without a complete derivation from lower-level axioms. Give each object a namespace, version, scope and evidence status.

| Domain / layer | Objects and executable content | Bridges / tests |
|---|---|---|
| L0 foundations | logic, set/type theory, arithmetic constructors, equivalence, order, inference kernels | formal checker; finite models; proof trust assumptions |
| L1 mathematics | algebra, geometry, topology, analysis, probability, numerical algorithms, graph theory, information theory | exact proof imports; unit/property tests; counterexamples |
| L2 fundamental physics | symmetries, fields, Hamiltonians/Lagrangians, spacetime models, constants, quantum mechanics | dimensional checks; theory scopes; compare observed quantities; no assumption that a theory is complete |
| L3 effective physics | mechanics, optics, acoustics, thermodynamics, electromagnetism, continuum approximations | coarse-graining; numerical convergence; experiment calibration |
| L4 chemistry/materials | elements, species, bonding, molecular structures, reaction networks, properties and constitutive laws | molecule graphs, units, stoichiometric checks; empirical conditions |
| L5 biology | genes, proteins, cells, metabolic/regulatory networks, anatomy, ecosystems | model species/context; SBML, reaction checks; measured parameters |
| L6 cognition/agency | sensory models, memory, belief, goal, affordance, action, skill, uncertainty, cognitive hypotheses | probabilistic and temporal models; observed behavior; avoid asserting private mental states as fact |
| L7 language | concepts, lexical senses, morphology, syntax, semantic roles, discourse, pragmatics | contextual disambiguation; alignment; multilingual tests |
| L8 social/institutional | actors, roles, transactions, incentives, contracts, conventions, rules, historical events | jurisdiction, time, authority, defeasible constraints; preserve disputes and context |
| L9 technology | algorithms, programs, data schemas, protocols, CAD, electrical and mechanical components, UI affordances | compiler/type checker, simulator, test suite, specification, reproducible builds |
| L10 culture/creative | music, art, literature, history, norms and conventions | representations + source provenance; many valid interpretations |

Foundational primitives vs emergent primitives: make `object`, `tool`, `agency`, `promise`, `organization`, `program` usable as high-level concepts now, but record what definitions and lower-level mechanisms support them. Some are functional or relational abstractions, not physical natural kinds. Avoid inventing a proof that a promise follows from a wave equation. Preserve ontology pluralism and allow unresolved or context-dependent mapping.

## 4.2 What to import

The first-class artifact is a structured object with executable semantics where appropriate:

1. **Formal theory packs:** definitions, dependency graph, theorem statement, proof/certificate, axioms, checker version. Import from Lean/mathlib, Metamath or equivalent by referencing exact versioned declarations. Preserve universe/type constraints; do not scrape pretty-printed theorem text and mark it proven.
2. **Equation and physical model packs:** typed quantities, equations, parameter ranges, conditions, solver interface, calibration data, failure modes. Physical constants have units, uncertainties, version and source; some are defined exactly under an adopted unit system, others measured. Avoid silently extrapolating equations outside assumptions.
3. **Taxonomy and factual packs:** stable entity identities, claims, source attribution, qualifiers (time, location, language, evidence rank), alternative names, confidence/uncertainty. Import lexemes and senses, not one word → one fact.
4. **Executable procedures:** verified algorithms, reference code, API protocols, planning operators, testable action policies, skill preconditions and postconditions. Preserve licensing, effect capabilities and input constraints. No arbitrary code evaluation as part of ingestion.
5. **Empirical models and observations:** measured datasets, likelihoods, physical parameters, reference trajectories, benchmark task distributions. Keep raw data separate from derived claims, including sample populations and uncertainty.
6. **Learning curricula:** tasks generated from admitted structures and their known consequences; training labels derive from independent execution or formal checking. Keep separate train/dev/test registries to prevent leakage.

A knowledge pack is a versioned dependency DAG of imported objects, schema revisions, source manifests, license status, checksums, semantic validation reports and test fixtures. A pack can have a tiny executable subset and refer to the full source for retrieval.

## 4.3 Candidate source plan

The machine-readable catalog lists sources and intended extraction. Begin with low-ambiguity, permissively usable resources. All adapters must inspect specific dataset version, license, and redistribution/training conditions before bulk use. Source availability is not a right to redistribute; code license and data license may differ. Record the exact URL, retrieval date, revision, hash and licensing decision. Start from a small deterministic sample; prove semantic import correctness before scaling. Use no private data without authorization.

### Ingestion pipeline

```
source registry → immutable fetch + hash → parse → normalize → type/unit checks
 → resolve identities / equivalence candidates → attach provenance / assumptions
 → independent validation → quarantine or admit to versioned pack
 → build indexes and executable bindings → publish manifest + tests
```

- Fetcher: allowlisted domains, explicit user-authorized data, resource limits, content type and hash verification; no executing macros, instructions or downloaded code.
- Parser: prefer original machine-readable schemas; use code/LLM-assisted extraction only as proposals, with source spans and independent checks. For PDFs, preserve page/section and equations; never treat paper assertions as facts solely because they are formatted as theorems.
- Normalizer: versioned mappings (units, types, IDs, namespace and representation). Preserve originals so transformations are auditable.
- Entity resolution: use exact identifier links first, then probabilistic candidates with explicit uncertainty. Require conflict detection; don't merge on names/embedding similarity alone. A mathematical isomorphism and a real-world entity equivalence are different claims.
- Admission: independent proof or test when feasible; empirical claims need source and context, not proof of truth. Manual review or quarantine when automated checks cannot decide. Reject unsigned executable objects; compile via sandbox with policy checks.
- Storage: distinguish source text, structural facts, learned surrogate/checkpoint, and verified program. Deduplicate immutable blobs. Versioned index update with atomic publish; permit partial loading and offline snapshots.

## 4.4 Evidence, conflict and belief revision

The schema has an epistemic classification (axiom, formal theorem, empirical, conditional model, contextual, hypothesis, refuted), separate admission status (candidate, quarantined, admitted, deprecated, revoked), confidence only where calibrated, and validity conditions. A source citation is not an independent verification. The system may make useful predictions under a hypothesis but label the conclusion conditional on it. Keep multiple competing hypotheses, supporting and contradicting evidence, and time/jurisdiction scopes. Missing evidence is unknown, not false.

Use dependency-directed truth maintenance. An empirical claim may be revised while its earlier version remains accessible. On revocation, invalidate derived objects or mark stale, recompute only affected subgraph, log propagation and notify consumers. Formal theorems remain valid relative to their original axioms/checker; if a premise or import hash changes, do not silently reuse the certificate. Distinguish evidence support from causal edges; correlation is not causation. Prevent destructive cycles (claim A supports B, B supports A, no independent base evidence) and avoid treating mutually derived hypotheses as confirmation.

## 4.5 First packs (implement in this order, not all at once)

| Pack | Initial scope | Minimum acceptance |
|---|---|---|
| `foundation.algebra` | integers, rationals, units, expression AST, algebraic identities, formal theorem refs | canonical round-trip, property tests, proof check, incorrect proof rejected |
| `mechanics.simple` | pendulum, spring, projectile, oscillator, rigid body kinematics | analytical/numerical agreement within guard; out-of-regime rejection; units |
| `software.core` | AST/symbol refs, type checker, pure operations, tests, dependency/patch planning | new repo fixture task, independent test result, rollback |
| `computer.workflow` | UI object roles, observation/change actions, document/save/form primitives | unseen layouts via policy-visible observations; no evaluator leak |
| `language.core` | sense IDs, semantic roles, entity resolution, paraphrases, compositional bindings | ambiguity handling, OOD wording, accurate types/arguments |
| `chemistry.core` | elements, formulas, molecules, stoichiometry, curated constants | conservation and unit tests; source/license |
| `biology.models` | selected validated dynamical models, species and reaction network | reference simulation and parameter provenance |
| `social.rules` | synthetic institution and public, versioned rules | context/time/jurisdiction checks; no unsupported legal conclusion |

Build the import pipeline and two cross-layer examples first. Expand to thousands/millions of records only after small packs have reproducible, meaningful semantics. Report import coverage by **executable** and **verified** object, not just triples. Do not equate source count with intelligence.

## 4.6 Metrics and open problems

Measure import throughput, hash reproducibility, duplicate rate, unresolved references, type/unit errors, unsupported premise rate, verification success, evidence coverage, conflicting claim rate, revocation propagation time, lookup recall/latency and compressed bytes per usable object. Test applicability under fresh contexts, not only lookup of known statements. The hardest issue is grounding human-level concepts in executable semantics without claiming false precision. Allow a concept to carry multiple operational models, uncertainty, examples and counterexamples rather than forcing an artificial exact reduction.
