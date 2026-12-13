# DICK / Structural Intelligence Research & Engineering Dossier

**Revision 0.1 — 13 December 2026**  
**Status:** implementation proposal; not a report of completed engineering.  
**Target:** CommandAGI/neurosymbolic-harness, with downstream ComputaCo and embodied-world integrations.

## The thesis

A general intelligence system should pay for the complexity of the relevant problem, not repeatedly activate a parameterized representation of everything it knows. Build a small learned substrate that creates, grounds, selects, manipulates, executes, and revises compositional representations. Externalize reusable factual, theoretical, and procedural information into inspectable, executable knowledge objects. Let that library grow without assuming that the neural parameter count must grow proportionally. Treat this as a falsifiable research hypothesis, not an established scaling law.

The central architecture is **a typed, multiresolution, executable ontology with learned bridges and a resource-aware cognitive compiler**. Existing DICK-Synth neural research and OmniGraph symbolic functionality are valuable candidates, not privileged immutable design choices.

## Reading order

| File | Purpose |
|---|---|
| [01_MANDATE.md](docs/01_MANDATE.md) | success criteria, non-goals, claims discipline, decision rules |
| [02_FOUNDATIONS_AND_COST.md](docs/02_FOUNDATIONS_AND_COST.md) | first principles, information and computational costs, concrete budgets |
| [03_ARCHITECTURE_AND_IR.md](docs/03_ARCHITECTURE_AND_IR.md) | compositional IR, algebra, subsystem contracts, runtime and example |
| [04_ONTOLOGY_AND_KNOWLEDGE.md](docs/04_ONTOLOGY_AND_KNOWLEDGE.md) | domain map, knowledge ingestion, provenance, executable representations |
| [05_BRIDGES_AND_MATERIALIZATION.md](docs/05_BRIDGES_AND_MATERIALIZATION.md) | cross-scale maps, validity, uncertainty, approximation, refinement |
| [06_DISCOVERY_AND_LEARNING.md](docs/06_DISCOVERY_AND_LEARNING.md) | abstraction induction, neural controller, continual learning, curriculum |
| [07_VERIFICATION_AND_GOVERNANCE.md](docs/07_VERIFICATION_AND_GOVERNANCE.md) | proof kernel, empirical checks, adversarial tests, trust boundaries |
| [08_RUNTIME_AND_DEPLOYMENT.md](docs/08_RUNTIME_AND_DEPLOYMENT.md) | sparse runtime, memory, kernels, offline operation, hardware strategy |
| [09_EXPERIMENTAL_PROGRAM.md](docs/09_EXPERIMENTAL_PROGRAM.md) | baselines, factorial experiments, scaling, benchmarks, evidence gates |
| [10_DOMAIN_PROVING_GROUNDS.md](docs/10_DOMAIN_PROVING_GROUNDS.md) | physics, reasoning, language, programming, computer use, robotics |
| [11_IMPLEMENTATION_ROADMAP.md](docs/11_IMPLEMENTATION_ROADMAP.md) | repository migration, workstreams, phases, dependencies and definition of done |
| [12_RESEARCH_LEDGER_AND_SOURCES.md](docs/12_RESEARCH_LEDGER_AND_SOURCES.md) | prior art, source interpretation, repo snapshot, risks and negative results |
| [13_ARCHITECTURAL_REVIEW_QUESTIONS.md](docs/13_ARCHITECTURAL_REVIEW_QUESTIONS.md) | decision points, failure modes and research questions |

## Machine-readable companion files

- `specs/knowledge.schema.json`, `specs/bridge.schema.json`, `specs/operator.schema.json`, `specs/experiment.schema.json`: draft JSON Schema 2020-12 contracts. They specify representation shape, not semantic validity.
- `examples/`: pendulum operator/bridge, claims and experiment fixtures. These are illustrative specifications, not admitted production knowledge.
- `specs/source_catalog.csv`: candidate datasets, libraries and standards, with intended import semantics and licensing checks. Only the listed references marked checked were reviewed during this task; others require inspection before ingestion.
- `specs/backlog.json`: dependency-aware work packages with evidence gates and risk controls.
- `experiments/matrix.csv`: initial experiment matrix; all rows are planned, not run.
- `reference/cost_model.py` and `reference/test_cost_model.py`: standalone arithmetic for transparent representation/compute estimates; not a simulator or model.
- `prompts/MASTER_IMPLEMENTATION_PROMPT.md` and `prompts/PARALLEL_WORKSTREAMS.md`: copyable agent briefs, including integration and handoff requirements.
- `sources/`: the two supplied PDFs, copied verbatim for local analysis. They are reference material, not an assertion of their claims or a redistribution license.

## Start here if implementing

1. Read 01, 03, 07, 09, 11; inspect the current checkout rather than assuming the December 13 snapshot is still current.
2. Preserve current behavior in tests; capture a reproducible baseline and clean held-out split before changing architecture.
3. Agree on the typed representation, proof/evidence boundaries, budgets and execution interface. Start with three vertical slices (formal algebra, mechanical pendulum, sandboxed computer workflow).
4. Implement real knowledge imports, bridge validation and adaptive execution in parallel. Run paired controlled comparisons with a frozen neural budget. Do not wait for a huge ontology to be complete.
5. Only promote changes supported by evidence. Record failures in the research ledger. Keep speculative theory in a separate namespace and do not silently elevate it to fact.

## Read offline / reproduce dossier checks

Open the Markdown files in any editor, Obsidian, VS Code, or a Markdown viewer. Math uses conventional LaTeX delimiters. JSON and CSV files can be parsed locally. From the dossier root:

```sh
python3 -m unittest discover -s reference -v
python3 reference/cost_model.py
python3 reference/validate_bundle.py
```

The first two commands require only Python 3.10+. Full schema validation additionally uses `jsonschema` when installed. Neither downloads data nor executes imported knowledge. `MANIFEST.sha256` provides file integrity, not authenticity or scientific validation.

## Scope and limitations

The repo baseline is the earlier inspected commit `32789acd3a36d6ac3f4565c70b2c7f84af982267` (13:11 PST, Dec 13). No local repo changes, model training, or hardware checks were performed for this dossier. The budgets, milestones and interface designs are proposed defaults, subject to experimental revision. The two papers motivate specific mathematical concepts; neither proves that all physical and human-level phenomena follow from a small chosen axiom set. The package is deliberately Markdown-first and repo-ready, rather than a single fixed-layout document. It is intended for private review and implementation planning.
