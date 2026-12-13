# 11 — Implementation roadmap and repository migration

## 11.1 Current baseline and integration policy

Target `CommandAGI/neurosymbolic-harness` (see 12 for the earlier inspected commit and relevant source files). It already documents OmniGraph, low-rank association, symbolic motifs, planner, causal logic, spreading activation, program synthesis, knowledge resources and native architecture zoo. Reuse good components; verify them in the current checkout. The proposed ontological compiler is an architectural extension, not a claim those features already exist. Do not discard running experiments or uncommitted user work. Start with read-only `git status`, branch/head and artifact inventory; capture reproducible baseline, dirty diff and environment. Use isolated worktrees per workstream and merge through tests. Never force-push or delete unrelated state.

## 11.2 Proposed module layout (adapt to actual repository)

```
contracts/                  canonical schemas, types, format version, golden fixtures
  ir/                      typed AST, value/effect semantics, canonicalization
  knowledge/               claim/operator/bridge/pack definitions
runtime/                    graph materialization, budgeted executor, cache, tracing
  storage/                 immutable object store, metadata, indexes, invalidation
  verifier/                proof/measurement/test and authorization adapters
  adapters/                existing OmniGraph, TS/Python, tools, solver interfaces
knowledge/                 source registry, importers, validation, packs (large blobs external)
  importers/               formal, units/physics, lexical, factual, code, SBML
  packs/                   manifests and minimal fixtures
bridges/                   model registry, project/refine, uncertainty, learned/analytic bridges
learning/                  controller, grounding, program induction, compiler, replay, memory
training/                  preserve architecture zoo; add paired fixed-core/controller runs
benchmarks/                independent generators/evaluators, sealed splits, cost harness
integrations/              ComputaCo/CommandAGI/embodied environment adapters
scripts/                   reproducible CLI, training, packaging, local daemon
```

Actual placement should respect the repo's package boundaries. Do not create duplicated TypeScript/Python semantics without cross-runtime golden tests. Keep schema migration backwards compatible or versioned; use a single manifest. Large datasets/checkpoints should not be committed indiscriminately; store authorized artifacts in a versioned location with hashes and retrieval instructions.

## 11.3 Phases with dependency and acceptance gates

| Phase | Work | Deliverable / exit condition |
|---|---|---|
| P0 baseline | inventory, reproduce, profile, audit claims, seal benchmark | commit, manifest, baseline reports, missing evidence disclosed |
| P1 contract | typed IR, units, identity, evidence, effects, budgets; storage and trace | canonical cross-runtime fixtures; wrong type/units/proof rejected; revision invalidation |
| P2 vertical slices | algebra pack, pendulum/oscillator pack, sandboxed GUI workflow | genuine end-to-end execution, unknown/out-of-domain handling, independent checks |
| P3 structural learning | controller + library induction and bridge selection, fixed-core protocol | baseline B0–B7; measurable novel compositional transfer or honest negative result |
| P4 native optimization | reference vs fused kernels, incremental decode, graph caching | measured end-to-end speed/state parity; no causality/accuracy regression |
| P5 domain expansion | systematic importers and new packs, perception/code/embodiment | new pack use via shared contracts, independently verified data/transfer |
| P6 robust deployment | offline daemon/SDK, package validation, security, release | reproducible clean install, traceable benchmarks, versioned rollback and documented scope |

Parallelism: P0 and interface design can overlap but baseline capture precedes claims. P1 contract is required for integrative work; draft adapters can proceed behind stable versioned boundaries. P4 profiling can start immediately on current neural code without blocking symbolic work. P2 slices should converge before expansive ingestion. P3 and P5 iterate as empirical evidence dictates. These are dependency gates, not deadlines or a guarantee of positive results.

## 11.4 Workstream ownership

| Workstream | Responsibility | Critical interface |
|---|---|---|
| W1 core IR/runtime | types, units, exact operators, budgets, serialization, execution | `Operator`, `Outcome`, `Ref`, `Budget` |
| W2 knowledge/provenance | registry, imports, scoped evidence, revisions and indexes | pack manifest, claim schema, independent validators |
| W3 bridges | causal/approximate maps, materialization, uncertainty and calibration | bridge registry, model signature, guard/refinement API |
| W4 discovery/controller | typed candidate ranking, synthesis, library mining, replay | plan IR, observation and reward trace |
| W5 native architecture | zoo, incremental state, optimized kernels, training | learned controller binding, checkpoint manifest |
| W6 evaluation | split generator, independent verification, Pareto cost | experiment records, evaluator permissions |
| W7 integration | sandbox UI, simulation/robot, product adapters | typed observations/actions, permissions, task contracts |
| W8 release/operations | CI, reproducible builds, offline packages, data license and security | artifact manifest, migration and rollback |

Each stream supplies actual implementation, tests, measured behavior, constraints and handoff. W6 owns the sealed evaluation and does not share answers with W4/W5. W1 owns schema changes; W2/W3/W7 review compatibility. Worktrees prevent conflicting modifications. Use a small integration trunk with feature flags and backward-compatible commits. Maintain a dependency-aware backlog in `specs/backlog.json`; update when actual repo structure or evidence differs.

## 11.5 Concrete initial tickets

1. Snapshot actual state, compare latest commits with earlier baseline; list scripts/checkpoints/results and current process ownership. Reproduce one small native run and existing symbolic eval. Record failures. No optimization until a valid reference is available.
2. Create canonical `Ref`, typed values, units/dimensions, effects, proposition/status and `Outcome` semantics. Establish deterministic TS↔Python round-trip tests and bounded executor; include unknown and denied tests.
3. Implement content-addressed registry and scoped claim/evidence graph. Test an imported fact, contradictory fact, dependency revocation, cache invalidation and atomic pack load. Record license/provenance.
4. Implement formal algebra pack with actual proof/certificate checking or exact reference computations. A toy checker must be labeled toy; do not call arbitrary generated text a proof. Add negative certificates and type/unit errors.
5. Implement mechanical model and small-angle bridge with numerical/analytic reference; calibrate guard, record error and actual cost. Verify adaptive fallback at high amplitude or invalid parameters.
6. Implement sandbox computer task with observations, typed plan, effect authorization and independent end-state verifier. Test unseen layouts, ambiguity, errors and evaluator isolation.
7. Implement bounded controller selecting candidate operator/arguments, train under small fixed parameter budget. Compare deterministic and dense controls with equal knowledge/tools. Mine one new generic procedure; test it on novel instances; store evidence and cost.
8. Audit native architecture state semantics; implement exact sequential vs chunk tests, causal/gradient checks, and incremental cache parity. Benchmark true batch-1 decoding and memory; fuse kernels only after profiling.
9. Establish repeated paired-run harness, sealed tasks, resource accounting and ledger. Run fixed-core growth experiment; include negative results. No UI feature counts as a research gate.
10. Expand imports/domain adapters only with validated mappings; package offline runtime and reproducible examples. Publish a claim/evidence matrix, not marketing metrics.

## 11.6 Integration acceptance checklist

- All declared APIs implemented with real behavior or explicitly unimplemented; no hidden stub returning success. Public interfaces have types, errors, bounds and tests.
- Existing regressions preserved; schema and source versions pinned; no silent format break. Every critical path has a positive and negative test.
- Independent verification of formal and empirical outcomes; source/assumption provenance and uncertainty shown.
- Actual costs measured end to end; raw/hybrid modes separate; training exposure and source bytes accounted for.
- Sandbox and permission boundaries, data isolation, resource quotas, cancellation, checkpoint/rollback and license checks validated.
- Reproduction commands run from clean environment or documented blockers. No claims of completed training or checkpoint availability without evidence. Each unfinished item has a next actionable step.

## 11.7 Agent operating protocol

Inspect → formulate falsifiable hypothesis → implement smallest complete experiment → test → profile → compare → critique → merge or reject → update ledger → reprioritize. Parallelize independent work only within allocated compute and permissions. Optimize verified capability per unit of engineering effort; resist architecture bloat. Prefer complete vertical slices to broad incomplete scaffolding. Make technical decisions autonomously; escalate genuine permission, budget, destructive migration, legal or safety blockers. When work is interrupted, leave exact paths, commits, commands, process/checkpoint status, known failures and next experiment. Never imply background progress unless an actual authorized process exists.
