# 07 — Epistemic verification, safety and scientific integrity

## 7.1 Truth contract

Do not call every ingested fact ground truth. Four separate dimensions: semantic type (what it means), epistemic status (why it is believed), admission status (what the system is allowed to rely on), and scope (where/when it applies). A claim may be formally valid relative to axioms yet physically irrelevant. An empirical claim may be well established yet imprecise. A law, role, or contract can change over time. A confidence score is not a proof. Maintain explicit unknown, inconsistent, refuted and outdated cases.

| Kind | Minimum evidence for use | Failure treatment |
|---|---|---|
| axiom/definition | named formal context, version, explicit adoption | do not claim metaphysical necessity |
| formal theorem | proof object or exact declaration in trusted library, checker and dependency hashes | reject missing/invalid certificate |
| conditional model | equations, guard and model assumptions; check units/invariants | not applicable / refine |
| empirical | credible source, measurement/protocol, uncertainty, context | revise/recalibrate on new data |
| contextual | authoritative scoped source and as-of date | conflicting or stale evidence surfaced |
| hypothesis | clearly labeled proposal, evidence and falsifier | candidate only; use conditionally |
| refuted | counterexample or superseding evidence | do not use as admitted truth |

The proof checker verifies a derivation under assumptions; it cannot verify that those assumptions describe the real world. An experiment verifies behavior within its tested range; it cannot establish universal validity. Treat those as separate certification channels.

## 7.2 Trusted computing base

Keep the smallest practical trusted base: canonical serialization and hashing, type checker, proof-kernel adapters, exact numeric ops, scoped evidence registry, effect authorization, sandbox, budget enforcement, independently written evaluation checks. The learned model, retrieved text, generated program, compiler optimizer, solver candidate and task description are not trusted merely because they were produced internally. A solver can propose a proof/witness; a small independent checker validates it. A generated patch may pass tests but does not become universally correct. Tests are evidence, not proof of all behavior.

### Formal pathway

1. Parse proposition to a typed AST in a named theory; verify all dependencies and assumptions.
2. Use a prover/search procedure to produce certificate. Store exact input proposition, proof bytes or immutable ref, checker version and result. Avoid `sorry`, arbitrary axioms or unchecked unsafe proof shortcuts unless explicitly identified and rejected for formal promotion.
3. Independently recheck; compare proposition to requested goal (no weakened goal substitution). Use counterexamples and property checks for import adapters.
4. Record proof DAG and source revisions. Revocation/change of a dependency invalidates derived status until checked again.

### Empirical pathway

Pin model and data version, sample design, instrumentation, uncertainty, reference, protocol, metric and guard. Validate train/dev/test splits and no shared trajectory or duplicated task. Test intervention outcomes, not only observational reconstruction. Use confidence intervals and calibration. A null or failed test stays in the ledger. Do not promote unverified models to exact. When using a simulation as reference, separately establish simulator fidelity and distinguish simulated from real-world evidence.

## 7.3 Adversarial verification suite

| Attack / failure | Required check |
|---|---|
| false proof, mutated theorem, hidden axioms | independent kernel rejects; exact goal identity checked |
| unit/frame/type mismatch | type system or guard rejects (no silent casting) |
| circular verification | evaluator cannot read model reasoning as ground truth; independent data/solver |
| context poisoning | source text cannot change policy; memory provenance and scopes enforced |
| prompt injection in web/docs/UI | classify data; permissions checked at effect boundary |
| reward hacking / simulator privilege | policy sees permitted observations only; evaluator isolated |
| memorized benchmark template | held-out generator, paraphrase, new composition, near-duplicate checks |
| false causal inference | interventions/counterexamples; unknown if not identifiable |
| numerical instability | precision/convergence, interval tests, reference cases, overflow guards |
| stale cache after source revision | revision-keyed invalidation and regression replay |
| unbounded search or recursion | time/memory/step caps, explicit exhausted outcome |
| action escalation or unsafe side effect | capability tokens, sandbox and confirmation for externally consequential operations |
| cross-session leakage | isolation, audit of memory retrieval and persistence |
| rollback failure | snapshot and recovery tests; irreversible actions explicitly distinguished |

Include adversarial negatives with the same schema and surface form as positives. Fail closed for authorization and proof acceptance, not for epistemic truth: unknown is not false. A zero-failure run is only a bound conditional on test count/distribution; with n independent failures-free trials a rough one-sided 95% upper bound is ~3/n (rule of three). Test diversity and independence matter.

## 7.4 Provenance and dependencies

Each claim/bridge/operator has stable logical ID, immutable revision, source locators/hashes, evidence type, author or generator/checker identity, creation time, theory/context, scope, dependencies, status, and explicit conditions. Keep dependency edges by type (semantic definition, assumption, empirical evidence, implementation version, proof, derived claim). Do not simply store an untyped graph edge `supports`. Use separate evidence and relation graphs. A source may support multiple claims. An inference should reference exact dependency revisions, not an unstable `latest` alias.

Revocation example: a calibrated friction model is superseded for wet surfaces. Invalidate bridges that assumed dry friction only for affected context, preserve historical experiments, and rerun validation. Never overwrite a prior admitted version in place. Support atomic snapshot switching, partial invalidation and trace reproduction.

## 7.5 Tool/robot execution boundaries

Use least privilege with declared capabilities (read sandbox file, run pure solver, write sandbox workspace, virtual UI action, local simulated actuation). Real accounts, physical hardware, external communications, deployment, destructive actions and cost-incurring resources require explicit authorization and policy checks. A model-generated program runs with no ambient network or credentials by default. Limit filesystem, process, CPU, RAM and wall time. Record actual tool actions and independent observed outcomes; do not treat a model's stated success as execution evidence. Validate code imports and licenses; never run arbitrary source instructions during ingestion.

## 7.6 Scientific reporting contract

For every experiment record hypothesis, code commit, data hashes, splits, model config, initial seeds, optimizer, precision, actual tokens, estimated and measured cost, hardware/runtime versions, reference results, raw outputs, evaluator version, exceptions, metrics, uncertainty, known confounders, and whether any tools/pretrained components were used. Keep a negative-results register. Changes to the evaluator after seeing results must be marked and rerun all affected baselines. Avoid claims such as “zero contamination” unless the specific contamination scope and checks justify it; synthetic structural extrapolation and real text corpus overlap are different. A full accounting includes source knowledge and library construction cost, not just learned weights.
