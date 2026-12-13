# 06 — Abstraction discovery, bridge learning and continual cognition

## 6.1 Target learning dynamics

Separate mechanisms by what they update. Fast state tracks observations and working memory; episodic store persists experience; neural parameters learn general control and grounding; local associative slots learn bounded new associations; the abstraction compiler changes the available instruction/library set; imported knowledge changes by source revision. Do not implement all of these as one undifferentiated context buffer. Use independent budgets, checkpoints, update schedules, and promotion criteria.

| Learning channel | Update | Timescale | Main risk |
|---|---|---|---|
| working state | graph deltas, temporary bindings, recurrent state | per observation/step | stale identity, context poisoning |
| episodic | append observed event + evidence, index | per event/session | incorrect retrieval, privacy |
| local associative | selected PKM values or explicit key/value store | supervised updates | slot collision, interference |
| procedural | induced reusable typed program + test | batch of episodes | overfitting a template |
| ontological | definitions, bridge, scope and dependency changes | versioned publish | false generalization |
| neural | encoder/controller weights | offline/controlled training | forgetting, collapse, leakage |

The core research hypothesis is that these channels can interact so capability grows via structures rather than continual global retraining. Compare them independently before combining.

## 6.2 Abstraction compiler

Take successful and failed traces, proof DAGs, action graphs, ASTs, simulator events and tasks. Seek repeated typed substructures and regular transformations. Candidate methods: subtree hashing and anti-unification, frequent subgraph mining with typed constraints, e-graphs/equality saturation, inductive logic programming, grammar induction, partial evaluation, sketch/program synthesis, and learned proposal distributions. DreamCoder is directly relevant prior art for jointly growing a symbolic library and learned search policy; equality saturation provides a way to represent equivalent expressions and extract low-cost forms [S03, S05]. Do not assume a particular mechanism wins.

### Proposed wake–compile–sleep loop

1. **Wake:** solve a set of tasks under existing library and budget. Log the exact operator trace, outcome, independent check, cost, and observation context. Record failures, not only successful executions.
2. **Mine:** normalize traces and detect recurring typed fragments. Anti-unify concrete arguments into typed variables; propose a function/skill with preconditions, postconditions, invariants and effects. For dynamics, propose structural causal equations or surrogate bridges. Retain provenance to all motivating traces.
3. **Simplify:** use trusted rewrites, e-graph extraction or compiler optimization to reduce code/cost. Check preservation of semantics; do not use an approximate rewrite as exact equality. Learn cost models from measured runs.
4. **Validate:** run a small independent checker, randomized tests, counterexamples, and held-out task instances. Check compositional transfer, not just reconstructed training examples. Measure marginal library storage, retrieval overhead, runtime, errors, and actual reuse.
5. **Promote:** candidate remains in sandbox until the admission gate passes. Publish immutable revision, dependencies, scope, evidence and rollback; never permit a generated procedure to acquire new capabilities automatically.
6. **Sleep:** generate novel tasks by composing admitted primitives and variations; replay balanced real tasks; train routing, binding, proposal and value models. Use a train-only task generator. Keep sealed tests entirely outside the loop.
7. **Retire/revise:** if a library item becomes invalid, underused, superseded or expensive, revoke/deprecate it or recompute dependents. Preserve experiment history.

### Library objective

A candidate abstraction a has incremental description size ΔL (definition + metadata + dependencies + index), amortized acquisition cost C_build, expected future invocation count n, cost savings ΔC and task benefit ΔU. One useful engineering criterion is

`net(a) = n * (λc ΔC + λu ΔU) - λs ΔL - λb C_build - λr risk(a)`.

This is a configurable decision score, not a universal theorem. For exact program refactoring, compare description length of library + encoded traces before/after. For causal models, include held-out intervention error, robustness, and relevant falsifying cases. Prefer reusable parameterized abstractions over example memorization. Multiple candidates can share a common library dependency; account for marginal cost as well as total.

### Example: learn a transferable workflow

Given successful `find textbox → type value → click submit → verify persisted record` traces across several forms, induce a typed `submitForm(fields, target, postcondition)` operator. Its contract requires an unambiguous matching field, valid input, allowed submit action, and a postcondition observed independently. It can bind to a new form with different labels/layout through grounding. If modal errors occur, it branches on observation and retries within budget. A hardcoded list of target application strings is not transfer. Test on held-out app families and adversarial ambiguous field labels.

## 6.3 Learned controller and representation learning

The controller should operate over typed active graph neighborhoods, operator catalog candidates, task goals and evidence. An initial experiment can encode each typed record as a learned embedding plus explicit attributes; use sparse relation-aware message passing and cross-attention only over candidate operations. A small recurrent core maintains deliberation state, emits operator selection and argument bindings, predicts uncertainty/cost and chooses to stop/refine/ask. Train from independent solver traces (including failures), then use offline RL or verifiable rewards where success is objectively observable. Avoid a single reward model serving as proposal, teacher, judge and evaluator. Separate action masks (type/permission) from learned preference scores; track invalid proposal rates.

### Objectives to ablate

- Supervised operator/argument binding, next-step and trace imitation from known valid procedures.
- Graph contrastive learning with true semantic equivalences and hard non-equivalent negatives; preserve units and role asymmetry.
- Predictive state / intervention consistency for learned bridges, with calibrated uncertainty and OOD examples.
- Program synthesis via constrained decoding, enumerative/SMT-guided search and verifier feedback; record search budgets.
- Planning/value learning from outcome and resource cost; use temporal credit assignment, not final text quality only.
- Multi-objective control (success, compute, time, uncertainty, safety); no reward for exploiting test labels or hidden state.

Keep language realization distinct from reasoning: a correct typed result can be rendered via a deterministic template in exact domains, or a learned surface decoder for open-ended dialogue. Assess naturalness separately from truth. Native learned-only tests must not use templates or solvers without being labeled hybrid.

## 6.4 Native architecture research

Retain DICK-Synth v2 as a candidate, not an immutable center. Compare dense GQA, exact/chunked DeltaNet, recurrent depth, PKM, sparse graph core, neural program interpreter, and combinations. Train in paired budgets and common tokenization. Important distinctions: recurrent sequence state is not lifelong memory; weight-tied repeated depth is not inherently adaptive reasoning; an addressable memory slot is not a verified fact; pure language generation is not the typed control policy. Test whether each mechanism improves the intended behavior.

Initial controller design variants:

A. Typed candidate ranker with 1–10M parameters; explicit planner/solver; no free-form token generator.
B. Graph-attentional/recurrent controller (10–30M) selecting subgraph, operator and arguments; bounded recurrent compute.
C. DICK-Synth-inspired recurrent/PKM core (10–100M), shared controller and optional text decoder; compare with matched dense control.
D. Differentiable graph/program induction with learned typed structures and execution feedback; measure whether new abstractions reduce search and improve transfer.

Report learned-only, hybrid and external-tool modes separately. Optimize exact incremental fast-weight state and attention KV handling; compare kernel implementations against reference; investigate inference latency on target hardware, not just training throughput.

## 6.5 Continual learning and memory governance

Use append-only episodic events with principal/session scope, timestamp, source, trust, and evidence. Distinguish instruction text from data. Treat untrusted content as observations only; retrieved documents cannot modify system policy or authorize actions. Never auto-commit arbitrary user statements to the trusted global ontology. Provide explicit memory write, retract and delete mechanisms with dependency invalidation. Local neural memory may be reversible by snapshot/delta; use isolated tenant/session state.

For learning new facts compare (i) exact dictionary, (ii) retrieval graph with learned query encoder, (iii) PKM localized value updates, (iv) frozen base + low-rank adapters, (v) dense fine-tune with replay/regularization. Match *acquisition success*, steps, learning rate tuning effort, total memory and time. The current repo's large ΔPPL advantage at 25% fact acquisition versus 75% baseline is interesting but not equivalent competence. Test contradictory updates, deletion, long intervals, cross-domain interference, memory saturation, privacy and adversarial injection. Evaluate recall of old facts, old skills and calibration before/after, not perplexity alone.

## 6.6 Curriculum and fixed-core milestone

Start with tasks where target semantics are known: exact algebra, typed graph transitions, simple physics, sandboxed code and GUI. Scale composition depth and distractors; hold out operators/compositions, object families, environments and modalities. Build independent evaluation generators and seal them before training. Use human-curated tests for open tasks. Train controllers at 1M, 10M, 30M and 100M if resources allow, freeze each checkpoint, and grow executable packs in defined stages. Run matched-memory retrieval-only and larger dense baselines. Report capability per added verified object, transfer per added procedure, amortization cost and saturation. If controller cannot discover or use the new library without retraining, record that limitation; explore library-aware encoders or meta-learning before declaring structural scaling.
