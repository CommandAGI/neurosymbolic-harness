# 03 — Reference architecture and cognitive intermediate representation

## 3.1 Architectural contract

The primary unit is not a token or an embedding but a **typed executable knowledge object**. Neural tensors are first-class values and may be used wherever useful; symbolic representations are not a prohibition against neural computation. Keep representation semantics independent of the inference implementation.

```mermaid
flowchart TD
  X[Language, sensors, digital state, task] --> E[Grounding encoders]
  E --> W[Versioned belief / world graph]
  K[Trusted knowledge packs] --> W
  W --> C[Learned cognitive controller]
  C --> P[Typed plan / program IR]
  P --> R[Budgeted runtime / graph scheduler]
  R --> S[Solvers, neural kernels, procedures, tools]
  S --> V[Verification / measurement / observation]
  V --> W
  V --> L[Experience and candidate library]
  L --> A[Abstraction compiler + bridge learner]
  A --> G[Admission gates]
  G --> K
```

The diagram describes a target architecture, not the current implementation. The controller consumes a bounded task-specific view and proposes a typed program or action, not an unbounded string of commands. Runtime execution produces evidence and observed state deltas. A proposal is not automatically a fact. Admit reusable knowledge only via the governance protocol in 07.

## 3.2 Foundational algebra (initial, deliberately small)

Select a minimal practical typed core rather than insisting on a mathematically smallest foundation. Start with algebraic data types, products/sums, parametric polymorphism, binding, application, recursion with explicit resource bounds, equality, predicates, finite quantification, graph constructors, tensor operations and effects. Treat dependent typing/refinement as optional extensions backed by a proof checker. Lean/mathlib remains a formal source and certificate checker, not the required runtime for every operation.

| Family | Core operations / values | Notes |
|---|---|---|
| data | Bool, Int, Rational, Float, Interval, Distribution, String, Bytes, Enum | arbitrary-precision exact numerics where required; represent float error |
| structure | product, sum, list, map, set, graph, hyperedge, tensor, record | explicit arity, shape, ordering, identity |
| computation | let, var, lambda, apply, map, fold, bounded loop, branch, match | total/pure subset; bounded partial functions as explicit effects |
| logic | Eq, And, Or, Not, Implies, Forall, Exists, derivation | quantifier scope and assumptions; unknown ≠ false |
| quantities | dimension vector, unit, conversion, uncertainty | exact conversion factors when available |
| space/time | frame, coordinate, transform, time interval, order, event | frame composition checks, timestamp and clock domain |
| dynamics | state, transition, observation, intervention, invariant | executable deterministic/stochastic functions |
| action | capability, preconditions, effects, observation, compensation | authorized effects only; never infer authorization from a plan |
| abstraction | projection, refinement, quotient, embedding, model selector | explicit validity and error |

Derived constructs (e.g. group, field, differentiable manifold, finite-state machine, causal DAG, workflow, skill, material, organization) are definitions built on the core or imported with an interpretable interface. New primitives should justify their addition through coverage, reduction of complexity or hardware efficiency. Avoid collapsing all numeric operations into predicate strings or forcing all data through graph nodes.

## 3.3 Four graphs with explicit boundaries

- **Definition graph:** content-addressed immutable types, concepts, equations, procedures, models, proofs, bridges and references. Cycles allowed only when semantics supports recursion/fixed points; imports are version-pinned.
- **Claim graph:** propositions and contextual evidence. A claim is not the same as its subject. Multiple sources may support or oppose a claim. Track dependencies and revocation. Contradictions remain explicit and scoped.
- **Belief/world graph:** agent-specific, time-indexed observed and inferred state, hypotheses, uncertainty, object tracks, identity and provenance. Distinguish simulator oracle from policy-visible state.
- **Execution graph:** ephemeral typed dataflow, control-flow and effect dependencies, with incremental update, budget and trace. Values can be references to persistent objects rather than copying them.

Reuse OmniGraph encoders/adapters where they are accurate; do not force the existing JS node object to serve as the on-disk format, proof term language and hot tensor representation simultaneously. Provide lossless mappings among representations or document deliberate lossy projections.

### Data layout

Each durable object has a stable logical ID and immutable revision (content hash). Canonical serialization must specify UTF-8, ordering, number encoding, units, null/unknown distinction, and hash version. Use a specified canonical JSON profile or canonical CBOR; restrict exact numerics to tagged integers/rationals, avoiding unstable platform floating-point strings. Keep large tensors and source files in content-addressed blobs. Packed runtime IDs can be uint32 local handles; map them to stable references at boundaries. Maintain forward/reverse indexes by predicate, object type, scope, time and relation. Store truth-maintenance justifications in append-only records.

## 3.4 Knowledge object contract

A concept is a typed symbol with definitions, aliases, constraints, representation schemes and known relations, not a single embedding. An operator is a callable transition or inference rule with typed signature and assumptions; a bridge is a mapping between representational domains; a claim is a proposition with evidence; a model is a state space and generative dynamics; a skill is a closed-loop controller with termination and safety. They may share schema infrastructure but should not be conflated.

```ts
// Illustrative TS contracts, not existing APIs.
type Ref = { id: string; revision: string };
type Evidence = { kind: 'proof' | 'measurement' | 'source' | 'test' | 'hypothesis'; locator: string; hash?: string };
type Budget = { wallMs: number; maxSteps: number; maxBytes: number; maxSearchNodes: number; maxToolCalls: number };
type Outcome<T> =
  | { kind: 'ok'; value: T; evidence: Evidence[]; trace: Ref; cost: Cost }
  | { kind: 'unknown' | 'invalid' | 'out_of_budget' | 'denied' | 'failed'; reason: string; trace: Ref; cost: Cost };
interface Cost { wallMs: number; neuralFlopsEstimated?: number; bytesRead?: number; peakBytes?: number; toolCalls: number; }
interface Operator<I,O> {
  definition: Ref;
  inputType: Ref;
  outputType: Ref;
  check(input: I, context: Context): CheckResult;
  execute(input: I, context: Context, budget: Budget): Promise<Outcome<O>>;
}
interface Bridge<X,Z> {
  source: Ref; target: Ref;
  project(x: X, context: Context): Outcome<Z>;
  refine(z: Z, evidence: Evidence[], context: Context): Outcome<Distribution<X>>;
  // refinement need not be an inverse: abstraction is generally many-to-one.
}
```

`Context`, `CheckResult` and `Distribution` are to be specified in the implementation PR; the JSON schemas in the dossier cover record shape, not these full runtime types. The typed execution contract should define errors, cancellation and deterministic replay semantics before coding adapters. Use distinct outcomes for invalid preconditions, missing evidence, rejected proofs and exhausted budget.

## 3.5 Controller and plan representation

The controller is trained to select operations, bind arguments, allocate search/computation, choose an abstraction, request observations, and recognize failure. It may emit a constrained program DSL or score legal typed candidates. A syntax- and type-constrained decoder reduces invalid actions; do not hide failures by silently replacing invalid outputs with hardcoded correct answers. Evaluate raw controller choices, valid-plan rate, recovery, and eventual outcomes separately. Recurrent loops can enable variable computation, but use explicit budget/halting and compare against equal-FLOP controls. Program proposal, plan scoring and verification may use different models to avoid circularity.

A plan includes goal, typed input refs, dependencies, operator invocations, expected pre/postconditions, permission scopes, estimated cost, maximum allowed uncertainty, failure branches, and verification. A solver receives bounded local state. A plan can revise itself based on observations; preserve the trace of actual effects. Irreversible actions require separate policy/permission gates; dry runs do not imply authorization. Keep model proposals untrusted even when confidence is high.

## 3.6 One executable vertical slice: pendulum query

Question: estimate period of a 1 m simple pendulum at 10 degrees and standard gravity. Ground `pendulum`, `length`, `angle`, `gravity` into typed quantities. Retrieve ideal simple-pendulum dynamics and the small-angle bridge. Check assumptions (point mass, massless rigid link, uniform g, negligible damping, angle within declared guard). Convert angle to radians; calculate `T0=2π sqrt(L/g)`; for higher accuracy use the elliptic-integral exact model or integrate the ODE. Attach error estimate and source/evidence. If the user asks for a damped or driven pendulum, switch to a different model rather than applying the same bridge outside its domain. If a length is missing, request it or output a symbolic expression. The claim that a real pendulum matches the ideal model requires empirical evidence, not just a mathematical proof.

This exercise connects language, concepts, numerical execution, cross-resolution bridge, validity and verification in one small task. `examples/` contains illustrative records. The same pipeline should operate on code, interfaces, and robot actions. A demonstration that simply detects the string “pendulum” and prints a formula does not pass.

## 3.7 Architecture boundaries and migration

Keep a small trusted symbolic/runtime core and explicit adapters to Python ML, native kernels, Lean/SMT, simulation, tool APIs and storage. Favor functional pure semantics for operations that do not mutate state; effects must go through a capability registry. Use deterministic stable IDs, typed shape checks, bounded evaluation and cancellation. Maintain interoperability between Python and TypeScript via versioned schemas and golden traces; binary packed storage is an optimization of those semantics, not a separate truth.

Do not rewrite the repo wholesale before regression tests. Implement new capabilities beside existing ones, use adapters for existing motifs and graph encoders, and retire duplicated paths only after parity and evidence. See 11 for workstreams and dependency gates.
