# 10 — Domain proving grounds and transfer tests

## Why multiple domains

The architecture should be reusable across intellectual, technological and embodied tasks, but different domains expose different bottlenecks. Begin with controlled slices that exercise the same core contracts, then broaden complexity. Every domain needs explicit observations, actions, representation, ground truth, source scope, independent verifier, baselines and cost accounting. Below are proposed benchmark designs, not existing results.

## A. Formal mathematics and algorithms

**Representation:** typed expression ASTs, exact numbers, formal theorem declarations, proof DAG, constraints, reusable tactics and algorithms. **Tasks:** normalize expressions, solve arithmetic and finite logic, verify programs/invariants, construct short proofs, synthesize functions from examples, prove novel compositions of library lemmas. **Checks:** independent exact arithmetic, Lean/SMT certificate validation where appropriate, reference execution on hidden test cases. Do not accept a proof of a different proposition or arbitrary axioms. **Transfer:** new domains, theorem families, expressions, increased compositional depth; report search and proof-check cost. **Baseline:** CAS/prover alone, learned-only model, model with same prover, enumerative synthesis. A proof may be tiny, search expensive; measure both.

## B. Physics and engineering

**Representation:** quantities with dimensions, frame transforms, state/transition models, constraints, boundary conditions, materials, uncertainty, executable solvers and surrogates. **Tasks:** pendulum period, spring response, projectile, RC circuit, coupled oscillator, modal acoustics, mechanical leverage, collision feasibility. **Checks:** closed-form reference where possible, independently implemented convergent numerical reference, measurements where available. **Transfer:** new parameters, boundary conditions, excitation frequencies, damping, nonlinear regime. Test cases outside surrogate guard. **Baseline:** direct numerical solver, hand-selected approximation, learned-only predictor, learned selector with same models. Evaluate error vs actual compute and uncertainty calibration. Never infer correctness of a real physical model merely from a derivation or simulation.

## C. Chemistry and biology

Start with conservation, stoichiometry, molecular graph queries, reaction balancing and small SBML models rather than trying to derive chemistry from speculative geometry. **Representation:** identifiers, chemical formulas, molecular graphs, reaction network with rate laws, units, species/context and parameters. **Checks:** mass/charge balance when applicable, reference solvers, source versions and published trajectories. **Transfer:** new reactions, organisms, initial conditions; distinguish equilibrium and kinetic assumptions. **Baseline:** exact graph/stoichiometric solver and mechanistic model reference. Later test hierarchical regulatory networks and uncertainty. Biological complexity includes contingent historical information; do not assume minimal axioms predict all species or individual states.

## D. Natural language and social/institutional knowledge

**Representation:** sense IDs, entity links, semantic roles, scope/time/context, dialogue state, goals, attributed claims and evidence. **Tasks:** paraphrase grounding, ambiguous reference resolution, extracting typed requests, generating truthful grounded explanations, contradictory statements, rule applicability. **Checks:** independent annotated cases and executable semantics where possible; human evaluation for open-ended language quality. **Transfer:** novel wording, languages, domains, unseen combinations, ambiguous or insufficient evidence. **Baseline:** conventional retrieval-augmented model with same source access. Treat social rules as contingent and jurisdiction/time-specific; do not claim formal certainty of beliefs, motives, law or cultural conventions. Refuse unsupported inference about private mental states. The goal is functional semantic grounding, not proof of a universal theory of consciousness.

## E. Software engineering

**Representation:** repository graph (files, AST nodes, symbols, references, dependencies, tests, build configs), task scope, typed patch program, invariants, observed test outputs. **Tasks:** local bug fix, implement new function, refactor preserving interface, cross-file feature, regression debugging, new library usage, multi-step change. **Checks:** compile, typecheck, independent hidden tests, review diff, sandbox execution, no changes to tests to fake success. **Transfer:** held-out repositories, languages, architectures and novel dependencies; use temporal/repository splits to reduce contamination. **Baseline:** grep/AST/IDE tools + dense controller, conventional agent with same tools, deterministic refactoring tool. Measure cost per correct patch, retrieval volume, invalid patch rate, test overhead, human intervention. An executable program library can reduce repeated synthesis; it cannot magically infer missing requirements.

## F. ComputaCo / computer use

Use a staged sandbox rather than relying on a single privileged simulator state. Three distinct tracks:

1. **Structured:** provide permitted UI tree/semantic observations. Evaluate typed grounding, planning, recovery and end-state success. Structured actions may be valid in this track, but not pixel-only or embodied tracks.
2. **Visual:** observations restricted to screenshots and documented sensors; actions to keyboard/mouse events. No hidden DOM, app DB, task success flags or oracle identifiers to the policy. Compare vision grounding and incremental belief graph vs repeated screenshot inference.
3. **Physical embodiment:** robot camera, tactile/proprioception/audio where available; only physically possible motor commands. Device events must arise from contact and transduction (e.g. key displacement, mouse motion). Separate evaluator access to simulator state.

Tasks: save document, fill form, find information, edit spreadsheet, debug code, issue-tracker and chat workflow, unfamiliar layout, error recovery, multi-app task. Assess success by independent application state or observation; audit permissions. Randomize layouts, fonts, colors, latency, overlays, dialogs and distractions. Hold out app families and task compositions. Replay trajectories and record observations/actions with versioned schemas. A world model trained with full state may be used as teacher/reference, but the policy must not access it at evaluation. Integrate only through explicit adapters to existing product APIs, inspect actual contracts first.

## G. Embodied intellectual and dexterous work

Use `CommandAGI/embodied-computer-world` as a candidate physical proving ground, not an assumed validated simulator. Its documented robot/camera/contact/peripheral realism requires separate audit. Build tasks around keyboard, mouse, written exams, piano, drawing and mechanical tools; attach bridge objects for interaction, transduction and sensing. Validate no teleportation, impossible grasps, self-collision shortcuts, or hidden state mutation; use measured physical traces and real robot transfer when feasible. Follow a ladder: isolated contact mechanics → single key/pen stroke → multi-step action → combined intellectual task. Baselines: hand-designed controller, learned policy with same observations, oracle-state policy separately labeled. Score physically valid success, precision, timing, energy, recoveries, and generalization across object/robot families.

For writing, evaluation reads actual rendered/deposited marks, not intended text. For music, note events must result from modeled instrument mechanics and acoustic output; use original or authorized scores. For manipulation, verify contact constraints and task state independently. High visual fidelity is not physical fidelity; reduced-order models can be legitimate when validated at task-relevant resolution.

## H. Scientific reasoning and research

**Representation:** hypotheses, assumptions, causal models, evidence, experiment designs, observations, proof/measurement records and counterexamples. **Tasks:** choose discriminating experiments, infer parameters, propose mechanism, identify invalid inference, compare theories, revise belief after contradictory data. **Checks:** known synthetic causal ground truth and independent experimental or mathematical verification, followed by held-out real scientific cases. **Transfer:** new mechanisms and intervention regimes. Reward useful falsifiable hypotheses and correct uncertainty, not plausible prose. Do not grant a generated paper truth status because it contains formal notation.

## Integration milestone

A single typed runtime and controller should solve held-out tasks spanning algebra, physics and a sandboxed computer workflow using the same operator/bridge/evidence semantics. Demonstrate cross-domain reuse: e.g. constraint solving and bounded search shared by algebra, mechanical fitting and GUI planning; identity tracking and pre/postcondition verification shared by robotics and software. Then freeze the controller and add a new domain pack, measure genuine zero/few-shot ability to use its operators. Report what is shared, what needs new encoders, what was imported, and what was learned. Do not claim cross-domain competence merely because several separate handcrafted demos exist.
