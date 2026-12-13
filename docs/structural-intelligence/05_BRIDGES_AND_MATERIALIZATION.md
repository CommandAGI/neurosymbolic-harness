# 05 — Inter-layer bridges, causal abstraction and adaptive materialization

## 5.1 Goal

Represent a phenomenon at the cheapest resolution adequate for a query, while retaining the ability to refine it when accuracy, ambiguity or novel interventions demand. A bridge translates among formal models, sensory evidence and action/intent representations. Terminology (noumena/phenomena) is philosophical motivation; the engineering problem is operational: mapping representations to observed behavior and consequences, not assuming direct access to unknowable underlying reality.

Let low-level state X, intervention A, dynamics F, abstract state Z, abstract intervention U, abstraction φ, intervention map ψ and abstract dynamics G satisfy a task-scoped relation:

`d(φ(F(x,a)), G(φ(x), ψ(a))) ≤ ε`

for x and a in a declared domain. For stochastic systems compare distributions with task-appropriate distances, e.g. Wasserstein or total variation where justified, not just point means. Exact commutativity may be proven for a finite or formal model; approximate validity generally requires empirical calibration or analytic bounds. Counterfactuals require extra causal assumptions beyond observational fit. No mapping is automatically invertible: refinement gives a set/distribution of consistent microstates conditional on evidence, not reconstructed truth from a lossy code.

## 5.2 Bridge classes

| Class | Example | Evidence / semantics |
|---|---|---|
| exact structure-preserving | coordinate conversion, group homomorphism, unit conversion | proof or verified algebraic equivalence with domains |
| exact abstraction for task | finite automaton quotient preserving accepting language | equivalence certificate / partition refinement |
| asymptotic / bounded analytic | small-angle pendulum, continuum limit, linearization | assumptions, explicit residual/bound, dimension checks |
| numerical surrogate | reduced-order vibration or fluid model | reference solver, convergence/error statistics, envelope |
| learned perceptual grounding | RGB → GUI element/pose/belief | held-out calibration, ambiguous results and OOD checks |
| learned causal abstraction | contact dynamics → switch-actuation model | intervention pairs, domain randomization, transfer error |
| procedural/temporal | action primitives → skill/options policy | task success, termination, safety, duration, failure handling |
| semantic/contextual | natural-language concept → typed query or institutional rule | disambiguation, context, source evidence; no guaranteed equivalence |
| conjectural | novel physics/cognition correspondence | hypothesis namespace; no trusted promotion without evidence |

A bridge may be implemented by a deterministic program, solver, table, probabilistic model, neural network or composition. The representation contract must not require every bridge to be an embedding transform.

## 5.3 Bridge record and validation protocol

Required: input/output types and model versions; direction; intervention mapping where relevant; executable binding; assumptions and validity guard; uncertainty representation and error metric; proof/test refs; cost profile and hardware; failure and refinement policy; dependencies; status and version. Optional reverse/refinement binding with non-invertibility declared. Track observed coverage (which cases actually tested), temporal horizon and failure modes. `specs/bridge.schema.json` and `examples/pendulum_bridge.json` are draft serialization contracts, not admission certificates.

1. Generate paired reference outcomes from analytic results, higher-fidelity simulator or measured data. Include interventions that distinguish plausible but wrong causal models.
2. Split by regimes, object families, environments and trajectories before fitting. Avoid adjacent time steps from the same trajectory across train/test. Use deterministic seed/versioned generators plus sealed private evaluation.
3. Fit bridge or derive theorem; compute residual/error and cost. Test invariants: units, symmetry, conservation where applicable, precondition sensitivity, boundary behavior, compositional consistency.
4. Calibrate uncertainty and a validity/abstention mechanism on dev, evaluate empirical coverage and selective risk on held-out test. Stress cases intentionally violate assumptions. Never interpret a confidence output as a mathematical bound unless proved.
5. Compare all alternative routes to the same typed output under matched target tolerance. Measure encoder, decoding, solver, transfer, checking, switching and refinement costs. Include failures and fallback.
6. Promote with a signed/versioned validation report. For an empirically fitted bridge, report observed error and domain; do not label it exact. Invalidate bridge when source/target model revision changes unless compatibility is re-established.

## 5.4 Adaptive resolution policy

A query supplies goal, error tolerance/utility, allowed observations, deadline, memory and compute budget. The planner searches representation routes (possibly multi-hop) and selects an executable path whose guard is satisfied and risk acceptable. Cost estimates guide routing but measured actual cost governs evaluation. Use a bounded search over the ontology of models/operators; enumerate candidates by type and capability, prune dominated paths, rank with learned policy. Distinguish epistemic uncertainty (missing knowledge) from aleatoric variability. If model assumptions are unverified, treat validity as unknown.

```
resolve query types and task-relevant observables
retrieve valid candidate representations and paths
estimate each path's cost, risk, guard coverage and available evidence
choose feasible path or return unknown/out-of-budget
execute with step, time, memory and effect limits
verify result and observed residuals
if inadequate: refine state, seek evidence, switch model or abstain
record outcome, actual cost and discrepancy; propose future compilation
```

For chains of Lipschitz-continuous maps with known local error bounds, propagate e_{i+1} ≤ L_i e_i + ε_i; only use the bound when constants and assumptions are established. Otherwise calibrate joint composed error empirically; independence cannot be assumed. Track errors over time, not only one-step. When changing resolution, preserve coordinate frames, units, invariants and consistency with observations. Cache materializations by object revision, parameters, evidence context, numerical precision and backend version. Use lazy evaluation and dependency invalidation.

### Concrete bridge example: pianist and piano

- Intention: perform a score (structured pitch/time/dynamic targets).
- Musical model: note events and timing; cheap prediction of harmonic structure.
- Mechanism: key travel, lever ratio, hammer motion, string tension, dampers, pedal state.
- Acoustic model: modal dynamics, radiation, propagation and microphone response.
- Sensory model: images, tactile contact, audio and proprioception.

To generate a rough score playback, an admitted note-event synthesizer suffices. To assess dexterous robotic execution, the policy must apply physically possible actions and notes must result from verified key/hammer interactions; a MIDI oracle is not an action substitute. To repair the instrument, refine to mechanical and acoustic states; to study material properties, refine further. This is a multi-fidelity modeling choice, not a claim all layers are mathematically reducible in current science. Use CommandAGI/embodied-computer-world as a downstream environment after validating interface semantics (see 10).

## 5.5 Bridge learning objectives

Train φ, G and intervention map where appropriate with supervised reconstruction of task variables, intervention-consistency loss, task loss, compactness and compute cost. For differentiable models use gradients; for symbolic structures use search and verification. One illustrative objective:

`L = L_task + λ_int L_intervention + λ_inv L_invariant + λ_cal L_calibration + λ_size bits(z) + λ_cost C_actual`

Normalize terms, report coefficients, and ablate. Do not enforce reconstruction of irrelevant microstate detail; retain a source ref and refinement policy. Bridge outputs must be typed, not arbitrary text. Learn alternatives from diverse environments and ensure new bridges cannot quietly override admitted ones.

## 5.6 Research targets and acceptance

- Exact commutation tests on finite state machines and algebraic coordinate transforms (zero tolerated logical mismatch).
- Physics: pendulum and modal oscillator; test analytic bridge residual across amplitude, damping and parameter regime; compare cost with a reference integrator.
- GUI: screenshot → UI belief; test unseen themes, layouts, occlusion, fonts and resolutions. Compare against privileged-state oracle separately; never train on test screenshots.
- Cross-scale action: contact→keypress and note event; no hidden direct state writes, verify physical feasibility and observation-only policy.
- Learned multi-domain controller: select bridge type and refine on intervention errors, evaluated on novel compositions rather than known template prompts.

Proposed promotion criteria: exact bridges pass all formal checks; approximate bridges meet a preregistered error/coverage target with uncertainty and valid guard; adaptive routing improves measured end-to-end cost at fixed task accuracy; out-of-domain behavior abstains or refines. Include negative examples, report confidence intervals and the proportion of cases routed to fallback. A shortcut that is only cheaper when its failures are ignored is not a win.
