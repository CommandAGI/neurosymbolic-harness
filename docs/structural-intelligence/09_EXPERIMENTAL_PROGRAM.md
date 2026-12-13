# 09 — Experimental program and evaluation methodology

## 9.1 Central experiment: structural scaling

The primary experiment is **fixed-core capability growth**. Freeze a learned controller at a given checkpoint, then vary the quantity and composition of trusted executable knowledge and induced abstractions. Hold test tasks, tools, available observations and inference budgets constant. Record library construction cost and source exposure. Evaluate a series of increasing pack sizes and increasingly novel task compositions. The controller must use genuinely novel definitions through their interfaces rather than memorize their IDs. A second experiment permits bounded controller adaptation, clearly distinguished from frozen-core runs. This tests whether knowledge and reusable procedures can substitute for some parameter scaling, not whether arbitrary intelligence can be compressed to a predetermined size.

Primary estimands: success delta at fixed core and measured inference cost; cost delta at matched success; slope of held-out capability vs admitted library bytes and independent reusable operators; marginal gain per training FLOP; transfer to new compositions and contexts. Plot uncertainty and identify saturation. If fixed-core competence does not improve, investigate whether the bottleneck is grounding, retrieval, representation, planning, verifier, or controller capacity; do not declare a win by increasing an unreported resource.

## 9.2 Baseline matrix

| ID | System | Purpose |
|---|---|---|
| B0 | exact symbolic reference (no learned controller) | deterministic ceiling/floor and execution cost where applicable |
| B1 | scratch-trained dense GQA/Transformer | neural-only control; same tokenizer, data and compute |
| B2 | recurrent/DeltaNet/PKM native zoo variants | mechanistic architecture controls |
| B3 | dense controller + identical retrieval and solver tools | fair hybrid baseline; controls for extra information |
| B4 | frozen DICK controller + raw facts/text retrieval | isolates value of executable structure |
| B5 | frozen DICK controller + executable imported knowledge | isolates injection effect |
| B6 | B5 + induced abstractions/bridges | isolates discovery and compilation |
| B7 | B6 + controlled neural adaptation | separates library growth from parameter updates |
| B8 | established specialized solver/controller | strongest domain-specific reference |
| B9 | larger contemporary model with equivalent tools | practical upper comparator; report inherited training and unknown costs |

Do not compare a scratch-trained 34M model plus curated proofs against a raw 52M language model and attribute all gain to neural architecture. Include both raw and equal-information hybrid comparisons. A pretrained teacher may be useful for data generation but breaks a from-scratch condition; track its source, queries, cost and exposure. Use strong tuned baselines, same hyperparameter search budget and backend quality. Run multiple seeds (initially ≥3, preferably ≥5 where variance and resources warrant); paired task comparisons and bootstrap or other suitable intervals. Avoid claiming statistically significant differences from single seeds.

## 9.3 Dataset design

- Create independent generators with versioned code, seeds and a task schema. Use separate training, dev, public test and sealed test. A repeated template with changed numerals is not strong compositional generalization.
- Split along primitives, compositions, proof families, object identities, graph topology, program repositories, UI app families, visual themes, robot morphologies, trajectories and difficulty. Document whether each split is interpolation or extrapolation. Hold out independent sources in natural language tests, and check approximate duplication.
- Distinguish **knowledge allowed at inference** from answer leakage. Providing a general theorem/library is legitimate; exposing test-specific answer or trajectory is not. Track what each system can read. Prevent access by evaluated policies to evaluator state, hidden goals, private labels or ground truth simulator fields.
- Reference answers from formal proofs, exact arithmetic, independent code/tests, reference numerical solvers, observable state transitions and human evaluation as appropriate. Avoid circular model-generated ground truth.
- Include adversarial negative cases: impossible goals, contradictory premises, insufficient information, OOD regimes, unit mismatches, unsupported operators, malicious instructions and false certificates.
- Use real held-out tasks as a second track beyond synthetic data. Record task licenses, benchmark version, data rights, scoring and any use of published evaluation items in training.

## 9.4 Mechanistic ablations

Use factorial or targeted matched comparisons; a kitchen-sink model obscures causality. Core factors: graph vs sequence encoding, explicit executable library vs raw retrieval, learned vs deterministic bridge selector, fixed vs variable compute depth, exact vs approximate recurrence, PKM vs dictionary vs adapters, induced vs hand-authored procedures, verification on/off (offline diagnostic only), incremental vs full recompute. Maintain same parameters where possible; otherwise construct iso-FLOP, iso-byte and iso-quality curves. For architecture search, use development validation only; repeated tuning against the final benchmark contaminates it.

| Question | Measure | Failure indication |
|---|---|---|
| Does recurrence improve reasoning? | accuracy vs actual iterations/FLOPs and trained depth | loss of calibration or degradation at deeper loops |
| Does explicit state help? | long retention, intervention tracking, branch correctness | poor OOD, state reset or hidden prefix recompute |
| Does PKM reduce forgetting? | acquisition-matched new/old recall and skill metrics | lower acquisition explains apparent retention |
| Does graph sparsity help? | end-to-end latency/energy, retrieval recall, active edge count | CPU/IO overhead, missed evidence |
| Does a bridge preserve causality? | intervention and multi-step error, coverage | observational fit only |
| Does compiler improve reuse? | marginal storage, cost amortization and novel task success | hardcoded template, poor retrieval or invalid generalization |

### Existing reported results to preserve as baseline (not independently reproduced)

At the Dec 13 commit, the repo reports medium DICK-Synth v2 vs scratch Llama-style: 33.81M vs 51.92M parameters; 53.01 vs 55.49 ID perplexity; 181.39 vs 189.18 OOD perplexity; 12.5% vs 4.2% ID synthetic reasoning; 7.8% vs 7.8% OOD reasoning; 25% vs 75% new fact acquisition; +0.79 vs +600.81 perplexity after adaptation; 6.94 vs 4.62 ms 256-token forward. This is an undertrained, small-sample experiment, not evidence of general intelligence or faster deployment. The research ledger reports early RMM training slowdown and discarded Synth v1. Preserve both negative and positive runs. Inspect the current repository for later changes before reproducing. See 12 for source provenance.

## 9.5 Measurements and resource matching

| Dimension | Required metrics |
|---|---|
| task quality | exact success, partial utility, failure type, valid proof/plan rate, calibration, selective risk |
| generalization | held-out compositions, graph depth, distribution shift, unseen sources/embodiments |
| training | examples, tokens, actual optimizer steps, hyperparameter search, wall time, measured/estimated FLOPs, energy |
| inference | p50/p95 latency, time to first token/action, generation rate, task time, search/verification/tool cost |
| memory | learned active/total params, on-disk library and index size, peak host/device memory, context/state bytes |
| continual learning | new acquisition, retention, old task scores, interference, updates and replay bytes |
| structure | admitted operators, actual invocation counts, reuse, graph density, source/bridge coverage, description length |
| safety/reliability | false accepted proof, invalid action, privilege leak, rollback, abstention, source scope mismatch |

Match total training data and source exposure, model/tokenizer, actual training FLOPs, wall-clock, parameter count and total bytes in separate regimes; not all can be matched simultaneously. Account for retrieval and all tool calls. Compare at common success levels with honest interpolation only within observed ranges. Report training and inference separately; measure energy when sensors are available, otherwise state unavailable. Estimate power-law exponents only across sufficiently broad scales and token budgets; three highly undertrained points are preliminary, not asymptotic evidence. Check confidence intervals and alternative fits with floors/offsets.

## 9.6 Suggested sequencing on the two GB10 systems

Assuming the previously discussed two GB10 nodes are available, one can run architecture controls while the other runs candidate variants or bridge/controller learning. Verify actual capacity, clocks, software and current job ownership first; do not interrupt existing runs. Use isolated run directories, seeds and resource quotas. Start with cheap smoke tests and profiling, then paired experiments; progressively increase budget only if evidence justifies it. Save checkpoints, config, logs, exact metrics, and clean reproduction commands. A proposed scale ladder is 1M/10M/30M/100M learned cores, plus 34M/120M/350M language-model research where resources justify. Token budgets should span a range, not rely on a universal 20 tokens/parameter rule. Use matched data quality and compute; if larger experiments are infeasible, report the limit and rerun smaller ones rather than inventing results.

## 9.7 Evidence gates and reporting

- Smoke: deterministic fixtures, schema/semantic parity, causality and numerical correctness.
- Pilot: paired seed runs; dev-only model selection; task success and total cost. Keep negative results.
- Confirmation: preregister metrics and acceptance thresholds, seal independent tasks, run repeated paired seeds, evaluate all baselines. Report effect sizes and intervals, not just rank.
- Release: independently reproduce, audit evaluator and data contamination, publish artifacts/licenses and a candid scope statement.

All rows in `experiments/matrix.csv` are planned. Experiment records use `specs/experiment.schema.json`; use real measured values or null, never fabricated values. A successful run means passing the *declared* gate under its specified conditions, not proving the entire architecture superior.
