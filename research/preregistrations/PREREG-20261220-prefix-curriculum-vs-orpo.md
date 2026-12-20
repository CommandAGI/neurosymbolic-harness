# PREREG-20261220 — Breaking the Sparse-Reward Horizon: Annealed Prefix-Curriculum + Parallel Sandbox Verification vs. Standard `pass@k` ORPO

- **Date:** `2026-12-20`
- **Track:** `T2.prefix_curriculum` + `T2.trace_distill` vs. `T2.ei_orpo` (`research/techniques/CATALOG.md`)
- **Target Models:** `DICK-large` (`40.89M`), `DICK-medium` (`21.43M`), `DICK-small` (`11.75M`) (`training/dick_arch_zoo.py`, `dick_synth`)
- **Target Compute:** RackSavant NVIDIA GB10 (`119 GiB` unified Grace-Blackwell memory; single-node or dual-node)

---

## 1. Motivation & Baseline Observation

In `artifacts/continuous_evolution_ledger.jsonl` (`Rounds 1–65`), `v2.3` Execution-Verified Expert Iteration + Reference-Free `ORPO` achieved `valPpl = 2.28`, `mbppHeldoutPassAt1 = 70.0%`, and `heldoutEpistemicPassAt1 = 93.33%`, then plateaued for **17 consecutive rounds** at:
- `unseenCodePassAt1 = 5.56%` (`UNSEEN_CLEAN_CODING_BENCH`, 36 strictly uncontaminated multi-step Python tasks)
- `heldoutMathPassAt1 = 6.67%` (60 stem-disjoint multi-step GSM/MetaMath problems)

**Diagnosis (`research/LESSONS.md` L03 & L06):**
1. When full-trajectory `pass@K = 0` on a hard task, zero `(winner, loser)` pairs enter the ORPO buffer for that task family.
2. Serial `python3 -I` subprocess verification limits rollout sample count `K` per 22-minute round.
3. `~87,000` new execution-verified SFT trajectories generated locally (`Waves 84–316`) have not yet been merged into the GB10 replay stream.

---

## 2. Experimental Arms (Matched Model Checkpoints & Matched Wall-Clock / Token Budget)

All arms start from the identical Round-65 promoted checkpoint (`dick_circuit_large.pt`, after syncing any post-Dec-16 GB10 promotion) and evaluate on the **unchanged, strictly decontaminated 4-domain held-out matrix**:

1. **Arm A (`control_orpo_v23`):** Existing pure scratch `pass@K` rollout harvesting + monolithic `ORPO` + `109.6k` updated epistemic SFT replay.
2. **Arm B (`parallel_pool_high_k`):** Arm A + 20-worker pre-forked Grace-ARM `python3 -I` verification pool (`4×` larger rollout budget `K` at matched wall-clock time).
3. **Arm C (`annealed_prefix_curriculum`):** Arm B + **Adaptive Prefix-Completion Curriculum** on *training-split* tasks whose scratch rollout pass rate is `0/K`: sample completions conditioned on `50%` → `25%` → `0%` verified reference prefixes (strictly from the decontaminated training pool, **never** from any held-out evaluation benchmark!), constructing valid `(completed_winner, failed_completion_loser)` ORPO pairs and annealing prefix length to `0%` once `>= 1/K` completions pass.
4. **Arm D (`prefix_plus_solver_trace_distill`):** Arm C + paraphrased execution-trace trajectories synthesized purely from deterministic local `ts/src/` provers/solvers (zero external LLM calls; strict SHA-256 stem & concept-family decontamination against all 4 eval suites).

---

## 3. Primary Metrics & Success / Falsification Criteria

- **Primary Endpoints (10 matched-compute rounds per arm):**
  1. `unseenCodePassAt1` (`greedy T=0`, `python3 -I` isolated assertions on `UNSEEN_CLEAN_CODING_BENCH`)
  2. `heldoutMathPassAt1` (`greedy T=0`, exact final numeric verification on held-out 60-task math split)
  3. Non-regression guards: `mbppHeldoutPassAt1 >= 70.0%`, `heldoutEpistemicPassAt1 >= 93.33%`, `valPpl` non-degraded within `+0.03`.
  4. Systems efficiency: GPU utilization duty cycle (`% time >80% SM busy`) and round wall-clock duration (`seconds/round`).
- **Promotion Criterion:** Promote an arm only if it achieves a strict Pareto improvement (`>= +8.0` percentage-point gain on `unseenCodePassAt1` or `heldoutMathPassAt1` with zero regression beyond tolerance on `mbppHeldoutPassAt1` and `heldoutEpistemicPassAt1`).
- **Falsification Criterion:** If Arm C fails to outperform Arm B (`parallel_pool_high_k`) at matched total tokens/wall-clock, reject prefix-hinted ORPO and pivot directly to step-level `GRPO` (`T2.step_grpo`) + neural sketch induction (`T3.neural_program_inducer`).
