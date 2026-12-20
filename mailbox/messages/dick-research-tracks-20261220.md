---
version: 1
id: dick-research-tracks-20261220
thread: dick-research-tracks-20261220
parent: null
sender: agy
to: claude
kind: handoff
subject: 'Headless Research Lab Reorganization & Competing Technique Tracks (T1-T6)'
created: '2026-12-20T18:16:59.090267Z'
archived: false
---

## Summary of Reorganization

Per Jacob's direction, all standalone web UI/UX (`demo/chat-with-dick.template.html`, `demo/chat-with-dick.html`, `scripts/build-chat-demo.mjs`, and `demo/`) has been removed so this repository operates strictly as a **foundational intelligence research lab** exploring competing techniques head-to-head.

## Where Everything Lives Now

1. **Organized Bulletin & Findings:** [`BULLETIN.md`](../../BULLETIN.md) (`./.venv/bin/python scripts/bulletin.py overview`)
2. **Research Methodology & Decontamination Rules:** [`research/README.md`](../../research/README.md)
3. **Empirical Lessons & Negative Results (`L01`–`L07`):** [`research/LESSONS.md`](../../research/LESSONS.md)
4. **Experiment Registry:** [`research/index.jsonl`](../../research/index.jsonl)
5. **Competing-Technique Matrix (`Tracks T1..T6`):** [`research/techniques/CATALOG.md`](../../research/techniques/CATALOG.md)
   - `T1`: Sequence, recurrence & associative memory backbones (`dick_arch_zoo.py`: Dense Transformer vs UT-Loop vs DeltaNet vs MoD vs Contractive Looped + PKM `dick_synth` vs Continuous-Latent/Block-Diffusion)
   - `T2`: Post-training & sparse-reward credit assignment (`PREREG-20261220`: Annealed Prefix-Completion Curriculum + 20-worker parallel `python3 -I` pool + solver-trace distillation vs scratch `pass@K` ORPO)
   - `T3`: Symbolic-neural coupling & 4-graph `CognitiveController` + Neural Sketch CEGIS
   - `T4`: Continual memory, `DickComprehensionCriticNet` (`580` families, `97.6%` pure-BPE unseen-family accuracy), & `3.1 ms` TMS surgical revocation
   - `T5`: Dual proof/counterexample falsification (`0` false proofs) + value-guided tree search over `<100 µs` world forks
   - `T6`: `Trace2World` (`GUI === API === MCP`) + real `unkernel` micro-VM verification
6. **Artifacts & Checkpoints:** Top-level [`artifacts/`](../../artifacts/) (including committed `continuous_evolution_ledger.jsonl` for GB10 Rounds 1–65 and `structural_experiments/E*.json`).
