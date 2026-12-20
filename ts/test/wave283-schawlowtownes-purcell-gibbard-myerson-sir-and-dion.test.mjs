import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 283.1: Schawlow-Townes Laser Linewidth (#513) & Purcell Enhancement Factor (#514)", async () => {
  const engSt = new EpistemicComprehensionEngine();
  const rSt = await engSt.ingest(
    "A single-mode Schawlow-Townes distributed-feedback laser has spontaneous emission factor 0.4, cold-cavity linewidth 5 MHz, and coherent output power 2.5 mW. Schawlow-Townes laser linewidth is 7.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rSt.verdict, "UNDERSTOOD");
  assert.match(rSt.markdownSummary, /\b4\b/);
  assert.equal((await engSt.tryResolveClarificationAsync("Schawlow-Townes laser linewidth is 4"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engSt.tryAnswerFollowUp("What is the Schawlow-Townes linewidth-power product?")?.answer ?? "", /\*\*10\*\*/);

  const engPc = new EpistemicComprehensionEngine();
  const rPc = await engPc.ingest(
    "A resonant Purcell photonic-crystal nanocavity has Purcell prefactor 0.25, cavity quality factor 2400, and normalized mode volume 1.5. Purcell enhancement factor is 560.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rPc.verdict, "UNDERSTOOD");
  assert.match(rPc.markdownSummary, /400/);
  assert.equal((await engPc.tryResolveClarificationAsync("Purcell enhancement factor is 400"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engPc.tryAnswerFollowUp("What is the Purcell quality-to-volume ratio?")?.answer ?? "", /\*\*1600\*\*/);
});

test("Wave 283.2: Gibbard-Satterthwaite Theorem & Myerson's Optimal Auction Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(
    planner.proveMathGoal("prove the Gibbard-Satterthwaite strategyproof voting theorem").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Gibbard-Satterthwaite theorem holds on quasilinear monetary transfer domains").verdict,
    "FALSIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Myerson's optimal auction theorem").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Myerson's virtual-valuation theorem works without regularity or ironing").verdict,
    "FALSIFIED",
  );
});

test("Wave 283.3: Multi-Turn ParticleFilterSir -> verify_sir_effective_sample_size_and_tracking in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `ParticleFilterSir` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_particle_filter_sir_systematic_resampling");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_sir_effective_sample_size_and_tracking()` to ParticleFilterSir",
    history: [
      { role: "user", text: "implement ParticleFilterSir" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_particle_filter_ess_systematic_resampling_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_sir_effective_sample_size_and_tracking() is True`], { timeout: 4000 });
});

test("Wave 283.4 (1,096 TS TESTS!): tcp_synack_retries, PostgreSQL parallel_tuple_cost, Dion Optimizer & Direct Calculators", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does Linux `tcp_synack_retries` bound half-open SYN_RECV table residency?", history: [] })?.route,
    "discourse:systems_linux_tcp_synack_retries_half_open_handshake_amplification",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `parallel_tuple_cost` model Gather ring-buffer transfer cost?", history: [] })?.route,
    "discourse:db_postgres_parallel_tuple_cost_shm_mq_gather_ipc_penalty",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `Dion optimizer` scale orthonormalized updates across distributed LLM shards?", history: [] })?.route,
    "discourse:ml_dion_distributed_orthonormalized_low_rank_error_feedback_llm",
  );
  const st = tryGeneralCognition(
    "Compute Schawlow-Townes laser linewidth for emission factor 0.4, cavity linewidth 5 MHz, and output power 2.5 mW",
  );
  assert.equal(st?.route, "general:schawlow_townes_linewidth");
  assert.match(st?.answer ?? "", /\*\*4\*\*/);
  const pc = tryGeneralCognition(
    "Compute Purcell enhancement factor for Purcell prefactor 0.25, quality factor 2400, and mode volume 1.5",
  );
  assert.equal(pc?.route, "general:purcell_enhancement_factor");
  assert.match(pc?.answer ?? "", /\*\*400\*\*/);
});
