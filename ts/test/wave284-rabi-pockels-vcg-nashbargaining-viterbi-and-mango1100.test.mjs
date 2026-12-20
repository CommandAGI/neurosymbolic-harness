import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 284.1 (HISTORIC 1,100TH TYPESCRIPT TEST MILESTONE!!): Rabi Detuned Frequency (#515) & Pockels Half-Wave Voltage (#516)", async () => {
  const engRb = new EpistemicComprehensionEngine();
  const rRb = await engRb.ingest(
    "A coherently-driven Rabi superconducting transmon qubit has resonant Rabi rate 6 MHz and laser-microwave detuning 8 MHz. Rabi generalized flopping frequency is 13.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rRb.verdict, "UNDERSTOOD");
  assert.match(rRb.markdownSummary, /\b10\b/);
  assert.equal((await engRb.tryResolveClarificationAsync("Rabi generalized flopping frequency is 10"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engRb.tryAnswerFollowUp("What is the Rabi peak excited-state population?")?.answer ?? "", /\*\*0\.36\*\*/);

  const engPk = new EpistemicComprehensionEngine();
  const rPk = await engPk.ingest(
    "A transverse Pockels lithium-niobate modulator crystal has optical wavelength 1500 nm, electrode gap 2 mm, cubed-index electro-optic product 0.25, and interaction crystal length 30 mm. Pockels half-wave voltage is 275.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rPk.verdict, "UNDERSTOOD");
  assert.match(rPk.markdownSummary, /200/);
  assert.equal((await engPk.tryResolveClarificationAsync("Pockels half-wave voltage is 200"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engPk.tryAnswerFollowUp("What is the Pockels half-wave voltage-length product?")?.answer ?? "", /\*\*6000 V\*mm\*\*/);
});

test("Wave 284.2: Vickrey-Clarke-Groves (VCG) Truthfulness & Nash Bargaining Solution + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(
    planner.proveMathGoal("prove the Vickrey-Clarke-Groves dominant-strategy truthful mechanism theorem").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the VCG theorem always achieves strict ex-post budget balance").verdict,
    "FALSIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Nash's axiomatic bargaining solution theorem").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Nash's bargaining solution theorem holds without convexity of the utility set").verdict,
    "FALSIFIED",
  );
});

test("Wave 284.3: Multi-Turn ViterbiHmmDecoder -> verify_viterbi_exact_map_path_against_exhaustive in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `ViterbiHmmDecoder` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_viterbi_log_space_hmm_map_decoder");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_viterbi_exact_map_path_against_exhaustive()` to ViterbiHmmDecoder",
    history: [
      { role: "user", text: "implement ViterbiHmmDecoder" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_viterbi_exhaustive_map_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_viterbi_exact_map_path_against_exhaustive() is True`], { timeout: 4000 });
});

test("Wave 284.4: tcp_keepalive_intvl, PostgreSQL min_parallel_table_scan_size, Mango Optimizer & Direct Calculators", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does Linux `tcp_keepalive_intvl` space dead-peer TCP keepalive probes?", history: [] })?.route,
    "discourse:systems_linux_tcp_keepalive_intvl_dead_peer_probe_spacing",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `min_parallel_table_scan_size` scale worker counts logarithmically?", history: [] })?.route,
    "discourse:db_postgres_min_parallel_table_scan_size_logarithmic_worker_cap",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `Mango optimizer` pair Newton-Schulz orthogonalization with adaptive norm scaling?", history: [] })?.route,
    "discourse:ml_mango_momentum_orthogonalized_adaptive_norm_scaling_llm",
  );
  const rb = tryGeneralCognition(
    "Compute Rabi generalized flopping frequency for Rabi rate 6 MHz and detuning 8 MHz",
  );
  assert.equal(rb?.route, "general:rabi_generalized_frequency");
  assert.match(rb?.answer ?? "", /\*\*10 MHz\*\*/);
  const pk = tryGeneralCognition(
    "Compute Pockels half-wave voltage for wavelength 1500 nm, electrode gap 2 mm, electro-optic product 0.25, and crystal length 30 mm",
  );
  assert.equal(pk?.route, "general:pockels_half_wave_voltage");
  assert.match(pk?.answer ?? "", /\*\*200 V\*\*/);
});
