import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 288.1: Minnaert Bubble Frequency (#523) & Step-Index Fiber Numerical Aperture (#524)", async () => {
  const engMn = new EpistemicComprehensionEngine();
  const rMn = await engMn.ingest(
    "A submerged Minnaert cavitating microbubble has Minnaert prefactor 0.16, polytropic pressure-density ratio 225, and equilibrium bubble radius 0.4 mm. Minnaert bubble resonance frequency is 9.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rMn.verdict, "UNDERSTOOD");
  assert.match(rMn.markdownSummary, /\b6\b/);
  assert.equal((await engMn.tryResolveClarificationAsync("Minnaert bubble resonance frequency is 6"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engMn.tryAnswerFollowUp("What is the Minnaert frequency-radius invariant?")?.answer ?? "", /\*\*2\.4\*\*/);

  const engNa = new EpistemicComprehensionEngine();
  const rNa = await engNa.ingest(
    "A step-index silica telecom fiber has core refractive index 1.5 and cladding refractive index 1.2. Step-index numerical aperture is 1.35.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rNa.verdict, "UNDERSTOOD");
  assert.match(rNa.markdownSummary, /0\.9/);
  assert.equal((await engNa.tryResolveClarificationAsync("Step-index numerical aperture is 0.9"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engNa.tryAnswerFollowUp("What is the step-index relative index-squared contrast?")?.answer ?? "", /\*\*0\.18\*\*/);
});

test("Wave 288.2: Zermelo's Backward-Induction Theorem & Kuhn's Perfect-Recall Equivalence Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(
    planner.proveMathGoal("prove Zermelo's backward-induction theorem for finite perfect-information games").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Zermelo's theorem holds for simultaneous-move imperfect-information games").verdict,
    "FALSIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Kuhn's perfect-recall theorem on behavioral strategies").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Kuhn's equivalence theorem holds without perfect recall").verdict,
    "FALSIFIED",
  );
});

test("Wave 288.3: Multi-Turn SmithWatermanLocalAligner -> verify_smith_waterman_local_motif_recovery in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `SmithWatermanLocalAligner` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_smith_waterman_zero_floored_local_alignment");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_smith_waterman_local_motif_recovery()` to SmithWatermanLocalAligner",
    history: [
      { role: "user", text: "implement SmithWatermanLocalAligner" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_smith_waterman_conserved_motif_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_smith_waterman_local_motif_recovery() is True`], { timeout: 4000 });
});

test("Wave 288.4: tcp_ecn_fallback, PostgreSQL vacuum_cost_page_dirty, GaLore 2 & Direct Calculators", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does Linux `tcp_ecn_fallback` rescue SYN packets dropped by broken middleboxes?", history: [] })?.route,
    "discourse:systems_linux_tcp_ecn_fallback_middlebox_syn_ece_blackhole",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `vacuum_cost_page_dirty` throttle autovacuum WAL write amplification?", history: [] })?.route,
    "discourse:db_postgres_vacuum_cost_page_dirty_wal_checkpoint_amplification",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `GaLore 2` replace full SVD stalls with fast randomized subspace updates?", history: [] })?.route,
    "discourse:ml_galore2_fast_randomized_svd_fsdp_subspace_pretraining",
  );
  const mn = tryGeneralCognition(
    "Compute Minnaert bubble resonance frequency for Minnaert prefactor 0.16, pressure-density ratio 225, and bubble radius 0.4 mm",
  );
  assert.equal(mn?.route, "general:minnaert_bubble_frequency");
  assert.match(mn?.answer ?? "", /\*\*6 kHz\*\*/);
  const na = tryGeneralCognition(
    "Compute step-index numerical aperture for core refractive index 1.5 and cladding refractive index 1.2",
  );
  assert.equal(na?.route, "general:step_index_numerical_aperture");
  assert.match(na?.answer ?? "", /\*\*0\.9\*\*/);
});
