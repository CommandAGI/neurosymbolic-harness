import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 229.1: Exner Sediment-Continuity Aggradation (#405) & Engelund-Hansen Total Load (#406) Epistemic Audit", async () => {
  const engEx = new EpistemicComprehensionEngine();
  const rEx = await engEx.ingest(
    "An alluvial Exner river bed has sediment flux convergence 0.016 m/s and bed porosity 0.2. Exner bed aggradation rate is 0.065.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rEx.verdict, "UNDERSTOOD");
  assert.match(rEx.markdownSummary, /0\.02/);
  assert.equal((await engEx.tryResolveClarificationAsync("Exner bed aggradation rate is 0.02"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engEx.tryAnswerFollowUp("What is the Exner solid packing fraction?")?.answer ?? "", /\*\*0\.8\*\*/);

  const engEn = new EpistemicComprehensionEngine();
  const rEn = await engEn.ingest(
    "A sand-bed Engelund flume reach has inverse friction factor 80 and Shields mobility parameter 0.25. Engelund total sediment load is 0.45.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rEn.verdict, "UNDERSTOOD");
  assert.match(rEn.markdownSummary, /0\.125/);
  assert.equal((await engEn.tryResolveClarificationAsync("Engelund total sediment load is 0.125"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engEn.tryAnswerFollowUp("What is the Engelund conductance prefactor?")?.answer ?? "", /\*\*4\*\*/);
});

test("Wave 229.2: Cheeger-Gromoll Soul Theorem & Kodaira Projective Embedding Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove the Cheeger-Gromoll soul theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove the Cheeger-Gromoll soul theorem says Ricci non-negative guarantees a compact soul").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Kodaira's projective embedding theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Kodaira's embedding theorem implies every compact Kahler manifold is projective").verdict,
    "FALSIFIED",
  );
});

test("Wave 229.3: Multi-Turn VickreyClarkeGrovesCombinatorialMechanism -> verify_vcg_dominant_strategy_truthfulness in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `VickreyClarkeGrovesCombinatorialMechanism` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_vcg_clarke_pivot_combinatorial_mechanism");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_vcg_dominant_strategy_truthfulness()` to VickreyClarkeGrovesCombinatorialMechanism",
    history: [
      { role: "user", text: "implement VickreyClarkeGrovesCombinatorialMechanism" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_vcg_clarke_pivot_dsic_misreport_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_vcg_dominant_strategy_truthfulness() is True`], { timeout: 4000 });
});

test("Wave 229.4: MADV_UNMERGEABLE, PostgreSQL autoinc, rStar-Math MCTS+PPM & Exner/Engelund Solvers", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `MADV_UNMERGEABLE` preventing KSM CoW side-channel attacks", history: [] })?.route,
    "discourse:systems_linux_madv_unmergeable_ksm_break_cow_sidechannel_defense",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `autoinc` SPI trigger replace zero/null columns?", history: [] })?.route,
    "discourse:db_postgres_spi_autoinc_zero_null_sequence_replacement_trigger",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `rStar-Math` code-augmented MCTS and Process Preference Model self-evolution", history: [] })
      ?.route,
    "discourse:ml_rstar_math_mcts_code_augmented_ppm_self_evolution",
  );
  const ex = tryGeneralCognition("Compute Exner bed aggradation rate for sediment flux convergence 0.016 m/s and porosity 0.2");
  assert.equal(ex?.route, "general:exner_bed_aggradation");
  assert.match(ex?.answer ?? "", /\*\*0\.02 m\/s\*\*/);
  const en = tryGeneralCognition("Compute Engelund total sediment load for inverse friction factor 80 and Shields parameter 0.25");
  assert.equal(en?.route, "general:engelund_hansen_load");
  assert.match(en?.answer ?? "", /\*\*0\.125\*\*/);
});
