import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 305.1: Darcy Porous Discharge (#557) & Kozeny-Carman Bed Permeability (#558)", async () => {
  const engDp = new EpistemicComprehensionEngine();
  const rDp = await engDp.ingest(
    "A saturated Darcy sandstone aquifer core has permeability-area-over-viscosity factor 0.05, pressure drop 120 kPa, and core length 1.5 m. Darcy porous discharge is 6.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rDp.verdict, "UNDERSTOOD");
  assert.match(rDp.markdownSummary, /\b4\b/);
  assert.equal((await engDp.tryResolveClarificationAsync("Darcy porous discharge is 4"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engDp.tryAnswerFollowUp("What is the Darcy hydraulic pressure gradient?")?.answer ?? "", /\*\*80 kPa\/m\*\*/);

  const engKc = new EpistemicComprehensionEngine();
  const rKc = await engKc.ingest(
    "A monodisperse Kozeny-Carman glass-bead column has grain diameter squared 36 um2, cubed porosity 0.08, and Kozeny denominator 1.44. Kozeny-Carman bed permeability is 3.8.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rKc.verdict, "UNDERSTOOD");
  assert.match(rKc.markdownSummary, /\b2\b/);
  assert.equal((await engKc.tryResolveClarificationAsync("Kozeny-Carman bed permeability is 2"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engKc.tryAnswerFollowUp("What is the Kozeny-Carman porosity-diameter product?")?.answer ?? "", /\*\*2\.88 um2\*\*/);
});

test("Wave 305.2: Shannon's Noisy-Channel Coding Theorem & Shannon's Noiseless Source-Coding Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("Prove Shannon's noisy-channel coding theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("Prove Shannon's noisy-channel theorem shows feedback strictly increases DMC capacity").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("Prove Shannon's noiseless source-coding theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("Prove Shannon's noiseless source-coding theorem gives a prefix-free binary code strictly below Shannon entropy").verdict,
    "FALSIFIED",
  );
});

test("Wave 305.3: Multi-Turn HammingSecded7484Codec -> verify_secded_single_error_fix_and_double_error_detect in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "Implement `HammingSecded7484Codec` in Python", history: [] });
  assert.ok(t1?.handled && t1.pythonCodeToVerify);
  const t2 = tryMultiTurnDiscourse({
    prompt: "Add `verify_secded_single_error_fix_and_double_error_detect()` to HammingSecded7484Codec",
    history: [
      { role: "user", text: "Implement `HammingSecded7484Codec` in Python" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2?.handled && t2.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { stdio: "pipe" });
});

test("Wave 305.4: tcp_base_mss, PostgreSQL archive_timeout, Coconut Continuous Thought & Direct Calculators", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does Linux `tcp_base_mss` set a fallback floor for PLPMTUD?", history: [] })?.route,
    "discourse:systems_linux_tcp_base_mss_rfc4821_plpmtud_blackhole_floor",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does PostgreSQL `archive_timeout` bound disaster-recovery RPO?", history: [] })?.route,
    "discourse:db_postgres_archive_timeout_rpo_forced_wal_segment_switch",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does `coconut_continuous_thought` superpose latent search branches?", history: [] })?.route,
    "discourse:ml_coconut_chain_of_continuous_thought_latent_bfs_reasoning",
  );
  assert.match(
    tryGeneralCognition("Compute Darcy porous discharge for permeability-area-over-viscosity factor 0.05, pressure drop 120 kPa, and core length 1.5 m")?.answer ?? "",
    /\*\*4\*\*/,
  );
  assert.match(
    tryGeneralCognition("Compute Kozeny-Carman bed permeability for grain diameter squared 36 um2, cubed porosity 0.08, and Kozeny denominator 1.44")?.answer ?? "",
    /\*\*2 um2\*\*/,
  );
});
