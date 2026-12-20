import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 287.1: Eyring Reverberation Time (#521) & Helmholtz Cavity Angular Frequency (#522)", async () => {
  const engEy = new EpistemicComprehensionEngine();
  const rEy = await engEy.ingest(
    "An absorptive Eyring broadcast studio chamber has Eyring constant 0.16, room volume 300 m3, total surface area 200 m2, and log-absorption factor 0.4. Eyring reverberation decay time is 1.15.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rEy.verdict, "UNDERSTOOD");
  assert.match(rEy.markdownSummary, /0\.6/);
  assert.equal((await engEy.tryResolveClarificationAsync("Eyring reverberation decay time is 0.6"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engEy.tryAnswerFollowUp("What is the Eyring equivalent absorption area?")?.answer ?? "", /\*\*80 m2\*\*/);

  const engHm = new EpistemicComprehensionEngine();
  const rHm = await engHm.ingest(
    "A vented Helmholtz bass-reflex acoustic enclosure has sound speed 340 m/s, neck cross-section 0.04 m2, cavity volume 0.16 m3, and effective neck length 0.25 m. Helmholtz cavity angular frequency is 490.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rHm.verdict, "UNDERSTOOD");
  assert.match(rHm.markdownSummary, /340/);
  assert.equal((await engHm.tryResolveClarificationAsync("Helmholtz cavity angular frequency is 340"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engHm.tryAnswerFollowUp("What is the Helmholtz geometric stiffness ratio?")?.answer ?? "", /\*\*1\*\*/);
});

test("Wave 287.2: Bondareva-Shapley Core Balancedness & Fudenberg-Maskin Folk Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(
    planner.proveMathGoal("prove the Bondareva-Shapley balancedness theorem for cooperative game cores").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Bondareva-Shapley theorem shows every superadditive 3-player game has a non-empty core").verdict,
    "FALSIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Fudenberg-Maskin Folk theorem for infinitely repeated games").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Folk theorem for repeated games holds for finitely repeated Prisoner's Dilemma with known horizon").verdict,
    "FALSIFIED",
  );
});

test("Wave 287.3: Multi-Turn NeedlemanWunschGlobalAligner -> verify_needleman_wunsch_optimal_alignment_score in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `NeedlemanWunschGlobalAligner` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_needleman_wunsch_global_sequence_alignment");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_needleman_wunsch_optimal_alignment_score()` to NeedlemanWunschGlobalAligner",
    history: [
      { role: "user", text: "implement NeedlemanWunschGlobalAligner" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_needleman_wunsch_traceback_score_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_needleman_wunsch_optimal_alignment_score() is True`], { timeout: 4000 });
});

test("Wave 287.4: tcp_pingpong_thresh, PostgreSQL vacuum_cost_page_miss, NorMuon & Direct Calculators", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does Linux `tcp_pingpong_thresh` avoid spurious 40ms delayed ACKs?", history: [] })?.route,
    "discourse:systems_linux_tcp_pingpong_thresh_delayed_ack_interactive_rpc",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `vacuum_cost_page_miss` weight OS page-cache hits during VACUUM?", history: [] })?.route,
    "discourse:db_postgres_vacuum_cost_page_miss_os_pagecache_throttling",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `NorMuon` add neuron-wise second-moment normalization to orthogonalized Muon?", history: [] })?.route,
    "discourse:ml_normuon_neuron_wise_second_moment_orthogonalized_muon_llm",
  );
  const ey = tryGeneralCognition(
    "Compute Eyring reverberation decay time for Eyring constant 0.16, room volume 300 m3, surface area 200 m2, and log-absorption factor 0.4",
  );
  assert.equal(ey?.route, "general:eyring_reverberation_time");
  assert.match(ey?.answer ?? "", /\*\*0\.6 s\*\*/);
  const hm = tryGeneralCognition(
    "Compute Helmholtz cavity angular frequency for sound speed 340 m/s, neck cross-section 0.04 m2, cavity volume 0.16 m3, and neck length 0.25 m",
  );
  assert.equal(hm?.route, "general:helmholtz_cavity_frequency");
  assert.match(hm?.answer ?? "", /\*\*340 rad\/s\*\*/);
});
