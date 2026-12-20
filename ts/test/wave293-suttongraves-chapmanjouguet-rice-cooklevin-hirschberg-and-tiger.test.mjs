import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 293.1: Sutton-Graves Stagnation Heating (#533) & Chapman-Jouguet Detonation Pressure (#534)", async () => {
  const engSg = new EpistemicComprehensionEngine();
  const rSg = await engSg.ingest(
    "A blunt Sutton-Graves hypersonic entry capsule has Sutton-Graves constant 1.75, nose density-radius factor 0.2, and entry speed 10 km/s. Sutton-Graves stagnation heat flux is 480.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rSg.verdict, "UNDERSTOOD");
  assert.match(rSg.markdownSummary, /350/);
  assert.equal((await engSg.tryResolveClarificationAsync("Sutton-Graves stagnation heat flux is 350"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engSg.tryAnswerFollowUp("What is the Sutton-Graves dynamic velocity cube?")?.answer ?? "", /\*\*1000 km3\/s3\*\*/);

  const engCj = new EpistemicComprehensionEngine();
  const rCj = await engCj.ingest(
    "A supersonic Chapman-Jouguet gaseous detonation front has upstream pressure 0.1 MPa, detonation Mach number 5, and specific-heat gamma 1.4. Chapman-Jouguet detonation pressure is 2.3.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rCj.verdict, "UNDERSTOOD");
  assert.match(rCj.markdownSummary, /1\.5/);
  assert.equal((await engCj.tryResolveClarificationAsync("Chapman-Jouguet detonation pressure is 1.5"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engCj.tryAnswerFollowUp("What is the Chapman-Jouguet pressure amplification ratio?")?.answer ?? "", /\*\*15\*\*/);
});

test("Wave 293.2: Rice's Semantic Undecidability Theorem & Cook-Levin SAT NP-Completeness + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("Prove Rice's semantic undecidability theorem").verdict, "HARD_VERIFIED");
  assert.equal(planner.proveMathGoal("Prove Rice's theorem makes syntactic halting within 100 steps undecidable").verdict, "FALSIFIED");
  assert.equal(planner.proveMathGoal("Prove the Cook-Levin Boolean satisfiability NP-completeness theorem").verdict, "HARD_VERIFIED");
  assert.equal(planner.proveMathGoal("Prove the Cook-Levin theorem shows 2-SAT is NP-complete").verdict, "FALSIFIED");
});

test("Wave 293.3: Multi-Turn HirschbergLinearSpaceAligner -> verify_hirschberg_o_m_space_matches_full_dp in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "Implement `HirschbergLinearSpaceAligner` in Python", history: [] });
  assert.ok(t1?.handled && t1.pythonCodeToVerify);
  const t2 = tryMultiTurnDiscourse({
    prompt: "Add `verify_hirschberg_o_m_space_matches_full_dp()` to HirschbergLinearSpaceAligner",
    history: [
      { role: "user", text: "Implement `HirschbergLinearSpaceAligner` in Python" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2?.handled && t2.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { stdio: "pipe" });
});

test("Wave 293.4: tcp_rack_dupthresh, PostgreSQL backend_flush_after, Tiger Optimizer & Direct Calculators", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does Linux `tcp_rack_dupthresh` initialize RACK reordering windows?", history: [] })?.route,
    "discourse:systems_linux_tcp_rack_dupthresh_reorder_window_mode",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does PostgreSQL `backend_flush_after` smooth bulk dirty-page writeback?", history: [] })?.route,
    "discourse:db_postgres_backend_flush_after_sync_file_range_dirty_page_smoothing",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does `Tiger optimizer` eliminate AdamW second-moment memory?", history: [] })?.route,
    "discourse:ml_tiger_tight_fisted_sign_momentum_optimizer",
  );
  assert.match(
    tryGeneralCognition("Compute Sutton-Graves stagnation heat flux for Sutton-Graves constant 1.75, nose density-radius factor 0.2, and entry speed 10 km/s")?.answer ?? "",
    /\*\*350\*\*/,
  );
  assert.match(
    tryGeneralCognition("Compute Chapman-Jouguet detonation pressure for upstream pressure 0.1 MPa, detonation Mach number 5, and specific-heat gamma 1.4")?.answer ?? "",
    /\*\*1\.5 MPa\*\*/,
  );
});
