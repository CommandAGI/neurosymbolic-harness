import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { trySymbolicMathAndPuzzles } from "../dist/systems-and-life.js";

test("Wave 310.1 (568 EPISTEMIC FAMILIES, 107.3k SFT & 1,204 TS TESTS MILESTONE!!): Venturi (#567) & Pitot Airspeed (#568!)", async () => {
  const engVt = new EpistemicComprehensionEngine();
  const rVt = await engVt.ingest(
    "A calibrated Venturi inline flowmeter has discharge coefficient 0.96, throat area 0.05 m2, and beta-adjusted velocity root 12.5 m/s. Venturi throat flow rate is 0.92.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rVt.verdict, "UNDERSTOOD");
  assert.match(rVt.markdownSummary, /0\.6/);
  assert.equal((await engVt.tryResolveClarificationAsync("Venturi throat flow rate is 0.6"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engVt.tryAnswerFollowUp("What is the Venturi ideal inviscid flow rate?")?.answer ?? "", /\*\*0\.625 m3\/s\*\*/);

  const engPt = new EpistemicComprehensionEngine();
  const rPt = await engPt.ingest(
    "An aircraft Pitot-static airspeed probe has dynamic stagnation pressure 2250 Pa and freestream air density 1.25 kg/m3. Pitot stagnation flow speed is 82.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rPt.verdict, "UNDERSTOOD");
  assert.match(rPt.markdownSummary, /60/);
  assert.equal((await engPt.tryResolveClarificationAsync("Pitot stagnation flow speed is 60"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engPt.tryAnswerFollowUp("What is the Pitot dynamic pressure per unit density?")?.answer ?? "", /\*\*1800 m2\/s2\*\*/);
});

test("Wave 310.2: Plotkin High-Distance Binary Code Bound & MacWilliams Dual-Code Weight-Enumerator Identity + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("Prove Plotkin's high-distance binary code bound").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("Prove Plotkin's bound proves no binary code of distance d < n/2 has exponentially many codewords").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("Prove MacWilliams's dual-code weight-enumerator identity").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("Prove MacWilliams's identity proves identical weight enumerators imply codes are monomially equivalent").verdict,
    "FALSIFIED",
  );
});

test("Wave 310.3: Multi-Turn BchSyndromeBerlekampWelch -> verify_berlekamp_welch_corrupted_reed_solomon_repair in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "Implement `BchSyndromeBerlekampWelch` in Python", history: [] });
  assert.ok(t1?.handled && t1.pythonCodeToVerify);
  const t2 = tryMultiTurnDiscourse({
    prompt: "Add `verify_berlekamp_welch_corrupted_reed_solomon_repair()` to BchSyndromeBerlekampWelch",
    history: [
      { role: "user", text: "Implement `BchSyndromeBerlekampWelch` in Python" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2?.handled && t2.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { stdio: "pipe" });
});

test("Wave 310.4: tcp_no_ssthresh_metrics_save, log_recovery_conflict_waits, Zamba2, Calculators & Historic Audit #50 WIS + EditDist + DFVS", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does Linux `tcp_no_ssthresh_metrics_save` keep RTT while dropping lowered ssthresh?", history: [] })?.route,
    "discourse:systems_linux_tcp_no_ssthresh_metrics_save_keep_rtt_drop_ssthresh",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does PostgreSQL `log_recovery_conflict_waits` surface Hot Standby replay stalls?", history: [] })?.route,
    "discourse:db_postgres_log_recovery_conflict_waits_deadlock_timeout_standby",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does `bd3_lm` Block Discrete Denoising Diffusion enable KV-caching in diffusion LMs?", history: [] })?.route,
    "discourse:ml_bd3_lm_semi_autoregressive_block_discrete_diffusion_kv_cache",
  );
  assert.match(
    tryGeneralCognition("Compute Venturi throat flow rate for discharge coefficient 0.96, throat area 0.05 m2, and beta-adjusted velocity root 12.5 m/s")?.answer ?? "",
    /\*\*0\.6 m3\/s\*\*/,
  );
  assert.match(
    tryGeneralCognition("Compute Pitot stagnation flow speed for dynamic stagnation pressure 2250 Pa and freestream air density 1.25 kg/m3")?.answer ?? "",
    /\*\*60 m\/s\*\*/,
  );

  // Historic Live Audit #50 exact solvers: Weighted Interval Scheduling, Levenshtein + Replay Script, & Directed Feedback Vertex Set!
  const wis = trySymbolicMathAndPuzzles(
    "find the exact maximum-weight non-overlapping schedule of intervals [[1, 3, 50], [2, 5, 20], [3, 6, 70], [4, 7, 60]]",
  );
  assert.equal(wis?.route, "math:weighted_interval_scheduling");
  assert.match(wis?.answer ?? "", /\*\*120\*\*/);

  const lev = trySymbolicMathAndPuzzles(
    'compute the exact Levenshtein edit distance between strings "exponential" and "polynomial"',
  );
  assert.equal(lev?.route, "math:edit_distance_levenshtein");
  assert.match(lev?.answer ?? "", /\*\*6\*\*/);

  const dfvs = trySymbolicMathAndPuzzles(
    "find the exact minimum directed feedback vertex set to make directed adjacency matrix [[0, 1, 0, 0], [0, 0, 1, 1], [1, 0, 0, 0], [0, 1, 0, 0]] acyclic",
  );
  assert.equal(dfvs?.route, "math:directed_feedback_vertex_set");
  assert.match(dfvs?.answer ?? "", /\*\*1\*\*/);
});
