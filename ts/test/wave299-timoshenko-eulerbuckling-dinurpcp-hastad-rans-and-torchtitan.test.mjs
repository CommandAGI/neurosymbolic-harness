import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 299.1: Timoshenko Shear Beam Deflection (#545) & Euler Column Critical Buckling (#546)", async () => {
  const engTm = new EpistemicComprehensionEngine();
  const rTm = await engTm.ingest(
    "A thick Timoshenko composite sandwich cantilever has bending deflection 1.8 mm, tip shear force 600 N, beam span 0.5 m, and shear rigidity 1500 N. Timoshenko sandwich tip deflection is 3.4.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rTm.verdict, "UNDERSTOOD");
  assert.match(rTm.markdownSummary, /2/);
  assert.equal((await engTm.tryResolveClarificationAsync("Timoshenko sandwich tip deflection is 2"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engTm.tryAnswerFollowUp("What is the Timoshenko pure shear deflection share?")?.answer ?? "", /\*\*0\.2 mm\*\*/);

  const engEb = new EpistemicComprehensionEngine();
  const rEb = await engEb.ingest(
    "A slender Euler pinned titanium strut has pi-squared factor 9.87, flexural rigidity 400 N*m2, and effective column length 2 m. Euler critical buckling load is 1250.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rEb.verdict, "UNDERSTOOD");
  assert.match(rEb.markdownSummary, /987/);
  assert.equal((await engEb.tryResolveClarificationAsync("Euler critical buckling load is 987"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engEb.tryAnswerFollowUp("What is the Euler half-length buckling load?")?.answer ?? "", /\*\*3948 N\*\*/);
});

test("Wave 299.2: Dinur's Gap-Amplification PCP Theorem & Hastad's 3-LIN / 3-SAT Optimal Inapproximability + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("Prove Dinur's gap-amplification PCP theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("Prove the PCP theorem shows 2-query Boolean PCP with perfect completeness captures NP").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("Prove Hastad's 3-LIN optimal inapproximability theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("Prove Hastad's 3-SAT theorem shows (7/8)-approximation to MAX-3-SAT is NP-hard").verdict,
    "FALSIFIED",
  );
});

test("Wave 299.3: Multi-Turn RansAsymmetricNumeralSystem -> verify_rans_lifo_stack_near_shannon_entropy in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "Implement `RansAsymmetricNumeralSystem` in Python", history: [] });
  assert.ok(t1?.handled && t1.pythonCodeToVerify);
  const t2 = tryMultiTurnDiscourse({
    prompt: "Add `verify_rans_lifo_stack_near_shannon_entropy()` to RansAsymmetricNumeralSystem",
    history: [
      { role: "user", text: "Implement `RansAsymmetricNumeralSystem` in Python" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2?.handled && t2.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { stdio: "pipe" });
});

test("Wave 299.4: tcp_min_rtt_wlen, PostgreSQL wal_skip_threshold, TorchTitan & Direct Calculators", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does Linux `tcp_min_rtt_wlen` expire stale min_rtt after BGP reroutes?", history: [] })?.route,
    "discourse:systems_linux_tcp_min_rtt_wlen_windowed_min_rtt_reroute_tracking",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does PostgreSQL `wal_skip_threshold` bypass pg_wal under minimal wal_level?", history: [] })?.route,
    "discourse:db_postgres_wal_skip_threshold_minimal_wal_level_fsync_bypass",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does `TorchTitan` compose 4D DTensor parallelism?", history: [] })?.route,
    "discourse:ml_torchtitan_composable_4d_dtensor_fsdp2_parallelism",
  );
  assert.match(
    tryGeneralCognition("Compute Timoshenko sandwich tip deflection for bending deflection 1.8 mm, tip shear force 600 N, beam span 0.5 m, and shear rigidity 1500 N")?.answer ?? "",
    /\*\*2 mm\*\*/,
  );
  assert.match(
    tryGeneralCognition("Compute Euler critical buckling load for pi-squared factor 9.87, flexural rigidity 400 N*m2, and effective column length 2 m")?.answer ?? "",
    /\*\*987 N\*\*/,
  );
});
