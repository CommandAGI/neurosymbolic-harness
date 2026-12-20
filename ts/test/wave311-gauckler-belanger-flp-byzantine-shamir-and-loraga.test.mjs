import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 311.1: Gauckler-Manning Open-Channel Speed (#569) & Belanger Hydraulic Jump Sequent Depth (#570)", async () => {
  const engGm = new EpistemicComprehensionEngine();
  const rGm = await engGm.ingest(
    "A concrete Gauckler-Manning floodway channel has two-thirds hydraulic-radius power 1.5, square-root bed slope 0.04, and Manning roughness n 0.015. Gauckler-Manning channel speed is 6.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rGm.verdict, "UNDERSTOOD");
  assert.match(rGm.markdownSummary, /\b4\b/);
  assert.equal((await engGm.tryResolveClarificationAsync("Gauckler-Manning channel speed is 4"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engGm.tryAnswerFollowUp("What is the Gauckler-Manning conveyance factor?")?.answer ?? "", /\*\*100\*\*/);

  const engBj = new EpistemicComprehensionEngine();
  const rBj = await engBj.ingest(
    "A stilling-basin Belanger hydraulic jump has upstream depth 0.5 m and upstream Froude number 6. Belanger conjugate sequent depth is 6.2.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rBj.verdict, "UNDERSTOOD");
  assert.match(rBj.markdownSummary, /\b4\b/);
  assert.equal((await engBj.tryResolveClarificationAsync("Belanger conjugate sequent depth is 4"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engBj.tryAnswerFollowUp("What is the Belanger sequent depth ratio?")?.answer ?? "", /\*\*8\*\*/);
});

test("Wave 311.2: Fischer-Lynch-Paterson FLP Impossibility & Lamport-Shostak-Pease Byzantine Generals 3f + 1 + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("Prove Fischer-Lynch-Paterson FLP asynchronous consensus impossibility").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("Prove FLP impossibility forbids Ben-Or randomized consensus").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("Prove Lamport-Shostak-Pease Byzantine Generals 3f + 1 threshold theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("Prove Byzantine Generals consensus for n = 3 and f = 1 oral messages is solvable").verdict,
    "FALSIFIED",
  );
});

test("Wave 311.3: Multi-Turn ShamirSecretSharingGf257 -> verify_shamir_k_minus_1_information_theoretic_uniformity in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "Implement `ShamirSecretSharingGf257` in Python", history: [] });
  assert.ok(t1?.handled && t1.pythonCodeToVerify);
  const t2 = tryMultiTurnDiscourse({
    prompt: "Add `verify_shamir_k_minus_1_information_theoretic_uniformity()` to ShamirSecretSharingGf257",
    history: [
      { role: "user", text: "Implement `ShamirSecretSharingGf257` in Python" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2?.handled && t2.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { stdio: "pipe" });
});

test("Wave 311.4: tcp_rto_max_ms, synchronized_standby_slots, LoRA-GA & Direct Calculators (#569-#570)", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does Linux `tcp_rto_max_ms` cap exponential retransmission backoff per netns?", history: [] })?.route,
    "discourse:systems_linux_tcp_rto_max_ms_per_namespace_exponential_backoff_cap",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does PostgreSQL `synchronized_standby_slots` gate logical decoding failover?", history: [] })?.route,
    "discourse:db_postgres_synchronized_standby_slots_failover_logical_cdc_barrier",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does `LoRA-GA` align low-rank initialization with full-matrix gradient SVD?", history: [] })?.route,
    "discourse:ml_lora_ga_first_step_full_finetuning_gradient_svd_alignment",
  );
  assert.match(
    tryGeneralCognition("Compute Gauckler-Manning channel speed for two-thirds hydraulic-radius power 1.5, square-root bed slope 0.04, and Manning roughness n 0.015")?.answer ?? "",
    /\*\*4 m\/s\*\*/,
  );
  assert.match(
    tryGeneralCognition("Compute Belanger conjugate sequent depth for upstream depth 0.5 m and upstream Froude number 6")?.answer ?? "",
    /\*\*4 m\*\*/,
  );
});
