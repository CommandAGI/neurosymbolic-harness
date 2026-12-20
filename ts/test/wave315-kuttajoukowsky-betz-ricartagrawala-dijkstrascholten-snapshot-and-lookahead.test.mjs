import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 315.1: Kutta-Joukowsky Airfoil Lift (#577) & Betz Wind Rotor Power Limit (#578)", async () => {
  const engKj = new EpistemicComprehensionEngine();
  const rKj = await engKj.ingest(
    "An inviscid Kutta-Joukowsky lifting airfoil vortex has freestream air density 1.2 kg/m3, flight speed 50 m/s, and bound circulation 8 m2/s. Kutta-Joukowsky lift per span is 640.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rKj.verdict, "UNDERSTOOD");
  assert.match(rKj.markdownSummary, /\b480\b/);
  assert.equal((await engKj.tryResolveClarificationAsync("Kutta-Joukowsky lift per span is 480"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engKj.tryAnswerFollowUp("What is the Kutta-Joukowsky mass flux per unit area?")?.answer ?? "", /\*\*60 kg\/\(m2\*s\)\*\*/);

  const engBz = new EpistemicComprehensionEngine();
  const rBz = await engBz.ingest(
    "An ideal Betz horizontal-axis wind rotor has Betz coefficient 0.59, half-density-area-kilowatt factor 0.2, and cubed wind speed 1000 m3/s3. Betz wind power limit is 165.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rBz.verdict, "UNDERSTOOD");
  assert.match(rBz.markdownSummary, /\b118\b/);
  assert.equal((await engBz.tryResolveClarificationAsync("Betz wind power limit is 118"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engBz.tryAnswerFollowUp("What is the Betz unextracted kinetic wind power?")?.answer ?? "", /\*\*200 kW\*\*/);
});

test("Wave 315.2: Ricart-Agrawala Distributed Mutual Exclusion & Dijkstra-Scholten Termination Detection + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("Prove Ricart-Agrawala's 2(N-1) distributed mutual exclusion theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("Prove Ricart-Agrawala tolerates a silent process crash without blocking").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("Prove Dijkstra-Scholten's diffusing computation termination detection theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("Prove Dijkstra-Scholten allows an internal node to detach while its deficit is positive").verdict,
    "FALSIFIED",
  );
});

test("Wave 315.3: Multi-Turn ChandyLamportSnapshotSimulator -> verify_chandy_lamport_token_conservation_invariant in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "Implement `ChandyLamportSnapshotSimulator` in Python", history: [] });
  assert.ok(t1?.handled && t1.pythonCodeToVerify);
  const t2 = tryMultiTurnDiscourse({
    prompt: "Add `verify_chandy_lamport_token_conservation_invariant()` to ChandyLamportSnapshotSimulator",
    history: [
      { role: "user", text: "Implement `ChandyLamportSnapshotSimulator` in Python" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2?.handled && t2.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { stdio: "pipe" });
});

test("Wave 315.4: hung_task_timeout_secs, wal_sync_method, Lookahead Decoding & Direct Calculators (#577-#578)", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does Linux `hung_task_timeout_secs` detect wedged D-state threads?", history: [] })?.route,
    "discourse:systems_linux_hung_task_timeout_secs_khungtaskd_d_state_detector",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does PostgreSQL `wal_sync_method` choose between fdatasync and open_datasync?", history: [] })?.route,
    "discourse:db_postgres_wal_sync_method_fdatasync_open_datasync_o_dsync",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does `Lookahead Decoding` accelerate LLM generation without a draft model?", history: [] })?.route,
    "discourse:ml_lookahead_decoding_jacobi_2d_ngram_draft_free_speculation",
  );
  assert.match(
    tryGeneralCognition("Compute Kutta-Joukowsky lift per span for freestream air density 1.2 kg/m3, flight speed 50 m/s, and bound circulation 8 m2/s")?.answer ?? "",
    /\*\*480 N\/m\*\*/,
  );
  assert.match(
    tryGeneralCognition("Compute Betz wind power limit for Betz coefficient 0.59, half-density-area-kilowatt factor 0.2, and cubed wind speed 1000 m3/s3")?.answer ?? "",
    /\*\*118 kW\*\*/,
  );
});
