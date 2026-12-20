import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 313.1: Euler Turbomachine Head (#573) & Pelton Impulse Waterwheel Power (#574)", async () => {
  const engEt = new EpistemicComprehensionEngine();
  const rEt = await engEt.ingest(
    "A radial Euler centrifugal pump impeller has blade tip speed 20 m/s, exit tangential whirl speed 14.7 m/s, and gravity 9.8 m/s2. Euler turbomachine theoretical head is 44.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rEt.verdict, "UNDERSTOOD");
  assert.match(rEt.markdownSummary, /\b30\b/);
  assert.equal((await engEt.tryResolveClarificationAsync("Euler turbomachine theoretical head is 30"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engEt.tryAnswerFollowUp("What is the Euler specific impeller work?")?.answer ?? "", /\*\*294 m2\/s2\*\*/);

  const engPw = new EpistemicComprehensionEngine();
  const rPw = await engPw.ingest(
    "A high-head Pelton impulse waterwheel has momentum flux factor 0.75 and bucket deflection speed 32 m/s. Pelton wheel shaft power is 35.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rPw.verdict, "UNDERSTOOD");
  assert.match(rPw.markdownSummary, /\b24\b/);
  assert.equal((await engPw.tryResolveClarificationAsync("Pelton wheel shaft power is 24"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engPw.tryAnswerFollowUp("What is the Pelton wheel wattage?")?.answer ?? "", /\*\*24000 W\*\*/);
});

test("Wave 313.2: Lamport Paxos Quorum Intersection Safety & Brewer-Gilbert-Lynch CAP Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("Prove Lamport's Paxos majority quorum safety theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("Prove Paxos guarantees termination under dueling proposers without a leader").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("Prove Gilbert-Lynch's Brewer CAP impossibility theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("Prove the CAP theorem forces choosing Consistency vs Availability even when there is no partition").verdict,
    "FALSIFIED",
  );
});

test("Wave 313.3: Multi-Turn ChineseRemainderGarnerMixedRadix -> verify_garner_mixed_radix_matches_direct_crt in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "Implement `ChineseRemainderGarnerMixedRadix` in Python", history: [] });
  assert.ok(t1?.handled && t1.pythonCodeToVerify);
  const t2 = tryMultiTurnDiscourse({
    prompt: "Add `verify_garner_mixed_radix_matches_direct_crt()` to ChineseRemainderGarnerMixedRadix",
    history: [
      { role: "user", text: "Implement `ChineseRemainderGarnerMixedRadix` in Python" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2?.handled && t2.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { stdio: "pipe" });
});

test("Wave 313.4: rp_filter, logical_replication_mode, BOFT & Direct Calculators (#573-#574)", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does Linux `rp_filter` strict vs loose mode impact asymmetric BGP routing?", history: [] })?.route,
    "discourse:systems_linux_rp_filter_strict_vs_loose_asymmetric_routing",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does PostgreSQL `logical_replication_mode` force immediate transaction streaming?", history: [] })?.route,
    "discourse:db_postgres_logical_replication_mode_immediate_stream_serialize",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does `BOFT` Butterfly Orthogonal Fine-Tuning preserve hyperspherical angles?", history: [] })?.route,
    "discourse:ml_boft_butterfly_factorization_hyperspherical_orthogonal_peft",
  );
  assert.match(
    tryGeneralCognition("Compute Euler turbomachine theoretical head for blade tip speed 20 m/s, exit tangential whirl speed 14.7 m/s, and gravity 9.8 m/s2")?.answer ?? "",
    /\*\*30 m\*\*/,
  );
  assert.match(
    tryGeneralCognition("Compute Pelton wheel shaft power for momentum flux factor 0.75 and bucket deflection speed 32 m/s")?.answer ?? "",
    /\*\*24 kW\*\*/,
  );
});
