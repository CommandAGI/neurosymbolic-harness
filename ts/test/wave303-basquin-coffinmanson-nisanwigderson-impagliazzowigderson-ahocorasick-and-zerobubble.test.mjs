import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 303.1: Basquin High-Cycle Fatigue (#553) & Coffin-Manson Plastic Strain Amplitude (#554)", async () => {
  const engBq = new EpistemicComprehensionEngine();
  const rBq = await engBq.ingest(
    "A polished Basquin martensitic steel shaft has fatigue strength coefficient 960 MPa and reversal decay factor 0.25. Basquin alternating stress amplitude is 320.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rBq.verdict, "UNDERSTOOD");
  assert.match(rBq.markdownSummary, /240/);
  assert.equal((await engBq.tryResolveClarificationAsync("Basquin alternating stress amplitude is 240"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engBq.tryAnswerFollowUp("What is the Basquin stress range peak-to-peak?")?.answer ?? "", /\*\*480 MPa\*\*/);

  const engCm = new EpistemicComprehensionEngine();
  const rCm = await engCm.ingest(
    "A thermally cycled Coffin-Manson nickel superalloy blade has fatigue ductility coefficient 0.6 and plastic reversal decay factor 0.02. Coffin-Manson plastic strain amplitude is 0.028.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rCm.verdict, "UNDERSTOOD");
  assert.match(rCm.markdownSummary, /0\.012/);
  assert.equal((await engCm.tryResolveClarificationAsync("Coffin-Manson plastic strain amplitude is 0.012"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engCm.tryAnswerFollowUp("What is the Coffin-Manson plastic strain range?")?.answer ?? "", /\*\*0\.024\*\*/);
});

test("Wave 303.2: Nisan-Wigderson Hardness-vs-Randomness PRG & Impagliazzo-Wigderson P = BPP Derandomization + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("Prove the Nisan-Wigderson hardness-vs-randomness PRG theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("Prove the Nisan-Wigderson theorem gives a cryptographic PRG secure against adversaries with more time than the generator").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("Prove the Impagliazzo-Wigderson P = BPP derandomization theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("Prove the Impagliazzo-Wigderson theorem proves P = BPP unconditionally today").verdict,
    "FALSIFIED",
  );
});

test("Wave 303.3: Multi-Turn AhoCorasickMultiPatternAutomaton -> verify_aho_corasick_overlapping_dictionary_hits in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "Implement `AhoCorasickMultiPatternAutomaton` in Python", history: [] });
  assert.ok(t1?.handled && t1.pythonCodeToVerify);
  const t2 = tryMultiTurnDiscourse({
    prompt: "Add `verify_aho_corasick_overlapping_dictionary_hits()` to AhoCorasickMultiPatternAutomaton",
    history: [
      { role: "user", text: "Implement `AhoCorasickMultiPatternAutomaton` in Python" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2?.handled && t2.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { stdio: "pipe" });
});

test("Wave 303.4: tcp_adv_win_scale, PostgreSQL createrole_self_grant, Zero-Bubble Pipeline Parallelism & Direct Calculators", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does Linux `tcp_adv_win_scale` split SO_RCVBUF against sk_buff metadata overhead?", history: [] })?.route,
    "discourse:systems_linux_tcp_adv_win_scale_sk_buff_metadata_overhead_split",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does PostgreSQL `createrole_self_grant` tighten delegated role administration?", history: [] })?.route,
    "discourse:db_postgres_createrole_self_grant_pg16_delegated_role_admin",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does `zero_bubble_pp` split backward B and W GEMMs to eliminate pipeline bubbles?", history: [] })?.route,
    "discourse:ml_zero_bubble_pipeline_parallelism_zb_h1_zb_v_b_w_split",
  );
  assert.match(
    tryGeneralCognition("Compute Basquin alternating stress amplitude for fatigue strength coefficient 960 MPa and reversal decay factor 0.25")?.answer ?? "",
    /\*\*240 MPa\*\*/,
  );
  assert.match(
    tryGeneralCognition("Compute Coffin-Manson plastic strain amplitude for fatigue ductility coefficient 0.6 and plastic reversal decay factor 0.02")?.answer ?? "",
    /\*\*0\.012\*\*/,
  );
});
