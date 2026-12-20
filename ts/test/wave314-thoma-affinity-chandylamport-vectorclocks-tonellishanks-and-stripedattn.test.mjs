import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 314.1: Thoma Hydro-Turbine Cavitation (#575) & Pump Cubic Affinity Power (#576)", async () => {
  const engTh = new EpistemicComprehensionEngine();
  const rTh = await engTh.ingest(
    "A Francis-style Thoma hydro-turbine runner has available net positive suction head 9 m and net turbine head 60 m. Thoma cavitation parameter is 0.28.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rTh.verdict, "UNDERSTOOD");
  assert.match(rTh.markdownSummary, /0\.15/);
  assert.equal((await engTh.tryResolveClarificationAsync("Thoma cavitation parameter is 0.15"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engTh.tryAnswerFollowUp("What is the Thoma net-minus-suction head difference?")?.answer ?? "", /\*\*51 m\*\*/);

  const engAf = new EpistemicComprehensionEngine();
  const rAf = await engAf.ingest(
    "A variable-speed Affinity centrifugal coolant pump has baseline shaft power 16 kW and impeller speed ratio 1.5. Affinity scaled pump power is 76.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rAf.verdict, "UNDERSTOOD");
  assert.match(rAf.markdownSummary, /\b54\b/);
  assert.equal((await engAf.tryResolveClarificationAsync("Affinity scaled pump power is 54"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engAf.tryAnswerFollowUp("What is the Affinity scaled pump head ratio?")?.answer ?? "", /\*\*2\.25\*\*/);
});

test("Wave 314.2: Chandy-Lamport Consistent Global Snapshot & Mattern-Fidge Vector Clock Isomorphism + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("Prove Chandy-Lamport's FIFO consistent global snapshot theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("Prove Chandy-Lamport records consistent cuts over non-FIFO channels without coloring").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("Prove Mattern-Fidge vector clocks exact causality theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("Prove scalar Lamport clocks satisfy L(a) < L(b) implies a happens-before b").verdict,
    "FALSIFIED",
  );
});

test("Wave 314.3: Multi-Turn TonelliShanksModularSqrt -> verify_tonelli_shanks_euler_criterion_completeness in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "Implement `TonelliShanksModularSqrt` in Python", history: [] });
  assert.ok(t1?.handled && t1.pythonCodeToVerify);
  const t2 = tryMultiTurnDiscourse({
    prompt: "Add `verify_tonelli_shanks_euler_criterion_completeness()` to TonelliShanksModularSqrt",
    history: [
      { role: "user", text: "Implement `TonelliShanksModularSqrt` in Python" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2?.handled && t2.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { stdio: "pipe" });
});

test("Wave 314.4: watermark_scale_factor, brin_autosummarize, Striped Attention & Direct Calculators (#575-#576)", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does Linux `watermark_scale_factor` wake kswapd before direct reclaim?", history: [] })?.route,
    "discourse:systems_linux_vm_watermark_scale_factor_kswapd_direct_reclaim_headroom",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does PostgreSQL `brin_autosummarize` keep append-only BRIN summaries fresh?", history: [] })?.route,
    "discourse:db_postgres_brin_autosummarize_autovacuum_work_item_tail_ranges",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does `Striped Attention` balance causal-mask triangles across ring GPUs?", history: [] })?.route,
    "discourse:ml_striped_attention_round_robin_causal_triangle_ring_balance",
  );
  assert.match(
    tryGeneralCognition("Compute Thoma cavitation parameter for available net positive suction head 9 m and net turbine head 60 m")?.answer ?? "",
    /\*\*0\.15\*\*/,
  );
  assert.match(
    tryGeneralCognition("Compute Affinity scaled pump power for baseline shaft power 16 kW and impeller speed ratio 1.5")?.answer ?? "",
    /\*\*54 kW\*\*/,
  );
});
