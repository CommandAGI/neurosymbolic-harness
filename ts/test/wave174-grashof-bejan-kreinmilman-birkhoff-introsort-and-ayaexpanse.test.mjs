import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 174.1: Grashof Number + Buoyancy Velocity QA & Bejan Number + Square-Root Scale QA", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest(
    "A heated vertical plate plume has gravity 10 m/s^2, thermal expansion 0.003 1/K, temperature excess 20 K, height 0.1 m, and kinematic viscosity 0.0001 m^2/s. Grashof number is 15000.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /60000/);
  assert.equal((await eng.tryResolveClarificationAsync("Grashof number is 60000"))?.report?.verdict, "UNDERSTOOD");
  assert.match(eng.tryAnswerFollowUp("What is the buoyancy velocity scale?")?.answer ?? "", /0\.2449 m\/s/);

  const engBe = new EpistemicComprehensionEngine();
  const rBe = await engBe.ingest(
    "A microchannel heat sink has pressure drop 200 Pa, channel length 0.01 m, dynamic viscosity 0.001 Pa*s, and thermal diffusivity 0.0001 m^2/s. Bejan number is 50000.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rBe.verdict, "UNDERSTOOD");
  assert.match(rBe.markdownSummary, /200000/);
  assert.equal((await engBe.tryResolveClarificationAsync("Bejan number is 200000"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engBe.tryAnswerFollowUp("What is the Bejan square-root scale?")?.answer ?? "", /447\.2136/);
});

test("Wave 174.2: Krein–Milman & Birkhoff–von Neumann Theorems + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove the Krein-Milman theorem").verdict, "HARD_VERIFIED");
  assert.equal(planner.proveMathGoal("prove the Krein-Milman theorem on the closed unit ball of L^1([0, 1])").verdict, "FALSIFIED");
  assert.equal(planner.proveMathGoal("prove the Birkhoff-von Neumann theorem").verdict, "HARD_VERIFIED");
  assert.equal(planner.proveMathGoal("prove the Birkhoff-von Neumann theorem for row-stochastic only matrices").verdict, "FALSIFIED");
});

test("Wave 174.3: Multi-Turn MusserIntrosort -> introsort_with_fallback_telemetry in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `MusserIntrosort` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_musser_1997_introsort_quicksort_heapsort_hybrid");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `introsort_with_fallback_telemetry(arr)` to MusserIntrosort",
    history: [
      { role: "user", text: "implement MusserIntrosort" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_introsort_with_fallback_telemetry");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    ["-I", "-c", `${code}\ns, fb = introsort_with_fallback_telemetry([9,1,8,2,7,3,6,4,5], 1); assert s == [1,2,3,4,5,6,7,8,9] and fb >= 1`],
    { timeout: 4000 },
  );
});

test("Wave 174.4: Linux IP_MTU_DISCOVER, Apache Fluss Arrow Streaming, Cohere Aya Expanse & Grashof Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `IP_MTU_DISCOVER` DF-bit PMTUD probing", history: [] })?.route,
    "discourse:systems_linux_ip_mtu_discover_df_bit_pmtud",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `Apache Fluss` stream Arrow columnar logs for Flink?", history: [] })?.route,
    "discourse:db_apache_fluss_arrow_columnar_streaming_lakehouse",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Cohere `Aya Expanse` multilingual data arbitrage and model merging", history: [] })?.route,
    "discourse:ml_cohere_aya_expanse_multilingual_data_arbitrage_merging",
  );
  const cg = tryGeneralCognition(
    "Compute the Grashof number for gravity 10 m/s^2, expansion 0.003 1/K, excess 20 K, height 0.1 m, and viscosity 0.0001 m^2/s",
  );
  assert.equal(cg?.route, "general:grashof_buoyancy_number");
  assert.match(cg?.answer ?? "", /\*\*60000\*\*/);
});
