import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 182.1: Iribarren Surf-Similarity Number + Breaker QA & Keulegan-Carpenter Number + Morison Loading QA", async () => {
  const engIr = new EpistemicComprehensionEngine();
  const rIr = await engIr.ingest(
    "A shoaling coastal wave on beach slope 0.18 has deep-water wave height 1.44 m and deep-water wavelength 100 m. Iribarren number is 0.6.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rIr.verdict, "UNDERSTOOD");
  assert.match(rIr.markdownSummary, /1\.5/);
  assert.equal((await engIr.tryResolveClarificationAsync("Iribarren number is 1.5"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engIr.tryAnswerFollowUp("What is the Iribarren breaker type?")?.answer ?? "", /plunging breaker/);

  const engKc = new EpistemicComprehensionEngine();
  const rKc = await engKc.ingest(
    "An offshore riser cylinder has peak orbital velocity 1.5 m/s, wave period 8 s, and cylinder diameter 0.6 m. Keulegan-Carpenter number is 9.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rKc.verdict, "UNDERSTOOD");
  assert.match(rKc.markdownSummary, /\b20\b/);
  assert.equal((await engKc.tryResolveClarificationAsync("Keulegan-Carpenter number is 20"))?.report?.verdict, "UNDERSTOOD");
  assert.match(
    engKc.tryAnswerFollowUp("What is the Keulegan-Carpenter loading regime?")?.answer ?? "",
    /drag-and-vortex-shedding dominated/,
  );
});

test("Wave 182.2: Kolmogorov-Arnold Superposition & Maschke's Semisimple Group Algebra Theorems + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove the Kolmogorov-Arnold superposition theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove the Kolmogorov-Arnold theorem yields C^k smooth inner functions for all C^k functions").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Maschke's group algebra theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Maschke's theorem holds when char(F) divides |G| in F_p[C_p]").verdict,
    "FALSIFIED",
  );
});

test("Wave 182.3: Multi-Turn StorerSzymanskiLZSSCompressor -> lzss_roundtrip_and_token_ratio in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `StorerSzymanskiLZSSCompressor` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_storer_szymanski_1982_lzss_flag_bit_sliding_window");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `lzss_roundtrip_and_token_ratio(data, window, min_len)` to StorerSzymanskiLZSSCompressor",
    history: [
      { role: "user", text: "implement StorerSzymanskiLZSSCompressor" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_lzss_roundtrip_and_token_ratio");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    [
      "-I",
      "-c",
      `${code}\nok, ratio = lzss_roundtrip_and_token_ratio('abracadabra_abracadabra_aaaaaaa'); assert ok and ratio < 0.65`,
    ],
    { timeout: 4000 },
  );
});

test("Wave 182.4: Linux SO_BUSY_POLL, PeerDB ClickHouse CDC, TII Falcon-Mamba-7B & Iribarren/KC Solvers", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `SO_BUSY_POLL` low-latency NAPI polling", history: [] })?.route,
    "discourse:systems_linux_so_busy_poll_napi_rx_queue_spin_latency",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `Sequin` stream Postgres logical replication slots into transactional queues?", history: [] })?.route,
    "discourse:db_sequin_postgres_logical_replication_transactional_stream_consumer",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `IBM Granite-3.1` enterprise long-context language model architecture", history: [] })?.route,
    "discourse:ml_ibm_granite_3_1_long_context_rope_enterprise_architecture",
  );
  const cgIr = tryGeneralCognition("Compute the Iribarren number for slope 0.18, wave height 1.44 m, and wavelength 100 m");
  assert.equal(cgIr?.route, "general:iribarren_surf_similarity_number");
  assert.match(cgIr?.answer ?? "", /\*\*1\.5\*\*/);
  const cgKc = tryGeneralCognition(
    "Compute the Keulegan-Carpenter number for velocity 1.5 m/s, period 8 s, and diameter 0.6 m",
  );
  assert.equal(cgKc?.route, "general:keulegan_carpenter_oscillatory_number");
  assert.match(cgKc?.answer ?? "", /\*\*20\*\*/);
});
