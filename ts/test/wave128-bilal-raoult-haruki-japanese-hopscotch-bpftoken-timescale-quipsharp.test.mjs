import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 128.1: Bilal Mean + Variance QA & Raoult Binary Solution Vapor Pressure Conservation", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest("A Bilal distribution has rate 1. Bilal mean is 1.4.", {
    isKnownSymbol: () => true,
  });
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /0\.8333/);
  const rep1 = await eng.tryResolveClarificationAsync("Bilal mean is 0.8333");
  assert.equal(rep1?.report?.verdict, "UNDERSTOOD");

  const qa1 = eng.tryAnswerFollowUp("Based on that Bilal distribution, what is the Bilal variance?");
  assert.equal(qa1?.handled, true);
  assert.equal(qa1?.route, "comprehension:admitted_bilal_variance_query");
  assert.match(qa1?.answer ?? "", /0\.3611/);

  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "An ideal binary solution has component A mole fraction 0.4 with pure vapor pressures 100 kPa and 50 kPa. Total solution vapor pressure is 85 kPa.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  assert.match(r2.markdownSummary, /70 kPa/);
  const rep2 = await eng2.tryResolveClarificationAsync("Total solution vapor pressure is 70 kPa");
  assert.equal(rep2?.report?.verdict, "UNDERSTOOD");
});

test("Wave 128.2: Haruki Three-Circle Chord Lemma & Japanese Cyclic Polygon Inradii Proofs + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();

  assert.equal(planner.proveMathGoal("prove Haruki's three-circle lemma AE * BF / EF is constant").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Haruki's lemma implies AE * BF is constant without dividing by EF").verdict,
    "FALSIFIED",
  );

  assert.equal(
    planner.proveMathGoal("prove the Japanese theorem for triangulations of a cyclic polygon").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Japanese theorem holds for every non-cyclic rhombus").verdict,
    "FALSIFIED",
  );
});

test("Wave 128.3: Multi-Turn HopscotchHashTable -> hopscotch_load_and_probe_stats & Raoult Solver", () => {
  const h1 = tryMultiTurnDiscourse({
    prompt: "implement Herlihy's `HopscotchHashTable` in python with H-slot bitmap neighborhoods",
    history: [],
  });
  assert.equal(h1?.route, "discourse:code_herlihy_hopscotch_hash_table");
  execFileSync("python3", ["-I", "-c", h1.pythonCodeToVerify], { timeout: 3000 });

  const h2 = tryMultiTurnDiscourse({
    prompt: "now extend HopscotchHashTable with `hopscotch_load_and_probe_stats(ht)`",
    history: [
      { role: "user", text: "implement HopscotchHashTable in python" },
      { role: "assistant", text: h1.answer },
    ],
  });
  assert.equal(h2?.route, "discourse:code_multiturn_hopscotch_load_and_probe_stats");
  execFileSync("python3", ["-I", "-c", h2.pythonCodeToVerify], { timeout: 3000 });

  const rl = tryGeneralCognition(
    "Using Raoult's law, calculate vapor pressure for mole fraction 0.4 with pure vapor pressures 100 kPa and 50 kPa",
  );
  assert.equal(rl?.route, "general:raoults_law_binary_vle");
  assert.match(rl?.answer ?? "", /70(?:\.0+)?\\text\{ kPa\}/);
});

test("Wave 128.4: Linux BPF Token User-Namespace Delegation, TimescaleDB Hypercore & QuIP# E8 Lattice", () => {
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "how does Linux BPF_TOKEN_CREATE safely delegate eBPF loading to unprivileged user namespaces via bpffs?",
      history: [],
    })?.route,
    "discourse:systems_linux_bpf_token_delegated_userns_ebpf",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "how does TimescaleDB combine Hypertable chunks with Hypercore hybrid row-columnar compression?",
      history: [],
    })?.route,
    "discourse:db_timescaledb_hypertable_chunks_and_hypercore_compression",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "how does QuIP# combine Randomized Hadamard incoherence with E8P lattice codebooks for 2-bit LLMs?",
      history: [],
    })?.route,
    "discourse:ml_quip_sharp_hadamard_incoherence_and_e8_lattice_quantization",
  );
});
