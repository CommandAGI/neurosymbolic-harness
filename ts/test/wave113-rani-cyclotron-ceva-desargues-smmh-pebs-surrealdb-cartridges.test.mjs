import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 113.1: Rani Mean + Variance QA & Electron Cyclotron Gyration Frequency Conservation", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest("A Rani distribution has rate 1. Rani mean is 6.5.", {
    isKnownSymbol: () => true,
  });
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /4\.84/);

  const rep1 = await eng.tryResolveClarificationAsync("Rani mean is 4.84");
  assert.equal(rep1?.report?.verdict, "UNDERSTOOD");

  const qa1 = eng.tryAnswerFollowUp("Based on that Rani distribution, what is the Rani variance?");
  assert.equal(qa1?.handled, true);
  assert.equal(qa1?.route, "comprehension:admitted_rani_variance_query");
  assert.match(qa1?.answer ?? "", /5\.4544/);

  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "A non-relativistic electron gyrates in a magnetic field of 2.5 T. Electron cyclotron frequency is 92 GHz.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  assert.match(r2.markdownSummary, /69\.98 GHz/);
  const rep2 = await eng2.tryResolveClarificationAsync("Electron cyclotron frequency is 69.98 GHz");
  assert.equal(rep2?.report?.verdict, "UNDERSTOOD");
});

test("Wave 113.2: Ceva Triangle Concurrency & Desargues Projective Perspective Proofs + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();

  const cOk = planner.proveMathGoal("prove Ceva's theorem for concurrent triangle cevians via signed ratios");
  assert.equal(cOk.verdict, "HARD_VERIFIED");
  assert.match(cOk.markdownSummary, /1\.000000/);

  const cBad = planner.proveMathGoal(
    "prove Ceva's theorem iff holds for unsigned absolute value ratios |BD/DC|*|CE/EA|*|AF/FB| = 1",
  );
  assert.equal(cBad.verdict, "FALSIFIED");
  assert.match(cBad.markdownSummary, /Menelaus/i);

  const dOk = planner.proveMathGoal(
    "prove Desargues's theorem for perspective triangles in projective 3-space",
  );
  assert.equal(dOk.verdict, "HARD_VERIFIED");
  assert.match(dOk.markdownSummary, /p \+ q \+ r = 0/);

  const dBad = planner.proveMathGoal(
    "prove Desargues's theorem holds in every 2D projective plane from incidence axioms alone",
  );
  assert.equal(dBad.verdict, "FALSIFIED");
  assert.match(dBad.markdownSummary, /Moulton Plane/i);
});

test("Wave 113.3: Multi-Turn Arvind-Rangan SymmetricMinMaxHeap -> smmh_drain_sorted & Electron Cyclotron Solver", () => {
  const sm1 = tryMultiTurnDiscourse({
    prompt: "implement Arvind and Rangan's `SymmetricMinMaxHeap` (`SMMH`) in python with insert, find_min, find_max, and pop_min",
    history: [],
  });
  assert.equal(sm1?.handled, true);
  assert.equal(sm1?.route, "discourse:code_arvind_rangan_smmh");
  execFileSync("python3", ["-I", "-c", sm1.pythonCodeToVerify], { timeout: 3000 });

  const sm2 = tryMultiTurnDiscourse({
    prompt: "now extend SymmetricMinMaxHeap with `smmh_drain_sorted(h)` extracting all elements in ascending order",
    history: [
      { role: "user", text: "implement SymmetricMinMaxHeap in python" },
      { role: "assistant", text: sm1.answer },
    ],
  });
  assert.equal(sm2?.handled, true);
  assert.equal(sm2?.route, "discourse:code_multiturn_smmh_drain_sorted");
  execFileSync("python3", ["-I", "-c", sm2.pythonCodeToVerify], { timeout: 3000 });

  const cy = tryGeneralCognition(
    "Calculate the electron cyclotron frequency for an electron in a magnetic field of 2.5 T",
  );
  assert.equal(cy?.route, "general:electron_cyclotron_frequency");
  assert.match(cy?.answer ?? "", /69\.98\\text\{ GHz\}/);
});

test("Wave 113.4: Linux perf PEBS + Last Branch Record, SurrealDB Direct Record Graph Links & Cartridges Self-Study KV Compression", () => {
  const pb = tryMultiTurnDiscourse({
    prompt: "how do Intel PEBS and Last Branch Record (LBR) eliminate instruction skid and DWARF stack unwinding overhead in Linux perf?",
    history: [],
  });
  assert.equal(pb?.route, "discourse:systems_linux_perf_pebs_and_lbr_hardware_profiling");

  const sr = tryMultiTurnDiscourse({
    prompt: "how does SurrealDB execute multi-hop graph traversals via direct record links and ordered KV prefixes without join tables?",
    history: [],
  });
  assert.equal(sr?.route, "discourse:db_surrealdb_direct_record_graph_links_and_mvcc");

  const ct = tryMultiTurnDiscourse({
    prompt: "how do Cartridges compress million-token corpora into a trainable prefix KV-cache via offline Self-Study?",
    history: [],
  });
  assert.equal(ct?.route, "discourse:ml_cartridges_self_study_kv_cache_compression");
});
