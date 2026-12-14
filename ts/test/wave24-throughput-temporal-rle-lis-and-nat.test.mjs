import assert from "node:assert/strict";
import test from "node:test";
import { execFileSync } from "node:child_process";

import { EpistemicComprehensionEngine, toCanonicalUnit } from "../dist/epistemic-comprehension.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { trySystemsAndMechanismReasoning } from "../dist/systems-and-life.js";

const KNOWN = new Set([
  "backup", "buffer", "size", "telemetry", "recorder", "data", "coolant", "tank", "capacity", "pump",
  "phase", "alpha", "beta", "gamma", "mitochondrion", "mitochondria", "organelle", "pyruvate",
  "oxidation", "nadh", "chloroplast", "sunlight", "absorption", "atp", "synthesis",
]);
const isKnown = (w) => KNOWN.has(String(w || "").toLowerCase());

test("Wave 24: Universal Rate*Duration conservation (DataRate*Time & FlowRate*Time) and Allen temporal precedence + Socratic schedule repair", async () => {
  // 1. Canonical unit conversions for data_rate & flow_rate
  assert.equal(toCanonicalUnit(80, "MB/s").canonicalValue, 80_000_000);
  assert.equal(toCanonicalUnit(400, "Mbps").canonicalValue, 50_000_000);
  assert.equal(toCanonicalUnit(120, "L/min").canonicalValue, 2);

  // 2. DataRate * Duration > MaxBound (80 MB/s * 30 s = 2.4 GB > 2 GB) fails closed!
  const engData = new EpistemicComprehensionEngine();
  const repDataBad = await engData.ingest(
    "Maximum backup buffer size is 2 GB. The telemetry recorder streams data at 80 MB/s for 30 s.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(repDataBad.verdict, "UNDERSTOOD");
  assert.ok(repDataBad.gaps.some((g) => g.kind === "quantitative_inconsistency" && /2\.4 GB/.test(g.detail)));

  // Within bound (50 MB/s * 30 s = 1.5 GB <= 2 GB) -> UNDERSTOOD!
  const engDataOk = new EpistemicComprehensionEngine();
  const repDataOk = await engDataOk.ingest(
    "Maximum backup buffer size is 2 GB. The telemetry recorder streams data at 50 MB/s for 30 s.",
    { isKnownSymbol: isKnown },
  );
  assert.equal(repDataOk.verdict, "UNDERSTOOD");

  // 3. FlowRate * Duration > MaxBound (120 L/min * 5 min = 600 L > 500 L) fails closed!
  const engFlow = new EpistemicComprehensionEngine();
  const repFlowBad = await engFlow.ingest(
    "Maximum coolant tank capacity is 500 L. The coolant pump delivers coolant at 120 L/min for 5 min.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(repFlowBad.verdict, "UNDERSTOOD");
  assert.ok(repFlowBad.gaps.some((g) => g.kind === "quantitative_inconsistency" && /600 L/.test(g.detail)));

  // 4. Allen Temporal Precedence Violation (Alpha ends 14:00 > Beta starts 13:30) + Interactive Socratic Repair -> UNDERSTOOD!
  const engTemp = new EpistemicComprehensionEngine();
  const repTempBad = await engTemp.ingest(
    "Phase Alpha finishes before Phase Beta starts. Phase Alpha finishes at 14:00. Phase Beta starts at 13:30.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(repTempBad.verdict, "UNDERSTOOD");
  assert.ok(repTempBad.probes.some((p) => p.kind === "temporal_precedence_consistency" && p.passed === false));

  const fixed = await engTemp.tryResolveClarificationAsync("Phase Beta starts at 14:30");
  assert.equal(fixed?.handled, true);
  assert.equal(fixed?.report?.verdict, "UNDERSTOOD");
  assert.ok(fixed?.report?.probes.some((p) => p.kind === "temporal_precedence_consistency" && p.passed === true));

  // 5. Taxonomic + Action + Nominalized-Process 3-hop composition ("mitochondrion IsA organelle" + "oxidize pyruvate" + "pyruvate oxidation produces NADH")
  const engBio = new EpistemicComprehensionEngine();
  const repBio = await engBio.ingest(
    "Every mitochondrion is an organelle. Mitochondria oxidize pyruvate. Pyruvate oxidation produces NADH.",
    { isKnownSymbol: isKnown },
  );
  assert.equal(repBio.verdict, "UNDERSTOOD");
  assert.ok(repBio.probes.some((p) => p.kind === "taxonomic_process_composition" && p.passed === true));

  const qaBio = engBio.tryAnswerFollowUp("Which organelle oxidizes pyruvate, and what does that end up producing?");
  assert.equal(qaBio?.route, "comprehension:admitted_taxonomic_process_query");
  assert.match(qaBio?.answer || "", /mitochondrion[\s\S]*pyruvate[\s\S]*nadh/i);
});

test("Wave 24: Verified RLE encode/decode, O(N log N) LIS + path reconstruction, TCP TIME_WAIT/NAT, and B-tree index write amplification", () => {
  // 1. run_length_encode -> run_length_decode multi-turn
  const rle = tryMultiTurnDiscourse({
    prompt: 'write a python function `run_length_encode(s)` that compresses consecutive identical characters like "aaabbcccc" into "a3b2c4"',
    history: [],
  });
  assert.equal(rle?.route, "discourse:code_run_length_encode");
  execFileSync("python3", ["-I", "-c", rle.pythonCodeToVerify], { timeout: 1500 });

  const rld = tryMultiTurnDiscourse({
    prompt: 'now write `run_length_decode(encoded)` that handles multi-digit counts like "a12b3"',
    history: [
      { role: "user", text: "write a python function `run_length_encode(s)`" },
      { role: "assistant", text: rle.answer },
    ],
  });
  assert.equal(rld?.route, "discourse:code_run_length_decode");
  execFileSync("python3", ["-I", "-c", rld.pythonCodeToVerify], { timeout: 1500 });

  // 2. longest_increasing_subsequence O(N log N) -> multi-turn subsequence elements reconstruction
  const lis = tryMultiTurnDiscourse({
    prompt: "write a python function `longest_increasing_subsequence(nums)` in O(n log n) time using patience sorting / bisect",
    history: [],
  });
  assert.equal(lis?.route, "discourse:code_lis_patience_sort");
  execFileSync("python3", ["-I", "-c", lis.pythonCodeToVerify], { timeout: 1500 });

  const lisRec = tryMultiTurnDiscourse({
    prompt: "how do i modify that to reconstruct and return the actual subsequence elements themselves?",
    history: [
      { role: "user", text: "write longest_increasing_subsequence(nums)" },
      { role: "assistant", text: lis.answer },
    ],
  });
  assert.equal(lisRec?.route, "discourse:code_lis_reconstruct_elements");
  execFileSync("python3", ["-I", "-c", lisRec.pythonCodeToVerify], { timeout: 1500 });

  // 3. TCP TIME_WAIT & tcp_tw_recycle behind NAT
  const tcp = tryMultiTurnDiscourse({
    prompt: "why does TCP need TIME_WAIT for 2*MSL after closing a connection, and why is tcp_tw_recycle dangerous behind NAT?",
    history: [],
  });
  assert.equal(tcp?.route, "discourse:net_tcp_time_wait_and_nat");
  assert.match(tcp.answer, /LAST_ACK[\s\S]*PAWS[\s\S]*NAT/);

  // 4. B-tree index write amplification (and verify systems:compare_sqlite_vs_postgres no longer hijacks it!)
  const sysHijack = trySystemsAndMechanismReasoning(
    "why does adding an index in SQLite or Postgres sometimes make WRITE throughput significantly slower and cause write amplification?",
  );
  assert.notEqual(sysHijack?.route, "systems:compare_sqlite_vs_postgres");

  const idxWa = tryMultiTurnDiscourse({
    prompt: "why does adding an index in SQLite or Postgres sometimes make WRITE throughput significantly slower and cause write amplification?",
    history: [],
  });
  assert.equal(idxWa?.route, "discourse:db_btree_index_write_amplification");
  assert.match(idxWa.answer, /page splits[\s\S]*HOT[\s\S]*Heap-Only Tuple/i);
});
