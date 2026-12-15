import test from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";

test("Wave 93.1: Epistemic Nakagami Power Variance + Second-Moment QA & Rydberg Hydrogen Spectral Wavelength Conservation (134 Families!)", async () => {
  const eng1 = new EpistemicComprehensionEngine();
  const r1 = await eng1.ingest(
    "A Nakagami distribution has shape 2 and spread 16. Nakagami power variance is 200.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.equal(r1.quarantinedClaims.length, 1);
  assert.match(r1.gaps[0].detail, /\b128\b/);

  const fix1 = await eng1.tryResolveClarificationAsync("Nakagami power variance is 128");
  assert.ok(fix1 && fix1.handled);
  assert.equal(fix1.report.verdict, "UNDERSTOOD");

  const qa1 = eng1.tryAnswerFollowUp("Based on that Nakagami distribution, what is the Nakagami mean square?");
  assert.ok(qa1 && qa1.handled);
  assert.equal(qa1.route, "comprehension:admitted_nakagami_second_moment_query");
  assert.match(qa1.answer, /\b16\b/);

  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "A hydrogen transition drops from upper level 3 to lower level 2. Rydberg spectral wavelength is 520 nm.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  assert.equal(r2.quarantinedClaims.length, 1);
  assert.match(r2.gaps[0].detail, /656\.1123 nm/);

  const fix2 = await eng2.tryResolveClarificationAsync("Rydberg spectral wavelength is 656.1123 nm");
  assert.ok(fix2 && fix2.handled);
  assert.equal(fix2.report.verdict, "UNDERSTOOD");
});

test("Wave 93.2: ProofPlanner — Planar Isoperimetric Inequality via Wirtinger & Krein-Rutman Positive Cone Theorem (+ Falsifiers)", () => {
  const planner = new SoftHardProofPlanner();
  const p1 = planner.proveMathGoal(
    "prove the planar isoperimetric inequality L^2 >= 4 pi A via Parseval and Green's theorem Fourier series",
  );
  assert.equal(p1.verdict, "HARD_VERIFIED");
  assert.match(p1.markdownSummary, /Parseval/);

  const f1 = planner.proveMathGoal(
    "prove the planar isoperimetric inequality attains equality for a square",
  );
  assert.equal(f1.verdict, "FALSIFIED");

  const p2 = planner.proveMathGoal(
    "prove the Krein-Rutman cone spectral theorem for compact cone-preserving linear operators with r(T) > 0",
  );
  assert.equal(p2.verdict, "HARD_VERIFIED");
  assert.match(p2.markdownSummary, /Pringsheim/);

  const f2 = planner.proveMathGoal(
    "prove the Krein-Rutman theorem guarantees a positive eigenvector when spectral radius r(T) = 0",
  );
  assert.equal(f2.verdict, "FALSIFIED");
});

test("Wave 93.3: Multi-Turn Monotone RadixHeap -> radix_heap_dijkstra & Goodrich-Mitzenmacher IBLT in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "write Ahuja's monotone `RadixHeap` class in python with `push(key, val)` and `pop_min()`",
    history: [],
  });
  assert.ok(t1 && t1.handled && t1.pythonCodeToVerify);
  assert.equal(t1.route, "discourse:code_ahuja_monotone_radix_heap");
  execFileSync("python3", ["-I", "-c", t1.pythonCodeToVerify], { timeout: 4000 });

  const t2 = tryMultiTurnDiscourse({
    prompt: "now extend the RadixHeap with `radix_heap_dijkstra(n, adj, src)` for single-source shortest paths",
    history: [
      { role: "user", text: "write RadixHeap" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2 && t2.handled && t2.pythonCodeToVerify);
  assert.equal(t2.route, "discourse:code_multiturn_radix_heap_dijkstra");
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { timeout: 4000 });

  const t3 = tryMultiTurnDiscourse({
    prompt: "write Goodrich and Mitzenmacher's `InvertibleBloomLookupTable` (`IBLT`) class in python with XOR peeling",
    history: [],
  });
  assert.ok(t3 && t3.handled && t3.pythonCodeToVerify);
  assert.equal(t3.route, "discourse:code_goodrich_mitzenmacher_iblt");
  execFileSync("python3", ["-I", "-c", t3.pythonCodeToVerify], { timeout: 4000 });
});

test("Wave 93.4: Linux signalfd/timerfd/eventfd, DuckLake SQL Lakehouse Catalog, NVIDIA Hymba & Rydberg Hydrogen Solver", () => {
  const sys = tryMultiTurnDiscourse({
    prompt: "how do Linux signalfd, timerfd_create, and eventfd unify epoll event loops and avoid async-signal-safety races?",
    history: [],
  });
  assert.ok(sys && sys.handled);
  assert.equal(sys.route, "discourse:systems_linux_signalfd_timerfd_eventfd_unified_loop");

  const db = tryMultiTurnDiscourse({
    prompt: "how does DuckLake replace Apache Iceberg's S3 Avro manifest file trees with a transactional SQL catalog?",
    history: [],
  });
  assert.ok(db && db.handled);
  assert.equal(db.route, "discourse:db_ducklake_sql_catalog_vs_iceberg_manifests");

  const ml = tryMultiTurnDiscourse({
    prompt: "how does NVIDIA Hymba fuse parallel attention heads and Mamba SSM heads inside the same layer with meta-tokens?",
    history: [],
  });
  assert.ok(ml && ml.handled);
  assert.equal(ml.route, "discourse:ml_nvidia_hymba_intra_layer_attention_mamba_fusion");

  const ryd = tryGeneralCognition(
    "Using the Rydberg formula for hydrogen, calculate the wavelength and photon energy for the Balmer transition from n = 3 to n = 2",
  );
  assert.ok(ryd && ryd.handled);
  assert.equal(ryd.route, "general:rydberg_hydrogen_transition_wavelength_and_energy");
  assert.match(ryd.answer, /656\.1123\\text\{ nm\}/);
  assert.match(ryd.answer, /1\.8897\\text\{ eV\}/);
});
