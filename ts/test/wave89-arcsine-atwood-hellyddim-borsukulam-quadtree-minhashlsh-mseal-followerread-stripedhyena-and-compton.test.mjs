import test from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";

test("Wave 89.1: Epistemic Arcsine Variance + Mean QA & Atwood Pulley Linear Acceleration Conservation (126 Families!)", async () => {
  const eng1 = new EpistemicComprehensionEngine();
  const r1 = await eng1.ingest(
    "An arcsine distribution spans from 0 to 8. Arcsine variance is 16.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.equal(r1.quarantinedClaims.length, 1);
  assert.match(r1.gaps[0].detail, /\b8\b/);

  const fix1 = await eng1.tryResolveClarificationAsync("Arcsine variance is 8");
  assert.ok(fix1 && fix1.handled);
  assert.equal(fix1.report.verdict, "UNDERSTOOD");

  const qa1 = eng1.tryAnswerFollowUp("Based on that arcsine distribution, what is the arcsine mean?");
  assert.ok(qa1 && qa1.handled);
  assert.equal(qa1.route, "comprehension:admitted_arcsine_mean_query");
  assert.match(qa1.answer, /\b4\b/);

  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "Pulley mass A is 3 kg. Pulley mass B is 1 kg. Atwood pulley acceleration is 7.5 m/s^2.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  assert.equal(r2.quarantinedClaims.length, 1);
  assert.match(r2.gaps[0].detail, /4\.9033 m\/s\^2/);

  const fix2 = await eng2.tryResolveClarificationAsync("Atwood pulley acceleration is 4.9033 m/s^2");
  assert.ok(fix2 && fix2.handled);
  assert.equal(fix2.report.verdict, "UNDERSTOOD");
});

test("Wave 89.2: ProofPlanner — Helly d-Dimensional Convex Intersection & Borsuk-Ulam Antipodal Theorem (+ Falsifiers)", () => {
  const planner = new SoftHardProofPlanner();
  const p1 = planner.proveMathGoal(
    "prove Helly's d-dimensional convex intersection theorem by induction using Radon's affine dependence lemma",
  );
  assert.equal(p1.verdict, "HARD_VERIFIED");
  assert.match(p1.markdownSummary, /Radon/);

  const f1 = planner.proveMathGoal(
    "prove Helly's d-dimensional theorem holds with only d-wise pairwise intersections in R^2",
  );
  assert.equal(f1.verdict, "FALSIFIED");

  const p2 = planner.proveMathGoal(
    "prove the Borsuk-Ulam antipodal theorem for continuous maps from S^n to R^n",
  );
  assert.equal(p2.verdict, "HARD_VERIFIED");
  assert.match(p2.markdownSummary, /Borsuk/);

  const f2 = planner.proveMathGoal(
    "prove the Borsuk-Ulam antipodal theorem holds when mapping S^n into R^{n+1}",
  );
  assert.equal(f2.verdict, "FALSIFIED");
});

test("Wave 89.3: Multi-Turn 2D Spatial QuadTree -> quadtree_count_circle & Broder MinHashLSH in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "write a 2D spatial `QuadTree` class in python with `insert(x, y)` and `query_rect(rx0, ry0, rx1, ry1)`",
    history: [],
  });
  assert.ok(t1 && t1.handled && t1.pythonCodeToVerify);
  assert.equal(t1.route, "discourse:code_spatial_quadtree_2d");
  execFileSync("python3", ["-I", "-c", t1.pythonCodeToVerify], { timeout: 4000 });

  const t2 = tryMultiTurnDiscourse({
    prompt: "now extend the QuadTree with `quadtree_count_circle(qt, cx, cy, r)` counting points inside a circle",
    history: [
      { role: "user", text: "write QuadTree" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2 && t2.handled && t2.pythonCodeToVerify);
  assert.equal(t2.route, "discourse:code_multiturn_quadtree_count_circle");
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { timeout: 4000 });

  const t3 = tryMultiTurnDiscourse({
    prompt: "write Broder's banded `MinHashLSH` class in python with `insert(doc_id, tokens)` and `query_candidates(tokens)`",
    history: [],
  });
  assert.ok(t3 && t3.handled && t3.pythonCodeToVerify);
  assert.equal(t3.route, "discourse:code_broder_minhash_lsh_bands");
  execFileSync("python3", ["-I", "-c", t3.pythonCodeToVerify], { timeout: 4000 });
});

test("Wave 89.4: Linux mseal(2) VMA Sealing, CockroachDB/TiDB Follower Reads, StripedHyena & Compton Scattering Recoil", () => {
  const sys = tryMultiTurnDiscourse({
    prompt: "how does the Linux mseal(2) memory sealing syscall protect browser JIT and RELRO VMAs against mprotect and munmap attacks?",
    history: [],
  });
  assert.ok(sys && sys.handled);
  assert.equal(sys.route, "discourse:systems_linux_mseal_immutable_vma_sealing");

  const db = tryMultiTurnDiscourse({
    prompt: "how do Follower Reads in CockroachDB and TiDB use ReadIndex and Closed Timestamps to eliminate cross-region WAN Raft RTT?",
    history: [],
  });
  assert.ok(db && db.handled);
  assert.equal(db.route, "discourse:db_follower_reads_readindex_and_closed_timestamps");

  const ml = tryMultiTurnDiscourse({
    prompt: "how does StripedHyena in Evo combine O(N log N) FFT long convolutions with sparse GQA attention?",
    history: [],
  });
  assert.ok(ml && ml.handled);
  assert.equal(ml.route, "discourse:ml_stripedhyena_fft_long_convolution_hybrid");

  const atw = tryGeneralCognition(
    "For an Atwood machine with masses 3 kg and 1 kg, calculate the linear acceleration and rope tension",
  );
  assert.ok(atw && atw.handled);
  assert.equal(atw.route, "general:atwood_machine_acceleration_and_tension");
  assert.match(atw.answer, /4\.9033/);
  assert.match(atw.answer, /14\.7100/);
});
