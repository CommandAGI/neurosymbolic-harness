import test from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";

test("Wave 81.1 (110th Epistemic Family!): Rayleigh Variance + Mean QA & Brewster Polarization Angle Conservation", async () => {
  const eng1 = new EpistemicComprehensionEngine();
  const r1 = await eng1.ingest(
    "A Rayleigh wind-speed distribution has scale 10. Rayleigh variance is 100.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.equal(r1.quarantinedClaims.length, 1);
  assert.match(r1.gaps[0].detail, /42\.9204/);

  const fix1 = await eng1.tryResolveClarificationAsync("Rayleigh variance is 42.9204");
  assert.ok(fix1 && fix1.handled);
  assert.equal(fix1.report.verdict, "UNDERSTOOD");

  const qa1 = eng1.tryAnswerFollowUp("Based on that Rayleigh distribution, what is the Rayleigh mean?");
  assert.ok(qa1 && qa1.handled);
  assert.equal(qa1.route, "comprehension:admitted_rayleigh_mean_query");
  assert.match(qa1.answer, /12\.5331/);

  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "Incident refractive index is 1.0. Transmitted refractive index is 1.7321. Brewster polarization angle is 45 deg.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  assert.equal(r2.quarantinedClaims.length, 1);
  assert.match(r2.gaps[0].detail, /60\.0007 deg/);

  const fix2 = await eng2.tryResolveClarificationAsync("Brewster polarization angle is 60.0007 deg");
  assert.ok(fix2 && fix2.handled);
  assert.equal(fix2.report.verdict, "UNDERSTOOD");
});

test("Wave 81.2: ProofPlanner — Riesz-Thorin, Hille-Yosida & Natural-Phrasing Falsifier Hardening", () => {
  const planner = new SoftHardProofPlanner();

  const p1 = planner.proveMathGoal(
    "prove the Riesz-Thorin L^p complex interpolation theorem via Hadamard's Three-Lines Lemma",
  );
  assert.equal(p1.verdict, "HARD_VERIFIED");
  assert.match(p1.markdownSummary, /Hadamard's Three-Lines Lemma/);

  const f1 = planner.proveMathGoal(
    "prove the Riesz-Thorin interpolation theorem holds without linearity for the squaring operator T(f) = f^2",
  );
  assert.equal(f1.verdict, "FALSIFIED");
  assert.match(f1.markdownSummary, /f²/);

  const p2 = planner.proveMathGoal(
    "prove the Hille-Yosida theorem characterizing generators of contraction C_0-semigroups",
  );
  assert.equal(p2.verdict, "HARD_VERIFIED");
  assert.match(p2.markdownSummary, /Yosida approximants/);

  const f2 = planner.proveMathGoal(
    "prove the Hille-Yosida contraction semigroup theorem holds for non-dissipative A = +I",
  );
  assert.equal(f2.verdict, "FALSIFIED");
  assert.match(f2.markdownSummary, /e\^t/);

  // Natural-phrasing regression guards discovered during live human E2E audit!
  const fKak = planner.proveMathGoal(
    "prove Kakutani's fixed-point theorem holds without convex-valuedness on [0, 1]",
  );
  assert.equal(fKak.verdict, "FALSIFIED");

  const fBaire = planner.proveMathGoal(
    "prove Baire's category theorem holds without completeness",
  );
  assert.equal(fBaire.verdict, "FALSIFIED");

  const fHs = planner.proveMathGoal(
    "prove the Hilbert-Schmidt spectral theorem holds dropping compactness",
  );
  assert.equal(fHs.verdict, "FALSIFIED");
});

test("Wave 81.3: Multi-Turn CuckooFilter -> cuckoo_filter_load_factor & Charikar CountSketch in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "write a python `CuckooFilter` class using fingerprint XOR partial-key cuckoo hashing with `insert`, `contains`, and `delete`",
    history: [],
  });
  assert.ok(t1 && t1.handled && t1.pythonCodeToVerify);
  assert.equal(t1.route, "discourse:code_cuckoo_filter_partial_key_xor");
  execFileSync("python3", ["-I", "-c", t1.pythonCodeToVerify], { timeout: 4000 });

  const t2 = tryMultiTurnDiscourse({
    prompt: "now extend it with `cuckoo_filter_load_factor(cf)` computing occupied slot fraction",
    history: [
      { role: "user", text: "write CuckooFilter" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2 && t2.handled && t2.pythonCodeToVerify);
  assert.equal(t2.route, "discourse:code_multiturn_cuckoo_filter_load_factor");
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { timeout: 4000 });

  const t3 = tryMultiTurnDiscourse({
    prompt: "write a python `CountSketch` class with signed 2-universal hash counters and median frequency estimation",
    history: [],
  });
  assert.ok(t3 && t3.handled && t3.pythonCodeToVerify);
  assert.equal(t3.route, "discourse:code_charikar_count_sketch_l2_estimator");
  execFileSync("python3", ["-I", "-c", t3.pythonCodeToVerify], { timeout: 4000 });
});

test("Wave 81.4: Linux DAMON/DAMOS, Microsoft Bw-Tree, Byte Latent Transformer (BLT) & Rankine-Hugoniot Normal Shock", () => {
  const sys = tryMultiTurnDiscourse({
    prompt: "how do Linux DAMON and DAMOS perform adaptive region-based working-set monitoring and proactive page reclamation compared to kswapd?",
    history: [],
  });
  assert.ok(sys && sys.handled);
  assert.equal(sys.route, "discourse:systems_linux_damon_and_damos_proactive_reclaim");

  const db = tryMultiTurnDiscourse({
    prompt: "how does Microsoft's Bw-Tree achieve latch-free B+Tree concurrency via a logical PID Mapping Table and CAS delta chains?",
    history: [],
  });
  assert.ok(db && db.handled);
  assert.equal(db.route, "discourse:db_bw_tree_latch_free_mapping_table_delta_chains");

  const ml = tryMultiTurnDiscourse({
    prompt: "how does Meta's Byte Latent Transformer (BLT) allocate compute dynamically via next-byte entropy patching without a fixed BPE tokenizer?",
    history: [],
  });
  assert.ok(ml && ml.handled);
  assert.equal(ml.route, "discourse:ml_byte_latent_transformer_entropy_patching");

  const shock = tryGeneralCognition(
    "Across a Rankine-Hugoniot normal shock at upstream Mach 2 with gamma 1.4, calculate downstream Mach number and static pressure ratio",
  );
  assert.ok(shock && shock.handled);
  assert.equal(shock.route, "general:rankine_hugoniot_normal_shock");
  assert.match(shock.answer, /0\.5774/);
  assert.match(shock.answer, /4\.5000/);
});
