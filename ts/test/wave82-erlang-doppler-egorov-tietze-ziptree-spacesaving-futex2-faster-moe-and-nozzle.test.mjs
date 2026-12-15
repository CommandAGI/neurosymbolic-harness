import test from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";

test("Wave 82.1: Epistemic Erlang-k Variance + Mean QA & Acoustic Doppler Frequency Shift Conservation (112 Families!)", async () => {
  const eng1 = new EpistemicComprehensionEngine();
  const r1 = await eng1.ingest(
    "An Erlang multi-stage lifetime has stages 4 and rate 0.5. Erlang variance is 8.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.equal(r1.quarantinedClaims.length, 1);
  assert.match(r1.gaps[0].detail, /16/);

  const fix1 = await eng1.tryResolveClarificationAsync("Erlang variance is 16");
  assert.ok(fix1 && fix1.handled);
  assert.equal(fix1.report.verdict, "UNDERSTOOD");

  const qa1 = eng1.tryAnswerFollowUp("Based on that Erlang distribution, what is the Erlang mean?");
  assert.ok(qa1 && qa1.handled);
  assert.equal(qa1.route, "comprehension:admitted_erlang_mean_query");
  assert.match(qa1.answer, /\b8\b/);

  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "Source acoustic frequency is 680 Hz. Sound propagation speed is 340 m/s. Approaching source speed is 34 m/s. Observed Doppler frequency is 820 Hz.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  assert.equal(r2.quarantinedClaims.length, 1);
  assert.match(r2.gaps[0].detail, /755\.5556 Hz/);

  const fix2 = await eng2.tryResolveClarificationAsync("Observed Doppler frequency is 755.5556 Hz");
  assert.ok(fix2 && fix2.handled);
  assert.equal(fix2.report.verdict, "UNDERSTOOD");
});

test("Wave 82.2: ProofPlanner — Egorov Almost-Uniform Convergence & Tietze Continuous Extension (+ Falsifiers)", () => {
  const planner = new SoftHardProofPlanner();
  const p1 = planner.proveMathGoal(
    "prove Egorov's theorem that pointwise a.e. convergence on a finite measure space implies almost-uniform convergence",
  );
  assert.equal(p1.verdict, "HARD_VERIFIED");
  assert.match(p1.markdownSummary, /FINITE measure/);

  const f1 = planner.proveMathGoal(
    "prove Egorov's theorem holds on an infinite measure space like Lebesgue measure on R",
  );
  assert.equal(f1.verdict, "FALSIFIED");

  const p2 = planner.proveMathGoal(
    "prove Tietze's continuous extension theorem for closed subsets of normal spaces",
  );
  assert.equal(p2.verdict, "HARD_VERIFIED");
  assert.match(p2.markdownSummary, /Weierstrass M-test/);

  const f2 = planner.proveMathGoal(
    "prove Tietze's extension theorem holds for non-closed open subset (0, 1] with sin(1/x)",
  );
  assert.equal(f2.verdict, "FALSIFIED");
});

test("Wave 82.3: Multi-Turn Tarjan ZipTree -> zip_tree_range_count & Metwally SpaceSaving in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "write a python Tarjan `ZipTree` class using geometric ranks and `unzip`/`zip` pointer surgery",
    history: [],
  });
  assert.ok(t1 && t1.handled && t1.pythonCodeToVerify);
  assert.equal(t1.route, "discourse:code_tarjan_zip_tree_geometric_ranks");
  execFileSync("python3", ["-I", "-c", t1.pythonCodeToVerify], { timeout: 4000 });

  const t2 = tryMultiTurnDiscourse({
    prompt: "now extend it with `zip_tree_range_count(zt, lo, hi)` counting keys in [lo, hi]",
    history: [
      { role: "user", text: "write ZipTree" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2 && t2.handled && t2.pythonCodeToVerify);
  assert.equal(t2.route, "discourse:code_multiturn_zip_tree_range_count");
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { timeout: 4000 });

  const t3 = tryMultiTurnDiscourse({
    prompt: "write a python Metwally `SpaceSaving` heavy-hitter stream counter class tracking maximum overestimation error",
    history: [],
  });
  assert.ok(t3 && t3.handled && t3.pythonCodeToVerify);
  assert.equal(t3.route, "discourse:code_metwally_space_saving_heavy_hitters");
  execFileSync("python3", ["-I", "-c", t3.pythonCodeToVerify], { timeout: 4000 });
});

test("Wave 82.4: Linux futex2/futex_waitv, Microsoft FASTER HybridLog, Aux-Loss-Free MoE & Choked Nozzle", () => {
  const sys = tryMultiTurnDiscourse({
    prompt: "how do Linux futex_waitv and futex2 eliminate single-lock emulation overhead for Wine/Proton and global NUMA futex hash contention?",
    history: [],
  });
  assert.ok(sys && sys.handled);
  assert.equal(sys.route, "discourse:systems_linux_futex2_and_futex_waitv");

  const db = tryMultiTurnDiscourse({
    prompt: "how does Microsoft FASTER's HybridLog combine in-place mutable RAM updates with Copy-on-Write read-only and disk regions under epoch protection?",
    history: [],
  });
  assert.ok(db && db.handled);
  assert.equal(db.route, "discourse:db_microsoft_faster_hybridlog_epoch_kv");

  const ml = tryMultiTurnDiscourse({
    prompt: "how do SpecInfer and Sequoia optimize hardware-aware token-tree speculative decoding via tree-attention masks and dynamic programming?",
    history: [],
  });
  assert.ok(ml && ml.handled);
  assert.equal(ml.route, "discourse:ml_specinfer_sequoia_hardware_tree_speculative_decoding");

  const noz = tryGeneralCognition(
    "For an isentropic choked nozzle with stagnation pressure 1000 kPa and gamma 1.4, calculate the critical pressure ratio and throat pressure",
  );
  assert.ok(noz && noz.handled);
  assert.equal(noz.route, "general:isentropic_choked_nozzle_critical_ratio");
  assert.match(noz.answer, /0\.5283/);
  assert.match(noz.answer, /528\.28/);
});
