import test from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";

test("Wave 97.1: Epistemic Burr Type XII Median + Unit Survival QA & Supersonic Mach Cone Half-Angle Conservation", async () => {
  const eng1 = new EpistemicComprehensionEngine();
  const r1 = await eng1.ingest(
    "A Burr distribution has inner shape 2 and outer shape 1. Burr median is 3.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  const fix1 = await eng1.tryResolveClarificationAsync("Burr median is 1");
  assert.equal(fix1?.report?.verdict, "UNDERSTOOD");
  const qa1 = eng1.tryAnswerFollowUp("Based on that Burr distribution, what is the Burr unit survival?");
  assert.equal(qa1?.route, "comprehension:admitted_burr_unit_survival_query");
  assert.match(qa1?.answer ?? "", /0\.5/);

  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "A supersonic aircraft flies at Mach 2. Mach cone half-angle is 45 deg.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  const fix2 = await eng2.tryResolveClarificationAsync("Mach cone half-angle is 30 deg");
  assert.equal(fix2?.report?.verdict, "UNDERSTOOD");
});

test("Wave 97.2: Sperner's Simplicial Lemma & Bollobás's Set-Pairs Inequality (+ Falsifiers)", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Sperner's lemma guarantees an odd number of panchromatic n-simplices").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Sperner's lemma holds for an arbitrary boundary coloring without Sperner boundary conditions").verdict,
    "FALSIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Bollobas's set-pairs inequality sum C(|A_i| + |B_i|, |A_i|)^(-1) <= 1").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Bollobas's set-pairs inequality allows 7 pairs with a = 2 and b = 2 strictly more than C(a + b, a)").verdict,
    "FALSIFIED",
  );
});

test("Wave 97.3: Multi-Turn BWTFMIndex -> fm_locate_positions & Thaler-Ravishankar hrw_rendezvous_hash in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "write Ferragina and Manzini's Burrows-Wheeler `BWTFMIndex` class in python with `count_pattern`",
    history: [],
  });
  assert.equal(t1?.route, "discourse:code_ferragina_manzini_bwt_fm_index");
  execFileSync("python3", ["-I", "-c", t1.pythonCodeToVerify], { timeout: 4000 });

  const t2 = tryMultiTurnDiscourse({
    prompt: "now extend the BWTFMIndex with `fm_locate_positions(fm, pattern)` to return sorted match offsets",
    history: [
      { role: "user", text: "write BWTFMIndex" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_fm_locate_positions");
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { timeout: 4000 });

  const hrw = tryMultiTurnDiscourse({
    prompt: "write Thaler and Ravishankar's Highest Random Weight `hrw_rendezvous_hash(key, nodes)` function in python",
    history: [],
  });
  assert.equal(hrw?.route, "discourse:code_thaler_ravishankar_hrw_rendezvous_hash");
  execFileSync("python3", ["-I", "-c", hrw.pythonCodeToVerify], { timeout: 4000 });
});

test("Wave 97.4: Linux SCHED_DEADLINE EDF/CBS, SQLite WAL2, DeepSeek mHC & Supersonic Mach Cone Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does Linux SCHED_DEADLINE combine Earliest Deadline First (EDF) and Constant Bandwidth Server (CBS) throttling?", history: [] })?.route,
    "discourse:systems_linux_sched_deadline_edf_cbs_realtime",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does SQLite WAL2 dual write-ahead logging eliminate checkpoint starvation?", history: [] })?.route,
    "discourse:db_sqlite_wal2_dual_wal_vs_checkpoint_starvation",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how do Manifold-Constrained Hyper-Connections (mHC) use Sinkhorn projection onto the Birkhoff polytope?", history: [] })?.route,
    "discourse:ml_mhc_manifold_constrained_hyper_connections_sinkhorn",
  );
  const mc = tryGeneralCognition("Calculate the supersonic Mach cone half-angle for a jet flying at Mach 2");
  assert.ok(mc && mc.handled);
  assert.match(mc.answer, /30\.00(?:\d*)\^\\circ/);
});
