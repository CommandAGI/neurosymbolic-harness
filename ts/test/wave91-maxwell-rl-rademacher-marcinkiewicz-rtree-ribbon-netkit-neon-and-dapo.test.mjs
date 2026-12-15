import test from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";

test("Wave 91.1: Epistemic Maxwell-Boltzmann Second Moment + Mode QA & RL Inductive Time-Constant Conservation (130 Families!)", async () => {
  const eng1 = new EpistemicComprehensionEngine();
  const r1 = await eng1.ingest(
    "A Maxwell-Boltzmann distribution has scale 4. Maxwell-Boltzmann mean square speed is 80.",
    { isKnownSymbol: () => false },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.equal(r1.quarantinedClaims.length, 1);
  assert.match(r1.gaps[0].detail, /\b48\b/);

  const fix1 = await eng1.tryResolveClarificationAsync("Maxwell-Boltzmann mean square speed is 48");
  assert.ok(fix1 && fix1.handled);
  assert.equal(fix1.report.verdict, "UNDERSTOOD");

  const qa1 = eng1.tryAnswerFollowUp("Based on that Maxwell-Boltzmann distribution, what is the Maxwell-Boltzmann mode?");
  assert.ok(qa1 && qa1.handled);
  assert.equal(qa1.route, "comprehension:admitted_maxwell_boltzmann_mode_query");
  assert.match(qa1.answer, /5\.6569/);

  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "Coil inductance is 120 mH. Coil resistance is 30 ohm. RL time constant is 9 ms.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  assert.equal(r2.quarantinedClaims.length, 1);
  assert.match(r2.gaps[0].detail, /4 ms/);

  const fix2 = await eng2.tryResolveClarificationAsync("RL time constant is 4 ms");
  assert.ok(fix2 && fix2.handled);
  assert.equal(fix2.report.verdict, "UNDERSTOOD");
});

test("Wave 91.2: ProofPlanner — Rademacher Lipschitz a.e. Differentiability & Marcinkiewicz Real Interpolation (+ Falsifiers)", () => {
  const planner = new SoftHardProofPlanner();
  const p1 = planner.proveMathGoal(
    "prove Rademacher's theorem that every locally Lipschitz map on R^n is Frechet differentiable Lebesgue almost everywhere",
  );
  assert.equal(p1.verdict, "HARD_VERIFIED");
  assert.match(p1.markdownSummary, /Fubini/);

  const f1 = planner.proveMathGoal(
    "prove Rademacher's theorem implies every Lipschitz function on R is everywhere differentiable at every point",
  );
  assert.equal(f1.verdict, "FALSIFIED");

  const p2 = planner.proveMathGoal(
    "prove the Marcinkiewicz real weak-type L^p interpolation theorem via Calderon truncation and the layer-cake formula",
  );
  assert.equal(p2.verdict, "HARD_VERIFIED");
  assert.match(p2.markdownSummary, /Calderón/);

  const f2 = planner.proveMathGoal(
    "prove Marcinkiewicz interpolation upgrades weak-type (1, 1) to strong-type (1, 1) at the lower endpoint p = 1",
  );
  assert.equal(f2.verdict, "FALSIFIED");
});

test("Wave 91.3: Multi-Turn Guttman 2D RTree -> rtree_nearest_rect & RocksDB Banded RibbonFilter in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "write Guttman's 2D spatial `RTree` class in python with `insert(rect, payload)` and `search_intersecting(query_rect)`",
    history: [],
  });
  assert.ok(t1 && t1.handled && t1.pythonCodeToVerify);
  assert.equal(t1.route, "discourse:code_guttman_2d_rtree");
  execFileSync("python3", ["-I", "-c", t1.pythonCodeToVerify], { timeout: 4000 });

  const t2 = tryMultiTurnDiscourse({
    prompt: "now extend the RTree with `rtree_nearest_rect(rt, px, py)` using MINDIST branch-and-bound",
    history: [
      { role: "user", text: "write RTree" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2 && t2.handled && t2.pythonCodeToVerify);
  assert.equal(t2.route, "discourse:code_multiturn_rtree_nearest_rect");
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { timeout: 4000 });

  const t3 = tryMultiTurnDiscourse({
    prompt: "write RocksDB's banded GF(2) `RibbonFilter` class in python with `contains(key)`",
    history: [],
  });
  assert.ok(t3 && t3.handled && t3.pythonCodeToVerify);
  assert.equal(t3.route, "discourse:code_rocksdb_banded_ribbon_filter");
  execFileSync("python3", ["-I", "-c", t3.pythonCodeToVerify], { timeout: 4000 });
});

test("Wave 91.4: Linux netkit eBPF Device, Neon Pageserver/Safekeeper Branching, ByteDance DAPO RLVR & RL Coil Solver", () => {
  const sys = tryMultiTurnDiscourse({
    prompt: "how does the Linux 6.7 netkit (BPF_PROG_TYPE_NETKIT) device in Cilium avoid veth pair softirq backlog thrashing?",
    history: [],
  });
  assert.ok(sys && sys.handled);
  assert.equal(sys.route, "discourse:systems_linux_netkit_ebpf_vs_veth_softirq");

  const db = tryMultiTurnDiscourse({
    prompt: "how does Neon disaggregate Postgres into Safekeepers and a Pageserver for instant copy-on-write LSN database branching?",
    history: [],
  });
  assert.ok(db && db.handled);
  assert.equal(db.route, "discourse:db_neon_pageserver_safekeeper_lsn_branching");

  const ml = tryMultiTurnDiscourse({
    prompt: "how does DAPO fix GRPO entropy collapse and advantage dilution using Clip-Higher, Dynamic Sampling, and token-level loss?",
    history: [],
  });
  assert.ok(ml && ml.handled);
  assert.equal(ml.route, "discourse:ml_dapo_clip_higher_and_token_level_rlvr");

  const rl = tryGeneralCognition(
    "For an RL series circuit with 120 mH inductance and 30 ohm resistance, calculate the time constant and corner frequency",
  );
  assert.ok(rl && rl.handled);
  assert.equal(rl.route, "general:rl_inductive_time_constant_and_corner");
  assert.match(rl.answer, /4\.0000\\text\{ ms\}/);
  assert.match(rl.answer, /39\.7887\\text\{ Hz\}/);
});
