import assert from "node:assert/strict";
import test from "node:test";
import { execFileSync } from "node:child_process";

import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { trySolveWordProblem } from "../dist/general-cognition.js";

const isKnown = () => true;

test("Wave 80.1 (80-Wave Milestone!): Epistemic Gumbel Variance + Mean QA & Malus Polarizer Intensity Conservation (108 Families!)", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest(
    "A Gumbel extreme-value distribution has location 10 and scale 3. Gumbel variance is 9.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.ok(r1.gaps.some((g) => g.kind === "quantitative_inconsistency" && /14\.8044/.test(g.detail)));

  const rep1 = await eng.tryResolveClarificationAsync("Gumbel variance is 14.8044");
  assert.equal(rep1?.handled, true);
  assert.equal(rep1?.report?.verdict, "UNDERSTOOD");

  const qa1 = eng.tryAnswerFollowUp("Based on that Gumbel distribution, what is the Gumbel mean?");
  assert.equal(qa1?.route, "comprehension:admitted_gumbel_mean_query");
  assert.match(qa1?.answer || "", /= 11\.7316\b/);

  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "Incident light intensity is 400 W/m^2. Polarizer analyzer angle is 60 deg. Transmitted light intensity is 200 W/m^2.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  assert.ok(r2.gaps.some((g) => g.kind === "quantitative_inconsistency" && /100 W\/m\^2/.test(g.detail)));

  const rep2 = await eng2.tryResolveClarificationAsync("Transmitted light intensity is 100 W/m^2");
  assert.equal(rep2?.handled, true);
  assert.equal(rep2?.report?.verdict, "UNDERSTOOD");
});

test("Wave 80.2: ProofPlanner — Hilbert-Schmidt Compact Self-Adjoint Spectral Theorem & Kakutani Fixed-Point Theorem (+ Falsifiers)", () => {
  const planner = new SoftHardProofPlanner();
  const p1 = planner.proveMathGoal(
    "prove the Hilbert-Schmidt Spectral Theorem for compact self-adjoint operators on a Hilbert space",
  );
  assert.equal(p1.verdict, "HARD_VERIFIED");
  assert.match(p1.markdownSummary, /Banach–Alaoglu/);

  const f1 = planner.proveMathGoal(
    "prove the compact self-adjoint spectral theorem holds for non-compact multiplication operator M_x on L^2([0, 1])",
  );
  assert.equal(f1.verdict, "FALSIFIED");
  assert.match(f1.markdownSummary, /σ_p\(M_x\) = ∅/);

  const p2 = planner.proveMathGoal(
    "prove Kakutani's set-valued fixed-point theorem for compact convex-valued correspondences",
  );
  assert.equal(p2.verdict, "HARD_VERIFIED");
  assert.match(p2.markdownSummary, /Brouwer's Fixed-Point Theorem/);

  const f2 = planner.proveMathGoal(
    "prove Kakutani's fixed-point theorem holds without convex-valued sets for two-point values",
  );
  assert.equal(f2.verdict, "FALSIFIED");
  assert.match(f2.markdownSummary, /\{0, 1\}/);
});

test("Wave 80.3: Multi-Turn RobinHoodHashMap -> robin_hood_max_psl & Fagin ExtendibleHashing in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "write a python `RobinHoodHashMap` class using PSL displacement and backward-shift deletion",
    history: [],
  });
  assert.ok(t1 && t1.handled && t1.pythonCodeToVerify);
  assert.equal(t1.route, "discourse:code_robin_hood_hashmap_backward_shift");
  execFileSync("python3", ["-I", "-c", t1.pythonCodeToVerify], { timeout: 4000 });

  const t2 = tryMultiTurnDiscourse({
    prompt: "now extend it with `robin_hood_max_psl(table)` measuring maximum probe sequence length",
    history: [
      { role: "user", text: "write RobinHoodHashMap" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2 && t2.handled && t2.pythonCodeToVerify);
  assert.equal(t2.route, "discourse:code_multiturn_robin_hood_max_psl");
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { timeout: 4000 });

  const t3 = tryMultiTurnDiscourse({
    prompt: "write a python Fagin `ExtendibleHashing` class with `global_depth` directory doubling and `local_depth` bucket splitting",
    history: [],
  });
  assert.ok(t3 && t3.handled && t3.pythonCodeToVerify);
  assert.equal(t3.route, "discourse:code_fagin_extendible_hashing");
  execFileSync("python3", ["-I", "-c", t3.pythonCodeToVerify], { timeout: 4000 });
});

test("Wave 80.4: Linux sched_ext eBPF CPU Schedulers, Silo Epoch Multicore OCC, TTT/Titans Neural Memory & Mach Cone", () => {
  const s1 = tryMultiTurnDiscourse({
    prompt: "how does Linux sched_ext (BPF_PROG_TYPE_SCHED_EXT) allow pluggable eBPF CPU schedulers with safe EEVDF fallback?",
    history: [],
  });
  assert.ok(s1?.handled);
  assert.equal(s1.route, "discourse:systems_linux_sched_ext_ebpf_cpu_scheduler");

  const s2 = tryMultiTurnDiscourse({
    prompt: "how does Silo achieve multicore OLTP scalability via coarse epochs and decentralized TID words?",
    history: [],
  });
  assert.ok(s2?.handled);
  assert.equal(s2.route, "discourse:db_silo_epoch_based_multicore_occ");

  const s3 = tryMultiTurnDiscourse({
    prompt: "how do Test-Time Training layers (TTT-MLP) and Titans update neural long-term memory via inner-loop gradient descent?",
    history: [],
  });
  assert.ok(s3?.handled);
  assert.equal(s3.route, "discourse:ml_ttt_layers_and_titans_neural_memory");

  const s4 = trySolveWordProblem(
    "For supersonic flight at Mach 2, calculate the Mach cone half-angle",
  );
  assert.ok(s4?.handled);
  assert.equal(s4.route, "general:supersonic_mach_cone_half_angle");
  assert.match(s4.answer, /30\.00\^\\circ/);
});
