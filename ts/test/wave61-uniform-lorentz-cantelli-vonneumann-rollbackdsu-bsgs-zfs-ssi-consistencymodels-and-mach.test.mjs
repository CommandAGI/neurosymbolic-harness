import assert from "node:assert/strict";
import test from "node:test";
import { execFileSync } from "node:child_process";

import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { trySolveWordProblem } from "../dist/general-cognition.js";

const isKnown = () => true;

test("Wave 61.1: Epistemic Uniform(a,b) Moments + Sub-Interval QA & Magnetic Lorentz Force F=B*I*L", async () => {
  const eng1 = new EpistemicComprehensionEngine();
  // X ~ Uniform(10, 40) => E[X] = 25, Var(X) = 900 / 12 = 75 != 110!
  const r1 = await eng1.ingest(
    "Signal jitter follows a continuous uniform distribution from 10 to 40. Mean signal jitter is 25. Variance of signal jitter is 110.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.ok(r1.gaps.some((g) => g.kind === "quantitative_inconsistency" && /= 75\b/i.test(g.detail)));
  assert.ok(r1.probes.some((p) => p.kind === "uniform_interval_moment_reconciliation" && p.passed === false));

  const fix1 = await eng1.tryResolveClarificationAsync("Variance of signal jitter is 75");
  assert.equal(fix1?.handled, true);
  assert.equal(fix1?.report?.verdict, "UNDERSTOOD");

  // P(16 <= X <= 28) = (28 - 16) / (40 - 10) = 12 / 30 = 40% (0.4000)!
  const qa1 = eng1.tryAnswerFollowUp("Based on that uniform distribution spec, what is the probability of falling between 16 and 28?");
  assert.equal(qa1?.route, "comprehension:admitted_uniform_subinterval_query");
  assert.match(qa1?.answer || "", /40% \(0\.4000\)/);

  // Magnetic Lorentz Force: B = 2 tesla, I = 15 A, L = 50 cm (0.5 m) => F = 15 N != 25 N!
  const engLor = new EpistemicComprehensionEngine();
  const rLor = await engLor.ingest(
    "Magnetic flux density is 2 tesla. Conductor current is 15 A. Active wire length is 50 cm. Magnetic Lorentz force is 25 N.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(rLor.verdict, "UNDERSTOOD");
  assert.ok(rLor.gaps.some((g) => g.kind === "quantitative_inconsistency" && /15 N/i.test(g.detail)));

  const fixLor = await engLor.tryResolveClarificationAsync("Magnetic Lorentz force is 15 N");
  assert.equal(fixLor?.handled, true);
  assert.equal(fixLor?.report?.verdict, "UNDERSTOOD");
});

test("Wave 61.2: ProofPlanner — Cantelli's One-Sided Inequality & Von Neumann's Trace Inequality (+ Falsifiers)", () => {
  const planner = new SoftHardProofPlanner();

  const cantOk = planner.proveMathGoal("Prove Cantelli's one-sided inequality P(X - mu >= a) <= sigma^2 / (sigma^2 + a^2) for a > 0.");
  assert.equal(cantOk.verdict, "HARD_VERIFIED");
  assert.match(cantOk.markdownSummary, /t\* = σ² \/ a/);

  const cantBad = planner.proveMathGoal("Prove Cantelli's inequality bounds two-sided deviations P(|X - mu| >= a) <= sigma^2 / (sigma^2 + a^2).");
  assert.equal(cantBad.verdict, "FALSIFIED");
  assert.match(cantBad.markdownSummary, /1 \/ \(1 \+ 1\) = 1\/2/);

  const vnOk = planner.proveMathGoal("Prove Von Neumann's trace inequality Re tr(A* B) <= sum sigma_i(A) sigma_i(B).");
  assert.equal(vnOk.verdict, "HARD_VERIFIED");
  assert.match(vnOk.markdownSummary, /doubly stochastic[\s\S]*14 = 3·4 \+ 1·2/);

  const vnBad = planner.proveMathGoal("Prove Von Neumann's trace inequality holds with eigenvalues |tr(A* B)| <= sum |lambda_i(A)| |lambda_i(B)|.");
  assert.equal(vnBad.verdict, "FALSIFIED");
  assert.match(vnBad.markdownSummary, /\[\[0, 1\], \[0, 0\]\]/);
});

test("Wave 61.3: Multi-Turn RollbackDSU -> Offline Dynamic Bipartiteness & Shanks BSGS Discrete Log executed in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "Write a Python class `RollbackDSU` supporting O(log n) union-by-size and O(1) rollback.",
    history: [],
  });
  assert.ok(t1 && t1.handled && t1.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", t1.pythonCodeToVerify], { timeout: 4000 });

  const t2 = tryMultiTurnDiscourse({
    prompt: "Now extend `RollbackDSU` with `offline_dynamic_bipartiteness(n, edge_intervals, total_steps)` over a time segment tree.",
    history: [
      { role: "user", text: "Write RollbackDSU" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2 && t2.handled && t2.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { timeout: 4000 });

  const bsgs = tryMultiTurnDiscourse({
    prompt: "Write a Python function `discrete_log_bsgs(a, b, m)` using Baby-Step Giant-Step.",
    history: [],
  });
  assert.ok(bsgs && bsgs.handled && bsgs.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", bsgs.pythonCodeToVerify], { timeout: 4000 });
});

test("Wave 61.4: ext4 Journaling vs ZFS/Btrfs CoW, SI Write-Skew vs SSI, Consistency Models/DPM-Solver++ & Compressible Mach Stagnation Solver", () => {
  const fs1 = tryMultiTurnDiscourse({
    prompt: "Compare ext4 journaling modes (data=ordered vs data=journal) against ZFS and Btrfs Copy-on-Write for eliminating the RAID-5 write-hole.",
    history: [],
  });
  assert.ok(fs1 && fs1.handled);
  assert.match(fs1.answer, /data=ordered[\s\S]*uberblock[\s\S]*write hole/i);

  const ssi = tryMultiTurnDiscourse({
    prompt: "Explain the Snapshot Isolation write-skew anomaly and how Serializable Snapshot Isolation (SSI) detects dangerous rw-antidependency structures.",
    history: [],
  });
  assert.ok(ssi && ssi.handled);
  assert.match(ssi.answer, /on_call[\s\S]*SIREAD[\s\S]*rw-antidependenc/i);

  const cm = tryMultiTurnDiscourse({
    prompt: "How do Consistency Models and DPM-Solver++ accelerate 1,000-step DDPM diffusion sampling via the PF-ODE?",
    history: [],
  });
  assert.ok(cm && cm.handled);
  assert.match(cm.answer, /DPM-Solver\+\+[\s\S]*self-consistency/i);

  const mach = trySolveWordProblem(
    "An aircraft flies at true airspeed 600 m/s in air at static temperature 220 K (gamma = 1.4, specific gas constant 287.05 J/(kg*K)). Calculate the local speed of sound, Mach number, and isentropic stagnation temperature.",
  );
  assert.ok(mach && mach.handled);
  assert.match(mach.answer, /297\.34[\s\S]*2\.0179[\s\S]*399\.16/);
});
