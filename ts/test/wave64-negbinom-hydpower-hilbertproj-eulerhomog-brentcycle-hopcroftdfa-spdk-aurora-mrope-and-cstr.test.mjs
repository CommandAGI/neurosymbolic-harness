import assert from "node:assert/strict";
import test from "node:test";
import { execFileSync } from "node:child_process";

import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { trySolveWordProblem } from "../dist/general-cognition.js";

const isKnown = () => true;

test("Wave 64.1: Epistemic Negative Binomial Waiting Mean + Failures QA & Hydraulic Fluid Power P=dP*Q", async () => {
  const eng1 = new EpistemicComprehensionEngine();
  // r = 5, p = 25% (0.25) => E[T_r] = 5 / 0.25 = 20 != 30!
  const r1 = await eng1.ingest(
    "Independent packet probes with success probability 25% repeat until 5 successes occur. Expected total trials is 30.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.ok(r1.gaps.some((g) => g.kind === "quantitative_inconsistency" && /= 20\b/i.test(g.detail)));
  assert.ok(r1.probes.some((p) => p.kind === "negative_binomial_waiting_reconciliation" && p.passed === false));

  const fix1 = await eng1.tryResolveClarificationAsync("Expected total trials is 20");
  assert.equal(fix1?.handled, true);
  assert.equal(fix1?.report?.verdict, "UNDERSTOOD");

  // E[F_r] = 5 * 0.75 / 0.25 = 15, Var(T_r) = 5 * 0.75 / 0.0625 = 60!
  const qa1 = eng1.tryAnswerFollowUp("Based on that negative binomial spec, what is the expected number of failures before 5 successes?");
  assert.equal(qa1?.route, "comprehension:admitted_negbinom_failures_query");
  assert.match(qa1?.answer || "", /Expected Failures = 15, Waiting Variance = 60/);

  // Hydraulic Fluid Power: dP = 200 bar (2e7 Pa), Q = 3 L/s (3e-3 m^3/s) => P = 60 kW != 90 kW!
  const engHyd = new EpistemicComprehensionEngine();
  const rHyd = await engHyd.ingest(
    "Pump differential pressure is 200 bar. Hydraulic volumetric flow is 3 L/s. Delivered hydraulic power is 90 kW.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(rHyd.verdict, "UNDERSTOOD");
  assert.ok(rHyd.gaps.some((g) => g.kind === "quantitative_inconsistency" && /60 kW/i.test(g.detail)));

  const fixHyd = await engHyd.tryResolveClarificationAsync("Delivered hydraulic power is 60 kW");
  assert.equal(fixHyd?.handled, true);
  assert.equal(fixHyd?.report?.verdict, "UNDERSTOOD");
});

test("Wave 64.2: ProofPlanner — Hilbert Space Convex Projection Theorem & Euler's Homogeneous Function Theorem (+ Falsifiers)", () => {
  const planner = new SoftHardProofPlanner();

  const hilbOk = planner.proveMathGoal("Prove the Hilbert space projection theorem onto a nonempty closed convex subset.");
  assert.equal(hilbOk.verdict, "HARD_VERIFIED");
  assert.match(hilbOk.markdownSummary, /Parallelogram Law[\s\S]*−1\.2 ≤ 0/);

  const hilbBad = planner.proveMathGoal("Prove the Hilbert space projection theorem guarantees a unique closest point for every non-convex closed subset.");
  assert.equal(hilbBad.verdict, "FALSIFIED");
  assert.match(hilbBad.markdownSummary, /\{−1, \+1\}/);

  const eulOk = planner.proveMathGoal("Prove Euler's homogeneous function theorem x . grad f(x) = k f(x) for degree-k homogeneous C^1 functions.");
  assert.equal(eulOk.verdict, "HARD_VERIFIED");
  assert.match(eulOk.markdownSummary, /15 = 3 · 5/);

  const eulBad = planner.proveMathGoal("Prove Euler's homogeneous function theorem holds for inhomogeneous mixed-degree f(x, y) = x^3 + x y.");
  assert.equal(eulBad.verdict, "FALSIFIED");
  assert.match(eulBad.markdownSummary, /5 ≠ 3·2 = 6/);
});

test("Wave 64.3: Multi-Turn Brent Cycle Detection -> 10^18 Functional Graph Step & Hopcroft DFA Minimization in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "Write a Python function `brent_cycle_find(f, x0)` implementing Brent's teleporting cycle-detection algorithm returning (mu, lambda).",
    history: [],
  });
  assert.ok(t1 && t1.handled && t1.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", t1.pythonCodeToVerify], { timeout: 4000 });

  const t2 = tryMultiTurnDiscourse({
    prompt: "Now extend `brent_cycle_find` with `functional_graph_kth_step(f, x0, k)` handling k = 10**18 in O(mu + lambda) time.",
    history: [
      { role: "user", text: "Write brent_cycle_find" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2 && t2.handled && t2.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { timeout: 4000 });

  const dfa = tryMultiTurnDiscourse({
    prompt: "Write a Python function `minimize_dfa_hopcroft(alphabet, transitions, start, accepting)` implementing Hopcroft's DFA minimization.",
    history: [],
  });
  assert.ok(dfa && dfa.handled && dfa.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", dfa.pythonCodeToVerify], { timeout: 4000 });
});

test("Wave 64.4: SPDK & io_uring IOPOLL, Amazon Aurora 4/6 Redo-Log Quorum, NaViT + M-RoPE & First-Order CSTR Solver", () => {
  const spdk = tryMultiTurnDiscourse({
    prompt: "Compare SPDK user-space NVMe queue pairs and Linux io_uring IORING_SETUP_IOPOLL against POSIX pread/pwrite on sub-10us NVMe SSDs.",
    history: [],
  });
  assert.ok(spdk && spdk.handled);
  assert.match(spdk.answer, /VFIO[\s\S]*IORING_SETUP_IOPOLL/i);

  const aur = tryMultiTurnDiscourse({
    prompt: "How does Amazon Aurora's 'The Log Is the Database' 4/6 cross-AZ redo-log storage quorum eliminate full-page writes and checkpoint network I/O?",
    history: [],
  });
  assert.ok(aur && aur.handled);
  assert.match(aur.answer, /V_W = 4[\s\S]*V_R = 3/);

  const nav = tryMultiTurnDiscourse({
    prompt: "How do NaViT native-resolution patch packing and Qwen2-VL 3D M-RoPE improve OCR and GUI grounding over fixed 224x224 ViT resizing?",
    history: [],
  });
  assert.ok(nav && nav.handled);
  assert.match(nav.answer, /NaViT[\s\S]*M-RoPE[\s\S]*temporal t, height h, width w/);

  const cstr = trySolveWordProblem(
    "A steady-state CSTR of reactor volume 200 L processes a liquid feed at feed flow rate 50 L/min with first-order rate constant 0.75 1/min and inlet concentration 2.0 mol/L. Calculate space-time, Damkohler number, conversion, and effluent concentration.",
  );
  assert.ok(cstr && cstr.handled);
  assert.match(cstr.answer, /4\.00[\s\S]*3\.000[\s\S]*75\.00\\?%[\s\S]*0\.5000/);
});
