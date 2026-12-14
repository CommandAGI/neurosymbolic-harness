import assert from "node:assert/strict";
import test from "node:test";
import { execFileSync } from "node:child_process";

import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { trySolveWordProblem } from "../dist/general-cognition.js";
import { decomposeGuiInstruction } from "../dist/computaco.js";

const isKnown = () => true;

test("Wave 60.1: Epistemic M/M/1 Queueing Sojourn W=1/(mu-lambda) + Utilization QA & Angular Momentum L=I*omega", async () => {
  const eng1 = new EpistemicComprehensionEngine();
  // lambda = 80 req/s, mu = 100 req/s => W = 1/(100-80) = 0.05 s = 50 ms != 90 ms!
  const r1 = await eng1.ingest(
    "Arrival rate is 80 req/s. Service rate is 100 req/s. Mean sojourn latency is 90 ms.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.ok(r1.gaps.some((g) => g.kind === "quantitative_inconsistency" && /50 ms/i.test(g.detail)));
  assert.ok(r1.probes.some((p) => p.kind === "mm1_queueing_sojourn_reconciliation" && p.passed === false));

  const fix1 = await eng1.tryResolveClarificationAsync("Mean sojourn latency is 50 ms");
  assert.equal(fix1?.handled, true);
  assert.equal(fix1?.report?.verdict, "UNDERSTOOD");

  // rho = 80/100 = 80%, W_q = 0.8 / 20 = 0.04 s = 40 ms!
  const qa1 = eng1.tryAnswerFollowUp("Based on that M/M/1 queue spec, what are the server utilization and queueing wait time?");
  assert.equal(qa1?.route, "comprehension:admitted_mm1_utilization_wait_query");
  assert.match(qa1?.answer || "", /Utilization = 80%, Mean Queueing Wait = 40 ms/);

  // Angular Momentum Conservation: I = 5 kg*m^2, omega = 40 rad/s => L = 200 kg*m^2/s != 280 kg*m^2/s!
  const engAm = new EpistemicComprehensionEngine();
  const rAm = await engAm.ingest(
    "Reaction wheel moment of inertia is 5 kg*m^2. Wheel angular velocity is 40 rad/s. Angular momentum is 280 kg*m^2/s.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(rAm.verdict, "UNDERSTOOD");
  assert.ok(rAm.gaps.some((g) => g.kind === "quantitative_inconsistency" && /200 kg\*m\^2\/s/i.test(g.detail)));

  const fixAm = await engAm.tryResolveClarificationAsync("Angular momentum is 200 kg*m^2/s");
  assert.equal(fixAm?.handled, true);
  assert.equal(fixAm?.report?.verdict, "UNDERSTOOD");
});

test("Wave 60.2: ProofPlanner — Minkowski l_p Triangle Inequality & Weyl Hermitian Eigenvalue Perturbation (+ Falsifiers)", () => {
  const planner = new SoftHardProofPlanner();

  const minkOk = planner.proveMathGoal("Prove Minkowski's l_p triangle inequality ||x + y||_p <= ||x||_p + ||y||_p for p >= 1.");
  assert.equal(minkOk.verdict, "HARD_VERIFIED");
  assert.match(minkOk.markdownSummary, /6\.308[\s\S]*7\.4813/);

  const minkBad = planner.proveMathGoal("Prove Minkowski's triangle inequality holds for p = 1/2 where 0 < p < 1.");
  assert.equal(minkBad.verdict, "FALSIFIED");
  assert.match(minkBad.markdownSummary, /2² = 4[\s\S]*< 4/);

  const weylOk = planner.proveMathGoal("Prove Weyl's eigenvalue perturbation inequality |lambda_k(A + E) - lambda_k(A)| <= ||E||_2 for Hermitian matrices.");
  assert.equal(weylOk.verdict, "HARD_VERIFIED");
  assert.match(weylOk.markdownSummary, /0\.3028/);

  const weylBad = planner.proveMathGoal("Prove Weyl's eigenvalue perturbation inequality |lambda_k(A + E) - lambda_k(A)| <= ||E||_2 holds for all non-Hermitian Jordan matrices.");
  assert.equal(weylBad.verdict, "FALSIFIED");
  assert.match(weylBad.markdownSummary, /1,000 · ‖E‖₂/);
});

test("Wave 60.3: Multi-Turn Fenwick2D -> 2D Range-Add Point-Query & FWHT XOR Convolution + OS Qualifier Decomposition", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "Write a Python class `Fenwick2D` supporting O(log R log C) point `add` and submatrix `rect_sum`.",
    history: [],
  });
  assert.ok(t1 && t1.handled && t1.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", t1.pythonCodeToVerify], { timeout: 4000 });

  const t2 = tryMultiTurnDiscourse({
    prompt: "Now extend `Fenwick2D` with `range_add_point_query_2d(rows, cols, rect_updates, point_queries)` using 4-corner difference updates.",
    history: [
      { role: "user", text: "Write Fenwick2D" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2 && t2.handled && t2.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { timeout: 4000 });

  const fwht = tryMultiTurnDiscourse({
    prompt: "Write a Python function `fwht_xor_convolution(a, b)` using the Fast Walsh-Hadamard Transform.",
    history: [],
  });
  assert.ok(fwht && fwht.handled && fwht.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", fwht.pythonCodeToVerify], { timeout: 4000 });

  // Verify natural OS desktop qualifier stripping ("On that unkernel-windows desktop, open Notepad, ...")
  const sgs = decomposeGuiInstruction(
    'On that unkernel-windows desktop, open Notepad, create a directory win_audit, write "WIN32_OK=true" to win_audit/status.ini, and read win_audit/status.ini back',
  );
  assert.equal(sgs.length, 5);
  assert.equal(sgs[0].kind, "open_app");
  assert.equal(sgs[0].canonicalApp, "editor");
  assert.equal(sgs[1].kind, "open_app");
  assert.equal(sgs[1].canonicalApp, "terminal");
  assert.equal(sgs[2].kind, "shell_command");
  assert.equal(sgs[3].kind, "shell_command");
  assert.equal(sgs[4].kind, "shell_command");
  assert.equal(sgs[4].expectedReadFile, "win_audit/status.ini");
});

test("Wave 60.4: Linux MGLRU + PSI + systemd-oomd, Flexible Paxos, PRM/REBASE Test-Time Scaling & LMTD Heat-Exchanger Solver", () => {
  const mglru = tryMultiTurnDiscourse({
    prompt: "How do Linux MGLRU (Multi-Generational LRU), PSI memory.pressure, and systemd-oomd prevent kswapd page-reclaim thrashing?",
    history: [],
  });
  assert.ok(mglru && mglru.handled);
  assert.match(mglru.answer, /page tables[\s\S]*PSI[\s\S]*systemd-oomd/i);

  const fpaxos = tryMultiTurnDiscourse({
    prompt: "How does Flexible Paxos (FPaxos) relax strict majority quorums using |Q_1| + |Q_2| > N to accelerate steady-state Phase-2 replication?",
    history: [],
  });
  assert.ok(fpaxos && fpaxos.handled);
  assert.match(fpaxos.answer, /Q_1 \\cap Q_2 \\neq \\emptyset[\s\S]*\|Q_2\| = 3[\s\S]*\|Q_1\| = 8/);

  const prm = tryMultiTurnDiscourse({
    prompt: "Why does test-time compute scaling with a Process Reward Model (PRM) and REBASE or MCTS tree search outperform Self-Consistency majority voting?",
    history: [],
  });
  assert.ok(prm && prm.handled);
  assert.match(prm.answer, /Majority Voting[\s\S]*REBASE/i);

  const lmtd = trySolveWordProblem(
    "Calculate the log-mean temperature difference (LMTD) and heat-transfer duty for a counterflow heat exchanger with delta T_1 = 80 K, delta T_2 = 20 K, overall heat-transfer coefficient 500 W/(m^2*K), and exchange area 10 m^2.",
  );
  assert.ok(lmtd && lmtd.handled);
  assert.match(lmtd.answer, /43\.281[\s\S]*216\.404/);
});
