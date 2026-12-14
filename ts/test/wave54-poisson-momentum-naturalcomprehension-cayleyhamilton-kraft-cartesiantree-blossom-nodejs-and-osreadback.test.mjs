import assert from "node:assert/strict";
import test from "node:test";
import { execFileSync } from "node:child_process";

import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { decomposeGuiInstruction } from "../dist/computaco.js";

const isKnown = () => true;

test("Wave 54.1: Epistemic Poisson Equidispersion + Zero-Event QA & Linear Momentum p=m*v Conservation", async () => {
  const eng1 = new EpistemicComprehensionEngine();
  const r1 = await eng1.ingest(
    "Packet drops follow a Poisson distribution with mean rate 4. Variance of packet drops is 9.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.ok(r1.gaps.some((g) => g.kind === "quantitative_inconsistency" && /equal λ = 4/i.test(g.detail)));
  assert.ok(r1.probes.some((p) => p.kind === "poisson_variance_rate_reconciliation" && p.passed === false));

  const fix1 = await eng1.tryResolveClarificationAsync("Variance of packet drops is 4");
  assert.equal(fix1?.handled, true);
  assert.equal(fix1?.report?.verdict, "UNDERSTOOD");

  const qa1 = eng1.tryAnswerFollowUp("Based on that Poisson model, what is the probability of zero packet drops?");
  assert.equal(qa1?.route, "comprehension:admitted_poisson_zero_prob_query");
  assert.match(qa1?.answer || "", /^\*\*1\.8316%\*\*/);

  // Linear Momentum: m = 15 kg, v = 12 m/s => p = 180 kg*m/s != 240 kg*m/s!
  const engMom = new EpistemicComprehensionEngine();
  const rMom = await engMom.ingest(
    "Glider mass is 15 kg. Cruise velocity is 12 m/s. Linear momentum is 240 kg*m/s.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(rMom.verdict, "UNDERSTOOD");
  assert.ok(rMom.gaps.some((g) => g.kind === "quantitative_inconsistency" && /180 kg\*m\/s/i.test(g.detail)));

  const fixMom = await engMom.tryResolveClarificationAsync("Linear momentum is 180 kg*m/s");
  assert.equal(fixMom?.handled, true);
  assert.equal(fixMom?.report?.verdict, "UNDERSTOOD");
});

test("Wave 54.2: ProofPlanner — Cayley-Hamilton Theorem & Kraft-McMillan Inequality (+ Falsifiers)", () => {
  const planner = new SoftHardProofPlanner();

  const chOk = planner.proveMathGoal("Prove the Cayley-Hamilton theorem that every complex square matrix satisfies its own characteristic polynomial.");
  assert.equal(chOk.verdict, "HARD_VERIFIED");
  assert.match(chOk.markdownSummary, /adjugate[\s\S]*telescop/i);

  const chBad = planner.proveMathGoal(
    "Prove the Cayley-Hamilton theorem by substituting lambda = A directly into det(lambda I - A) to get det(A I - A) = det(0) = 0.",
  );
  assert.equal(chBad.verdict, "FALSIFIED");
  assert.match(chBad.markdownSummary, /SCALAR[\s\S]*MATRIX/);

  const kmOk = planner.proveMathGoal("Prove the Kraft-McMillan inequality for prefix-free D-ary codes.");
  assert.equal(kmOk.verdict, "HARD_VERIFIED");
  assert.match(kmOk.markdownSummary, /\(1, 2, 3, 3\)/);

  const kmBad = planner.proveMathGoal("Prove the Kraft-McMillan inequality allows a binary prefix-free code with codeword lengths 1, 2, 2, 2.");
  assert.equal(kmBad.verdict, "FALSIFIED");
  assert.match(kmBad.markdownSummary, /5\/4 = 1\.25 > 1/);
});

test("Wave 54.3: Multi-Turn CartesianTree -> LCA RMQ & Edmonds Blossom Non-Bipartite Max Matching executed in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "Write a Python class `CartesianTree` constructing a min-heap Cartesian tree in O(n) monotonic-stack time.",
    history: [],
  });
  assert.ok(t1 && t1.handled && t1.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", t1.pythonCodeToVerify], { timeout: 4000 });

  const t2 = tryMultiTurnDiscourse({
    prompt: "Now extend it with `range_min_via_cartesian_lca(arr, queries)` answering RMQ queries via LCA on the CartesianTree.",
    history: [
      { role: "user", text: "Write CartesianTree" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2 && t2.handled && t2.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { timeout: 4000 });

  const bl = tryMultiTurnDiscourse({
    prompt: "Write a Python function `edmonds_blossom_max_matching(n, edges)` computing a maximum matching in a general non-bipartite graph.",
    history: [],
  });
  assert.ok(bl && bl.handled && bl.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", bl.pythonCodeToVerify], { timeout: 4000 });
});

test("Wave 54.4: Premature Rewrite vs Runway Tradeoff, Node.js Event-Loop Profiling & OS 'read <file> back' Shell Compiler", () => {
  const rw = tryGeneralCognition(
    "Hey, I'm trying to decide whether to rewrite our Node.js backend in Rust right now — we only have 3 months of runway and 12 paying users. Thoughts?",
  );
  assert.ok(rw && rw.handled);
  assert.equal(rw.route, "general:tradeoff_rewrite_vs_runway");
  assert.match(rw.answer, /3 months of runway[\s\S]*napi-rs/i);

  const prof = tryMultiTurnDiscourse({
    prompt: "How do I profile where the Node.js event loop is blocking before rewriting the whole thing?",
    history: [],
  });
  assert.ok(prof && prof.handled);
  assert.match(prof.answer, /monitorEventLoopDelay[\s\S]*--cpu-prof/i);

  const steps = decomposeGuiInstruction(
    'on the computer, create directory macos_audit, write "DICK Wave 54 macOS OK" into macos_audit/report.txt, and read macos_audit/report.txt back',
  );
  const readStep = steps.find((s) => s.kind === "shell_command" && s.expectedReadFile === "macos_audit/report.txt");
  assert.ok(readStep, `Expected shell_command with expectedReadFile, got ${JSON.stringify(steps)}`);
});
