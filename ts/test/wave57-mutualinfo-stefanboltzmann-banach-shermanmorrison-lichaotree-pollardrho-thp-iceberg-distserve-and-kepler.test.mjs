import assert from "node:assert/strict";
import test from "node:test";
import { execFileSync } from "node:child_process";

import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { trySolveWordProblem } from "../dist/general-cognition.js";

const isKnown = () => true;

test("Wave 57.1: Epistemic Mutual Information + Conditional Entropy QA & Stefan-Boltzmann P=sigma*A*T^4 Conservation", async () => {
  const eng1 = new EpistemicComprehensionEngine();
  const r1 = await eng1.ingest(
    "Marginal entropy of X is 2.5 bits. Marginal entropy of Y is 2.0 bits. Joint entropy of X and Y is 3.8 bits. Mutual information of X and Y is 1.2 bits.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.ok(r1.gaps.some((g) => g.kind === "quantitative_inconsistency" && /0\.7 bits/i.test(g.detail)));
  assert.ok(r1.probes.some((p) => p.kind === "mutual_information_entropy_reconciliation" && p.passed === false));

  const fix1 = await eng1.tryResolveClarificationAsync("Mutual information of X and Y is 0.7 bits");
  assert.equal(fix1?.handled, true);
  assert.equal(fix1?.report?.verdict, "UNDERSTOOD");

  const qa1 = eng1.tryAnswerFollowUp("Based on those entropies, what are the mutual information and conditional entropy?");
  assert.equal(qa1?.route, "comprehension:admitted_mutual_information_query");
  assert.match(qa1?.answer || "", /I\(X; Y\) = 0\.7 bits, Conditional Entropy = 1\.3 bits/);

  // Stefan-Boltzmann: A = 2 m^2, T = 1000 K => P = 5.670374419e-8 * 2 * 1e12 = 113.4075 kW != 180 kW!
  const engSb = new EpistemicComprehensionEngine();
  const rSb = await engSb.ingest(
    "Blackbody radiator area is 2 m^2. Radiator temperature is 1000 K. Emitted thermal power is 180 kW.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(rSb.verdict, "UNDERSTOOD");
  assert.ok(rSb.gaps.some((g) => g.kind === "quantitative_inconsistency" && /113\.4075 kW/i.test(g.detail)));

  const fixSb = await engSb.tryResolveClarificationAsync("Emitted thermal power is 113.4075 kW");
  assert.equal(fixSb?.handled, true);
  assert.equal(fixSb?.report?.verdict, "UNDERSTOOD");
});

test("Wave 57.2: ProofPlanner — Banach Contraction Fixed-Point Theorem & Sherman-Morrison Matrix Inverse (+ Falsifiers)", () => {
  const planner = new SoftHardProofPlanner();

  const banOk = planner.proveMathGoal("Prove the Banach contraction mapping fixed-point theorem on a complete metric space.");
  assert.equal(banOk.verdict, "HARD_VERIFIED");
  assert.match(banOk.markdownSummary, /Cauchy[\s\S]*x\* = 4/i);

  const banBad = planner.proveMathGoal(
    "Prove Banach's fixed-point theorem holds for every strictly shrinking map d(T(x), T(y)) < d(x, y) without L < 1.",
  );
  assert.equal(banBad.verdict, "FALSIFIED");
  assert.match(banBad.markdownSummary, /x \+ e\^\{−x\}/);

  const smOk = planner.proveMathGoal("Prove the Sherman-Morrison rank-1 matrix inverse identity for invertible A + u v^T.");
  assert.equal(smOk.verdict, "HARD_VERIFIED");
  assert.match(smOk.markdownSummary, /\[\[5, 1\], \[6, 6\]\]/);

  const smBad = planner.proveMathGoal("Prove the Sherman-Morrison formula holds even when 1 + v^T A^{-1} u = 0.");
  assert.equal(smBad.verdict, "FALSIFIED");
  assert.match(smBad.markdownSummary, /SINGULAR/);
});

test("Wave 57.3: Multi-Turn LiChaoTree -> Quadratic Jump DP & Pollard's Rho 64-Bit Prime Factorization executed in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "Write a Python class `LiChaoTree` supporting dynamic non-monotone line insertion `add_line(m, b)` and minimum `query(x)`.",
    history: [],
  });
  assert.ok(t1 && t1.handled && t1.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", t1.pythonCodeToVerify], { timeout: 4000 });

  const t2 = tryMultiTurnDiscourse({
    prompt: "Now extend `LiChaoTree` with `min_cost_quadratic_jump_dp(heights, c)` solving `dp[j] = min_{i < j} ((h[j] - h[i])^2 + c + dp[i])` in O(n log H).",
    history: [
      { role: "user", text: "Write LiChaoTree" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2 && t2.handled && t2.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { timeout: 4000 });

  const rho = tryMultiTurnDiscourse({
    prompt: "Write a Python function `prime_factorize_64bit(n)` combining Pollard's rho with deterministic 64-bit Miller-Rabin.",
    history: [],
  });
  assert.ok(rho && rho.handled && rho.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", rho.pythonCodeToVerify], { timeout: 4000 });
});

test("Wave 57.4: Linux THP/khugepaged vs hugetlbfs, Apache Iceberg vs Hive S3, Disaggregated Prefill-Decode & Kepler LEO Solver", () => {
  const thp = tryMultiTurnDiscourse({
    prompt: "Why do Linux Transparent Huge Pages (THP = always) and khugepaged cause tail-latency spikes and RSS bloat compared to madvise or hugetlbfs?",
    history: [],
  });
  assert.ok(thp && thp.handled);
  assert.match(thp.answer, /compaction[\s\S]*MADV_HUGEPAGE/i);

  const ice = tryMultiTurnDiscourse({
    prompt: "How do Apache Iceberg and Delta Lake metadata snapshots and manifest column stats solve Apache Hive's S3 LIST and non-atomic write bottlenecks?",
    history: [],
  });
  assert.ok(ice && ice.handled);
  assert.match(ice.answer, /Manifest List[\s\S]*Hidden Partitioning/i);

  const dis = tryMultiTurnDiscourse({
    prompt: "Why does disaggregated prefill-decode LLM serving (DistServe / Splitwise) outperform colocated continuous batching on TTFT and ITL SLAs?",
    history: [],
  });
  assert.ok(dis && dis.handled);
  assert.match(dis.answer, /Compute-Bound[\s\S]*HBM-Bandwidth-Bound[\s\S]*RDMA/i);

  const kep = trySolveWordProblem(
    "Using Kepler's third law, calculate the orbital period, circular orbital speed, and local escape speed of a satellite in a circular Earth orbit at altitude 400 km.",
  );
  assert.ok(kep && kep.handled);
  assert.match(kep.answer, /92\.41[\s\S]*7\.673[\s\S]*10\.851/);
});
