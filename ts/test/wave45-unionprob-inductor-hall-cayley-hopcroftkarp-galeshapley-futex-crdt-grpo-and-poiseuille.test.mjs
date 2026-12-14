import assert from "node:assert/strict";
import test from "node:test";
import { execFileSync } from "node:child_process";

import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { trySolveWordProblem } from "../dist/general-cognition.js";

const isKnown = () => true;

test("Wave 45.1: Inclusion-Exclusion Union Probability + Union QA + Magnetic Inductor Energy E=1/2*L*I^2 Conservation", async () => {
  // 1a. Inclusion-Exclusion Union Violation: P(A)=30%, P(B)=25%, P(A & B)=10% => P(A v B) = 45%, not 55%!
  const eng1 = new EpistemicComprehensionEngine();
  const r1 = await eng1.ingest(
    "The probability of disk failure is 30%. The probability of fan failure is 25%. The joint probability of disk failure and fan failure is 10%. The probability of either disk failure or fan failure is 55%.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.ok(r1.gaps.some((g) => g.kind === "quantitative_inconsistency" && /45%/i.test(g.detail)));
  assert.ok(r1.probes.some((p) => p.kind === "inclusion_exclusion_union_probability" && p.passed === false));

  const fix1 = await eng1.tryResolveClarificationAsync(
    "Probability of either disk failure or fan failure is 45%",
  );
  assert.equal(fix1?.handled, true);
  assert.equal(fix1?.report?.verdict, "UNDERSTOOD");
  assert.ok(fix1?.report?.probes.some((p) => p.kind === "inclusion_exclusion_union_probability" && p.passed === true));

  // 1b. Union Probability Follow-Up QA from admitted marginals + joint probability!
  const engQa = new EpistemicComprehensionEngine();
  const rQa = await engQa.ingest(
    "The probability of network partition is 20%. The probability of clock drift is 15%. The joint probability of network partition and clock drift is 4%.",
    { isKnownSymbol: isKnown },
  );
  assert.equal(rQa.verdict, "UNDERSTOOD");
  const ansQa = engQa.tryAnswerFollowUp(
    "Based on that reliability audit, what is the probability of either network partition or clock drift?",
  );
  assert.equal(ansQa?.route, "comprehension:admitted_inclusion_exclusion_union_query");
  assert.match(ansQa?.answer || "", /^\*\*31%\*\*/);

  // 1c. Magnetic Inductor Stored Energy Conservation: E = 1/2 * 400 mH * (5 A)^2 = 5 J != 9 J!
  const engInd = new EpistemicComprehensionEngine();
  const rInd = await engInd.ingest(
    "Coil inductance is 400 mH. Winding current is 5 A. Stored magnetic energy is 9 J.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(rInd.verdict, "UNDERSTOOD");
  assert.ok(rInd.gaps.some((g) => g.kind === "quantitative_inconsistency" && /5 J/i.test(g.detail)));

  const fixInd = await engInd.tryResolveClarificationAsync("Stored magnetic energy is 5 J");
  assert.equal(fixInd?.handled, true);
  assert.equal(fixInd?.report?.verdict, "UNDERSTOOD");
});

test("Wave 45.2: Hall's Marriage Theorem (+ deficient-set falsifier) & Cayley's Labeled Tree Formula n^(n-2) via Prüfer bijection", () => {
  const planner = new SoftHardProofPlanner();

  const hallOk = planner.proveMathGoal(
    "Prove Hall's Marriage Theorem that a finite bipartite graph G = (L u R, E) has an L-saturating matching iff |N(S)| >= |S| for every S <= L.",
  );
  assert.equal(hallOk.verdict, "HARD_VERIFIED");
  assert.match(hallOk.markdownSummary, /512 3×3 bipartite graphs|Halmos–Vaughan/);

  const hallFalse = planner.proveMathGoal(
    "Prove Hall's Marriage Theorem variant that |N(S)| >= |S| - 1 suffices for an L-saturating bipartite matching.",
  );
  assert.equal(hallFalse.verdict, "FALSIFIED");
  assert.match(hallFalse.markdownSummary, /star-claw bipartite counterexample/i);

  const cayley = planner.proveMathGoal(
    "Prove Cayley's labeled tree formula that there are n^(n - 2) labeled trees on n vertices via the Prüfer code bijection.",
  );
  assert.equal(cayley.verdict, "HARD_VERIFIED");
  assert.match(cayley.markdownSummary, /125\/125 exact Prüfer/);
});

test("Wave 45.3: Multi-Turn Hopcroft-Karp O(E sqrt(V)) -> Kőnig Minimum Vertex Cover & Gale-Shapley Stable Matching executed in Python", () => {
  const hk = tryMultiTurnDiscourse({
    prompt: "Implement Hopcroft-Karp O(E sqrt(V)) maximum bipartite matching (`hopcroft_karp_matching(u_count, v_count, edges)`) in Python.",
    history: [],
  });
  assert.equal(hk?.route, "discourse:code_hopcroft_karp_bipartite_matching");
  execFileSync("python3", ["-I", "-c", hk.pythonCodeToVerify], { timeout: 5000 });

  const mvc = tryMultiTurnDiscourse({
    prompt: "Now use Kőnig's theorem to derive `bipartite_min_vertex_cover(u_count, v_count, edges)` from the maximum matching.",
    history: [
      { role: "user", text: "Implement hopcroft_karp_matching" },
      { role: "assistant", text: hk.answer },
    ],
  });
  assert.equal(mvc?.route, "discourse:code_konig_bipartite_min_vertex_cover");
  execFileSync("python3", ["-I", "-c", mvc.pythonCodeToVerify], { timeout: 5000 });

  const gs = tryMultiTurnDiscourse({
    prompt: "Implement Gale-Shapley deferred-acceptance stable matching (`gale_shapley_stable_matching(proposer_prefs, receiver_prefs)`) in Python.",
    history: [],
  });
  assert.equal(gs?.route, "discourse:code_gale_shapley_stable_matching");
  execFileSync("python3", ["-I", "-c", gs.pythonCodeToVerify], { timeout: 5000 });
});

test("Wave 45.4: Linux futex + FUTEX_LOCK_PI, CRDTs (CvRDT/CmRDT/OR-Set), DeepSeek-R1 GRPO vs PPO & Hagen-Poiseuille Solver", () => {
  const futex = tryMultiTurnDiscourse({
    prompt: "How does a Linux futex avoid kernel syscalls on uncontended locks, prevent lost wakeups in FUTEX_WAIT, and mitigate priority inversion via FUTEX_LOCK_PI?",
    history: [],
  });
  assert.equal(futex?.route, "discourse:sys_linux_futex_and_priority_inheritance");
  assert.match(futex?.answer || "", /CMPXCHG[\s\S]*EAGAIN[\s\S]*FUTEX_LOCK_PI/);

  const crdt = tryMultiTurnDiscourse({
    prompt: "Compare state-based CvRDTs and operation-based CmRDTs, and explain how an OR-Set resolves concurrent add and remove operations.",
    history: [],
  });
  assert.equal(crdt?.route, "discourse:dist_crdts_cvrdt_cmrdt_orset");
  assert.match(crdt?.answer || "", /join-semilattice[\s\S]*OR-Set/i);

  const grpo = tryMultiTurnDiscourse({
    prompt: "How does GRPO (Group Relative Policy Optimization) eliminate the value-critic network in PPO when training reasoning LLMs?",
    history: [],
  });
  assert.equal(grpo?.route, "discourse:ml_grpo_vs_ppo_reasoning_rl");
  assert.match(grpo?.answer || "", /Value Critic[\s\S]*\\hat\{A\}_i/);

  // Hagen-Poiseuille: r = 2 mm (2e-3 m), L = 0.5 m, dP = 4 kPa (4000 Pa), mu = 1 mPa*s (1e-3 Pa*s)
  // Q = pi * (16e-12) * 4000 / (8 * 1e-3 * 0.5) = pi * 64e-9 / 4e-3 = 16 * pi * 1e-6 m^3/s = 50.2655 mL/s!
  const hp = trySolveWordProblem(
    "Using Hagen-Poiseuille's law, calculate the laminar volumetric flow rate through a tube of radius 2 mm and length 0.5 m under a pressure drop of 4 kPa for water with dynamic viscosity 1 mPa*s.",
  );
  assert.equal(hp?.route, "general:hagen_poiseuille_laminar_flow");
  assert.match(hp?.answer || "", /50\.27\\text\{ mL\/s\}[\s\S]*16\\times/);
});
