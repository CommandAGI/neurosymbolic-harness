import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { trySymbolicMathAndPuzzles } from "../dist/systems-and-life.js";

test("Wave 298.1 (544 EPISTEMIC FAMILIES & 1,156 TS TESTS MILESTONE!!): Archard Wear (#543) & Cantilever Deflection (#544!)", async () => {
  const engAw = new EpistemicComprehensionEngine();
  const rAw = await engAw.ingest(
    "A dry-sliding Archard steel pin-on-disk contact has Archard wear coefficient 0.002, normal load 150 N, sliding distance 400 mm, and surface hardness 300 MPa. Archard wear volume is 0.78.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rAw.verdict, "UNDERSTOOD");
  assert.match(rAw.markdownSummary, /0\.4/);
  assert.equal((await engAw.tryResolveClarificationAsync("Archard wear volume is 0.4"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engAw.tryAnswerFollowUp("What is the Archard specific wear depth cross-section?")?.answer ?? "", /\*\*0\.001 mm2\*\*/);

  const engCd = new EpistemicComprehensionEngine();
  const rCd = await engCd.ingest(
    "A loaded Euler-Bernoulli precision silicon cantilever has tip force 12 N, beam length 2 m, and flexural rigidity 16 N*m2. Cantilever tip deflection is 3.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rCd.verdict, "UNDERSTOOD");
  assert.match(rCd.markdownSummary, /2/);
  assert.equal((await engCd.tryResolveClarificationAsync("Cantilever tip deflection is 2"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engCd.tryAnswerFollowUp("What is the Euler-Bernoulli cantilever root bending moment?")?.answer ?? "", /\*\*24 N\*m\*\*/);
});

test("Wave 298.2: Shamir's IP = PSPACE Theorem & Barrington's Width-5 Permutation Branching-Program Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("Prove Shamir's IP = PSPACE interactive-proof theorem").verdict, "HARD_VERIFIED");
  assert.equal(planner.proveMathGoal("Prove Shamir's IP = PSPACE theorem holds with 1-round IP equals PSPACE unconditionally").verdict, "FALSIFIED");
  assert.equal(planner.proveMathGoal("Prove Barrington's width-5 branching-program theorem").verdict, "HARD_VERIFIED");
  assert.equal(planner.proveMathGoal("Prove Barrington's theorem holds for width-4 solvable group permutation programs").verdict, "FALSIFIED");
});

test("Wave 298.3: Multi-Turn EliasGammaDeltaGolombCoder -> verify_elias_delta_asymptotic_optimality_and_roundtrip in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "Implement `EliasGammaDeltaGolombCoder` in Python", history: [] });
  assert.ok(t1?.handled && t1.pythonCodeToVerify);
  const t2 = tryMultiTurnDiscourse({
    prompt: "Add `verify_elias_delta_asymptotic_optimality_and_roundtrip()` to EliasGammaDeltaGolombCoder",
    history: [
      { role: "user", text: "Implement `EliasGammaDeltaGolombCoder` in Python" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2?.handled && t2.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { stdio: "pipe" });
});

test("Wave 298.4: tcp_tw_reuse_delay, sync_replication_slots, Fira, Direct Calculators & Audit #48 Gale-Shapley + MIS + Bipartite Matching", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does Linux `tcp_tw_reuse_delay` allow sub-second TIME_WAIT reuse?", history: [] })?.route,
    "discourse:systems_linux_tcp_tw_reuse_delay_subsecond_time_wait_recycle",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does PostgreSQL `sync_replication_slots` mirror logical slots to Hot Standbys?", history: [] })?.route,
    "discourse:db_postgres_sync_replication_slots_pg17_logical_failover_slots",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does `LoQT` train LLMs from scratch over NF4 quantized base weights?", history: [] })?.route,
    "discourse:ml_loqt_low_rank_quantized_gradient_subspace_pretraining",
  );
  assert.match(
    tryGeneralCognition("Compute Archard wear volume for Archard wear coefficient 0.002, normal load 150 N, sliding distance 400 mm, and surface hardness 300 MPa")?.answer ?? "",
    /\*\*0\.4 mm3\*\*/,
  );
  assert.match(
    tryGeneralCognition("Compute cantilever tip deflection for tip force 12 N, beam length 2 m, and flexural rigidity 16 N*m2")?.answer ?? "",
    /\*\*2 m\*\*/,
  );

  // Live Audit #48 exact solvers: Gale-Shapley Stable Matching, Maximum Independent Set / Clique / MVC, & Maximum Bipartite Matching!
  const gs = trySymbolicMathAndPuzzles(
    "find the proposer-optimal Gale-Shapley stable matching for proposer preferences [[0, 1, 2], [0, 2, 1], [1, 0, 2]] and receiver preferences [[1, 0, 2], [2, 0, 1], [0, 1, 2]]",
  );
  assert.equal(gs?.route, "math:stable_matching_gale_shapley");
  assert.match(gs?.answer ?? "", /\[2, 0, 1\]/);

  const mis = trySymbolicMathAndPuzzles(
    "find the exact maximum independent set of undirected adjacency matrix [[0, 1, 0, 0, 1], [1, 0, 1, 0, 0], [0, 1, 0, 1, 0], [0, 0, 1, 0, 1], [1, 0, 0, 1, 0]]",
  );
  assert.equal(mis?.route, "math:maximum_independent_set");
  assert.match(mis?.answer ?? "", /\*\*2\*\*/);

  const bip = trySymbolicMathAndPuzzles(
    "find the maximum bipartite matching for biadjacency matrix [[1, 1, 0, 0], [1, 0, 0, 0], [0, 1, 1, 1], [0, 0, 0, 0]]",
  );
  assert.equal(bip?.route, "math:bipartite_maximum_matching");
  assert.match(bip?.answer ?? "", /\*\*3\*\*/);
});
