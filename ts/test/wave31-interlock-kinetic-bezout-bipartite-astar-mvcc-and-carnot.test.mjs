import assert from "node:assert/strict";
import test from "node:test";
import { execFileSync } from "node:child_process";

import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";

const KNOWN = new Set([
  "engine", "ignition", "fuel", "pressure", "oxidizer", "flow",
  "projectile", "mass", "impact", "velocity", "kinetic", "energy",
]);
const isKnown = (w) => KNOWN.has(String(w || "").toLowerCase());

test("Wave 31: Conjunctive prerequisite De Morgan interlock clash & QA + Kinetic Energy E_k=1/2*m*v^2 conservation repair", async () => {
  // 1a. Conjunctive interlock violation: P requires both Q and R, Q active, R offline, P active -> logical_contradiction!
  const engBad = new EpistemicComprehensionEngine();
  const repBad = await engBad.ingest(
    "Engine ignition requires both fuel pressure and oxidizer flow. Fuel pressure is active. Oxidizer flow is offline. Engine ignition is active.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(repBad.verdict, "UNDERSTOOD");
  assert.ok(repBad.gaps.some((g) => g.kind === "logical_contradiction" && /prerequisite/i.test(g.detail)));

  // 1b. Valid conjunctive interlock + closed-book probe + follow-up QA ("can engine ignition be active?" -> No!)
  const engOk = new EpistemicComprehensionEngine();
  const repOk = await engOk.ingest(
    "Engine ignition requires both fuel pressure and oxidizer flow. Fuel pressure is active. Oxidizer flow is offline.",
    { isKnownSymbol: isKnown },
  );
  assert.equal(repOk.verdict, "UNDERSTOOD");
  assert.ok(repOk.probes.some((p) => p.kind === "conjunctive_prerequisite_interlock" && p.passed === true));

  const qaLock = engOk.tryAnswerFollowUp("Based on that interlock, can engine ignition be active?");
  assert.equal(qaLock?.route, "comprehension:admitted_conjunctive_interlock_query");
  assert.match(qaLock?.answer || "", /^\*\*No\*\*/);

  // 2. Kinetic energy E_k = 1/2 m v^2 (0.5 * 4 kg * (10 m/s)^2 = 200 J != 320 J) -> Socratic repair -> UNDERSTOOD!
  const engEk = new EpistemicComprehensionEngine();
  const repEkBad = await engEk.ingest(
    "Projectile mass is 4 kg. Impact velocity is 10 m/s. Kinetic energy is 320 J.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(repEkBad.verdict, "UNDERSTOOD");
  assert.ok(repEkBad.probes.some((p) => p.kind === "physical_law_conservation" && p.passed === false));

  const ekFixed = await engEk.tryResolveClarificationAsync("Kinetic energy is 200 J");
  assert.equal(ekFixed?.handled, true);
  assert.equal(ekFixed?.report?.verdict, "UNDERSTOOD");
  assert.ok(ekFixed?.report?.probes.some((p) => p.kind === "physical_law_conservation" && p.passed === true));
});

test("Wave 31: Bezout coprimality & falsifier, Konig bipartite odd-cycle theorem, A* grid -> coordinate path, Reservoir sampling, MVCC, Spectre, FlashAttention, Carnot & Little's Law", () => {
  const planner = new SoftHardProofPlanner();

  // 1. Bezout consecutive coprimality gcd(n, n+1)=1 -> HARD_VERIFIED; false gcd(n, n+2)=1 -> FALSIFIED at n=2!
  const copOk = planner.proveMathGoal("prove that any two consecutive integers n and n + 1 are always coprime (gcd(n, n + 1) = 1)");
  assert.equal(copOk.verdict, "HARD_VERIFIED");
  assert.match(copOk.markdownSummary, /bezout_linear_combination_identity/);

  const copBad = planner.proveMathGoal("prove or disprove: for every integer n, n and n + 2 are always coprime");
  assert.equal(copBad.verdict, "FALSIFIED");
  assert.match(copBad.markdownSummary, /gcd\(2, 4\) = 2/);

  // 2. Konig's bipartite <=> no odd cycle theorem -> HARD_VERIFIED across all 64 4-vertex graphs
  const bip = planner.proveMathGoal("prove that a finite graph is bipartite if and only if it contains no cycle of odd length");
  assert.equal(bip.verdict, "HARD_VERIFIED");
  assert.match(bip.markdownSummary, /bfs_layer_parity_coloring/);

  // 3. Multi-turn A* grid -> coordinate path reconstruction executed in python3 -I
  const a1 = tryMultiTurnDiscourse({
    prompt: "write a python function `astar_grid(grid, start, goal)` finding the shortest 4-directional path length on a 0/1 obstacle grid using A* search and Manhattan distance",
    history: [],
  });
  assert.equal(a1?.route, "discourse:code_astar_grid");
  execFileSync("python3", ["-I", "-c", a1.pythonCodeToVerify], { timeout: 1500 });

  const a2 = tryMultiTurnDiscourse({
    prompt: "now modify it to return the actual list of `(r, c)` coordinates along the shortest path",
    history: [
      { role: "user", text: "write astar_grid" },
      { role: "assistant", text: a1.answer },
    ],
  });
  assert.equal(a2?.route, "discourse:code_astar_grid_path_reconstruct");
  execFileSync("python3", ["-I", "-c", a2.pythonCodeToVerify], { timeout: 1500 });

  // 4. Reservoir sampling executed in python3 -I
  const res = tryMultiTurnDiscourse({
    prompt: "write a python function `reservoir_sample(stream, k)` that selects k items uniformly at random in a single pass over an iterator",
    history: [],
  });
  assert.equal(res?.route, "discourse:code_reservoir_sampling");
  execFileSync("python3", ["-I", "-c", res.pythonCodeToVerify], { timeout: 1500 });

  // 5. MVCC, Spectre/Meltdown, FlashAttention, Carnot (50.00%), and Little's Law (102 concurrent requests)
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "how does MVCC allow readers not to block writers in PostgreSQL, and why does Postgres require VACUUM?",
      history: [],
    })?.route,
    "discourse:db_postgres_mvcc_and_vacuum",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "how can Spectre or Meltdown leak secret memory across security boundaries if the CPU rolls back mispredicted speculative instructions?",
      history: [],
    })?.route,
    "discourse:sys_spectre_meltdown_cache_sidechannel",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "how does FlashAttention compute exact softmax attention without materializing the N x N matrix in GPU HBM, and how does online softmax rescaling work across tiles?",
      history: [],
    })?.route,
    "discourse:ml_flash_attention_online_softmax",
  );

  const carnot = tryGeneralCognition(
    "why cant even a frictionless ideal heat engine operating between a 600 K hot reservoir and a 300 K cold reservoir convert 100% of heat into work, and what is its maximum Carnot efficiency?",
  );
  assert.equal(carnot?.route, "general:carnot_efficiency_second_law");
  assert.match(carnot?.answer || "", /50\.00%/);

  const little = tryGeneralCognition(
    "using Littles Law, if our API receives 850 requests per second and each request has an average latency of 120 ms, how many concurrent requests are in flight on average?",
  );
  assert.equal(little?.route, "general:littles_law_concurrency");
  assert.match(little?.answer || "", /102 concurrent requests/);
});
