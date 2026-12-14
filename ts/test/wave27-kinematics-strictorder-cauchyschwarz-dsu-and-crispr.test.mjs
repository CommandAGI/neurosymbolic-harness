import assert from "node:assert/strict";
import test from "node:test";
import { execFileSync } from "node:child_process";

import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";

const KNOWN = new Set([
  "cruise", "groundspeed", "flight", "duration", "distance", "traveled",
  "model", "alpha", "beta", "gamma",
]);
const isKnown = (w) => KNOWN.has(String(w || "").toLowerCase());

test("Wave 27: Kinematics d=v*t conservation + Socratic repair & strict comparative order cycle detection + transitive order QA", async () => {
  // 1. Kinematics d = v * t violation: 120 m/s * 10 min (600 s) = 72 km != 95 km -> fails closed -> Socratic repair -> UNDERSTOOD!
  const engKin = new EpistemicComprehensionEngine();
  const repKinBad = await engKin.ingest(
    "Cruise groundspeed is 120 m/s. Flight duration is 10 min. Distance traveled is 95 km.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(repKinBad.verdict, "UNDERSTOOD");
  assert.ok(repKinBad.probes.some((p) => p.kind === "physical_law_conservation" && p.passed === false));

  const kinFixed = await engKin.tryResolveClarificationAsync("Distance traveled is 72 km");
  assert.equal(kinFixed?.handled, true);
  assert.equal(kinFixed?.report?.verdict, "UNDERSTOOD");
  assert.ok(kinFixed?.report?.probes.some((p) => p.kind === "physical_law_conservation" && p.passed === true));

  // 2. Transitive strict-order cycle (Alpha > Beta > Gamma > Alpha) -> caught fail-closed!
  const engCyc = new EpistemicComprehensionEngine();
  const repCyc = await engCyc.ingest(
    "Model Alpha is faster than Model Beta. Model Beta is faster than Model Gamma. Model Gamma is faster than Model Alpha.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(repCyc.verdict, "UNDERSTOOD");
  assert.ok(repCyc.gaps.some((g) => g.kind === "logical_contradiction" && /StrictOrder:faster/i.test(g.detail)));

  // 3. Acyclic comparative chain (including inverse "slower than") -> UNDERSTOOD + closed-book transitive QA!
  const engOrd = new EpistemicComprehensionEngine();
  const repOrd = await engOrd.ingest(
    "Model Alpha is faster than Model Beta. Model Gamma is slower than Model Beta.",
    { isKnownSymbol: isKnown },
  );
  assert.equal(repOrd.verdict, "UNDERSTOOD");
  assert.ok(repOrd.probes.some((p) => p.kind === "transitive_comparative_deduction" && p.passed === true));

  const qaYes = engOrd.tryAnswerFollowUp("Based on that ranking, is Model Alpha faster than Model Gamma?");
  assert.equal(qaYes?.route, "comprehension:admitted_transitive_order_query");
  assert.match(qaYes?.answer || "", /^\*\*Yes\*\*/);

  const qaNo = engOrd.tryAnswerFollowUp("Based on that ranking, is Model Gamma faster than Model Alpha?");
  assert.equal(qaNo?.route, "comprehension:admitted_transitive_order_query");
  assert.match(qaNo?.answer || "", /^\*\*No\*\*/);
});

test("Wave 27: Cauchy-Schwarz & Mersenne/Fermat Conjecture Falsifiers, UnionFind -> Kruskal MST, Cache Stampede Singleflight & CRISPR-Cas9 PAM", () => {
  const planner = new SoftHardProofPlanner();

  // 1. Cauchy-Schwarz -> HARD_VERIFIED
  const cs = planner.proveMathGoal(
    "prove the 2D Cauchy-Schwarz inequality (a1*b1 + a2*b2)^2 <= (a1^2 + a2^2)*(b1^2 + b2^2) for all real numbers",
  );
  assert.equal(cs.verdict, "HARD_VERIFIED");
  assert.match(cs.markdownSummary, /lagrange_sum_of_squares_identity/i);

  // 2. Mersenne prime fallacy (2^p - 1 for prime p) -> FALSIFIED at p=11 (2047 = 23 * 89)
  const mers = planner.proveMathGoal("prove or disprove: 2^p - 1 is prime for every prime number p");
  assert.equal(mers.verdict, "FALSIFIED");
  assert.match(mers.markdownSummary, /2047 = 23 × 89/);

  // 3. Fermat prime fallacy (2^(2^n) + 1) -> FALSIFIED at n=5 (641 * 6,700,417)
  const ferm = planner.proveMathGoal("prove or disprove: 2^(2^n) + 1 is prime for every natural number n");
  assert.equal(ferm.verdict, "FALSIFIED");
  assert.match(ferm.markdownSummary, /641 × 6,700,417/);

  // 4. UnionFind -> multi-turn Kruskal MST
  const uf = tryMultiTurnDiscourse({
    prompt: "write a python `UnionFind` (Disjoint Set Union) class with path compression and union by rank",
    history: [],
  });
  assert.equal(uf?.route, "discourse:code_union_find_dsu");
  execFileSync("python3", ["-I", "-c", uf.pythonCodeToVerify], { timeout: 1500 });

  const km = tryMultiTurnDiscourse({
    prompt: "now use it to write `kruskal_mst(n, edges)` returning the minimum spanning tree total weight (or -1 if disconnected)",
    history: [
      { role: "user", text: "write UnionFind" },
      { role: "assistant", text: uf.answer },
    ],
  });
  assert.equal(km?.route, "discourse:code_kruskal_mst");
  execFileSync("python3", ["-I", "-c", km.pythonCodeToVerify], { timeout: 1500 });

  // 5. Cache stampede singleflight & CRISPR-Cas9 PAM
  const st = tryMultiTurnDiscourse({
    prompt: "what is a cache stampede (thundering herd) when a hot Redis key expires, and how does singleflight request coalescing prevent database overload?",
    history: [],
  });
  assert.equal(st?.route, "discourse:dist_cache_stampede_singleflight");

  const cr = tryMultiTurnDiscourse({
    prompt: "how does CRISPR-Cas9 find and cut a target DNA sequence, and why does Cas9 check the PAM (NGG) motif first?",
    history: [],
  });
  assert.equal(cr?.route, "discourse:bio_crispr_cas9_pam_mechanism");
});
