import assert from "node:assert/strict";
import test from "node:test";
import { execFileSync } from "node:child_process";

import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { trySolveWordProblem } from "../dist/general-cognition.js";

const KNOWN = new Set([
  "dolphin", "mammal", "aquatic",
  "spring", "stiffness", "extension", "restoring", "force",
]);
const isKnown = (w) => KNOWN.has(String(w || "").toLowerCase());

test("Wave 42: Figure-III Darapti Shared-Subtype Syllogism + Illicit-Minor Guard & Hooke's Law F=k*x conservation repair", async () => {
  // 1a. Figure-III Darapti contradiction: Every dolphin is a mammal + Every dolphin is aquatic + No mammal is aquatic -> logical_contradiction!
  const engDarBad = new EpistemicComprehensionEngine();
  const repDarBad = await engDarBad.ingest(
    "Every dolphin is a mammal. Every dolphin is aquatic. No mammal is aquatic.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(repDarBad.verdict, "UNDERSTOOD");
  assert.ok(repDarBad.gaps.some((g) => g.kind === "logical_contradiction"));

  // 1b. Valid Darapti -> UNDERSTOOD + darapti_felapton_shared_subtype_witness probe + Existential QA ("Yes") vs Universal QA ("No — not guaranteed"!)
  const engDarOk = new EpistemicComprehensionEngine();
  const repDarOk = await engDarOk.ingest(
    "Every dolphin is a mammal. Every dolphin is aquatic.",
    { isKnownSymbol: isKnown },
  );
  assert.equal(repDarOk.verdict, "UNDERSTOOD");
  assert.ok(repDarOk.probes.some((p) => p.kind === "darapti_felapton_shared_subtype_witness" && p.passed === true));

  const qaSome = engDarOk.tryAnswerFollowUp("Based on that passage, are some mammals aquatic?");
  assert.equal(qaSome?.route, "comprehension:admitted_darapti_witness_query");
  assert.match(qaSome?.answer || "", /^\*\*Yes\*\*/);

  const qaEvery = engDarOk.tryAnswerFollowUp("Based on that passage, is every mammal aquatic?");
  assert.equal(qaEvery?.route, "comprehension:admitted_darapti_non_universal_guard");
  assert.match(qaEvery?.answer || "", /^\*\*No — not guaranteed/);

  // 2. Hooke's Elastic Spring Force Conservation: 400 N/m * 5 cm = 20 N != 35 N + Socratic repair -> UNDERSTOOD!
  const engHooke = new EpistemicComprehensionEngine();
  const repHookeBad = await engHooke.ingest(
    "Spring stiffness is 400 N/m. Spring extension is 5 cm. Restoring spring force is 35 N.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(repHookeBad.verdict, "UNDERSTOOD");
  assert.ok(repHookeBad.probes.some((p) => p.kind === "physical_law_conservation" && p.passed === false));

  const hookeFixed = await engHooke.tryResolveClarificationAsync("Restoring spring force is 20 N");
  assert.equal(hookeFixed?.handled, true);
  assert.equal(hookeFixed?.report?.verdict, "UNDERSTOOD");
  assert.ok(hookeFixed?.report?.probes.every((p) => p.passed === true));
});

test("Wave 42: De Moivre + Roots of Unity, Dirichlet Approximation, 0-1 BFS -> Obstacle Grid, Meet-in-the-Middle, SO_REUSEPORT, Tombstones, GPTQ/AWQ & Bond Duration", () => {
  const planner = new SoftHardProofPlanner();

  // 1. De Moivre's Theorem + Roots of Unity & Dirichlet's Diophantine Approximation Theorem
  const dm = planner.proveMathGoal(
    "prove De Moivres theorem (cos theta + i sin theta)^n = cos(n*theta) + i sin(n*theta) and deduce that the sum of the n-th roots of unity equals 0",
  );
  assert.equal(dm.verdict, "HARD_VERIFIED");
  assert.match(dm.markdownSummary, /trigonometric_addition_formulas/);

  const dir = planner.proveMathGoal(
    "prove Dirichlets approximation theorem that for any real alpha and positive integer N, there exist integers p and 1 <= q <= N such that |q*alpha - p| < 1/N",
  );
  assert.equal(dir.verdict, "HARD_VERIFIED");
  assert.match(dir.markdownSummary, /dirichlet_pigeonhole_on_fractional_parts/);

  // 2. Multi-Turn 0-1 BFS -> Minimum Obstacle Removal Grid & Meet-in-the-Middle Subset-Sum in python3 -I
  const b1 = tryMultiTurnDiscourse({
    prompt: "write a python function `zero_one_bfs(n, edges, src)` computing shortest paths in a directed graph with edge weights in {0, 1} in O(V + E) time using 0-1 BFS",
    history: [],
  });
  assert.equal(b1?.route, "discourse:code_zero_one_bfs_deque");
  execFileSync("python3", ["-I", "-c", b1.pythonCodeToVerify], { timeout: 1500 });

  const b2 = tryMultiTurnDiscourse({
    prompt: "now write `min_obstacle_removal_grid(grid)` using 0-1 BFS to find the minimum number of 1-obstacles to remove to travel from (0, 0) to (R-1, C-1)",
    history: [
      { role: "user", text: "write zero_one_bfs" },
      { role: "assistant", text: b1.answer },
    ],
  });
  assert.equal(b2?.route, "discourse:code_01_bfs_min_obstacle_grid");
  execFileSync("python3", ["-I", "-c", b2.pythonCodeToVerify], { timeout: 1500 });

  const mitm = tryMultiTurnDiscourse({
    prompt: "write a python function `subset_sum_meet_in_middle(nums, target)` solving exact subset sum in O(N * 2^(N/2)) time using meet-in-the-middle",
    history: [],
  });
  assert.equal(mitm?.route, "discourse:code_meet_in_the_middle_subset_sum");
  execFileSync("python3", ["-I", "-c", mitm.pythonCodeToVerify], { timeout: 1500 });

  // 3. Linux SO_REUSEPORT, Cassandra Tombstones / gc_grace_seconds, GPTQ vs AWQ INT4 Quantization, and Bond Price & Duration
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "how does Linux SO_REUSEPORT eliminate multi-core accept() lock contention and epoll thundering herds compared to a single shared listening socket?",
      history: [],
    })?.route,
    "discourse:sys_linux_so_reuseport_vs_accept_lock",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "why do Cassandra and ScyllaDB write tombstones on DELETE, and how does the gc_grace_seconds zombie data resurrection bug happen?",
      history: [],
    })?.route,
    "discourse:dist_tombstone_gc_grace_zombie_resurrection",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "compare GPTQ and AWQ for 4-bit INT4 LLM weight quantization, and explain why emergent activation outliers break naive round-to-nearest quantization",
      history: [],
    })?.route,
    "discourse:ml_gptq_vs_awq_int4_quantization",
  );

  const bond = trySolveWordProblem(
    "calculate the clean bond price, Macaulay duration, and modified duration of a 3-year $1,000 face value bond with a 5% annual coupon and a yield to maturity of 6%",
  );
  assert.equal(bond?.route, "general:bond_price_and_macaulay_duration");
  assert.match(bond?.answer || "", /\$973\.27[\s\S]*2\.86 years[\s\S]*2\.70/);
});
