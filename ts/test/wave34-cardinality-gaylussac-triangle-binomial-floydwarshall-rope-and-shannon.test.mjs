import assert from "node:assert/strict";
import test from "node:test";
import { execFileSync } from "node:child_process";

import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { decomposeGuiInstruction } from "../dist/computaco.js";

const KNOWN = new Set([
  "replica", "alpha", "beta", "gamma",
  "initial", "final", "chamber", "pressure", "temperature",
]);
const isKnown = (w) => KNOWN.has(String(w || "").toLowerCase());

test("Wave 34: Generalized k-of-n Cardinality Cap ('At most 2 replicas...') overflow & saturation QA + Gay-Lussac P1/T1=P2/T2 Kelvin conservation repair", async () => {
  // 1a. Cardinality overflow: At most 2 replicas active + 3 active -> logical_contradiction!
  const engCardBad = new EpistemicComprehensionEngine();
  const repCardBad = await engCardBad.ingest(
    "At most 2 replicas can be active simultaneously. Replica Alpha is active. Replica Beta is active. Replica Gamma is active.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(repCardBad.verdict, "UNDERSTOOD");
  assert.ok(repCardBad.gaps.some((g) => g.kind === "logical_contradiction" && /Cardinality cap violation/i.test(g.detail)));

  // 1b. Exact saturation (2/2 active) + closed-book saturation probe + follow-up QA ("Can Replica Gamma be active?" -> No!)
  const engCardOk = new EpistemicComprehensionEngine();
  const repCardOk = await engCardOk.ingest(
    "At most 2 replicas can be active simultaneously. Replica Alpha is active. Replica Beta is active.",
    { isKnownSymbol: isKnown },
  );
  assert.equal(repCardOk.verdict, "UNDERSTOOD");
  assert.ok(repCardOk.probes.some((p) => p.kind === "cardinality_cap_saturation" && p.passed === true));

  const qaGamma = engCardOk.tryAnswerFollowUp("Based on that cluster spec, can Replica Gamma be active?");
  assert.equal(qaGamma?.route, "comprehension:admitted_cardinality_cap_query");
  assert.match(qaGamma?.answer || "", /^\*\*No\*\*/);

  // 2. Gay-Lussac P1/T1 = P2/T2 in Kelvin (3 bar at 300 K heated to 600 K => 6 bar, NOT 9 bar!) + Socratic repair -> UNDERSTOOD!
  const engGl = new EpistemicComprehensionEngine();
  const repGlBad = await engGl.ingest(
    "Initial chamber pressure is 3 bar. Initial chamber temperature is 300 K. Final chamber temperature is 600 K. Final chamber pressure is 9 bar.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(repGlBad.verdict, "UNDERSTOOD");
  assert.ok(repGlBad.probes.some((p) => p.kind === "physical_law_conservation" && p.passed === false));

  const glFixed = await engGl.tryResolveClarificationAsync("Final chamber pressure is 6 bar");
  assert.equal(glFixed?.handled, true);
  assert.equal(glFixed?.report?.verdict, "UNDERSTOOD");
  assert.ok(glFixed?.report?.probes.some((p) => p.kind === "physical_law_conservation" && p.passed === true));
});

test("Wave 34: Triangle Inequality & Binomial Sum provers, Floyd-Warshall -> next_hop path reconstruction, Boyer-Moore majority vote, Dynamo Quorum, CAS ABA, RoPE, Coriolis & Shannon-Hartley", () => {
  const planner = new SoftHardProofPlanner();

  // 1. Triangle inequality |a + b| <= |a| + |b| -> HARD_VERIFIED, and false equality |a + b| = |a| + |b| -> FALSIFIED
  const triOk = planner.proveMathGoal("prove the triangle inequality |a + b| <= |a| + |b| for all real numbers a and b");
  assert.equal(triOk.verdict, "HARD_VERIFIED");
  assert.match(triOk.markdownSummary, /square_difference_factorization/);

  const triBad = planner.proveMathGoal("prove that |a + b| = |a| + |b| for all real numbers a and b");
  assert.equal(triBad.verdict, "FALSIFIED");

  // 2. Binomial coefficient sum 2^n & alternating sum 0 -> HARD_VERIFIED
  const binSum = planner.proveMathGoal("prove that the sum of binomial coefficients C(n, k) from k=0 to n equals 2^n");
  assert.equal(binSum.verdict, "HARD_VERIFIED");
  assert.match(binSum.markdownSummary, /binomial_theorem_evaluation\(x = 1, y = 1\)/);

  const binAlt = planner.proveMathGoal(
    "prove that the alternating sum of binomial coefficients (-1)^k C(n, k) from k=0 to n equals 0 for n >= 1",
  );
  assert.equal(binAlt.verdict, "HARD_VERIFIED");
  assert.match(binAlt.markdownSummary, /binomial_theorem_evaluation\(x = 1, y = -1\)/);

  // 3. Multi-turn Floyd-Warshall -> next_hop path reconstruction & Boyer-Moore Majority Vote in python3 -I
  const fw = tryMultiTurnDiscourse({
    prompt: "write a python function `floyd_warshall(n, edges)` computing all-pairs shortest path distances",
    history: [],
  });
  assert.equal(fw?.route, "discourse:code_floyd_warshall");
  execFileSync("python3", ["-I", "-c", fw.pythonCodeToVerify], { timeout: 1500 });

  const fwPath = tryMultiTurnDiscourse({
    prompt: "now extend `floyd_warshall` to maintain a `next_hop` matrix and write `reconstruct_fw_path(next_hop, u, v)` returning the exact vertex sequence",
    history: [
      { role: "user", text: "write floyd_warshall" },
      { role: "assistant", text: fw.answer },
    ],
  });
  assert.equal(fwPath?.route, "discourse:code_floyd_warshall_next_hop");
  execFileSync("python3", ["-I", "-c", fwPath.pythonCodeToVerify], { timeout: 1500 });

  const bm = tryMultiTurnDiscourse({
    prompt: "write a python function `majority_element(nums)` using the Boyer-Moore majority vote algorithm in O(n) time and O(1) space",
    history: [],
  });
  assert.equal(bm?.route, "discourse:code_boyer_moore_majority_vote");
  execFileSync("python3", ["-I", "-c", bm.pythonCodeToVerify], { timeout: 1500 });

  // 4. Dynamo Quorum R+W>N, CAS ABA, RoPE, Coriolis, and Shannon-Hartley Channel Capacity
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "in Dynamo-style quorum replication, why does R + W > N guarantee overlapping read/write quorums, and what are the tradeoffs?",
      history: [],
    })?.route,
    "discourse:dist_dynamo_quorum_replication",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "what is the ABA problem in lock-free CAS data structures and how do version tags or hazard pointers prevent it?",
      history: [],
    })?.route,
    "discourse:sys_cas_aba_problem",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "how do Rotary Position Embeddings (RoPE) encode relative token distance in dot-product attention via 2D rotations?",
      history: [],
    })?.route,
    "discourse:ml_rope_rotary_position_embeddings",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "why does the Coriolis effect make hurricanes spin counterclockwise in the Northern Hemisphere, and why doesnt it determine bathroom sink drain direction?",
      history: [],
    })?.route,
    "discourse:phys_coriolis_cyclones_vs_sink_rossby",
  );

  const sh = tryGeneralCognition(
    "what is the theoretical maximum data rate of a 20 MHz wireless channel with a 30 dB signal-to-noise ratio according to the Shannon-Hartley theorem?",
  );
  assert.equal(sh?.route, "general:shannon_hartley_capacity");
  assert.match(sh?.answer || "", /199\.34 Mbps/);

  // 5. Shorthand OS directory listing `list <dir>` inside compound Oxford-comma instructions
  const guiGoals = decomposeGuiInstruction(
    'create a folder wave34_win, write "wave34-win-verified" to wave34_win/report.txt, and list wave34_win',
  );
  assert.equal(guiGoals.length, 4); // open_app(terminal) + mkdir + write + ls -la
  assert.equal(guiGoals[3].kind, "shell_command");
  assert.equal(guiGoals[3].expectedListDir, "wave34_win");
});
