import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 111.1 (170th Epistemic Family Milestone): Aradhana Mean + Variance QA & Cherenkov Radiation Cone Angle Conservation", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest("An Aradhana distribution has rate 2. Aradhana mean is 1.45.", {
    isKnownSymbol: () => true,
  });
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /0\.9/);

  const rep1 = await eng.tryResolveClarificationAsync("Aradhana mean is 0.9");
  assert.equal(rep1?.report?.verdict, "UNDERSTOOD");

  const qa1 = eng.tryAnswerFollowUp("Based on that Aradhana distribution, what is the Aradhana variance?");
  assert.equal(qa1?.handled, true);
  assert.equal(qa1?.route, "comprehension:admitted_aradhana_variance_query");
  assert.match(qa1?.answer ?? "", /0\.59/);

  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "A relativistic particle with beta 1.0 travels through a dielectric of refractive index 2.0. Cherenkov cone angle is 42 deg.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  assert.match(r2.markdownSummary, /60 deg/);
  const rep2 = await eng2.tryResolveClarificationAsync("Cherenkov cone angle is 60 deg");
  assert.equal(rep2?.report?.verdict, "UNDERSTOOD");
});

test("Wave 111.2: Erdos-Renyi-Sos Friendship Theorem & Frame-Robinson-Thrall Hook-Length Formula Proofs + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();

  const frOk = planner.proveMathGoal(
    "prove the Erdos-Renyi-Sos friendship theorem for finite graphs where every pair has a unique common neighbor",
  );
  assert.equal(frOk.verdict, "HARD_VERIFIED");
  assert.match(frOk.markdownSummary, /A² = J \+ \(k − 1\)I/);

  const frBad = planner.proveMathGoal(
    "prove the friendship theorem holds for countably infinite graphs",
  );
  assert.equal(frBad.verdict, "FALSIFIED");
  assert.match(frBad.markdownSummary, /G_∞[\s\S]*NO universal vertex/i);

  const hkOk = planner.proveMathGoal(
    "prove the Frame-Robinson-Thrall hook-length formula for Standard Young Tableaux",
  );
  assert.equal(hkOk.verdict, "HARD_VERIFIED");
  assert.match(hkOk.markdownSummary, /Greene–Nijenhuis–Wilf[\s\S]*16/);

  const hkBad = planner.proveMathGoal(
    "prove the hook-length formula n! / prod h(i,j) counts semistandard Young tableaux with repeated entries",
  );
  assert.equal(hkBad.verdict, "FALSIFIED");
  assert.match(hkBad.markdownSummary, /Stanley's Hook-Content Formula[\s\S]*8 ≠ 2/);
});

test("Wave 111.3: Multi-Turn Tarjan HollowHeap -> hollow_drain_sorted & Cherenkov Cone Angle Solver", () => {
  const hh1 = tryMultiTurnDiscourse({
    prompt: "implement Hansen, Kaplan, Tarjan, and Zwick's `HollowHeap` in python with O(1) decrease_key and extract_min",
    history: [],
  });
  assert.equal(hh1?.handled, true);
  assert.equal(hh1?.route, "discourse:code_tarjan_hollow_heap");
  execFileSync("python3", ["-I", "-c", hh1.pythonCodeToVerify], { timeout: 3000 });

  const hh2 = tryMultiTurnDiscourse({
    prompt: "now extend HollowHeap with `hollow_drain_sorted(hh)` draining all keys in ascending order",
    history: [
      { role: "user", text: "implement HollowHeap in python" },
      { role: "assistant", text: hh1.answer },
    ],
  });
  assert.equal(hh2?.handled, true);
  assert.equal(hh2?.route, "discourse:code_multiturn_hollow_drain_sorted");
  execFileSync("python3", ["-I", "-c", hh2.pythonCodeToVerify], { timeout: 3000 });

  const ck = tryGeneralCognition(
    "Calculate the Cherenkov radiation cone angle for a particle with beta = 1.0 in a medium with refractive index 2.0",
  );
  assert.equal(ck?.route, "general:cherenkov_cone_angle");
  assert.match(ck?.answer ?? "", /60\.00\^\\circ/);
});

test("Wave 111.4: Linux fchmodat2(AT_SYMLINK_NOFOLLOW), SpacetimeDB In-Memory Wasm Reducers & MuonClip QK-Clip", () => {
  const fc = tryMultiTurnDiscourse({
    prompt: "how does Linux fchmodat2 close the AT_SYMLINK_NOFOLLOW POSIX symlink race without needing /proc?",
    history: [],
  });
  assert.equal(fc?.route, "discourse:systems_linux_fchmodat2_symlink_nofollow");

  const st = tryMultiTurnDiscourse({
    prompt: "how does SpacetimeDB execute deterministic Wasm reducers and push incremental SQL subscription deltas?",
    history: [],
  });
  assert.equal(st?.route, "discourse:db_spacetimedb_in_memory_wasm_reducers_and_subscriptions");

  const mc = tryMultiTurnDiscourse({
    prompt: "how does MuonClip (QK-Clip in Kimi K2) prevent attention-logit explosion during trillion-parameter Muon training?",
    history: [],
  });
  assert.equal(mc?.route, "discourse:ml_muonclip_qk_clip_attention_logit_bounding");
});
