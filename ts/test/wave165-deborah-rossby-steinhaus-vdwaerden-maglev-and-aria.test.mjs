import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 165.1: Deborah Number + Rheology QA & Rossby Number + Geostrophic Balance QA", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest(
    "A viscoelastic polymer melt has relaxation time 120 ms and observation time 40 ms. Deborah number is 1.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /deborah number = 3\b/i);
  assert.equal((await eng.tryResolveClarificationAsync("Deborah number is 3"))?.report?.verdict, "UNDERSTOOD");
  assert.match(eng.tryAnswerFollowUp("What is the rheological response?")?.answer ?? "", /elastic solid-like/);

  const engRo = new EpistemicComprehensionEngine();
  const rRo = await engRo.ingest(
    "A geophysical planetary current has speed 10 m/s, length scale 1000 km, and Coriolis parameter 0.0001 1/s. Rossby number is 0.4.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rRo.verdict, "UNDERSTOOD");
  assert.match(rRo.markdownSummary, /0\.1/);
  assert.equal((await engRo.tryResolveClarificationAsync("Rossby number is 0.1"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engRo.tryAnswerFollowUp("Does geostrophic balance hold?")?.answer ?? "", /Yes — Coriolis rotation dominates/);
});

test("Wave 165.2: Steinhaus's Difference-Set Theorem & van der Waerden's AP Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Steinhaus's difference-set theorem").verdict, "HARD_VERIFIED");
  assert.equal(planner.proveMathGoal("prove Steinhaus's theorem on the rationals Q").verdict, "FALSIFIED");
  assert.equal(planner.proveMathGoal("prove van der Waerden's theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove van der Waerden's theorem guarantees an infinite monochromatic arithmetic progression").verdict,
    "FALSIFIED",
  );
});

test("Wave 165.3: Multi-Turn MaglevConsistentBalancer -> maglev_disruption_fraction in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement Google's `MaglevConsistentBalancer` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_google_maglev_permutation_consistent_hashing");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `maglev_disruption_fraction(before, after)` to MaglevConsistentBalancer",
    history: [
      { role: "user", text: "implement MaglevConsistentBalancer" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_maglev_disruption_fraction");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    [
      "-I",
      "-c",
      `${code}\nb1 = MaglevConsistentBalancer(['a', 'b'], 17); b2 = MaglevConsistentBalancer(['a', 'b', 'c'], 17); assert 0.0 < maglev_disruption_fraction(b1, b2) < 0.7`,
    ],
    { timeout: 4000 },
  );
});

test("Wave 165.4: Linux TCP_USER_TIMEOUT, Dragonboat Multi-Group Raft, Rhymes Aria & Rossby Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `TCP_USER_TIMEOUT` RFC 5482 failover", history: [] })?.route,
    "discourse:systems_linux_tcp_user_timeout_rfc5482_failover",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `Dragonboat` scale multi-group pipelined Raft?", history: [] })?.route,
    "discourse:db_dragonboat_multi_group_pipelined_raft",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `Rhymes Aria` fine-grained multimodal native MoE", history: [] })?.route,
    "discourse:ml_rhymes_aria_fine_grained_multimodal_native_moe",
  );
  const cg = tryGeneralCognition("Compute the Rossby number for speed 10 m/s, length scale 1000 km, and Coriolis parameter 0.0001 1/s");
  assert.equal(cg?.route, "general:rossby_geophysical_number");
  assert.match(cg?.answer ?? "", /0\.1/);
});
