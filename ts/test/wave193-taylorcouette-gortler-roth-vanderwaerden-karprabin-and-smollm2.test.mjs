import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 193.1: Taylor-Couette Centrifugal Number + Vortex Regime QA & Gortler Number + Instability QA", async () => {
  const engTa = new EpistemicComprehensionEngine();
  const rTa = await engTa.ingest(
    "A concentric Taylor-Couette annulus has inner rotation rate 20 rad/s, inner cylinder radius 0.08 m, gap width 0.01 m, and kinematic viscosity 0.00002 m2/s. Taylor number is 25000.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rTa.verdict, "UNDERSTOOD");
  assert.match(rTa.markdownSummary, /80000/);
  assert.equal((await engTa.tryResolveClarificationAsync("Taylor number is 80000"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engTa.tryAnswerFollowUp("What is the Taylor vortex regime?")?.answer ?? "", /supercritical toroidal Taylor-vortex/);

  const engGo = new EpistemicComprehensionEngine();
  const rGo = await engGo.ingest(
    "A concave turbine-blade boundary layer has momentum-thickness Reynolds number 400, momentum thickness 0.0009 m, and wall curvature radius 0.36 m. Gortler number is 8.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rGo.verdict, "UNDERSTOOD");
  assert.match(rGo.markdownSummary, /\b20\b/);
  assert.equal((await engGo.tryResolveClarificationAsync("Gortler number is 20"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engGo.tryAnswerFollowUp("What is the Gortler vortex instability?")?.answer ?? "", /centrifugally unstable/);
});

test("Wave 193.2: Roth's 3-Term AP Theorem & Zariski's k-Algebra Field Lemma + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Roth's arithmetic progression theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Behrend's construction gives a positive density subset with no 3-term progression contradicting Roth's theorem").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Zariski's lemma").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove by Zariski's lemma that a finitely generated field extension k(t) is algebraic").verdict,
    "FALSIFIED",
  );
});

test("Wave 193.3: Multi-Turn KarpRabinRollingHashMatcher -> karp_rabin_multi_pattern_search in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `KarpRabinRollingHashMatcher` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_karp_rabin_1987_polynomial_rolling_fingerprint_matcher");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `karp_rabin_multi_pattern_search(text, patterns)` to KarpRabinRollingHashMatcher",
    history: [
      { role: "user", text: "implement KarpRabinRollingHashMatcher" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_karp_rabin_multi_pattern_search");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    ["-I", "-c", `${code}\nassert karp_rabin_multi_pattern_search('abracadabra', ['abra', 'cad']) == {'abra': [0, 7], 'cad': [4]}`],
    { timeout: 4000 },
  );
});

test("Wave 193.4: Linux IP_NODEFRAG, PgBouncer Transaction Pooling, HuggingFace SmolLM2 & Gortler Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `IP_NODEFRAG` raw packet reassembly bypass", history: [] })?.route,
    "discourse:systems_linux_ip_nodefrag_raw_socket_defragmentation_bypass",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `pg_bouncer` transaction pooling differ from session pooling?", history: [] })?.route,
    "discourse:db_pgbouncer_transaction_vs_session_pooling_prepared_statement_multiplexing",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `HuggingFace` `SmolLM2` data-centric sub-2B pretraining mix", history: [] })?.route,
    "discourse:ml_huggingface_smollm2_fineweb_edu_smoltalk_sub_2b_pretraining",
  );
  const cg = tryGeneralCognition("Compute the Gortler number for Reynolds number 400, momentum thickness 0.0009 m, and curvature radius 0.36 m");
  assert.equal(cg?.route, "general:gortler_centrifugal_number");
  assert.match(cg?.answer ?? "", /\*\*20\*\*/);
});
