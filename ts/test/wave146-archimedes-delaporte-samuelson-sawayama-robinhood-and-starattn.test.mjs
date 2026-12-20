import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 146.1: Archimedes Buoyant Force + Apparent Weight QA & Delaporte Mean + Variance QA", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest(
    "A submerged hull displaces volume 40 L in fluid of density 1025 kg/m3. Buoyant force is 520 N.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /402\.21 N/);
  const rep1 = await eng.tryResolveClarificationAsync("Buoyant force is 402.21 N");
  assert.equal(rep1?.report?.verdict, "UNDERSTOOD");
  const qaW = eng.tryAnswerFollowUp("For mass 60 kg, what is the Archimedes apparent submerged weight?");
  assert.equal(qaW?.route, "comprehension:admitted_archimedes_apparent_weight_query");
  assert.match(qaW?.answer ?? "", /186\.39/);

  const engDl = new EpistemicComprehensionEngine();
  const rDl = await engDl.ingest(
    "A Delaporte distribution has gamma shape 2, gamma scale 1.5, and Poisson rate 4. Delaporte mean is 10.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rDl.verdict, "UNDERSTOOD");
  assert.match(rDl.markdownSummary, /\b7\b/);
  const repDl = await engDl.tryResolveClarificationAsync("Delaporte mean is 7");
  assert.equal(repDl?.report?.verdict, "UNDERSTOOD");
  const qaDl = engDl.tryAnswerFollowUp("What is the Delaporte distribution variance?");
  assert.equal(qaDl?.route, "comprehension:admitted_delaporte_variance_query");
  assert.match(qaDl?.answer ?? "", /11\.5/);
});

test("Wave 146.2: Laguerre-Samuelson Outlier Bound & Sawayama-Thebault Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Samuelson's outlier inequality").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Samuelson's inequality holds with strict inequality for every sample").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove the Sawayama-Thebault theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove the Sawayama-Thebault theorem makes P, circumcenter O, and Q collinear").verdict,
    "FALSIFIED",
  );
});

test("Wave 146.3: Multi-Turn BuzhashCyclicRoller -> buzhash_content_defined_chunks in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "implement Cohen's `BuzhashCyclicRoller` cyclic polynomial rolling hash in Python",
    history: [],
  });
  assert.equal(t1?.route, "discourse:code_cohen_buzhash_cyclic_polynomial_roller");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `buzhash_content_defined_chunks(roller, data, mask_bits=3)` to BuzhashCyclicRoller",
    history: [
      { role: "user", text: "implement BuzhashCyclicRoller" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_buzhash_content_defined_chunks");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    ["-I", "-c", `${code}\nbz = BuzhashCyclicRoller(4)\ndata = b'ABCDEFGHIJKLMNOPQRST' * 4\ncks = buzhash_content_defined_chunks(bz, data, 2)\nassert b''.join(cks) == data and len(cks) >= 2`],
    { timeout: 4000 },
  );
});

test("Wave 146.4: Linux SO_PEERPIDFD, VictoriaLogs Stream Blocks, StarAttention & Archimedes Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `SO_PEERPIDFD` and `SCM_PIDFD`", history: [] })?.route,
    "discourse:systems_linux_so_peerpidfd_scm_pidfd_race_free_auth",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `VictoriaLogs` store logs without global inverted indexes?", history: [] })
      ?.route,
    "discourse:db_victorialogs_stream_column_blocks_vs_inverted_index",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain NVIDIA `StarAttention` two-phase long-context inference", history: [] })
      ?.route,
    "discourse:ml_nvidia_star_attention_two_phase_anchor_prefill_ring_decode",
  );
  const cg = tryGeneralCognition(
    "Using Archimedes' principle for a hull that displaces volume 40 L in density 1025 kg/m3, compute buoyant force",
  );
  assert.equal(cg?.route, "general:archimedes_buoyant_force");
  assert.match(cg?.answer ?? "", /402\.21 N/);
});
