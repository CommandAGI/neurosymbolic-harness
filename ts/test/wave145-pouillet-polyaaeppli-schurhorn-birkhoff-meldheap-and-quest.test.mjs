import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 145.1: Pouillet Wire Resistance + Conductance QA & Polya-Aeppli Mean + Variance QA", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest(
    "A copper conductor wire with resistivity 17.2 nOhm*m has length 50 m and cross-section 2 mm^2. Wire resistance is 620 mOhm.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /430 mOhm/);
  const rep1 = await eng.tryResolveClarificationAsync("Wire resistance is 430 mOhm");
  assert.equal(rep1?.report?.verdict, "UNDERSTOOD");
  const qaG = eng.tryAnswerFollowUp("What is the Pouillet wire electrical conductance?");
  assert.equal(qaG?.route, "comprehension:admitted_pouillet_conductance_query");
  assert.match(qaG?.answer ?? "", /2\.3256/);

  const engPa = new EpistemicComprehensionEngine();
  const rPa = await engPa.ingest(
    "A Polya-Aeppli distribution has cluster rate 3 and continuation probability 0.5. Polya-Aeppli mean is 9.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rPa.verdict, "UNDERSTOOD");
  assert.match(rPa.markdownSummary, /\b6\b/);
  const repPa = await engPa.tryResolveClarificationAsync("Polya-Aeppli mean is 6");
  assert.equal(repPa?.report?.verdict, "UNDERSTOOD");
  const qaPa = engPa.tryAnswerFollowUp("What is the Polya-Aeppli variance?");
  assert.equal(qaPa?.route, "comprehension:admitted_polya_aeppli_variance_query");
  assert.match(qaPa?.answer ?? "", /18/);
});

test("Wave 145.2: Schur-Horn Majorization & Birkhoff-von Neumann Polytope Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove the Schur-Horn theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove the Schur-Horn theorem for a diagonal violating trace equality").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Brauer's ovals of Cassini eigenvalue theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Brauer's ovals of Cassini bounds every eigenvalue by smallest deleted row sum").verdict,
    "FALSIFIED",
  );
});

test("Wave 145.3: Multi-Turn RandomizedMeldingHeap -> meld_heap_k_way_merge in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "implement Gambin-Malinowski `RandomizedMeldingHeap` in Python",
    history: [],
  });
  assert.equal(t1?.route, "discourse:code_gambin_malinowski_randomized_melding_heap");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `meld_heap_k_way_merge(lists)` to RandomizedMeldingHeap",
    history: [
      { role: "user", text: "implement RandomizedMeldingHeap" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_meld_heap_k_way_merge");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    ["-I", "-c", `${code}\nassert meld_heap_k_way_merge([[8, 2], [5, 1], [3]]) == [1, 2, 3, 5, 8]`],
    { timeout: 4000 },
  );
});

test("Wave 145.4: Linux F_SEAL_FUTURE_WRITE, RisingWave Hummock S3, Quest KV Sparsity & Pouillet Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `F_SEAL_WRITE` and `F_SEAL_FUTURE_WRITE` on memfd", history: [] })
      ?.route,
    "discourse:systems_linux_memfd_f_seal_write_and_future_write_zero_copy_ipc",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `CedarDB` and `Umbra` implement `vmcache` and Flying Start?", history: [] })?.route,
    "discourse:db_cedardb_umbra_vmcache_and_flying_start_compilation",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `Quest` query-aware sparsity for KV cache pages", history: [] })?.route,
    "discourse:ml_quest_query_aware_kv_cache_page_min_max_sparsity",
  );
  const cg = tryGeneralCognition(
    "Using Pouillet's law for resistivity 17.2 nOhm*m, length 50 m, and cross-section 2 mm^2, compute wire resistance",
  );
  assert.equal(cg?.route, "general:pouillet_wire_resistance");
  assert.match(cg?.answer ?? "", /430 mOhm/);
});
