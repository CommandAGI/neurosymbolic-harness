import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 199.1: Ozmidov Overturn Scale + Buoyancy Area QA & Porous Darcy Number + Resistance QA", async () => {
  const engOz = new EpistemicComprehensionEngine();
  const rOz = await engOz.ingest(
    "A stably stratified thermocline layer has turbulent dissipation rate 0.009 m2/s3 and buoyancy frequency 0.1 1/s. Ozmidov overturn scale is 1.2.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rOz.verdict, "UNDERSTOOD");
  assert.match(rOz.markdownSummary, /\b3\b/);
  assert.equal((await engOz.tryResolveClarificationAsync("Ozmidov overturn scale is 3"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engOz.tryAnswerFollowUp("What is the Ozmidov buoyancy area?")?.answer ?? "", /\*\*9 m\^2\*\*/);

  const engDa = new EpistemicComprehensionEngine();
  const rDa = await engDa.ingest(
    "A porous ceramic heat-sink cavity has intrinsic permeability 0.009 m2 and cavity width 0.3 m. Porous Darcy number is 0.4.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rDa.verdict, "UNDERSTOOD");
  assert.match(rDa.markdownSummary, /\b0\.1\b/);
  assert.equal((await engDa.tryResolveClarificationAsync("Porous Darcy number is 0.1"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engDa.tryAnswerFollowUp("What is the porous Darcy inverse resistance?")?.answer ?? "", /\*\*10\*\*/);
});

test("Wave 199.2: Kronecker-Weber Abelian Cyclotomic Theorem & Dedekind Prime Ideal Factorization + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove the Kronecker-Weber theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove the Kronecker-Weber theorem holds for non-abelian S_3 extensions like cube root of 2").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Dedekind's unique prime ideal factorization theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Dedekind's prime ideal factorization theorem holds in non-integrally-closed Z[sqrt(-3)]").verdict,
    "FALSIFIED",
  );
});

test("Wave 199.3: Multi-Turn EdmondsChuLiuDirectedMST -> verify_reachable_from_root in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `EdmondsChuLiuDirectedMST` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_chu_liu_edmonds_1965_cycle_contraction_directed_mst");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_reachable_from_root(n, root, edges)` to EdmondsChuLiuDirectedMST",
    history: [
      { role: "user", text: "implement EdmondsChuLiuDirectedMST" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_edmonds_chu_liu_reachability");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    [
      "-I",
      "-c",
      `${code}\ne = [(0,1,10),(0,2,10),(1,2,2),(2,3,4),(3,1,3)]\nassert verify_reachable_from_root(4, 0, e) is True and EdmondsChuLiuDirectedMST.min_arborescence_cost(4, 0, e) == 16.0`,
    ],
    { timeout: 4000 },
  );
});

test("Wave 199.4: TCP_SYNCNT, pg_trgm, EuroLLM-9B & Direct Ozmidov / Porous Darcy Solvers", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux socket option `TCP_SYNCNT` per-socket SYN retransmit limit", history: [] })?.route,
    "discourse:systems_linux_tcp_syncnt_per_socket_syn_retransmit_cap",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `pg_trgm` index unanchored ILIKE substring queries in PostgreSQL?", history: [] })?.route,
    "discourse:db_pg_trgm_gin_vs_gist_trigram_unanchored_ilike_index",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `EuroLLM-9B` 24-EU-language balanced tokenizer", history: [] })?.route,
    "discourse:ml_eurollm_9b_24_eu_language_balanced_bpe_cross_lingual_alignment",
  );
  const cg = tryGeneralCognition(
    "Compute the porous Darcy number for permeability 0.009 m2 and cavity width 0.3 m",
  );
  assert.equal(cg?.route, "general:porous_darcy_number");
  assert.match(cg?.answer ?? "", /\*\*0\.1\*\*/);
});
