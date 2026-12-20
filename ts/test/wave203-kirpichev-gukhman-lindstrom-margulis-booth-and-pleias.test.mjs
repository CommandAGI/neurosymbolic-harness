import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 203.1: Kirpichev Heat-Flux Number + Reference Flux QA & Gukhman Evaporation Number + Depression QA", async () => {
  const engKi = new EpistemicComprehensionEngine();
  const rKi = await engKi.ingest(
    "A radiantly heated ceramic tile has boundary heat flux 6000 W/m2, tile thickness 0.05 m, thermal conductivity 2 W/(m*K), and reference temperature span 30 K. Kirpichev heat-flux number is 1.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rKi.verdict, "UNDERSTOOD");
  assert.match(rKi.markdownSummary, /\b5\b/);
  assert.equal((await engKi.tryResolveClarificationAsync("Kirpichev heat-flux number is 5"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engKi.tryAnswerFollowUp("What is the Kirpichev conductive reference flux?")?.answer ?? "", /\*\*1200 W\/m2\*\*/);

  const engGu = new EpistemicComprehensionEngine();
  const rGu = await engGu.ingest(
    "A convective spray-drying airstream has dry-bulb temperature 400 K and wet-bulb temperature 320 K. Gukhman evaporation number is 0.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rGu.verdict, "UNDERSTOOD");
  assert.match(rGu.markdownSummary, /\b0\.2\b/);
  assert.equal((await engGu.tryResolveClarificationAsync("Gukhman evaporation number is 0.2"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engGu.tryAnswerFollowUp("What is the Gukhman wet-bulb depression?")?.answer ?? "", /\*\*80 K\*\*/);
});

test("Wave 203.2: Lindstrom's First-Order Characterization Theorem & Margulis's Normal Subgroup Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Lindström's theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Lindström's theorem holds after dropping compactness for infinitary logic").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Margulis's normal subgroup theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Margulis's normal subgroup theorem holds in rank 1 for SL_2(Z)").verdict,
    "FALSIFIED",
  );
});

test("Wave 203.3: Multi-Turn BoothLexicographicallyMinimalRotation -> booth_canonical_necklace in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `BoothLexicographicallyMinimalRotation` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_booth_1980_kmp_failure_minimal_cyclic_rotation");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `booth_canonical_necklace(s)` to BoothLexicographicallyMinimalRotation",
    history: [
      { role: "user", text: "implement BoothLexicographicallyMinimalRotation" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_booth_canonical_necklace");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    ["-I", "-c", `${code}\nassert booth_canonical_necklace("cab") == "abc" and booth_canonical_necklace("bca") == "abc"`],
    { timeout: 4000 },
  );
});

test("Wave 203.4: IPV6_V6ONLY, pg_buffercache, Pleias-1.0 & Direct Kirpichev / Gukhman Solvers", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux socket option `IPV6_V6ONLY` dual-stack socket binding", history: [] })?.route,
    "discourse:systems_linux_ipv6_v6only_dual_stack_ipv4_mapped_binding",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `pg_buffercache` inspect usagecount and dirty shared_buffers frames?", history: [] })?.route,
    "discourse:db_pg_buffercache_usagecount_clock_sweep_dirty_page_inspection",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `Pleias-1.0` open-corpus provenance pretraining", history: [] })?.route,
    "discourse:ml_pleias_1_0_common_corpus_provenance_rag_abstention",
  );
  const cg = tryGeneralCognition(
    "Compute the Kirpichev heat-flux number for heat flux 6000 W/m2, thickness 0.05 m, conductivity 2 W/(m*K), and span 30 K",
  );
  assert.equal(cg?.route, "general:kirpichev_heat_flux_number");
  assert.match(cg?.answer ?? "", /\*\*5\*\*/);
});
