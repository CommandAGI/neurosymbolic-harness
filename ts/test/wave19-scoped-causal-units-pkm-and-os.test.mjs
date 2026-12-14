import test from "node:test";
import assert from "node:assert/strict";
import { EpistemicComprehensionEngine, toCanonicalUnit } from "../dist/epistemic-comprehension.js";
import { decomposeGuiInstruction } from "../dist/computaco.js";

test("Wave 19: Piecewise scoped causal regimes pass regime_switching_counterfactual while same-regime clashes fail-closed", async () => {
  const engine = new EpistemicComprehensionEngine();

  // 1. Disjoint physical regimes ("Under normal pressure" vs "Above 80 bar") are piecewise consistent!
  const scopedRep = await engine.ingest(
    "Under normal pressure, catalyst alpha increases reaction yield. Above 80 bar, catalyst alpha decreases reaction yield.",
    { isKnownSymbol: () => true },
  );
  assert.equal(scopedRep.verdict, "UNDERSTOOD");
  assert.equal(scopedRep.quarantinedClaims.length, 0);
  assert.ok(
    scopedRep.probes.some((p) => p.kind === "regime_switching_counterfactual" && p.passed),
    "Expected passing regime_switching_counterfactual closed-book probe",
  );

  // Regime-qualified follow-up QA returns opposite signed effects per queried regime!
  const qHigh = engine.tryAnswerFollowUp("Above 80 bar, what happens to reaction yield if catalyst alpha increases?");
  assert.ok(qHigh?.handled);
  assert.match(qHigh.answer, /prevents \/ decreases/i);

  const qNorm = engine.tryAnswerFollowUp("Under normal pressure, what happens to reaction yield if catalyst alpha increases?");
  assert.ok(qNorm?.handled);
  assert.match(qNorm.answer, /causes \/ increases/i);

  // 2. Same-regime opposite polarity ("Above 80 bar" vs "Above 80 bar") MUST fail-closed as a logical contradiction!
  const clashEngine = new EpistemicComprehensionEngine();
  const sameRegimeClash = await clashEngine.ingest(
    "Above 80 bar, catalyst alpha increases reaction yield. Above 80 bar, catalyst alpha decreases reaction yield.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(sameRegimeClash.verdict, "UNDERSTOOD");
  assert.equal(sameRegimeClash.quarantinedClaims.length, 2);
  assert.ok(sameRegimeClash.gaps.some((g) => g.kind === "logical_contradiction"));

  // 3. Interactive causal-regime Socratic clarification resolves an unscoped contradiction into a verified piecewise model!
  const repairEngine = new EpistemicComprehensionEngine();
  const unscoped = await repairEngine.ingest(
    "Pyruvate increases atp synthesis. Pyruvate decreases atp synthesis.",
    { isKnownSymbol: () => true },
  );
  assert.equal(unscoped.verdict, "NOT_UNDERSTOOD");
  assert.equal(unscoped.quarantinedClaims.length, 2);

  const resolved = await repairEngine.tryResolveClarificationAsync(
    "Sentence 1 holds in aerobic conditions, and sentence 2 holds in anaerobic hypoxia.",
  );
  assert.ok(resolved?.handled);
  assert.equal(resolved.report?.verdict, "UNDERSTOOD");
  assert.equal(resolved.report?.quarantinedClaims.length, 0);
  assert.ok(resolved.report?.probes.some((p) => p.kind === "regime_switching_counterfactual" && p.passed));
});

test("Wave 19: Canonical physical/digital unit normalization & Verified-Only Neural PKM Consolidation Gate", async () => {
  assert.equal(toCanonicalUnit(4, "GB").canonicalValue, 4e9);
  assert.equal(toCanonicalUnit(512, "MB").canonicalValue, 5.12e8);
  assert.equal(toCanonicalUnit(2.4, "s").canonicalValue, 2.4);
  assert.equal(toCanonicalUnit(1500, "ms").canonicalValue, 1.5);

  let pkmCallCount = 0;
  const mockConsolidate = async (facts) => {
    pkmCallCount += 1;
    return {
      model: "zoo:pkm_memory:small",
      plasticityMode: "localized_pkm_slots",
      consolidatedCount: facts.length,
      verifiedRecallCount: facts.length,
      updatedParams: 32768,
      initLoss: 6.4,
      finalLoss: 0.12,
      latencyMs: 42.5,
    };
  };

  // Valid cross-unit bound (512 MB <= 4 GB) => UNDERSTOOD => consolidates into Neural PKM!
  const engineOk = new EpistemicComprehensionEngine();
  const repOk = await engineOk.ingest(
    "Maximum memory budget is 4 GB. The memory budget allocates 512 MB.",
    { isKnownSymbol: () => true, neuralConsolidateFn: mockConsolidate },
  );
  assert.equal(repOk.verdict, "UNDERSTOOD");
  assert.equal(pkmCallCount, 1);
  assert.equal(repOk.neuralConsolidation?.consolidated, true);
  assert.equal(repOk.neuralConsolidation?.consolidatedCount, 2);

  // Violated cross-unit bound (2.4 s == 2400 ms > 1500 ms) => quarantined => BLOCKS Neural PKM consolidation!
  const engineCrossBad = new EpistemicComprehensionEngine();
  const repCrossBad = await engineCrossBad.ingest(
    "Maximum response latency is 1500 ms. The response latency operates at 2.4 s.",
    { isKnownSymbol: () => true, neuralConsolidateFn: mockConsolidate },
  );
  assert.notEqual(repCrossBad.verdict, "UNDERSTOOD");
  assert.ok(repCrossBad.gaps.some((g) => g.kind === "quantitative_inconsistency"));
  assert.equal(pkmCallCount, 1, "Must NOT invoke neuralConsolidateFn on quarantined passage");
  assert.equal(repCrossBad.neuralConsolidation?.consolidated, false);

  // Dimensional unit mismatch (50 bar [pressure] vs 30 kg [mass]) => CAUGHT!
  const engineDimBad = new EpistemicComprehensionEngine();
  const repDimBad = await engineDimBad.ingest(
    "Maximum chamber pressure is 50 bar. The chamber pressure operates at 30 kg.",
    { isKnownSymbol: () => true, neuralConsolidateFn: mockConsolidate },
  );
  assert.notEqual(repDimBad.verdict, "UNDERSTOOD");
  assert.ok(repDimBad.gaps.some((g) => /Dimensional unit mismatch/i.test(g.detail)));
  assert.equal(pkmCallCount, 1);
});

test("Wave 19: decomposeGuiInstruction splits compound OS instructions across create folder, copy, rename, read, and list", () => {
  const sgs = decomposeGuiInstruction(
    "create a folder reports and create a file reports/v1.txt containing 'alpha' and copy reports/v1.txt to reports/v2.txt and read reports/v2.txt and list files in reports",
  );
  const shellGoals = sgs.filter((g) => g.kind === "shell_command");
  assert.equal(shellGoals.length, 5);
  assert.equal(shellGoals[0].expectedDirectory, "reports");
  assert.deepEqual(shellGoals[1].expectedFile, { path: "reports/v1.txt", content: "alpha" });
  assert.deepEqual(shellGoals[2].expectedFile, { path: "reports/v2.txt" });
  assert.equal(shellGoals[3].expectedReadFile, "reports/v2.txt");
  assert.equal(shellGoals[4].expectedListDir, "reports");
});
