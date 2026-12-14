import assert from "node:assert/strict";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/index.js";

const KNOWN_LEXICON = new Set([
  "pneumatic", "relief", "valve", "thermal", "surge", "manifold", "pressure",
  "coolant", "flow", "core", "stability", "meltdown", "temperature",
  "revenue", "cost", "profit", "inflammation", "cellular", "response",
]);
const isKnown = (w) => KNOWN_LEXICON.has(w.toLowerCase());

test("Wave 17: EpistemicComprehensionEngine verifies genuine multi-hop comprehension and answers closed-book causal & mediator-clamp follow-ups", async () => {
  const engine = new EpistemicComprehensionEngine();
  const rep = await engine.ingest(
    "BaroValve is defined as a pneumatic relief valve. Thermal surge triggers manifold pressure. Manifold pressure activates BaroValve. Maximum manifold pressure is 80 bar. The manifold pressure operates at 52 bar.",
    { isKnownSymbol: isKnown },
  );

  assert.equal(rep.verdict, "UNDERSTOOD");
  assert.equal(rep.ungroundedSymbols.length, 0);
  assert.equal(rep.quarantinedClaims.length, 0);
  assert.ok(rep.admittedClaims.length >= 4);
  assert.ok(rep.probes.some((p) => p.kind === "multihop_causal_entailment" && p.passed));
  assert.ok(rep.probes.some((p) => p.kind === "causal_mediation_counterfactual" && p.passed));
  assert.ok(rep.probes.some((p) => p.kind === "anti_fallacy_asymmetry" && p.passed));
  assert.ok(rep.probes.some((p) => p.kind === "quantitative_invariant" && p.passed));

  const intro = engine.tryAnswerFollowUp("did you understand everything in that text?");
  assert.equal(intro?.route, "comprehension:introspect_understood");
  assert.match(intro.answer, /100% comprehension/);

  const fwd = engine.tryAnswerFollowUp("if thermal surge happens, what happens to barovalve?");
  assert.equal(fwd?.route, "comprehension:admitted_causal_inference");
  assert.match(fwd.answer, /barovalve[\s\S]*\+/i);

  const clamped = engine.tryAnswerFollowUp(
    "if thermal surge happens and manifold pressure is blocked, what happens to barovalve?",
  );
  assert.equal(clamped?.route, "comprehension:admitted_causal_inference");
  assert.match(clamped.answer, /do\(thermal surge = 1\),\s*do\(manifold pressure = 0\)/i);
});

test("Wave 17: EpistemicComprehensionEngine detects ungrounded symbols, logical contradictions, quantitative mismatches, and opaque prose — quarantining broken claims", async () => {
  const engine = new EpistemicComprehensionEngine();

  // 1. Ungrounded symbol used without definition
  const rJargon = await engine.ingest("Zymogen-94 triggers inflammation. Inflammation activates cellular response.", {
    isKnownSymbol: isKnown,
  });
  assert.notEqual(rJargon.verdict, "UNDERSTOOD");
  assert.ok(rJargon.ungroundedSymbols.includes("zymogen-94"));
  assert.ok(rJargon.gaps.some((g) => g.kind === "ungrounded_symbol"));
  assert.ok(rJargon.quarantinedClaims.some((c) => c.subject === "zymogen-94"));
  assert.ok(rJargon.clarifyingQuestions.some((q) => /zymogen-94/i.test(q)));

  // 2. Cross-sentence causal polarity contradiction
  const rContra = await engine.ingest(
    "Coolant flow increases core stability. Core stability prevents meltdown. Coolant flow decreases core stability.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(rContra.verdict, "UNDERSTOOD");
  assert.ok(rContra.gaps.some((g) => g.kind === "logical_contradiction"));
  assert.ok(rContra.quarantinedClaims.length >= 2);

  // 3. Quantitative accounting & max-bound violations
  const rQuant = await engine.ingest(
    "Maximum core temperature is 75 C. The core temperature operates at 92 C. Revenue is $120M, cost is $85M, and profit is $50M.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(rQuant.verdict, "UNDERSTOOD");
  const quantGaps = rQuant.gaps.filter((g) => g.kind === "quantitative_inconsistency");
  assert.equal(quantGaps.length, 2);

  // 4. Opaque vacuous buzzword prose
  const rOpaque = await engine.ingest(
    "Synergistic paradigms holistically resonate across dynamic ecosystems while orchestrating ambient mindshare.",
    { isKnownSymbol: isKnown },
  );
  assert.equal(rOpaque.verdict, "NOT_UNDERSTOOD");
  assert.equal(rOpaque.structuralCoverage, 0);
  assert.ok(rOpaque.gaps.some((g) => g.kind === "opaque_unparsed_clause"));
});

test("Wave 17: OnlineComprehensionCalibrator learns from illusion-of-understanding surprises and monotonically reduces Brier error", async () => {
  const engine = new EpistemicComprehensionEngine();
  const deceptivePassage =
    "Maximum core temperature is 75 C. The core temperature operates at 95 C. Coolant flow triggers core stability. Coolant flow inhibits core stability.";

  const first = await engine.ingest(deceptivePassage, { isKnownSymbol: isKnown });
  assert.ok(first.calibration.brierAfterUpdate < first.calibration.brierBeforeUpdate);

  let latestPred = first.calibration.predictedBeforeTest;
  for (let k = 0; k < 4; k++) {
    const nxt = await engine.ingest(deceptivePassage, { isKnownSymbol: isKnown });
    assert.ok(nxt.calibration.predictedBeforeTest < latestPred);
    latestPred = nxt.calibration.predictedBeforeTest;
  }
  assert.ok(latestPred < 0.35, `Expected calibrated prediction < 0.35 on contradictory text, got ${latestPred}`);
});
