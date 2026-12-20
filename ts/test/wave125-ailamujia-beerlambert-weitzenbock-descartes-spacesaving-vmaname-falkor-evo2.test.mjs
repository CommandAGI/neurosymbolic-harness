import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 125.1: Ailamujia Mean + Variance QA & Beer-Lambert Optical Absorbance Conservation", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest("An Ailamujia distribution has rate 2. Ailamujia mean is 1.2.", {
    isKnownSymbol: () => true,
  });
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /0\.5/);
  const rep1 = await eng.tryResolveClarificationAsync("Ailamujia mean is 0.5");
  assert.equal(rep1?.report?.verdict, "UNDERSTOOD");

  const qa1 = eng.tryAnswerFollowUp("Based on that Ailamujia distribution, what is the Ailamujia variance?");
  assert.equal(qa1?.handled, true);
  assert.equal(qa1?.route, "comprehension:admitted_ailamujia_variance_query");
  assert.match(qa1?.answer ?? "", /0\.125/);

  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "An optical cuvette of path length 2 cm holds chromophore concentration 0.05 mM with molar absorptivity 15 mM^-1*cm^-1. Optical absorbance is 2.8.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  assert.match(r2.markdownSummary, /1\.5/);
  const rep2 = await eng2.tryResolveClarificationAsync("Optical absorbance is 1.5");
  assert.equal(rep2?.report?.verdict, "UNDERSTOOD");
});

test("Wave 125.2: Weitzenbock Triangle Inequality & Descartes Four-Circle Curvature Proofs + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();

  assert.equal(planner.proveMathGoal("prove Weitzenbock's inequality a^2 + b^2 + c^2 >= 4 * sqrt(3) * Area").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Weitzenbock's inequality holds with constant a^2 + b^2 + c^2 >= 6 * sqrt(3) * Area").verdict,
    "FALSIFIED",
  );

  assert.equal(planner.proveMathGoal("prove Descartes' four-circle kissing curvature theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Descartes' circle theorem holds with all positive curvatures for an enclosing surrounding circle").verdict,
    "FALSIFIED",
  );
});

test("Wave 125.3: Multi-Turn SpaceSavingSummary -> spacesaving_guaranteed_heavy_hitters & Beer-Lambert Solver", () => {
  const s1 = tryMultiTurnDiscourse({
    prompt: "implement Metwally's `SpaceSavingSummary` heavy-hitter stream counter in python with overestimation error tracking",
    history: [],
  });
  assert.equal(s1?.route, "discourse:code_metwally_spacesaving_heavy_hitters");
  execFileSync("python3", ["-I", "-c", s1.pythonCodeToVerify], { timeout: 3000 });

  const s2 = tryMultiTurnDiscourse({
    prompt: "now extend SpaceSavingSummary with `spacesaving_guaranteed_heavy_hitters(ss, min_true_count)`",
    history: [
      { role: "user", text: "implement SpaceSavingSummary in python" },
      { role: "assistant", text: s1.answer },
    ],
  });
  assert.equal(s2?.route, "discourse:code_multiturn_spacesaving_guaranteed_heavy_hitters");
  execFileSync("python3", ["-I", "-c", s2.pythonCodeToVerify], { timeout: 3000 });

  const bl = tryGeneralCognition(
    "Using Beer-Lambert law, calculate optical absorbance for path length 2 cm, concentration 0.05 mM, and molar absorptivity 15 mM^-1*cm^-1",
  );
  assert.equal(bl?.route, "general:beer_lambert_absorbance");
  assert.match(bl?.answer ?? "", /1\.5/);
});

test("Wave 125.4: Linux PR_SET_VMA_ANON_NAME, FalkorDB GraphBLAS Semiring Cypher & Evo 2 StripedHyena 2", () => {
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "how does Linux prctl PR_SET_VMA_ANON_NAME label anonymous allocator heaps in smaps without breaking VMA merging?",
      history: [],
    })?.route,
    "discourse:systems_linux_pr_set_vma_anon_name_heap_telemetry",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "how does FalkorDB execute Cypher queries via GraphBLAS sparse matrix SpGEMM semirings?",
      history: [],
    })?.route,
    "discourse:db_falkordb_graphblas_semiring_sparse_matrix_cypher",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "how does Evo 2's StripedHyena 2 scale single-nucleotide genomic modeling to 1M base pairs?",
      history: [],
    })?.route,
    "discourse:ml_evo2_stripedhyena2_multi_hybrid_genomic_architecture",
  );
});
