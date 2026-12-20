import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 134.1: Darcy Porous-Media Seepage Flow & Inverse-Chi-Squared Mean + Variance QA", async () => {
  // A = 4 m^2, L = 10 m, K = 2.5 mm/s, dh = 3 m -> Q = 2.5 * 4 * (3/10) = 3 L/s
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest(
    "A sand aquifer column of cross-section 4 m^2 and length 10 m with hydraulic conductivity 2.5 mm/s operates under head drop 3 m. Darcy seepage flow is 5.5 L/s.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /3 L\/s/);
  const rep1 = await eng.tryResolveClarificationAsync("Darcy seepage flow is 3 L/s");
  assert.equal(rep1?.report?.verdict, "UNDERSTOOD");

  // InvChiSq(nu=6): E[X] = 1/4 = 0.25, Var(X) = 2 / (16 * 2) = 0.0625
  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "An inverse-chi-squared distribution has 6 degrees of freedom. Inverse-chi-squared mean is 0.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  assert.match(r2.markdownSummary, /0\.25/);
  const rep2 = await eng2.tryResolveClarificationAsync("Inverse-chi-squared mean is 0.25");
  assert.equal(rep2?.report?.verdict, "UNDERSTOOD");
  const qa2 = eng2.tryAnswerFollowUp("What is the inverse-chi-squared variance?");
  assert.equal(qa2?.route, "comprehension:admitted_inv_chi_sq_variance_query");
  assert.match(qa2?.answer ?? "", /0\.0625/);
});

test("Wave 134.2: Gale-Shapley Stable Matching & Bolzano-Weierstrass Compactness Proofs + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove the Gale-Shapley deferred acceptance stable marriage theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Gale-Shapley guarantees a stable matching for every non-bipartite roommates instance").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove the Bolzano-Weierstrass theorem in R^d").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Bolzano-Weierstrass holds in infinite-dimensional Hilbert space l^2").verdict,
    "FALSIFIED",
  );
});

test("Wave 134.3: Multi-Turn LoudsTrie -> louds_prefix_keys & Darcy Seepage Direct Solver", () => {
  const l1 = tryMultiTurnDiscourse({
    prompt: "implement Jacobson's succinct `LoudsTrie` in python",
    history: [],
  });
  assert.equal(l1?.route, "discourse:code_jacobson_louds_succinct_trie");
  execFileSync("python3", ["-I", "-c", l1.pythonCodeToVerify], { timeout: 3000 });

  const l2 = tryMultiTurnDiscourse({
    prompt: "now extend LoudsTrie with `louds_prefix_keys(lt, prefix)`",
    history: [
      { role: "user", text: "implement LoudsTrie in python" },
      { role: "assistant", text: l1.answer },
    ],
  });
  assert.equal(l2?.route, "discourse:code_multiturn_louds_prefix_keys");
  execFileSync("python3", ["-I", "-c", l2.pythonCodeToVerify], { timeout: 3000 });

  const dr = tryGeneralCognition(
    "Using Darcy's law for cross-section 4 m^2, length 10 m, hydraulic conductivity 2.5 mm/s, and head drop 3 m, calculate seepage flow",
  );
  assert.equal(dr?.route, "general:darcy_seepage_flow");
  assert.match(dr?.answer ?? "", /3\\text\{ L\/s\}/);
});

test("Wave 134.4: Linux pidfd_getfd, Apache Doris Inverted Indexes & LongRoPE 2M Context", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does Linux `pidfd_getfd` duplicate file descriptors across processes?", history: [] })?.route,
    "discourse:systems_linux_pidfd_getfd_zero_socket_fd_duplication",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `Apache Doris` columnar inverted indexes and PipelineX MPP", history: [] })?.route,
    "discourse:db_apache_doris_inverted_index_and_pipeline_x_mpp",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `LongRoPE` scale LLM context windows to 2M tokens?", history: [] })?.route,
    "discourse:ml_longrope_evolutionary_nonuniform_rope_2m_context",
  );
});
