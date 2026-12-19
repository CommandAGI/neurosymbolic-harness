import test from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { analyzeWorkspaceOrUploadedFiles } from "../dist/uploaded-file-intelligence.js";
import { StructuralCausalModel } from "../dist/causal.js";
import { parsePolarOrRelationalQuery } from "../dist/logic-tms.js";

test("Wave 100.1: Epistemic Benini Median + e-Fold Survival QA, Fabry-Perot Finesse & Audit 8 Regressions", async () => {
  const eng1 = new EpistemicComprehensionEngine();
  const r1 = await eng1.ingest(
    "A Benini distribution has scale 10 and quadratic shape 1. Benini median is 35.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  const fix1 = await eng1.tryResolveClarificationAsync("Benini median is 22.9919");
  assert.equal(fix1?.report?.verdict, "UNDERSTOOD");
  const qa1 = eng1.tryAnswerFollowUp("Based on that Benini distribution, what is the Benini survival?");
  assert.equal(qa1?.route, "comprehension:admitted_benini_efold_survival_query");
  assert.match(qa1?.answer ?? "", /0\.3679/);

  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "A Fabry-Perot cavity has mirror reflectivity 90%. Cavity finesse is 45.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  const fix2 = await eng2.tryResolveClarificationAsync("Cavity finesse is 29.8038");
  assert.equal(fix2?.report?.verdict, "UNDERSTOOD");

  // Audit #8 regressions: Scoped operational regime QA, plural CSV anomalies, TMS given-clause, inline Pearl do(X=0)
  const engScoped = new EpistemicComprehensionEngine();
  await engScoped.ingest("Below 50 bar, relief valve stays closed. Above 80 bar, relief valve opens.", {
    isKnownSymbol: () => true,
  });
  const scopedQa = engScoped.tryAnswerFollowUp("Above 80 bar, what happens to relief valve?");
  assert.equal(scopedQa?.route, "comprehension:admitted_scoped_regime_query");
  assert.match(scopedQa?.answer ?? "", /opens/i);

  const csvAnom = analyzeWorkspaceOrUploadedFiles({
    prompt: "which node has the highest latency_ms and are there any anomalies or errors in cluster_metrics.csv?",
    newlyUploadedFiles: [
      {
        path: "cluster_metrics.csv",
        content: "node,latency_ms,rps,status\ngpu-01,18.2,1420,ok\ngpu-02,19.5,1390,ok\ngpu-03,142.8,310,error\ngpu-04,17.9,1450,ok\n",
      },
    ],
    workspaceTextFiles: [],
  });
  assert.match(csvAnom?.answer ?? "", /Anomalies \/ Error Spikes/);

  const pq = parsePolarOrRelationalQuery("do penguins fly, given birds normally fly but penguins are flightless birds?");
  assert.equal(pq?.subj, "penguin");
  assert.equal(pq?.obj, "fly");

  const scm = new StructuralCausalModel();
  const scmAns = scm.tryAnswerCausalQuery(
    "in a causal model where rain and sprinkler cause slippery road and slippery road causes accident, what happens if we intervene do(sprinkler = 0) after observing a slippery road?",
  );
  assert.ok(scmAns?.handled);
  assert.doesNotMatch(scmAns.answer, /Observed `and /);
  assert.match(scmAns.answer, /Observed `slippery road=1`/);
});

test("Wave 100.2: Krasnoselskii's Star-Shaped Visibility Theorem & Steinitz's Vector Sum Lemma (+ Falsifiers)", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(
    planner.proveMathGoal("prove Krasnoselskii's star-shaped visibility theorem in R^d").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Krasnoselskii's theorem holds when every 2 points in R^2 are pairwise visible in R^2").verdict,
    "FALSIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Steinitz's vector rearrangement lemma for zero-sum unit vectors in R^d").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Steinitz's vector rearrangement lemma for arbitrary unit vectors without zero-sum").verdict,
    "FALSIFIED",
  );
});

test("Wave 100.3: Multi-Turn Yen k-Shortest Loopless Paths -> yen_max_edge_overlap_jaccard & SieveCache in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "write Yen's k-shortest loopless paths `yen_k_shortest_paths(n, edges, s, t, k)` algorithm in python",
    history: [],
  });
  assert.equal(t1?.route, "discourse:code_yen_k_shortest_loopless_paths");
  execFileSync("python3", ["-I", "-c", t1.pythonCodeToVerify], { timeout: 4000 });

  const t2 = tryMultiTurnDiscourse({
    prompt: "now extend Yen with `yen_max_edge_overlap_jaccard(paths)` to compute max pairwise edge Jaccard overlap",
    history: [
      { role: "user", text: "write yen_k_shortest_paths" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_yen_edge_overlap_jaccard");
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { timeout: 4000 });

  const sv = tryMultiTurnDiscourse({
    prompt: "write the NSDI 2024 SIEVE cache eviction `SieveCache` class in python with a moving eviction hand",
    history: [],
  });
  assert.equal(sv?.route, "discourse:code_nsdi24_sieve_cache_eviction");
  execFileSync("python3", ["-I", "-c", sv.pythonCodeToVerify], { timeout: 4000 });
});

test("Wave 100.4: CXL.mem Type-3 Tiering, Meta CacheLib Hybrid Flash, Zero-Bubble Pipeline Parallelism & Fabry-Perot Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does CXL.mem Type-3 memory expansion expose CPU-less NUMA memory compared to PCIe DMA?", history: [] })?.route,
    "discourse:systems_cxl_mem_type3_coherent_memory_tiering",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does Meta CacheLib combine DRAM with Navy BigHash small-object and BlockCache large-object flash engines?", history: [] })?.route,
    "discourse:db_meta_cachelib_hybrid_dram_flash_navy",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does Zero-Bubble Pipeline Parallelism (ZB-H1 / ZB-H2) split backward B and W gradients to fill 1F1B bubbles?", history: [] })?.route,
    "discourse:ml_zero_bubble_pipeline_parallelism_b_w_split",
  );
  const fp = tryGeneralCognition("Calculate the finesse and free spectral range of a Fabry-Perot cavity with reflectivity 90% and length 5 cm");
  assert.equal(fp?.route, "general:fabry_perot_cavity_finesse_and_fsr");
  assert.match(fp?.answer ?? "", /29\.8038/);
});
