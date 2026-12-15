import test from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";

test("Wave 87.1: Epistemic Bates Uniform-Mean Variance + Mean QA & Compton X-Ray Scattering Shift Conservation (122 Families!)", async () => {
  const eng1 = new EpistemicComprehensionEngine();
  const r1 = await eng1.ingest(
    "A Bates distribution averages 3 draws on 0 to 12. Bates variance is 12.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.equal(r1.quarantinedClaims.length, 1);
  assert.match(r1.gaps[0].detail, /\b4\b/);

  const fix1 = await eng1.tryResolveClarificationAsync("Bates variance is 4");
  assert.ok(fix1 && fix1.handled);
  assert.equal(fix1.report.verdict, "UNDERSTOOD");

  const qa1 = eng1.tryAnswerFollowUp("Based on that Bates distribution, what is the Bates mean?");
  assert.ok(qa1 && qa1.handled);
  assert.equal(qa1.route, "comprehension:admitted_bates_mean_query");
  assert.match(qa1.answer, /\b6\b/);

  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "Compton scattering angle is 90 deg. Compton wavelength shift is 4.8 pm.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  assert.equal(r2.quarantinedClaims.length, 1);
  assert.match(r2.gaps[0].detail, /2\.4263 pm/);

  const fix2 = await eng2.tryResolveClarificationAsync("Compton wavelength shift is 2.4263 pm");
  assert.ok(fix2 && fix2.handled);
  assert.equal(fix2.report.verdict, "UNDERSTOOD");
});

test("Wave 87.2: ProofPlanner — Vitali 5r-Covering Lemma & Eberlein-Smulian Weak Sequential Compactness (+ Falsifiers)", () => {
  const planner = new SoftHardProofPlanner();
  const p1 = planner.proveMathGoal(
    "prove the Vitali covering lemma for families of balls with uniformly bounded radii",
  );
  assert.equal(p1.verdict, "HARD_VERIFIED");
  assert.match(p1.markdownSummary, /Zorn/);

  const f1 = planner.proveMathGoal(
    "prove the Vitali covering lemma holds with unbounded radii for concentric balls",
  );
  assert.equal(f1.verdict, "FALSIFIED");

  const p2 = planner.proveMathGoal(
    "prove the Eberlein-Smulian theorem equating weak compactness and weak sequential compactness in Banach spaces",
  );
  assert.equal(p2.verdict, "HARD_VERIFIED");
  assert.match(p2.markdownSummary, /Šmulian/);

  const f2 = planner.proveMathGoal(
    "prove the Eberlein-Smulian theorem holds on the closed unit ball of l^1 so every bounded sequence in l^1 has a weakly convergent subsequence",
  );
  assert.equal(f2.verdict, "FALSIFIED");
});

test("Wave 87.3: Multi-Turn Burkhard-Keller BKTree -> bktree_nearest_k & KLLSketch Quantile Compactor in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "write Burkhard-Keller's `BKTree` class in python with `insert(word)` and `search_within(query, max_dist)` using triangle-inequality pruning",
    history: [],
  });
  assert.ok(t1 && t1.handled && t1.pythonCodeToVerify);
  assert.equal(t1.route, "discourse:code_burkhard_keller_bktree");
  execFileSync("python3", ["-I", "-c", t1.pythonCodeToVerify], { timeout: 4000 });

  const t2 = tryMultiTurnDiscourse({
    prompt: "now extend the BKTree with `bktree_nearest_k(tree, query, k)` returning the k closest words",
    history: [
      { role: "user", text: "write BKTree" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2 && t2.handled && t2.pythonCodeToVerify);
  assert.equal(t2.route, "discourse:code_multiturn_bktree_nearest_k");
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { timeout: 4000 });

  const t3 = tryMultiTurnDiscourse({
    prompt: "write a `KLLSketch` streaming quantile compactor sketch class in python with `add(x)` and `quantile(q)`",
    history: [],
  });
  assert.ok(t3 && t3.handled && t3.pythonCodeToVerify);
  assert.equal(t3.route, "discourse:code_kll_quantile_compactor_sketch");
  execFileSync("python3", ["-I", "-c", t3.pythonCodeToVerify], { timeout: 4000 });
});

test("Wave 87.4: Linux memfd_secret Direct-Map Isolation, Cicada In-Memory MVCC OLTP, Lightning Attention & Fresnel Reflectance", () => {
  const sys = tryMultiTurnDiscourse({
    prompt: "how does Linux memfd_secret protect cryptographic keys stronger than mlock by unmapping pages from the kernel direct map?",
    history: [],
  });
  assert.ok(sys && sys.handled);
  assert.equal(sys.route, "discourse:systems_linux_memfd_secret_direct_map_isolation");

  const db = tryMultiTurnDiscourse({
    prompt: "how does Cicada sustain high-contention in-memory MVCC OLTP throughput using loosely synchronized clocks and contention-ordered optimistic validation?",
    history: [],
  });
  assert.ok(db && db.handled);
  assert.equal(db.route, "discourse:db_cicada_multiversion_optimistic_inmemory_oltp");

  const ml = tryMultiTurnDiscourse({
    prompt: "how does Lightning Attention in MiniMax-01 split intra-block left-product GEMMs from inter-block right-product state updates to eliminate causal cumsum bottlenecks?",
    history: [],
  });
  assert.ok(ml && ml.handled);
  assert.equal(ml.route, "discourse:ml_lightning_attention_intra_inter_block_tiling");

  const fr = tryGeneralCognition(
    "Using Fresnel's normal-incidence reflectance equation from incident index 1.0 into glass index 1.5, calculate reflectance and transmittance",
  );
  assert.ok(fr && fr.handled);
  assert.equal(fr.route, "general:fresnel_normal_incidence_reflectance");
  assert.match(fr.answer, /0\.0400/);
  assert.match(fr.answer, /0\.9600/);
});
