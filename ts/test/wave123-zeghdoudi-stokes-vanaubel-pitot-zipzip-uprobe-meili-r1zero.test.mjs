import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 123.1: Zeghdoudi Mean + Variance QA & Stokes Terminal Settling Velocity Conservation", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest("A Zeghdoudi distribution has rate 2. Zeghdoudi mean is 1.9.", {
    isKnownSymbol: () => true,
  });
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /1\.25/);
  const rep1 = await eng.tryResolveClarificationAsync("Zeghdoudi mean is 1.25");
  assert.equal(rep1?.report?.verdict, "UNDERSTOOD");

  const qa1 = eng.tryAnswerFollowUp("Based on that Zeghdoudi distribution, what is the Zeghdoudi variance?");
  assert.equal(qa1?.handled, true);
  assert.equal(qa1?.route, "comprehension:admitted_zeghdoudi_variance_query");
  assert.match(qa1?.answer ?? "", /0\.6875/);

  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "A spherical particle of radius 1 mm and density 2500 kg/m3 settles in fluid of density 1000 kg/m3 and viscosity 0.327 Pa*s. Stokes settling velocity is 18 mm/s.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  assert.match(r2.markdownSummary, /10 mm\/s/);
  const rep2 = await eng2.tryResolveClarificationAsync("Stokes settling velocity is 10 mm/s");
  assert.equal(rep2?.report?.verdict, "UNDERSTOOD");
});

test("Wave 123.2: Van Aubel Outer-Squares & Pitot Tangential Quadrilateral Proofs + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();

  assert.equal(planner.proveMathGoal("prove Van Aubel's quadrilateral theorem for outward squares").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Van Aubel's quadrilateral theorem holds for three outward and one inward square").verdict,
    "FALSIFIED",
  );

  assert.equal(
    planner.proveMathGoal("prove Pitot's theorem AB + CD = BC + DA for a tangential quadrilateral").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Pitot's theorem AB + CD = BC + DA holds for every convex rectangle").verdict,
    "FALSIFIED",
  );
});

test("Wave 123.3: Multi-Turn ZipZipTree -> zipzip_kth_smallest & Stokes Settling Velocity Solver", () => {
  const z1 = tryMultiTurnDiscourse({
    prompt: "implement Gila, Goodrich and Tarjan's `ZipZipTree` in python with `unzip` and double-rank pairs",
    history: [],
  });
  assert.equal(z1?.route, "discourse:code_gila_goodrich_tarjan_zip_zip_tree");
  execFileSync("python3", ["-I", "-c", z1.pythonCodeToVerify], { timeout: 3000 });

  const z2 = tryMultiTurnDiscourse({
    prompt: "now extend ZipZipTree with `zipzip_kth_smallest(tree, k)`",
    history: [
      { role: "user", text: "implement ZipZipTree in python" },
      { role: "assistant", text: z1.answer },
    ],
  });
  assert.equal(z2?.route, "discourse:code_multiturn_zipzip_kth_smallest");
  execFileSync("python3", ["-I", "-c", z2.pythonCodeToVerify], { timeout: 3000 });

  const st = tryGeneralCognition(
    "Calculate Stokes terminal settling velocity for radius 1 mm, particle density 2500 kg/m3, fluid density 1000 kg/m3, and viscosity 0.327 Pa*s",
  );
  assert.equal(st?.route, "general:stokes_particle_settling_velocity");
  assert.match(st?.answer ?? "", /(?:9\.9966|10(?:\.0+)?)\\text\{ mm\/s\}/);
});

test("Wave 123.4: Linux uprobe_multi Batch Attachment, Meilisearch LMDB/FST/Roaring & DeepSeek-R1-Zero Pure RLVR", () => {
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "how does Linux BPF_LINK_TYPE_UPROBE_MULTI eliminate per-symbol perf_event_open overhead?",
      history: [],
    })?.route,
    "discourse:systems_linux_uprobe_multi_batch_usdt_attachment",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "how does Meilisearch combine LMDB, FST prefix transducers, and RoaringBitmap bucket sort for typo search?",
      history: [],
    })?.route,
    "discourse:db_meilisearch_lmdb_fst_and_roaring_bucket_ranking",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "how did DeepSeek-R1-Zero develop emergent self-verification and aha-moment reflection from pure GRPO RL?",
      history: [],
    })?.route,
    "discourse:ml_deepseek_r1_zero_emergent_reflection_from_pure_rlvr",
  );
});
