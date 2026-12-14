import assert from "node:assert/strict";
import test from "node:test";
import { execFileSync } from "node:child_process";

import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { trySolveWordProblem } from "../dist/general-cognition.js";

const isKnown = () => true;

test("Wave 47.1: Law of Total Probability Audit + Two-Branch Bayes Posterior QA & Mechanical Work W=F*d Conservation", async () => {
  // 1a. Law of Total Probability Violation: P(fire)=10%, P(alarm|fire)=90%, P(alarm|no fire)=5% => P(alarm) = 13.5%, not 25%!
  const eng1 = new EpistemicComprehensionEngine();
  const r1 = await eng1.ingest(
    "The probability of fire is 10%. The probability of alarm given fire is 90%. The probability of alarm given no fire is 5%. The probability of alarm is 25%.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.ok(r1.gaps.some((g) => g.kind === "quantitative_inconsistency" && /13\.5%/i.test(g.detail)));
  assert.ok(r1.probes.some((p) => p.kind === "total_probability_partition_reconciliation" && p.passed === false));

  const fix1 = await eng1.tryResolveClarificationAsync("Probability of alarm is 13.5%");
  assert.equal(fix1?.handled, true);
  assert.equal(fix1?.report?.verdict, "UNDERSTOOD");
  assert.ok(fix1?.report?.probes.some((p) => p.kind === "total_probability_partition_reconciliation" && p.passed === true));

  // 1b. Two-Branch Bayes Posterior QA WITHOUT explicit marginal P(B) stated!
  // P(defect)=20%, P(positive scan | defect)=90%, P(positive scan | no defect)=15% => P(pos)=18%+12%=30% => P(defect|pos)=60%!
  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "The probability of wafer defect is 20%. The probability of positive scan given wafer defect is 90%. The probability of positive scan given no wafer defect is 15%.",
    { isKnownSymbol: isKnown },
  );
  assert.equal(r2.verdict, "UNDERSTOOD");
  const qa2 = eng2.tryAnswerFollowUp(
    "Based on that fab inspection model, what is the probability of wafer defect given positive scan?",
  );
  assert.equal(qa2?.route, "comprehension:admitted_bayes_total_prob_posterior_query");
  assert.match(qa2?.answer || "", /^\*\*60%\*\*/);

  // 1c. Mechanical Work Conservation: W = 250 N * 40 cm (0.4 m) = 100 J != 160 J!
  const engW = new EpistemicComprehensionEngine();
  const rW = await engW.ingest(
    "Applied actuator force is 250 N. Piston displacement is 40 cm. Mechanical work is 160 J.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(rW.verdict, "UNDERSTOOD");
  assert.ok(rW.gaps.some((g) => g.kind === "quantitative_inconsistency" && /100 J/i.test(g.detail)));

  const fixW = await engW.tryResolveClarificationAsync("Mechanical work is 100 J");
  assert.equal(fixW?.handled, true);
  assert.equal(fixW?.report?.verdict, "UNDERSTOOD");
});

test("Wave 47.2: Mantel's Triangle-Free Theorem (+ 7-edge falsifier) & Sperner's Antichain Theorem (+ LYM falsifier)", () => {
  const planner = new SoftHardProofPlanner();

  const mantelOk = planner.proveMathGoal(
    "Prove Mantel's theorem that every triangle-free simple graph on n vertices has at most floor(n^2 / 4) edges.",
  );
  assert.equal(mantelOk.verdict, "HARD_VERIFIED");
  assert.match(mantelOk.markdownSummary, /1,024 5-vertex graphs: max K_3-free edges = 6/);

  const mantelFalse = planner.proveMathGoal(
    "Prove Mantel's theorem variant that a triangle-free graph on 5 vertices can have 7 edges.",
  );
  assert.equal(mantelFalse.verdict, "FALSIFIED");
  assert.match(mantelFalse.markdownSummary, /EVERY graph with \|E\| ≥ 7 edges contains at least one triangle/);

  const spernerOk = planner.proveMathGoal(
    "Prove Sperner's theorem via the LYM inequality that any antichain in 2^[n] has size at most C(n, floor(n/2)).",
  );
  assert.equal(spernerOk.verdict, "HARD_VERIFIED");
  assert.match(spernerOk.markdownSummary, /C\(4, 2\) = 6 pairwise incomparable subsets/);

  const spernerFalse = planner.proveMathGoal(
    "Prove Sperner's theorem variant that 2^[n] for n = 4 admits an antichain of size 7.",
  );
  assert.equal(spernerFalse.verdict, "FALSIFIED");
  assert.match(spernerFalse.markdownSummary, /6 symmetric maximal chains/);
});

test("Wave 47.3: Multi-Turn Burrows-Wheeler Transform (bwt_encode -> bwt_decode) & Knuth Algorithm X Exact Cover executed in Python", () => {
  const b1 = tryMultiTurnDiscourse({
    prompt: "Implement the Burrows-Wheeler Transform `bwt_encode(text)` in Python.",
    history: [],
  });
  assert.equal(b1?.route, "discourse:code_bwt_encode");
  execFileSync("python3", ["-I", "-c", b1.pythonCodeToVerify], { timeout: 5000 });

  const b2 = tryMultiTurnDiscourse({
    prompt: "Now implement the inverse `bwt_decode(bwt)` using O(n) LF-mapping without reconstructing the rotation table.",
    history: [
      { role: "user", text: "Implement bwt_encode" },
      { role: "assistant", text: b1.answer },
    ],
  });
  assert.equal(b2?.route, "discourse:code_bwt_lf_mapping_decode");
  execFileSync("python3", ["-I", "-c", b2.pythonCodeToVerify], { timeout: 5000 });

  const ec = tryMultiTurnDiscourse({
    prompt: "Implement Knuth's Algorithm X `exact_cover(universe, subsets)` in Python with the minimum-remaining-values column heuristic.",
    history: [],
  });
  assert.equal(ec?.route, "discourse:code_knuth_algorithm_x_exact_cover");
  execFileSync("python3", ["-I", "-c", ec.pythonCodeToVerify], { timeout: 5000 });
});

test("Wave 47.4: jemalloc/tcmalloc vs ptmalloc2, Decoupled Micro-Partitions, DoRA/QLoRA NF4 & Tsiolkovsky Rocket Equation", () => {
  const jem = tryMultiTurnDiscourse({
    prompt: "Why do multi-threaded services suffer RSS memory bloat under glibc ptmalloc2, and how do jemalloc and tcmalloc fix fragmentation and lock contention?",
    history: [],
  });
  assert.equal(jem?.route, "discourse:sys_jemalloc_tcmalloc_vs_glibc_ptmalloc");
  assert.match(jem?.answer || "", /tcache[\s\S]*MADV_DONTNEED/i);

  const mp = tryMultiTurnDiscourse({
    prompt: "Compare Snowflake and BigQuery decoupled compute over immutable S3 micro-partitions against coupled shared-nothing MPP data warehouses.",
    history: [],
  });
  assert.equal(mp?.route, "discourse:db_decoupled_compute_storage_micropartitions");
  assert.match(mp?.answer || "", /FoundationDB[\s\S]*NVMe/i);

  const dora = tryMultiTurnDiscourse({
    prompt: "How do DoRA (Weight-Decomposed Low-Rank Adaptation) and QLoRA (4-bit NF4 + Double Quantization) improve upon standard LoRA?",
    history: [],
  });
  assert.equal(dora?.route, "discourse:ml_dora_and_qlora_nf4_vs_lora");
  assert.match(dora?.answer || "", /NF4[\s\S]*Double Quantization/i);

  const rk = trySolveWordProblem(
    "Using the Tsiolkovsky rocket equation, calculate delta-v for a stage with specific impulse 350 s, initial wet mass 100 tonnes, and final dry mass 20 tonnes.",
  );
  assert.equal(rk?.route, "general:tsiolkovsky_rocket_equation");
  assert.match(rk?.answer || "", /80\.00\\?%[\s\S]*5524\.12\\text\{ m\/s\}[\s\S]*5\.524\\text\{ km\/s\}/);
});
