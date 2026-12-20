import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 116.1: Milestone 180th Epistemic Family — Shambhu Mean + Variance QA & de Broglie Wavelength Conservation", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest("A Shambhu distribution has rate 1. Shambhu mean is 7.1.", {
    isKnownSymbol: () => true,
  });
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /5\.6688/);
  const rep1 = await eng.tryResolveClarificationAsync("Shambhu mean is 5.6688");
  assert.equal(rep1?.report?.verdict, "UNDERSTOOD");

  const qa1 = eng.tryAnswerFollowUp("Based on that Shambhu distribution, what is the Shambhu variance?");
  assert.equal(qa1?.handled, true);
  assert.equal(qa1?.route, "comprehension:admitted_shambhu_variance_query");
  assert.match(qa1?.answer ?? "", /6\.254/);

  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "A free electron travels at speed 1000 km/s. Electron de Broglie wavelength is 1.25 nm.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  assert.match(r2.markdownSummary, /0\.7274 nm/);
  const rep2 = await eng2.tryResolveClarificationAsync("Electron de Broglie wavelength is 0.7274 nm");
  assert.equal(rep2?.report?.verdict, "UNDERSTOOD");
});

test("Wave 116.2: Monge Three-Circle Similitude Axis & Brianchon Circumscribed Hexagon Proofs + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();

  const mgOk = planner.proveMathGoal("prove Monge's theorem on collinearity of external centers of similitude of three circles");
  assert.equal(mgOk.verdict, "HARD_VERIFIED");

  const mgBad = planner.proveMathGoal("prove Monge's similitude theorem holds in the affine Euclidean plane for equal radii r1 = r2");
  assert.equal(mgBad.verdict, "FALSIFIED");

  const brOk = planner.proveMathGoal("prove Brianchon's theorem for a hexagon circumscribed about a conic");
  assert.equal(brOk.verdict, "HARD_VERIFIED");

  const brBad = planner.proveMathGoal("prove Brianchon's theorem makes main diagonals concurrent for every convex hexagon");
  assert.equal(brBad.verdict, "FALSIFIED");
});

test("Wave 116.3: Multi-Turn RankPairingHeap -> rp_drain_sorted & de Broglie Electron Wavelength Solver", () => {
  const rp1 = tryMultiTurnDiscourse({
    prompt: "implement Haeupler, Sen and Tarjan's `RankPairingHeap` in python with insert, decrease_key, and pop_min",
    history: [],
  });
  assert.equal(rp1?.handled, true);
  assert.equal(rp1?.route, "discourse:code_haeupler_sen_tarjan_rank_pairing_heap");
  execFileSync("python3", ["-I", "-c", rp1.pythonCodeToVerify], { timeout: 3000 });

  const rp2 = tryMultiTurnDiscourse({
    prompt: "now extend RankPairingHeap with `rp_drain_sorted(h)`",
    history: [
      { role: "user", text: "implement RankPairingHeap in python" },
      { role: "assistant", text: rp1.answer },
    ],
  });
  assert.equal(rp2?.handled, true);
  assert.equal(rp2?.route, "discourse:code_multiturn_rp_drain_sorted");
  execFileSync("python3", ["-I", "-c", rp2.pythonCodeToVerify], { timeout: 3000 });

  const db = tryGeneralCognition(
    "Calculate the de Broglie wavelength of an electron moving at 1000 km/s",
  );
  assert.equal(db?.route, "general:de_broglie_matter_wavelength");
  assert.match(db?.answer ?? "", /0\.7274\\text\{ nm\}/);
});

test("Wave 116.4: Linux HugeTLB Vmemmap Optimization (HVO), Milvus Growing vs Sealed Segments & PRIME Implicit PRM", () => {
  const hv = tryMultiTurnDiscourse({
    prompt: "how does Linux HugeTLB Vmemmap Optimization (HVO / hugetlb_free_vmemmap) reclaim struct page metadata RAM?",
    history: [],
  });
  assert.equal(hv?.route, "discourse:systems_linux_hugetlb_vmemmap_optimization_hvo");

  const mv = tryMultiTurnDiscourse({
    prompt: "how does Milvus separate real-time Growing Segments from immutable Sealed Segments over a log broker?",
    history: [],
  });
  assert.equal(mv?.route, "discourse:db_milvus_disaggregated_growing_vs_sealed_segments");

  const pr = tryMultiTurnDiscourse({
    prompt: "how does PRIME compute token-level implicit process rewards from binary outcome verifiers without step labels?",
    history: [],
  });
  assert.equal(pr?.route, "discourse:ml_prime_implicit_process_reward_reinforcement");
});
