import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { trySymbolicMathAndPuzzles } from "../dist/systems-and-life.js";

test("Wave 119.1: Janardan Mean + Variance QA, Nernst Membrane Potential & Audit #17 Causal Mediator-Blocking", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest("A Janardan distribution has rate 1 and scale 1. Janardan mean is 2.4.", {
    isKnownSymbol: () => true,
  });
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /1\.5/);
  const rep1 = await eng.tryResolveClarificationAsync("Janardan mean is 1.5");
  assert.equal(rep1?.report?.verdict, "UNDERSTOOD");

  const qa1 = eng.tryAnswerFollowUp("Based on that Janardan distribution, what is the Janardan variance?");
  assert.equal(qa1?.handled, true);
  assert.equal(qa1?.route, "comprehension:admitted_janardan_variance_query");
  assert.match(qa1?.answer ?? "", /1\.75/);

  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "A monovalent potassium ion has extracellular concentration 15 mM and intracellular concentration 150 mM at 37 C. Nernst equilibrium potential is -42 mV.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  assert.match(r2.markdownSummary, /-61\.54 mV/);
  const rep2 = await eng2.tryResolveClarificationAsync("Nernst equilibrium potential is -61.54 mV");
  assert.equal(rep2?.report?.verdict, "UNDERSTOOD");

  // Audit #17 regressions: Pearl mediator-blocking do(rain=1, wet_pavement=0) + combined modPow/gcd/lcm
  const engScm = new EpistemicComprehensionEngine();
  await engScm.ingest("Rain causes wet_pavement. Wet_pavement causes wheel_slip.", { isKnownSymbol: () => true });
  const cAns = engScm.tryAnswerFollowUp(
    "If rain happens but we intervene to keep wet_pavement false, what happens to wheel_slip?",
  );
  assert.equal(cAns?.route, "comprehension:admitted_causal_inference");
  assert.match(cAns?.answer ?? "", /do\(rain = 1\)[\s\S]*do\(wet_pavement = 0\)[\s\S]*3\.0%/);

  const nt = trySymbolicMathAndPuzzles("What is 7^250 mod 13, and what are gcd(252, 198) and lcm(252, 198)?");
  assert.match(nt?.answer ?? "", /\*\*4\*\*[\s\S]*\*\*18\*\*[\s\S]*\*\*2,772\*\*/);
});

test("Wave 119.2: Sylvester-Gallai (+ Hesse CP^2 Falsifier), Morley Miracle & Rolle Theorem (+ |x| Falsifier)", () => {
  const planner = new SoftHardProofPlanner();

  const sgOk = planner.proveMathGoal("prove the Sylvester-Gallai theorem on ordinary two-point lines in R^2");
  assert.equal(sgOk.verdict, "HARD_VERIFIED");

  const sgBad = planner.proveMathGoal("prove the Sylvester-Gallai theorem holds in the complex projective plane CP^2");
  assert.equal(sgBad.verdict, "FALSIFIED");
  assert.match(sgBad.markdownSummary, /Hesse/i);

  const mrOk = planner.proveMathGoal("prove Morley's miracle theorem on adjacent angle trisectors of a triangle");
  assert.equal(mrOk.verdict, "HARD_VERIFIED");

  const mrBad = planner.proveMathGoal("prove Morley's theorem produces an equilateral triangle for angle quadrisectors");
  assert.equal(mrBad.verdict, "FALSIFIED");

  const rlOk = planner.proveMathGoal(
    "prove Rolle's theorem for a function continuous on [a, b] and differentiable on (a, b)",
  );
  assert.equal(rlOk.verdict, "HARD_VERIFIED");

  const rlBad = planner.proveMathGoal(
    "Prove or disprove: every continuous function f: [-1, 1] -> R with f(-1) = f(1) has some c in (-1, 1) where f'(c) = 0.",
  );
  assert.equal(rlBad.verdict, "FALSIFIED");
});

test("Wave 119.3: Multi-Turn Okasaki BankersDeque -> deque_drain_alternating & Nernst Potential Solver", () => {
  const bd1 = tryMultiTurnDiscourse({
    prompt: "implement Okasaki's persistent `BankersDeque` in python with `push_front`, `push_back`, `pop_front`, and `pop_back`",
    history: [],
  });
  assert.equal(bd1?.handled, true);
  assert.equal(bd1?.route, "discourse:code_okasaki_bankers_deque");
  execFileSync("python3", ["-I", "-c", bd1.pythonCodeToVerify], { timeout: 3000 });

  const bd2 = tryMultiTurnDiscourse({
    prompt: "now extend BankersDeque with `deque_drain_alternating(dq)`",
    history: [
      { role: "user", text: "implement BankersDeque in python" },
      { role: "assistant", text: bd1.answer },
    ],
  });
  assert.equal(bd2?.handled, true);
  assert.equal(bd2?.route, "discourse:code_multiturn_deque_drain_alternating");
  execFileSync("python3", ["-I", "-c", bd2.pythonCodeToVerify], { timeout: 3000 });

  const nr = tryGeneralCognition(
    "Calculate the Nernst potential at 37 C for extracellular concentration 15 mM and intracellular concentration 150 mM",
  );
  assert.equal(nr?.route, "general:nernst_membrane_potential");
  assert.match(nr?.answer ?? "", /-61\.54\\text\{ mV\}/);
});

test("Wave 119.4: Linux BPF tcp_congestion_ops, ParadeDB pg_search Tantivy MVCC & APOLLO Optimizer", () => {
  const tc = tryMultiTurnDiscourse({
    prompt: "how does Linux BPF struct_ops tcp_congestion_ops allow hot-swapping kernel TCP congestion control safely?",
    history: [],
  });
  assert.equal(tc?.route, "discourse:systems_linux_bpf_struct_ops_tcp_congestion");

  const pd = tryMultiTurnDiscourse({
    prompt: "how does ParadeDB pg_search enforce PostgreSQL MVCC visibility over embedded Tantivy BM25 segments?",
    history: [],
  });
  assert.equal(pd?.route, "discourse:db_paradedb_pg_search_tantivy_mvcc_bm25");

  const ap = tryMultiTurnDiscourse({
    prompt: "how does the APOLLO optimizer achieve AdamW pretraining quality in SGD-like memory via channel-wise scaling?",
    history: [],
  });
  assert.equal(ap?.route, "discourse:ml_apollo_channel_wise_low_rank_gradient_scaling_optimizer");
});
