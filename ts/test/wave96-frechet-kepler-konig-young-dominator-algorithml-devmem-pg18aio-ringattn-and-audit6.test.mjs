import test from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";

test("Wave 96.1: Epistemic Fréchet Median + Mode QA & Kepler Third Law Orbital Period Conservation", async () => {
  const eng1 = new EpistemicComprehensionEngine();
  const r1 = await eng1.ingest(
    "A Frechet distribution has shape 2 and scale 10. Frechet median is 18.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  const fix1 = await eng1.tryResolveClarificationAsync("Frechet median is 12.0112");
  assert.equal(fix1?.report?.verdict, "UNDERSTOOD");
  const qa1 = eng1.tryAnswerFollowUp("Based on that Frechet distribution, what is the Frechet mode?");
  assert.equal(qa1?.route, "comprehension:admitted_frechet_mode_query");
  assert.match(qa1?.answer ?? "", /8\.165/);

  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "An exoplanet has semi-major axis 4 AU around a 1 solar-mass star. Orbital period is 12 years.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  const fix2 = await eng2.tryResolveClarificationAsync("Orbital period is 8 years");
  assert.equal(fix2?.report?.verdict, "UNDERSTOOD");
});

test("Wave 96.2: Tutte's 1-Factor Perfect Matching Theorem & Young's Convolution Inequality (+ Falsifiers)", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Tutte's 1-factor perfect matching theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Tutte's 1-factor theorem allows a perfect matching on the claw K_{1,3} where o(G - S) > |S|").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Young's convolution inequality for 1 + 1/r = 1/p + 1/q").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Young's convolution inequality when 1 + 1/r != 1/p + 1/q violating dilation scaling").verdict,
    "FALSIFIED",
  );
});

test("Wave 96.3: Multi-Turn DominatorTree -> dominance_frontier & Li's AlgorithmLReservoir in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "write Cooper, Harvey, and Kennedy's CFG immediate dominator solver `compute_idom(n, cfg, entry)` in python",
    history: [],
  });
  assert.equal(t1?.route, "discourse:code_cooper_harvey_kennedy_dominator_tree");
  execFileSync("python3", ["-I", "-c", t1.pythonCodeToVerify], { timeout: 4000 });

  const t2 = tryMultiTurnDiscourse({
    prompt: "now extend `compute_idom` with `dominance_frontier(n, cfg, idom)` for SSA phi-nodes",
    history: [
      { role: "user", text: "write compute_idom" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_dominance_frontier_ssa");
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { timeout: 4000 });

  const algL = tryMultiTurnDiscourse({
    prompt: "write Kim-Hung Li's geometric-jump reservoir sampling `AlgorithmLReservoir` class in python",
    history: [],
  });
  assert.equal(algL?.route, "discourse:code_li_algorithm_l_geometric_reservoir_sampling");
  execFileSync("python3", ["-I", "-c", algL.pythonCodeToVerify], { timeout: 4000 });
});

test("Wave 96.4: Linux devmem TCP, PostgreSQL 18 AIO, ZigZag Ring Attention, Cold LiFePO4 & Kepler Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does Linux devmem TCP (NETDEV_DMABUF) deliver zero-copy NIC-to-GPU TCP?", history: [] })?.route,
    "discourse:systems_linux_devmem_tcp_netdev_dmabuf_gpu_zerocopy",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL 18 native asynchronous I/O (PgAioHandle and io_uring) work?", history: [] })?.route,
    "discourse:db_postgresql_18_native_aio_io_uring_shared_buffers",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does ZigZag Ring Attention balance causal-mask FLOPs?", history: [] })?.route,
    "discourse:ml_ring_attention_and_zigzag_causal_load_balancing",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "what happens to LiFePO4 battery internal resistance at 2°C ocean water vs 25°C, and does heating the pack waste more energy than it saves?",
      history: [],
    })?.route,
    "discourse:electrochem_cold_lifepo4_arrhenius_resistance_and_heating_tradeoff",
  );
  const kep = tryGeneralCognition("Using Kepler's third law, calculate the orbital period of a planet with semi-major axis 4 AU around a 1 solar-mass star");
  assert.equal(kep?.route, "general:kepler_third_law_orbital_period");
  assert.match(kep?.answer ?? "", /8\.0000\\text\{ years\}/);
});
