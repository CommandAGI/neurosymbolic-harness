import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { trySymbolicMathAndPuzzles } from "../dist/systems-and-life.js";

test("Wave 274.1 (496 UNIQUE EPISTEMIC FAMILIES & 1,060 TS TESTS!!): Pilling-Bedworth Ratio (#495) & Wagner Oxidation (#496)", async () => {
  const engPb = new EpistemicComprehensionEngine();
  const rPb = await engPb.ingest(
    "An oxidized Pilling-Bedworth chromium alloy surface has molar oxide volume 30 cm3/mol, metal stoichiometry count 2, and molar metal volume 10 cm3/mol. Pilling-Bedworth volume ratio is 2.4.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rPb.verdict, "UNDERSTOOD");
  assert.match(rPb.markdownSummary, /1\.5/);
  assert.equal((await engPb.tryResolveClarificationAsync("Pilling-Bedworth volume ratio is 1.5"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engPb.tryAnswerFollowUp("What is the Pilling-Bedworth volumetric expansion fraction?")?.answer ?? "", /\*\*0\.5\*\*/);

  const engWg = new EpistemicComprehensionEngine();
  const rWg = await engWg.ingest(
    "A thermally-grown Wagner silicon-dioxide film has initial oxide thickness 6 um, parabolic rate constant 4 um2/h, and oxidation duration 8 h. Wagner final oxide thickness is 14.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rWg.verdict, "UNDERSTOOD");
  assert.match(rWg.markdownSummary, /10/);
  assert.equal((await engWg.tryResolveClarificationAsync("Wagner final oxide thickness is 10"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engWg.tryAnswerFollowUp("What is the Wagner oxide thickness growth increment?")?.answer ?? "", /\*\*4 um\*\*/);
});

test("Wave 274.2: Guth-Katz Distinct Distances & Bourgain-Demeter-Guth Decoupling + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(
    planner.proveMathGoal("prove the Guth-Katz distinct distances theorem in the Euclidean plane").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Guth-Katz distinct distances theorem proves strict Omega(N) distinct distances without logarithmic loss").verdict,
    "FALSIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Bourgain-Demeter-Guth decoupling theorem on the moment curve").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Bourgain-Demeter-Guth decoupling theorem holds for flat degenerate hyperplanes without curvature").verdict,
    "FALSIFIED",
  );
});

test("Wave 274.3: Multi-Turn FastWalshHadamardTransform -> verify_fwht_parseval_involution in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `FastWalshHadamardTransform` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_fast_walsh_hadamard_transform_o_n_log_n_butterfly");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_fwht_parseval_involution()` to FastWalshHadamardTransform",
    history: [
      { role: "user", text: "implement FastWalshHadamardTransform" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_fwht_parseval_xor_convolution_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_fwht_parseval_involution() is True`], { timeout: 4000 });
});

test("Wave 274.4: optmem_max, PostgreSQL idle_session_timeout, SWAN, Pilling-Bedworth/Wagner & Audit #44 DARE + Max-Flow + Shortest-Path", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does Linux `optmem_max` cap ancillary socket control message buffers?", history: [] })?.route,
    "discourse:systems_linux_net_core_optmem_max_cmsg_ancillary_buffer_cap",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `idle_session_timeout` reclaim inactive client backend slots?", history: [] })?.route,
    "discourse:db_postgres_idle_session_timeout_pgbouncer_backend_slot_reclamation",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `SWAN optimizer` pretrain LLMs with zero persistent optimizer state?", history: [] })?.route,
    "discourse:ml_swan_stateless_whitening_and_normalization_zero_state_llm",
  );
  const pb = tryGeneralCognition(
    "Compute Pilling-Bedworth volume ratio for molar oxide volume 30 cm3/mol, stoichiometry count 2, and molar metal volume 10 cm3/mol",
  );
  assert.equal(pb?.route, "general:pilling_bedworth_ratio");
  assert.match(pb?.answer ?? "", /\*\*1\.5\*\*/);
  const wg = tryGeneralCognition(
    "Compute Wagner final oxide thickness for initial oxide thickness 6 um, parabolic rate constant 4 um2/h, and oxidation duration 8 h",
  );
  assert.equal(wg?.route, "general:wagner_oxide_thickness");
  assert.match(wg?.answer ?? "", /\*\*10 um\*\*/);

  // Live Audit #44: Discrete Algebraic Riccati (DARE), Edmonds-Karp Max-Flow Min-Cut, & Dijkstra / Bellman-Ford Shortest Path
  const dare = trySymbolicMathAndPuzzles(
    "solve the discrete-time algebraic Riccati equation P = A^T P A - A^T P B (R + B^T P B)^-1 B^T P A + Q for A = [[0, 1], [0, 1]], B = [[0], [1]], Q = [[2, 0], [0, 2]], R = [[3]]",
  );
  assert.equal(dare?.route, "math:discrete_algebraic_riccati");
  assert.match(dare?.answer ?? "", /\[\[2, 0\], \[0, 6\]\]/);
  assert.match(dare?.answer ?? "", /\[\[0, 2\/3\]\]/);

  const mf = trySymbolicMathAndPuzzles(
    "find the maximum s-t flow and minimum cut capacity from source 0 to sink 3 for capacity matrix [[0, 16, 13, 0], [0, 0, 10, 12], [0, 4, 0, 14], [0, 0, 0, 0]]",
  );
  assert.equal(mf?.route, "math:max_flow_min_cut");
  assert.match(mf?.answer ?? "", /\*\*26\*\*/);

  const sp = trySymbolicMathAndPuzzles(
    "find the shortest path and distance from node 0 to node 4 for adjacency weight matrix [[0, 4, 2, 0, 0], [0, 0, 5, 10, 0], [0, 0, 0, 3, 0], [0, 0, 0, 0, 11], [0, 0, 0, 0, 0]]",
  );
  assert.equal(sp?.route, "math:shortest_path_graph");
  assert.match(sp?.answer ?? "", /\*\*16\*\*/);
  assert.match(sp?.answer ?? "", /0 -> 2 -> 3 -> 4/);
});
