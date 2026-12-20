import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 249.1: Winkler Beam Deflection (#445) & Pasternak Shear-Layer Subgrade (#446) Epistemic Audit, Socratic Repair & Follow-Ups", async () => {
  const engWi = new EpistemicComprehensionEngine();
  const rWi = await engWi.ingest(
    "An infinite Winkler foundation beam has concentrated load 240 kN, characteristic wavenumber 0.5 1/m, subgrade modulus 3000 kN/m3, and beam width 1 m. Winkler peak deflection is 0.085.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rWi.verdict, "UNDERSTOOD");
  assert.match(rWi.markdownSummary, /0\.02/);
  assert.equal((await engWi.tryResolveClarificationAsync("Winkler peak deflection is 0.02"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engWi.tryAnswerFollowUp("What is the Winkler peak subgrade pressure?")?.answer ?? "", /\*\*60 kPa\*\*/);

  const engPa = new EpistemicComprehensionEngine();
  const rPa = await engPa.ingest(
    "A two-parameter Pasternak foundation slab has spring modulus 25000 kN/m3, vertical settlement 0.012 m, shear layer modulus 400 kN/m, and bending curvature 0.15 1/m2. Pasternak net subgrade reaction is 355.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rPa.verdict, "UNDERSTOOD");
  assert.match(rPa.markdownSummary, /\b240\b/);
  assert.equal((await engPa.tryResolveClarificationAsync("Pasternak net subgrade reaction is 240"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engPa.tryAnswerFollowUp("What is the Pasternak shear relief stress?")?.answer ?? "", /\*\*60 kPa\*\*/);
});

test("Wave 249.2: Ohsawa-Takegoshi L2 Extension Theorem & Skoda's L2 Division Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(
    planner.proveMathGoal("prove the Ohsawa-Takegoshi L2 extension theorem on pseudoconvex domains").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Ohsawa-Takegoshi L2 extension holds for strictly superharmonic concave weight -K |z|^2").verdict,
    "FALSIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Skoda's L2 division theorem for holomorphic tuples").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Skoda's L2 division theorem with exponent alpha = 1 with power |g|^2 always suffices for p >= 2").verdict,
    "FALSIFIED",
  );
});

test("Wave 249.3: Multi-Turn DanilevskyFrobeniusCharPoly -> verify_danilevsky_similarity_invariance in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `DanilevskyFrobeniusCharPoly` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_danilevsky_1937_cubic_time_frobenius_companion_charpoly");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_danilevsky_similarity_invariance()` to DanilevskyFrobeniusCharPoly",
    history: [
      { role: "user", text: "implement DanilevskyFrobeniusCharPoly" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_danilevsky_frobenius_companion_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_danilevsky_similarity_invariance() is True`], { timeout: 4000 });
});

test("Wave 249.4: Linux tcp_plb_enabled, PostgreSQL enable_incremental_sort, PyTorch CUDAGraph Trees & Direct Solvers", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does Linux `tcp_plb_enabled` Protective Load Balancing reroute congested IPv6 flows?", history: [] })?.route,
    "discourse:systems_linux_tcp_plb_enabled_ipv6_flowlabel_ecmp_congestion_reroute",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `enable_incremental_sort` exploit presorted index prefixes?", history: [] })?.route,
    "discourse:db_postgres_enable_incremental_sort_presorted_prefix_batches",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how do PyTorch `CUDAGraph Trees` share a single CUDA memory pool across branches?", history: [] })?.route,
    "discourse:ml_pytorch_cudagraph_trees_branching_shared_allocator_pool",
  );
  const wi = tryGeneralCognition(
    "Compute Winkler peak deflection for load 240 kN, wavenumber 0.5 1/m, modulus 3000 kN/m3, and width 1 m",
  );
  assert.equal(wi?.route, "general:winkler_beam_deflection");
  assert.match(wi?.answer ?? "", /\*\*0\.02 m\*\*/);
  const pa = tryGeneralCognition(
    "Compute Pasternak net subgrade reaction for spring modulus 25000 kN/m3, settlement 0.012 m, shear layer modulus 400 kN/m, and curvature 0.15 1/m2",
  );
  assert.equal(pa?.route, "general:pasternak_subgrade_reaction");
  assert.match(pa?.answer ?? "", /\*\*240 kPa\*\*/);
});
