import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 289.1: Optical Fiber V-Number (#525) & Gaussian Beam Rayleigh Range (#526)", async () => {
  const engVn = new EpistemicComprehensionEngine();
  const rVn = await engVn.ingest(
    "A single-mode V-number step-index waveguide has two-pi factor 6.28, core radius 4 um, numerical aperture 0.12, and operating wavelength 1.57 um. Fiber normalized V-number is 2.85.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rVn.verdict, "UNDERSTOOD");
  assert.match(rVn.markdownSummary, /1\.92/);
  assert.equal((await engVn.tryResolveClarificationAsync("Fiber normalized V-number is 1.92"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engVn.tryAnswerFollowUp("What is the V-number margin below LP11 single-mode cutoff?")?.answer ?? "", /\*\*0\.485\*\*/);

  const engRr = new EpistemicComprehensionEngine();
  const rRr = await engRr.ingest(
    "A focused Rayleigh Gaussian laser waist has pi factor 3.14, beam waist radius 10 um, and wavelength 1.57 um. Rayleigh beam range is 310.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rRr.verdict, "UNDERSTOOD");
  assert.match(rRr.markdownSummary, /200/);
  assert.equal((await engRr.tryResolveClarificationAsync("Rayleigh beam range is 200"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engRr.tryAnswerFollowUp("What is the Rayleigh confocal parameter?")?.answer ?? "", /\*\*400 um\*\*/);
});

test("Wave 289.2: Aumann's Correlated Equilibrium Polytope & Roughgarden-Tardos 4/3 Selfish-Routing PoA + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(
    planner.proveMathGoal("prove Aumann's correlated equilibrium theorem").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove correlated equilibrium payoffs always lie inside the convex hull of Nash equilibrium payoffs").verdict,
    "FALSIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Roughgarden-Tardos 4/3 affine selfish-routing price of anarchy theorem").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Roughgarden-Tardos 4/3 bound holds for all polynomial latency functions").verdict,
    "FALSIFIED",
  );
});

test("Wave 289.3: Multi-Turn BurrowsWheelerTransformBwt -> verify_bwt_lf_mapping_roundtrip_and_run_compression in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `BurrowsWheelerTransformBwt` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_burrows_wheeler_transform_lf_mapping");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_bwt_lf_mapping_roundtrip_and_run_compression()` to BurrowsWheelerTransformBwt",
    history: [
      { role: "user", text: "implement BurrowsWheelerTransformBwt" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_bwt_lf_mapping_rle_clustering_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_bwt_lf_mapping_roundtrip_and_run_compression() is True`], { timeout: 4000 });
});

test("Wave 289.4: tcp_max_reordering, PostgreSQL reserved_connections, COSMOS Optimizer & Direct Calculators", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does Linux `tcp_max_reordering` cap adaptive duplicate-ACK thresholds?", history: [] })?.route,
    "discourse:systems_linux_tcp_max_reordering_dupthresh_ceiling",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `reserved_connections` protect SRE rescue logins during pool exhaustion?", history: [] })?.route,
    "discourse:db_postgres_reserved_connections_pg_use_reserved_connections_incident_rescue",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `COSMOS optimizer` pair low-rank second-order subspaces with orthogonalized complements?", history: [] })?.route,
    "discourse:ml_cosmos_hybrid_kronecker_eigenbasis_low_rank_orthogonal_llm",
  );
  const vn = tryGeneralCognition(
    "Compute fiber normalized V-number for two-pi factor 6.28, core radius 4 um, numerical aperture 0.12, and wavelength 1.57 um",
  );
  assert.equal(vn?.route, "general:fiber_normalized_v_number");
  assert.match(vn?.answer ?? "", /\*\*1\.92\*\*/);
  const rr = tryGeneralCognition(
    "Compute Rayleigh beam range for pi factor 3.14, waist radius 10 um, and wavelength 1.57 um",
  );
  assert.equal(rr?.route, "general:rayleigh_beam_range");
  assert.match(rr?.answer ?? "", /\*\*200 um\*\*/);
});
