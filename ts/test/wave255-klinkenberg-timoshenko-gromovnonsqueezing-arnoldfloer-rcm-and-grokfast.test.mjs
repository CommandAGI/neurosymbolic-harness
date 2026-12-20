import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 255.1: Klinkenberg Gas Slippage (#457) & Timoshenko Shear Beam (#458) Epistemic Audit, Repair & Follow-Ups", async () => {
  const engKl = new EpistemicComprehensionEngine();
  const rKl = await engKl.ingest(
    "A tight Klinkenberg gas core plug has liquid-equivalent intrinsic permeability 12 mD, gas slippage factor 0.6 MPa, and mean pore pressure 0.4 MPa. Klinkenberg apparent gas permeability is 16.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rKl.verdict, "UNDERSTOOD");
  assert.match(rKl.markdownSummary, /\b30\b/);
  assert.equal((await engKl.tryResolveClarificationAsync("Klinkenberg apparent gas permeability is 30"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engKl.tryAnswerFollowUp("What is the Klinkenberg slippage enhancement ratio?")?.answer ?? "", /\*\*1\.5\*\*/);

  const engTi = new EpistemicComprehensionEngine();
  const rTi = await engTi.ingest(
    "A deep Timoshenko cantilever beam has tip load 60 kN, span length 3 m, flexural rigidity 5400 kN*m2, and effective shear rigidity 3600 kN. Timoshenko total tip deflection is 0.35.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rTi.verdict, "UNDERSTOOD");
  assert.match(rTi.markdownSummary, /0\.15/);
  assert.equal((await engTi.tryResolveClarificationAsync("Timoshenko total tip deflection is 0.15"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engTi.tryAnswerFollowUp("What is the Timoshenko shear deflection component?")?.answer ?? "", /\*\*0\.05 m\*\*/);
});

test("Wave 255.2: Gromov's Symplectic Non-Squeezing Theorem & Arnold Conjecture Floer Homology Bound + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(
    planner.proveMathGoal("prove Gromov's symplectic non-squeezing theorem via J-holomorphic curves").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Gromov's non-squeezing theorem shows volume-preserving diffeomorphism cannot squeeze ball into thinner cylinder").verdict,
    "FALSIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Arnold's conjecture for non-degenerate Hamiltonian fixed points via Floer homology").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Arnold's conjecture for Hamiltonian fixed points shows symplectic translation on torus has fixed points").verdict,
    "FALSIFIED",
  );
});

test("Wave 255.3: Multi-Turn ReverseCuthillMcKeeOrder -> verify_rcm_bandwidth_reduction in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `ReverseCuthillMcKeeOrder` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_reverse_cuthill_mckee_sparse_matrix_bandwidth_ordering");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_rcm_bandwidth_reduction()` to ReverseCuthillMcKeeOrder",
    history: [
      { role: "user", text: "implement ReverseCuthillMcKeeOrder" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_rcm_sparse_bandwidth_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_rcm_bandwidth_reduction() is True`], { timeout: 4000 });
});

test("Wave 255.4: Linux percpu_pagelist_high_fraction, PostgreSQL maintenance_io_concurrency, Grokfast & Direct Solvers", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does Linux `vm.percpu_pagelist_high_fraction` size per-CPU page caches?", history: [] })?.route,
    "discourse:systems_linux_vm_percpu_pagelist_high_fraction_pcp_arena",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `maintenance_io_concurrency` prefetch VACUUM and WAL redo pages?", history: [] })?.route,
    "discourse:db_postgres_maintenance_io_concurrency_recovery_vacuum_prefetch",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `Grokfast` accelerate grokking via EMA gradient filtering?", history: [] })?.route,
    "discourse:ml_grokfast_lowpass_ema_gradient_filter_grokking_acceleration",
  );
  const kl = tryGeneralCognition(
    "Compute Klinkenberg apparent gas permeability for permeability 12 mD, slippage factor 0.6 MPa, and pressure 0.4 MPa",
  );
  assert.equal(kl?.route, "general:klinkenberg_gas_permeability");
  assert.match(kl?.answer ?? "", /\*\*30 mD\*\*/);
  const ti = tryGeneralCognition(
    "Compute Timoshenko total tip deflection for load 60 kN, span length 3 m, flexural rigidity 5400 kN*m2, and shear rigidity 3600 kN",
  );
  assert.equal(ti?.route, "general:timoshenko_tip_deflection");
  assert.match(ti?.answer ?? "", /\*\*0\.15 m\*\*/);
});
