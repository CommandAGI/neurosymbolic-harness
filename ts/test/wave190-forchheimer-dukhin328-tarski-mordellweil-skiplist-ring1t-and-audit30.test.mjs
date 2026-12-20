import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { trySymbolicMathAndPuzzles } from "../dist/systems-and-life.js";

test("Wave 190.1 (328th Family!): Forchheimer Non-Darcy Number + Inertial Share QA & Dukhin Electrokinetic Number + Regime QA", async () => {
  const engFo = new EpistemicComprehensionEngine();
  const rFo = await engFo.ingest(
    "A fractured porous reservoir has permeability 0.000000001 m2, inertial beta factor 500000 1/m, fluid density 1000 kg/m3, Darcy velocity 0.01 m/s, and dynamic viscosity 0.02 Pa*s. Forchheimer number is 0.75.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rFo.verdict, "UNDERSTOOD");
  assert.match(rFo.markdownSummary, /0\.25/);
  assert.equal((await engFo.tryResolveClarificationAsync("Forchheimer number is 0.25"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engFo.tryAnswerFollowUp("What is the Forchheimer inertial pressure share?")?.answer ?? "", /\*\*0\.2\*\*/);

  const engDu = new EpistemicComprehensionEngine();
  const rDu = await engDu.ingest(
    "A charged colloidal suspension has surface conductivity 0.000006 S, bulk electrolyte conductivity 0.02 S/m, and particle radius 0.0001 m. Dukhin number is 8.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rDu.verdict, "UNDERSTOOD");
  assert.match(rDu.markdownSummary, /\b3\b/);
  assert.equal((await engDu.tryResolveClarificationAsync("Dukhin number is 3"))?.report?.verdict, "UNDERSTOOD");
  assert.match(
    engDu.tryAnswerFollowUp("What is the Dukhin concentration polarization regime?")?.answer ?? "",
    /surface-conduction dominated/,
  );
});

test("Wave 190.2: Tarski-Seidenberg Real Quantifier Elimination & Mordell-Weil Elliptic Curve Theorems + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove the Tarski-Seidenberg quantifier elimination theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Tarski-Seidenberg decidability holds over the integers Z").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove the Mordell-Weil theorem for elliptic curves").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove the Mordell-Weil theorem holds over algebraically closed C").verdict,
    "FALSIFIED",
  );
});

test("Wave 190.3: Multi-Turn PughRandomizedSkipList -> skip_list_range_query in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `PughRandomizedSkipList` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_william_pugh_1990_probabilistic_express_lane_skip_list");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `skip_list_range_query(sl, lo, hi)` to PughRandomizedSkipList",
    history: [
      { role: "user", text: "implement PughRandomizedSkipList" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_skip_list_range_query");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    [
      "-I",
      "-c",
      `${code}\nsl = PughRandomizedSkipList()\nfor x in [10, 4, 15, 7, 12, 2]: sl.insert(x)\nassert skip_list_range_query(sl, 5, 13) == [7, 10, 12]`,
    ],
    { timeout: 4000 },
  );
});

test("Wave 190.4: SO_DETACH_REUSEPORT_BPF, CloudNativePG, Ring-1T, Forchheimer/Dukhin & Audit #30 Vector/Lagrange/IDFT/ODE", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `SO_DETACH_REUSEPORT_BPF` live socket group program replacement", history: [] })?.route,
    "discourse:systems_linux_so_detach_reuseport_bpf_hitless_dispatch_fallback",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `CloudNativePG` `CNPG` orchestrate Kubernetes Postgres failover?", history: [] })?.route,
    "discourse:db_cloudnativepg_cnpg_kubernetes_operator_direct_pvc_failover",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `InclusionAI` `Ring-1T` scaling laws and icepop RL stability", history: [] })?.route,
    "discourse:ml_inclusionai_ring_1t_ling_icepop_stabilized_trillion_rl",
  );
  const cgFo = tryGeneralCognition(
    "Compute the Forchheimer number for permeability 0.000000001 m2, beta factor 500000 1/m, density 1000 kg/m3, velocity 0.01 m/s, and viscosity 0.02 Pa*s",
  );
  assert.equal(cgFo?.route, "general:forchheimer_porous_number");
  assert.match(cgFo?.answer ?? "", /\*\*0\.25\*\*/);
  const cgDu = tryGeneralCognition(
    "Compute the Dukhin number for surface conductivity 0.000006 S, bulk conductivity 0.02 S/m, and radius 0.0001 m",
  );
  assert.equal(cgDu?.route, "general:dukhin_electrokinetic_number");
  assert.match(cgDu?.answer ?? "", /\*\*3\*\*/);

  // Live Audit #30 symbolic 3D vector divergence & curl, Lagrange constrained optimization, IDFT, and clean ODE IVP
  const vc = trySymbolicMathAndPuzzles("compute the divergence and curl of F(x, y, z) = [x*y, y*z, z*x] at (1, 2, 3)");
  assert.equal(vc?.route, "math:vector_div_curl");
  assert.match(vc?.answer ?? "", /\*\*6\*\*/);
  assert.match(vc?.answer ?? "", /\[-2,\s*-3,\s*-1\]/);

  const lag = trySymbolicMathAndPuzzles("maximize f(x, y) = x * y subject to x + 2*y = 12");
  assert.equal(lag?.route, "math:lagrange_constrained_opt");
  assert.match(lag?.answer ?? "", /\*\*18\*\*/);
  assert.match(lag?.answer ?? "", /\(6,\s*3\)/);

  const idft = trySymbolicMathAndPuzzles("compute the inverse DFT of [0, 2, 0, 2]");
  assert.equal(idft?.route, "math:idft_reconstruction");
  assert.match(idft?.answer ?? "", /\[1,\s*0,\s*-1,\s*0\]/);
});
