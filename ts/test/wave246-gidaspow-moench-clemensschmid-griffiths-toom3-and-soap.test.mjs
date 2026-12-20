import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 246.1: Gidaspow Interphase Drag (#439) & Moench Double-Porosity Drawdown (#440) Epistemic Audit, Socratic Repair & Follow-Ups", async () => {
  const engGd = new EpistemicComprehensionEngine();
  const rGd = await engGd.ingest(
    "A dense Gidaspow fluidized riser has void fraction 0.5, gas viscosity 0.001 Pa*s, particle diameter 0.01 m, gas density 2 kg/m3, and slip velocity 0.4 m/s. Gidaspow interphase drag is 410.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rGd.verdict, "UNDERSTOOD");
  assert.match(rGd.markdownSummary, /820/);
  assert.equal((await engGd.tryResolveClarificationAsync("Gidaspow interphase drag is 820"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engGd.tryAnswerFollowUp("What is the Gidaspow viscous drag term?")?.answer ?? "", /\*\*750\*\*/);

  const engMo = new EpistemicComprehensionEngine();
  const rMo = await engMo.ingest(
    "A fractured Moench double-porosity aquifer has pumping rate 480 m3/d, fracture radial conductance 240 m2/d, fracture well function 1.8, and wellbore skin factor 0.6. Moench wellbore drawdown is 14.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rMo.verdict, "UNDERSTOOD");
  assert.match(rMo.markdownSummary, /\b6\b/);
  assert.equal((await engMo.tryResolveClarificationAsync("Moench wellbore drawdown is 6"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engMo.tryAnswerFollowUp("What is the Moench skin drawdown increment?")?.answer ?? "", /\*\*2\.4 m\*\*/);
});

test("Wave 246.2: Clemens-Schmid Exact Sequence & Griffiths Transversality + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(
    planner.proveMathGoal("prove the Clemens-Schmid exact sequence for semistable degenerations of Kahler manifolds").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Clemens-Schmid exact sequence forces Tate elliptic nodal curve has trivial monodromy").verdict,
    "FALSIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Griffiths transversality for variations of polarized Hodge structures").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Griffiths transversality allows arbitrary holomorphic map to period domain comes from geometry").verdict,
    "FALSIFIED",
  );
});

test("Wave 246.3: Multi-Turn ToomCookThreeWayPolyMul -> verify_toom3_five_point_interpolation in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `ToomCookThreeWayPolyMul` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_toom_cook_3_five_point_subquadratic_poly_multiply");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_toom3_five_point_interpolation()` to ToomCookThreeWayPolyMul",
    history: [
      { role: "user", text: "implement ToomCookThreeWayPolyMul" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_toom3_bodrato_interpolation_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_toom3_five_point_interpolation() is True`], { timeout: 4000 });
});

test("Wave 246.4: Linux TCP RACK-TLP, PostgreSQL ReadStream AIO, SOAP Optimizer & Direct Solvers", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does Linux TCP `RACK-TLP` detect tail packet loss?", history: [] })?.route,
    "discourse:systems_linux_tcp_rack_tlp_rfc8985_time_based_loss_detection",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `ReadStream` coalesce vectored AIO buffer prefetches?", history: [] })?.route,
    "discourse:db_postgres_readstream_vectored_aio_buffer_prefetch",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `Prodigy` D-Adaptation Adam estimate D_0 without manual LR sweeps?", history: [] })?.route,
    "discourse:ml_prodigy_d_adaptation_learning_rate_free_adam",
  );
  const gd = tryGeneralCognition(
    "Compute Gidaspow interphase drag for void fraction 0.5, viscosity 0.001 Pa*s, diameter 0.01 m, density 2 kg/m3, and slip velocity 0.4 m/s",
  );
  assert.equal(gd?.route, "general:gidaspow_interphase_drag");
  assert.match(gd?.answer ?? "", /\*\*820/);
  const mo = tryGeneralCognition(
    "Compute Moench wellbore drawdown for pumping rate 480 m3/d, conductance 240 m2/d, well function 1.8, and skin factor 0.6",
  );
  assert.equal(mo?.route, "general:moench_wellbore_drawdown");
  assert.match(mo?.answer ?? "", /\*\*6 m\*\*/);
});
