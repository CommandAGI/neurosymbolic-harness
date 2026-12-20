import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 302.1: Reynolds Tilted-Pad Slider Load (#551) & Sommerfeld Journal Bearing Number (#552)", async () => {
  const engRy = new EpistemicComprehensionEngine();
  const rRy = await engRy.ingest(
    "A converging Reynolds hydrodynamic thrust pad has viscosity-speed product 0.8 Pa*m, pad length 50 mm, geometry wedge factor 0.15, and outlet film thickness 0.2 mm. Reynolds slider load capacity is 62000.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rRy.verdict, "UNDERSTOOD");
  assert.match(rRy.markdownSummary, /45000/);
  assert.equal((await engRy.tryResolveClarificationAsync("Reynolds slider load capacity is 45000"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engRy.tryAnswerFollowUp("What is the Reynolds aspect ratio L over h0?")?.answer ?? "", /\*\*250\*\*/);

  const engSm = new EpistemicComprehensionEngine();
  const rSm = await engSm.ingest(
    "A high-speed Sommerfeld turbine journal bearing has radius-clearance squared ratio 1000, dynamic viscosity 0.03 Pa*s, rotational speed 40 rev/s, and specific bearing load 0.6 MPa. Sommerfeld bearing number is 2800.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rSm.verdict, "UNDERSTOOD");
  assert.match(rSm.markdownSummary, /2000/);
  assert.equal((await engSm.tryResolveClarificationAsync("Sommerfeld bearing number is 2000"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engSm.tryAnswerFollowUp("What is the Sommerfeld Hersey duty parameter?")?.answer ?? "", /\*\*2\*\*/);
});

test("Wave 302.2: Goldwasser-Sipser Public-vs-Private Coins & Babai-Moran Constant-Round AM Collapse + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("Prove the Goldwasser-Sipser public-coin set-lower-bound theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("Prove the Goldwasser-Sipser theorem simulates private coins with zero soundness error").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("Prove the Babai-Moran constant-round Arthur-Merlin theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("Prove the Babai-Moran theorem proves all of PSPACE collapses to AM[2]").verdict,
    "FALSIFIED",
  );
});

test("Wave 302.3: Multi-Turn FmIndexBackwardSearch -> verify_fm_index_exact_occurrence_counts in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "Implement `FmIndexBackwardSearch` in Python", history: [] });
  assert.ok(t1?.handled && t1.pythonCodeToVerify);
  const t2 = tryMultiTurnDiscourse({
    prompt: "Add `verify_fm_index_exact_occurrence_counts()` to FmIndexBackwardSearch",
    history: [
      { role: "user", text: "Implement `FmIndexBackwardSearch` in Python" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2?.handled && t2.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { stdio: "pipe" });
});

test("Wave 302.4: tcp_app_win, PostgreSQL allow_alter_system, AsyncTP & Direct Calculators", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does Linux `tcp_app_win` reserve application read buffer space?", history: [] })?.route,
    "discourse:systems_linux_tcp_app_win_application_read_buffer_reservation",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does PostgreSQL `allow_alter_system` protect declarative DBaaS configs?", history: [] })?.route,
    "discourse:db_postgres_allow_alter_system_managed_dbaas_guardrail",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does `AsyncTP` hide NVLink collective latency behind GEMM tiles?", history: [] })?.route,
    "discourse:ml_asynctp_pipelined_nvlink_allgather_reducescatter_matmul_overlap",
  );
  assert.match(
    tryGeneralCognition("Compute Reynolds slider load capacity for viscosity-speed product 0.8 Pa*m, pad length 50 mm, geometry wedge factor 0.15, and outlet film thickness 0.2 mm")?.answer ?? "",
    /\*\*45000 N\/m\*\*/,
  );
  assert.match(
    tryGeneralCognition("Compute Sommerfeld bearing number for radius-clearance squared ratio 1000, dynamic viscosity 0.03 Pa*s, rotational speed 40 rev/s, and specific bearing load 0.6 MPa")?.answer ?? "",
    /\*\*2000\*\*/,
  );
});
