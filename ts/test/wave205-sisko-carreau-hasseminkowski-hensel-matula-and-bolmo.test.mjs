import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 205.1: Sisko Apparent Viscosity + Stress QA & Carreau Apparent Viscosity + Weissenberg Product QA", async () => {
  const engSk = new EpistemicComprehensionEngine();
  const rSk = await engSk.ingest(
    "A lubricating Sisko grease has infinite-shear viscosity 0.4 Pa*s, Sisko consistency 3.2, shear rate 4 1/s, and Sisko index 0.5. Sisko apparent viscosity is 0.9.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rSk.verdict, "UNDERSTOOD");
  assert.match(rSk.markdownSummary, /\b2\b/);
  assert.equal((await engSk.tryResolveClarificationAsync("Sisko apparent viscosity is 2"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engSk.tryAnswerFollowUp("What is the Sisko wall shear stress?")?.answer ?? "", /\*\*8 Pa\*\*/);

  const engCy = new EpistemicComprehensionEngine();
  const rCy = await engCy.ingest(
    "An entangled Carreau polymer melt has infinite-shear viscosity 0.2 Pa*s, zero-shear viscosity 2.7 Pa*s, Carreau relaxation time 0.25 s, shear rate 3 1/s, and Carreau slope index 0. Carreau apparent viscosity is 0.9.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rCy.verdict, "UNDERSTOOD");
  assert.match(rCy.markdownSummary, /\b2\.2\b/);
  assert.equal((await engCy.tryResolveClarificationAsync("Carreau apparent viscosity is 2.2"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engCy.tryAnswerFollowUp("What is the Carreau Weissenberg product?")?.answer ?? "", /\*\*0\.75\*\*/);
});

test("Wave 205.2: Hasse-Minkowski Local-Global Quadratic Form Theorem & Witt's Quadratic Form Cancellation Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove the Hasse-Minkowski theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove the Hasse-Minkowski theorem extends to cubic forms like Selmer's cubic").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Witt's quadratic form cancellation theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Witt's cancellation theorem holds in characteristic 2 over F_2").verdict,
    "FALSIFIED",
  );
});

test("Wave 205.3: Multi-Turn MatulaSmallestLastVertexOrdering -> matula_greedy_color_count in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `MatulaSmallestLastVertexOrdering` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_matula_beck_1983_bucket_degeneracy_smallest_last_ordering");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `matula_greedy_color_count(n, edges)` to MatulaSmallestLastVertexOrdering",
    history: [
      { role: "user", text: "implement MatulaSmallestLastVertexOrdering" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_matula_greedy_color_count");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    ["-I", "-c", `${code}\nassert matula_greedy_color_count(4, [(0,1),(1,2),(2,0),(2,3)]) == 3`],
    { timeout: 4000 },
  );
});

test("Wave 205.4: UDP_CORK, pageinspect Tuple Forensics, AllenAI Bolmo & Direct Sisko / Carreau Solvers", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux socket option `UDP_CORK` scatter-gather datagram coalescing", history: [] })?.route,
    "discourse:systems_linux_udp_cork_msg_more_scatter_gather_datagram_coalescing",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `pageinspect` decode raw heap tuple t_xmin and t_infomask?", history: [] })?.route,
    "discourse:db_postgres_pageinspect_heap_page_items_t_xmin_xmax_infomask_forensics",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `AllenAI Bolmo` byte-level dynamic-patch open language model", history: [] })?.route,
    "discourse:ml_allenai_bolmo_byte_level_open_language_model_dynamic_patching",
  );
  const cg = tryGeneralCognition(
    "Compute the Carreau apparent viscosity for infinite-shear viscosity 0.2 Pa*s, zero-shear viscosity 2.7 Pa*s, time 0.25 s, shear rate 3 1/s, and index 0",
  );
  assert.equal(cg?.route, "general:carreau_apparent_viscosity");
  assert.match(cg?.answer ?? "", /\*\*2\.2 Pa·s\*\*/);
});
