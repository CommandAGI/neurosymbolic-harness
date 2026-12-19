import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { runWorkspaceAgentTurn } from "../dist/agent-loop.js";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { ChatWorkspaceManager } from "../dist/workspace.js";

test("Wave 106.1: Shanker Mean + Variance QA & Langmuir Electron Plasma Frequency Conservation", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest("A Shanker distribution has rate 2. Shanker mean is 1.1.", {
    isKnownSymbol: () => true,
  });
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /0\.6/);

  const rep1 = await eng.tryResolveClarificationAsync("Shanker mean is 0.6");
  assert.equal(rep1?.report?.verdict, "UNDERSTOOD");

  const qa1 = eng.tryAnswerFollowUp("Based on that Shanker distribution, what is the Shanker variance?");
  assert.equal(qa1?.handled, true);
  assert.equal(qa1?.route, "comprehension:admitted_shanker_variance_query");
  assert.match(qa1?.answer ?? "", /0\.34/);

  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest("An ionized plasma has electron density 1e16 m^-3. Plasma frequency is 1200 MHz.", {
    isKnownSymbol: () => true,
  });
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  assert.match(r2.markdownSummary, /897\.87 MHz/);
  const rep2 = await eng2.tryResolveClarificationAsync("Plasma frequency is 897.87 MHz");
  assert.equal(rep2?.report?.verdict, "UNDERSTOOD");
});

test("Wave 106.2: Szemeredi-Trotter Incidence & Vizing Edge-Coloring Proofs + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();

  const stOk = planner.proveMathGoal("prove the Szemeredi-Trotter point-line incidence theorem in R^2");
  assert.equal(stOk.verdict, "HARD_VERIFIED");
  assert.match(stOk.markdownSummary, /Crossing Lemma/i);

  const stBad = planner.proveMathGoal("prove the Szemeredi-Trotter theorem holds over finite fields F_p^2");
  assert.equal(stBad.verdict, "FALSIFIED");
  assert.match(stBad.markdownSummary, /p³/i);

  const vzOk = planner.proveMathGoal("prove Vizing's edge-coloring theorem for finite simple graphs");
  assert.equal(vzOk.verdict, "HARD_VERIFIED");
  assert.match(vzOk.markdownSummary, /Vizing fan/i);

  const vzBad = planner.proveMathGoal("prove Vizing's edge-coloring theorem holds for multigraphs with parallel edges");
  assert.equal(vzBad.verdict, "FALSIFIED");
  assert.match(vzBad.markdownSummary, /Shannon/i);
});

test("Wave 106.3: Multi-Turn Pagoda -> pagoda_pop_until, QuakeHeap, epoll_pwait2 + close_range, RisingWave, SOAP & Debye Solver", () => {
  const p1 = tryMultiTurnDiscourse({
    prompt: "implement Francon, Viennot, and Vuillemin's `Pagoda` priority queue in python with merge and extract_min",
    history: [],
  });
  assert.equal(p1?.handled, true);
  assert.equal(p1?.route, "discourse:code_francon_viennot_vuillemin_pagoda");
  execFileSync("python3", ["-I", "-c", p1.pythonCodeToVerify], { timeout: 3000 });

  const p2 = tryMultiTurnDiscourse({
    prompt: "now extend Pagoda with `pagoda_pop_until(p, threshold)` draining all keys <= threshold",
    history: [
      { role: "user", text: "implement Pagoda in python" },
      { role: "assistant", text: p1.answer },
    ],
  });
  assert.equal(p2?.handled, true);
  assert.equal(p2?.route, "discourse:code_multiturn_pagoda_pop_until");
  execFileSync("python3", ["-I", "-c", p2.pythonCodeToVerify], { timeout: 3000 });

  const qh = tryMultiTurnDiscourse({
    prompt: "write Timothy Chan's `QuakeHeap` in python with O(1) decrease_key and quake collapse",
    history: [],
  });
  assert.equal(qh?.handled, true);
  assert.equal(qh?.route, "discourse:code_chan_quake_heap");
  execFileSync("python3", ["-I", "-c", qh.pythonCodeToVerify], { timeout: 3000 });

  const ep = tryMultiTurnDiscourse({
    prompt: "how do Linux epoll_pwait2 and close_range (CLOSE_RANGE_UNSHARE) fix millisecond sleep and million-FD close loops?",
    history: [],
  });
  assert.equal(ep?.route, "discourse:systems_linux_epoll_pwait2_and_close_range");

  const rw = tryMultiTurnDiscourse({
    prompt: "how does RisingWave combine Chandy-Lamport streaming barriers with Hummock S3 shared state?",
    history: [],
  });
  assert.equal(rw?.route, "discourse:db_risingwave_streaming_barriers_and_hummock_s3");

  const soap = tryMultiTurnDiscourse({
    prompt: "how does the SOAP optimizer run Adam inside Shampoo's Kronecker preconditioner eigenbasis?",
    history: [],
  });
  assert.equal(soap?.route, "discourse:ml_soap_optimizer_shampoo_eigenbasis_adam");

  const deb = tryGeneralCognition(
    "Calculate the Debye screening length for a plasma with temperature 10000 K and density 1e16 m^-3",
  );
  assert.equal(deb?.route, "general:debye_plasma_screening_length");
  assert.match(deb?.answer ?? "", /69\.01/);
});

test("Wave 106.4 (Audit #11 Regressions): Conditional List-Comp Python Synthesis, Compound 3D Remove+Add, Multi-Gap Epistemic Repair, Weierstrass a.e. Falsifier & Postgres vs Kafka", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "dick-audit11-"));
  try {
    const ws = new ChatWorkspaceManager(tmpDir);
    const chatId = "audit11_unit";

    const pyW = await runWorkspaceAgentTurn({
      chatId,
      prompt:
        "write `pipeline.py` with `normalize_scores(scores)` that returns `[0.0 for _ in scores]` when `sum(scores) == 0` and `[x / sum(scores) for x in scores]` otherwise",
      workspaces: ws,
    });
    assert.equal(pyW.handled, true);
    const pyR = await runWorkspaceAgentTurn({
      chatId,
      prompt: "run `normalize_scores([2.0, 6.0])` and `normalize_scores([0.0, 0.0])` using `pipeline.py`",
      workspaces: ws,
      activeFile: "pipeline.py",
    });
    assert.match(pyR.answer, /\[0\.25, 0\.75\][\s\S]*\[0\.0, 0\.0\]/);

    await runWorkspaceAgentTurn({
      chatId,
      prompt: "create `gantry_cell.3d.tsx` with a steel base frame, two linear rails, and a spindle head",
      workspaces: ws,
    });
    await runWorkspaceAgentTurn({
      chatId,
      prompt: "remove the spindle head from `gantry_cell.3d.tsx` and add a laser cutter head above",
      workspaces: ws,
      activeFile: "gantry_cell.3d.tsx",
    });
    const tsx = ws.readFile(chatId, "gantry_cell.3d.tsx").content;
    assert.doesNotMatch(tsx, /Spindle Head/);
    assert.match(tsx, /Laser Cutter Head/);

    const eng = new EpistemicComprehensionEngine();
    const rBad = await eng.ingest(
      "Every Kryovex-9 module drives rotor_bus. A Wigner semicircle distribution has radius 6. Wigner variance is 14.",
      { isKnownSymbol: (s) => /^(?:module|drives|rotor|bus)$/i.test(s) },
    );
    assert.equal(rBad.verdict, "NOT_UNDERSTOOD");
    const rFix = await eng.tryResolveClarificationAsync(
      "Kryovex-9 is defined as a cryogenic superconducting bus coupler, and Wigner variance is 9",
    );
    assert.equal(rFix?.report?.verdict, "UNDERSTOOD");

    const planner = new SoftHardProofPlanner();
    const wRep = planner.proveMathGoal("prove that every continuous function on [0, 1] is differentiable almost everywhere");
    assert.equal(wRep.verdict, "FALSIFIED");
    assert.match(wRep.markdownSummary, /Weierstrass's nowhere-differentiable function/i);
    assert.match(wRep.markdownSummary, /Rademacher/i);

    const arch = tryMultiTurnDiscourse({
      prompt: "when should a backend team stick with PostgreSQL instead of splitting into microservices and Kafka?",
      history: [],
    });
    assert.equal(arch?.route, "discourse:arch_postgres_modular_monolith_vs_microservices_kafka");
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});
