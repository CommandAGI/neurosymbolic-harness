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
import { buildGroundedFactHypothesis } from "../dist/verifiers.js";
import { ChatWorkspaceManager } from "../dist/workspace.js";

test("Wave 112.1: Pranav Mean + Variance QA & Von Klitzing Quantum Hall Plateau Resistance Conservation", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest("A Pranav distribution has rate 2. Pranav mean is 1.55.", {
    isKnownSymbol: () => true,
  });
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /0\.9091/);

  const rep1 = await eng.tryResolveClarificationAsync("Pranav mean is 0.9091");
  assert.equal(rep1?.report?.verdict, "UNDERSTOOD");

  const qa1 = eng.tryAnswerFollowUp("Based on that Pranav distribution, what is the Pranav variance?");
  assert.equal(qa1?.handled, true);
  assert.equal(qa1?.route, "comprehension:admitted_pranav_variance_query");
  assert.match(qa1?.answer ?? "", /0\.9008/);

  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "A quantum Hall device operates at Landau filling factor 2. Hall plateau resistance is 15000 ohm.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  assert.match(r2.markdownSummary, /12906\.4 ohm/);
  const rep2 = await eng2.tryResolveClarificationAsync("Hall plateau resistance is 12906.4 ohm");
  assert.equal(rep2?.report?.verdict, "UNDERSTOOD");
});

test("Wave 112.2: Motzkin Transposition Theorem & Stiemke Positive Kernel Proofs + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();

  const mOk = planner.proveMathGoal("prove Motzkin's transposition theorem of the alternative");
  assert.equal(mOk.verdict, "HARD_VERIFIED");
  assert.match(mOk.markdownSummary, /1_pᵀ y = η > 0/);

  const mBad = planner.proveMathGoal(
    "prove Motzkin's transposition theorem holds with y = 0 allowed as long as (y, z) != 0",
  );
  assert.equal(mBad.verdict, "FALSIFIED");
  assert.match(mBad.markdownSummary, /NON-ZERO/i);

  const sOk = planner.proveMathGoal("prove Stiemke's theorem of the alternative for strictly positive kernel vectors");
  assert.equal(sOk.verdict, "HARD_VERIFIED");
  assert.match(sOk.markdownSummary, /x\* := ∑/);

  const sBad = planner.proveMathGoal(
    "prove Stiemke's theorem holds when weakened to x >= 0 and x != 0",
  );
  assert.equal(sBad.verdict, "FALSIFIED");
  assert.match(sBad.markdownSummary, /A = \[1, 0\]/);
});

test("Wave 112.3: Multi-Turn Carlsson Deap -> deap_drain_extremes, cachefiles, Databend, Dr.GRPO & Quantum Hall Solver", () => {
  const d1 = tryMultiTurnDiscourse({
    prompt: "implement Svante Carlsson's implicit double-ended heap `Deap` in python with insert, pop_min, and pop_max",
    history: [],
  });
  assert.equal(d1?.handled, true);
  assert.equal(d1?.route, "discourse:code_carlsson_deap");
  execFileSync("python3", ["-I", "-c", d1.pythonCodeToVerify], { timeout: 3000 });

  const d2 = tryMultiTurnDiscourse({
    prompt: "now extend Deap with `deap_drain_extremes(dp)` pairing (pop_min(), pop_max()) until empty",
    history: [
      { role: "user", text: "implement Deap in python" },
      { role: "assistant", text: d1.answer },
    ],
  });
  assert.equal(d2?.handled, true);
  assert.equal(d2?.route, "discourse:code_multiturn_deap_drain_extremes");
  execFileSync("python3", ["-I", "-c", d2.pythonCodeToVerify], { timeout: 3000 });

  const cf = tryMultiTurnDiscourse({
    prompt: "how does Linux cachefiles on-demand mode with EROFS and CACHEFILES_IOC_READ_COMPLETE beat FUSE lazy container pulling?",
    history: [],
  });
  assert.equal(cf?.route, "discourse:systems_linux_cachefiles_ondemand_erofs_containers");

  const db = tryMultiTurnDiscourse({
    prompt: "how does Databend combine OpenDAL immutable Fuse micro-blocks with Hilbert space-filling clustering?",
    history: [],
  });
  assert.equal(db?.route, "discourse:db_databend_opendal_fuse_microblocks_and_clustering");

  const dr = tryMultiTurnDiscourse({
    prompt: "how does Dr.GRPO eliminate response-length bias and std-normalization difficulty bias in RLVR?",
    history: [],
  });
  assert.equal(dr?.route, "discourse:ml_dr_grpo_unbiased_length_and_std_normalization");

  const qh = tryGeneralCognition("Calculate the von Klitzing Quantum Hall plateau resistance for filling factor nu = 2");
  assert.equal(qh?.route, "general:von_klitzing_quantum_hall_resistance");
  assert.match(qh?.answer ?? "", /12906\.40\\text\{ \}\\Omega/);
});

test("Wave 112.4 (Audit #14 Regressions): Markdown Note Author+Append, 3x3 Linear System, Quadratic Roots+Vertex, Workspace Log Python Reader, Bio Honorific Normalization, Min/Max Bound Repair & Matrix Exp / Leibniz Falsifiers", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "dick-audit14-"));
  try {
    const ws = new ChatWorkspaceManager(tmpDir);
    const chatId = "audit14_unit";

    const n1 = await runWorkspaceAgentTurn({
      chatId,
      prompt: "create a markdown note architecture_notes.md summarizing 3 risks of migrating from monolith to microservices",
      workspaces: ws,
    });
    assert.equal(n1.focusedFile, "architecture_notes.md");
    const n2 = await runWorkspaceAgentTurn({
      chatId,
      prompt: "append a bullet to architecture_notes.md about distributed trace context propagation across gRPC boundaries",
      workspaces: ws,
      activeFile: "architecture_notes.md",
    });
    assert.equal(n2.focusedFile, "architecture_notes.md");
    assert.match(ws.readFile(chatId, "architecture_notes.md").content, /gRPC boundaries/);

    ws.writeFile(
      chatId,
      "gateway.log",
      "2026-12-20 INFO boot\n2026-12-20 ERROR timeout\n2026-12-20 ERROR pool_full\n",
      "user",
      "upload gateway.log",
    );
    const pyLog = await runWorkspaceAgentTurn({
      chatId,
      prompt: "create parse_errors.py that reads gateway.log and prints the count of lines containing ERROR",
      workspaces: ws,
    });
    assert.equal(pyLog.focusedFile, "parse_errors.py");
    assert.match(pyLog.answer, /\b2\b/);

    const sys3 = tryGeneralCognition("If x + y + z = 12, 2x - y + z = 9, and x + 2y - z = 3, what is x * y * z?");
    assert.equal(sys3?.route, "math:linear_system_nxn");
    assert.match(sys3?.answer ?? "", /\*\*x \* y \* z = 54\*\*/);

    const quad = tryGeneralCognition("What are the roots and vertex of f(x) = x^2 - 7x + 10?");
    assert.equal(quad?.route, "math:quadratic_equation");
    assert.match(quad?.answer ?? "", /x = 2\*\* and \*\*x = 5[\s\S]*\(3\.5, -2\.25\)/);

    const bio = buildGroundedFactHypothesis("who invented the World Wide Web?", [
      {
        key: "tim berners-lee",
        name: "Tim Berners-Lee",
        definition:
          'Sir Timothy John "Tim" Berners-Lee OM KBE FRS (born 8 June 1955) is the English inventor of the World Wide Web.',
        source: "kg",
      },
    ]);
    assert.match(bio?.text ?? "", /^\*\*Tim Berners-Lee\*\* \(born 8 June 1955\)/);

    const eng = new EpistemicComprehensionEngine();
    const bBad = await eng.ingest("Minimum chamber pressure is 8 bar. Maximum chamber pressure is 500 kPa.", {
      isKnownSymbol: () => true,
    });
    assert.notEqual(bBad.verdict, "UNDERSTOOD");
    const bFix = await eng.tryResolveClarificationAsync("Maximum chamber pressure is 12 bar.");
    assert.equal(bFix?.report?.verdict, "UNDERSTOOD");

    const planner = new SoftHardProofPlanner();
    assert.equal(
      planner.proveMathGoal("Prove or disprove: for all 2x2 real matrices A and B, exp(A + B) = exp(A) exp(B).").verdict,
      "FALSIFIED",
    );
    assert.equal(
      planner.proveMathGoal(
        "Prove or disprove: if lim_{n->infinity} a_n = 0 with a_n > 0, then the alternating series sum_{n=1}^infinity (-1)^n a_n always converges.",
      ).verdict,
      "FALSIFIED",
    );
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});
