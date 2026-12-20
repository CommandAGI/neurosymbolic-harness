import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { parseInlineLogicPremisesAndQuery } from "../dist/logic-tms.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { analyzeWorkspaceOrUploadedFiles } from "../dist/uploaded-file-intelligence.js";

test("Wave 117.1: Garima Mean + Variance QA, Skin Depth Conservation & Live Audit #16 Regressions", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest("A Garima distribution has rate 2. Garima mean is 1.1.", {
    isKnownSymbol: () => true,
  });
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /0\.625/);
  const rep1 = await eng.tryResolveClarificationAsync("Garima mean is 0.625");
  assert.equal(rep1?.report?.verdict, "UNDERSTOOD");

  const qa1 = eng.tryAnswerFollowUp("Based on that Garima distribution, what is the Garima variance?");
  assert.equal(qa1?.handled, true);
  assert.equal(qa1?.route, "comprehension:admitted_garima_variance_query");
  assert.match(qa1?.answer ?? "", /0\.3594/);

  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "A conductor of conductivity 58 MS/m carries an AC signal at 10 kHz. Electromagnetic skin depth is 1.25 mm.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  assert.match(r2.markdownSummary, /0\.6609 mm/);
  const rep2 = await eng2.tryResolveClarificationAsync("Electromagnetic skin depth is 0.6609 mm");
  assert.equal(rep2?.report?.verdict, "UNDERSTOOD");

  // Live Audit #16 regressions: YAML config inspect, percentage-share splice repair, inline TMS parser, RF wavelength
  const yRes = analyzeWorkspaceOrUploadedFiles({
    prompt: "What port and database pool_size are configured in this YAML?",
    newlyUploadedFiles: [
      {
        path: "service.yaml",
        content: "server:\n  host: 0.0.0.0\n  port: 8443\ndatabase:\n  engine: postgres\n  pool_size: 32\n",
      },
    ],
  });
  assert.equal(yRes?.route, "file_intel:yaml_config_inspect");
  assert.match(yRes?.answer ?? "", /server\.port[\s\S]*8443[\s\S]*database\.pool_size[\s\S]*32/);

  const inlineParsed = parseInlineLogicPremisesAndQuery(
    "Normally birds fly, but penguins are birds that do not fly. If Opus is a penguin, does Opus fly?",
  );
  assert.equal(inlineParsed?.premises.length, 4);
  assert.equal(inlineParsed?.query.subj, "opus");

  const rf = tryGeneralCognition("What is the free-space wavelength in cm of a 2.4 GHz electromagnetic wave?");
  assert.equal(rf?.route, "general:wave_dispersion_wavelength");
  assert.match(rf?.answer ?? "", /12\.49 cm/);
});

test("Wave 117.2: Pascal Mystic Hexagram, Miquel Pivot & Bolzano-IVT (+ Discontinuous Falsifier)", () => {
  const planner = new SoftHardProofPlanner();

  const pOk = planner.proveMathGoal("prove Pascal's mystic hexagram theorem for six points on a conic");
  assert.equal(pOk.verdict, "HARD_VERIFIED");

  const pBad = planner.proveMathGoal("prove Pascal's hexagon theorem holds on the quartic oval x^4 + y^4 = 1");
  assert.equal(pBad.verdict, "FALSIFIED");

  const mqOk = planner.proveMathGoal("prove Miquel's triangle pivot theorem on the concurrency of three corner circles");
  assert.equal(mqOk.verdict, "HARD_VERIFIED");

  const mqBad = planner.proveMathGoal(
    "prove Miquel's theorem shows arbitrary points on a quadrilateral concur across all four corner circles",
  );
  assert.equal(mqBad.verdict, "FALSIFIED");

  const ivtOk = planner.proveMathGoal("prove the Intermediate Value Theorem for a continuous function on [a, b]");
  assert.equal(ivtOk.verdict, "HARD_VERIFIED");

  const ivtBad = planner.proveMathGoal(
    "Prove or disprove: every function f: [0, 1] -> R with f(0) = -1 and f(1) = 1 has some c in [0, 1] such that f(c) = 0.",
  );
  assert.equal(ivtBad.verdict, "FALSIFIED");
});

test("Wave 117.3: Multi-Turn Dietz-Sleator OrderMaintenanceList -> om_inversion_count & Skin Depth Solver", () => {
  const om1 = tryMultiTurnDiscourse({
    prompt: "implement Dietz and Sleator's `OrderMaintenanceList` in python with `insert_after` and O(1) `order(x, y)`",
    history: [],
  });
  assert.equal(om1?.handled, true);
  assert.equal(om1?.route, "discourse:code_dietz_sleator_order_maintenance");
  execFileSync("python3", ["-I", "-c", om1.pythonCodeToVerify], { timeout: 3000 });

  const om2 = tryMultiTurnDiscourse({
    prompt: "now extend OrderMaintenanceList with `om_inversion_count(om, seq)`",
    history: [
      { role: "user", text: "implement OrderMaintenanceList in python" },
      { role: "assistant", text: om1.answer },
    ],
  });
  assert.equal(om2?.handled, true);
  assert.equal(om2?.route, "discourse:code_multiturn_om_inversion_count");
  execFileSync("python3", ["-I", "-c", om2.pythonCodeToVerify], { timeout: 3000 });

  const sd = tryGeneralCognition(
    "Calculate the electromagnetic skin depth in copper (58 MS/m) at 10 kHz",
  );
  assert.equal(sd?.route, "general:electromagnetic_skin_depth");
  assert.match(sd?.answer ?? "", /0\.6609\\text\{ mm\}/);
});

test("Wave 117.4: Linux kTLS Zero-Copy sendfile, Qdrant Filterable HNSW & RLOO Unbiased Advantage", () => {
  const kt = tryMultiTurnDiscourse({
    prompt: "how does Linux kTLS enable zero-copy sendfile and NIC hardware TLS offload?",
    history: [],
  });
  assert.equal(kt?.route, "discourse:systems_linux_ktls_zero_copy_sendfile_and_nic_offload");

  const qd = tryMultiTurnDiscourse({
    prompt: "how does Qdrant's Filterable HNSW avoid the pre-filter and post-filter recall cliff?",
    history: [],
  });
  assert.equal(qd?.route, "discourse:db_qdrant_filterable_hnsw_and_cardinality_planner");

  const rl = tryMultiTurnDiscourse({
    prompt: "why does RLOO (REINFORCE Leave-One-Out) give an unbiased baseline without PPO's value critic or GRPO's std bias?",
    history: [],
  });
  assert.equal(rl?.route, "discourse:ml_rloo_unbiased_leave_one_out_baseline_vs_ppo_grpo");
});
