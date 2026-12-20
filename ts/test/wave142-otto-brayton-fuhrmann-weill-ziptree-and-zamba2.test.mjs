import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { analyzeWorkspaceOrUploadedFiles } from "../dist/uploaded-file-intelligence.js";

test("Wave 142.1: Ideal Otto Cycle + Temp-Ratio QA & Ideal Brayton Cycle + Compressor Exit Temp-Ratio QA", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest(
    "An ideal Otto cycle engine has compression ratio 8 and adiabatic index 1.4. Otto thermal efficiency is 72%.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /56\.4725%/);
  const rep1 = await eng.tryResolveClarificationAsync("Otto thermal efficiency is 56.4725%");
  assert.equal(rep1?.report?.verdict, "UNDERSTOOD");
  const qaOt = eng.tryAnswerFollowUp("What is the Otto isentropic compression temperature ratio?");
  assert.equal(qaOt?.route, "comprehension:admitted_otto_temp_ratio_query");
  assert.match(qaOt?.answer ?? "", /2\.2974/);

  const engBy = new EpistemicComprehensionEngine();
  const rBy = await engBy.ingest(
    "An ideal Brayton gas-turbine cycle operates at pressure ratio 8 with adiabatic index 1.4. Brayton thermal efficiency is 62%.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rBy.verdict, "UNDERSTOOD");
  assert.match(rBy.markdownSummary, /44\.7955%/);
  const repBy = await engBy.tryResolveClarificationAsync("Brayton thermal efficiency is 44.7955%");
  assert.equal(repBy?.report?.verdict, "UNDERSTOOD");
  const qaBy = engBy.tryAnswerFollowUp("What is the Brayton compressor exit temperature ratio?");
  assert.equal(qaBy?.route, "comprehension:admitted_brayton_temp_ratio_query");
  assert.match(qaBy?.answer ?? "", /1\.8114/);
});

test("Wave 142.2: Fuhrmann's Circle Diameter HI Theorem & Weill's Poncelet Bicentric Centroid Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Fuhrmann's circle theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Fuhrmann's circle has radius equals circumradius R for every equilateral triangle")
      .verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Weill's theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Weill's theorem that the centroid of the polygon's vertices is constant").verdict,
    "FALSIFIED",
  );
});

test("Wave 142.3: Multi-Turn Knuth DancingLinksX (Algorithm X) -> dlx_count_exact_covers in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "implement Knuth's `DancingLinksX` exact cover Algorithm X in Python",
    history: [],
  });
  assert.equal(t1?.route, "discourse:code_knuth_dancing_links_dlx");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `dlx_count_exact_covers(dlx)` to DancingLinksX",
    history: [
      { role: "user", text: "implement DancingLinksX" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_dlx_count_exact_covers");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    [
      "-I",
      "-c",
      `${code}\ndlx = DancingLinksX(4)\ndlx.add_row(0, [0, 1]); dlx.add_row(1, [2, 3]); dlx.add_row(2, [0, 2]); dlx.add_row(3, [1, 3])\nassert dlx_count_exact_covers(dlx) == 2`,
    ],
    { timeout: 4000 },
  );
});

test("Wave 142.4: Linux RWF_NOAPPEND, Chroma Distributed Blockfile S3, Zamba2/Bamba Hybrids & Otto/Brayton Direct Solvers", () => {
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "explain Linux `RWF_NOAPPEND` positional pwritev2 on O_APPEND files",
      history: [],
    })?.route,
    "discourse:systems_linux_rwf_noappend_positional_pwrite_fix",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "how does `Chroma` distributed LogService, Compactor, and Blockfile run on object storage?",
      history: [],
    })?.route,
    "discourse:db_chroma_distributed_wal_compactor_blockfile_s3",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "explain `Zamba2` weight-shared attention and `Bamba` Mamba-2 hybrids",
      history: [],
    })?.route,
    "discourse:ml_zamba2_shared_lora_attention_and_bamba_mamba2_hybrids",
  );
  const cgO = tryGeneralCognition(
    "For an Otto cycle with compression ratio 8 and adiabatic index 1.4, compute thermal efficiency",
  );
  assert.equal(cgO?.route, "general:otto_cycle_thermal_efficiency");
  assert.match(cgO?.answer ?? "", /56\.47/);
  const cgB = tryGeneralCognition(
    "For a Brayton cycle with pressure ratio 8 and adiabatic index 1.4, compute thermal efficiency",
  );
  assert.equal(cgB?.route, "general:brayton_cycle_thermal_efficiency");
  assert.match(cgB?.answer ?? "", /44\.80/);

  // Live Audit #22 regressions: .3d.tsx position/rotation inspection, concrete task-list triage, & AWS full-jitter backoff
  const fi3d = analyzeWorkspaceOrUploadedFiles({
    prompt: "what parts and coordinates are in cell.3d.tsx?",
    newlyUploadedFiles: [],
    workspaceTextFiles: [
      {
        path: "cell.3d.tsx",
        content:
          'export default () => (\n  <assembly name="cell">\n    <cylinder id="p1" name="Base Cylinder" position={[0, 0, 0]} size={[14, 16, 14]} color="#fbbf24" />\n    <sphere id="p2" name="Camera Mast" position={[0.4, 0.8, -0.2]} size={[9, 9, 9]} rotation={[0, 1.57, 0]} color="#22c55e" />\n  </assembly>\n);\n',
      },
    ],
  });
  assert.equal(fi3d?.route, "file_intel:3d_tsx_inspect");
  assert.match(fi3d?.answer ?? "", /pos `\[0\.4, 0\.8, -0\.2\]`[\s\S]*rot `\[0, 1\.57, 0\]`/);

  const triage = tryGeneralCognition(
    "help me prioritize: we still have motor thermal throttling, flaky websocket reconnects, and landing page animations left before Friday",
  );
  assert.equal(triage?.route, "general:prioritization_protocol");
  assert.match(triage?.answer ?? "", /1\. \*\*motor thermal throttling\*\*[\s\S]*2\. \*\*flaky websocket reconnects\*\*[\s\S]*3\. \*\*landing page animations\*\*/);

  const bj1 = tryMultiTurnDiscourse({
    prompt: "write a Python function `exponential_backoff_jitter(attempt, base=0.25, cap=16.0)` implementing AWS full jitter",
    history: [],
  });
  assert.equal(bj1?.route, "discourse:code_aws_exponential_backoff_full_jitter");
  const bj2 = tryMultiTurnDiscourse({
    prompt: "extend it with `decorrelated_jitter_stream(steps, base=0.25, cap=16.0, seed=42)`",
    history: [
      { role: "user", text: "implement exponential_backoff_jitter" },
      { role: "assistant", text: bj1.answer },
    ],
  });
  assert.equal(bj2?.route, "discourse:code_multiturn_decorrelated_jitter_stream");
  const bjCode = /```python\n([\s\S]*?)```/.exec(bj2?.answer ?? "")[1];
  execFileSync(
    "python3",
    ["-I", "-c", `${bjCode}\nseq = decorrelated_jitter_stream(8, 0.25, 16.0, 9)\nassert len(seq) == 8 and all(0.25 <= v <= 16.0 for v in seq)`],
    { timeout: 4000 },
  );
});
