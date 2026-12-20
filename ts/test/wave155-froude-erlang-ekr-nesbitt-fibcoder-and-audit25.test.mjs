import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { resolveEpisodicMemory } from "../dist/episodic-memory.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { ChatWorkspaceManager, runWorkspaceAgentTurn } from "../dist/node.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { trySymbolicMathAndPuzzles } from "../dist/systems-and-life.js";
import { analyzeWorkspaceOrUploadedFiles } from "../dist/uploaded-file-intelligence.js";

test("Wave 155.1: Froude Number + Wave Celerity QA, Erlang Mean + CV QA, & Audit #25 Vis-Viva Natural Phrasing", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest("An open-channel flow has flow speed 14 m/s and hydraulic depth 5 m. Froude number is 3.5.", {
    isKnownSymbol: () => true,
  });
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /froude number = 2\b/i);
  assert.equal((await eng.tryResolveClarificationAsync("Froude number is 2"))?.report?.verdict, "UNDERSTOOD");
  const qaFr = eng.tryAnswerFollowUp("What is the shallow-water gravity wave speed?");
  assert.equal(qaFr?.route, "comprehension:admitted_froude_wave_celerity_query");
  assert.match(qaFr?.answer ?? "", /7 m\/s \(supercritical\)/);

  const engEr = new EpistemicComprehensionEngine();
  const rEr = await engEr.ingest(
    "An Erlang waiting-time distribution has shape 4 stages and rate 2 1/s. Erlang mean is 5 s.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rEr.verdict, "UNDERSTOOD");
  assert.match(rEr.markdownSummary, /2 s/);
  assert.equal((await engEr.tryResolveClarificationAsync("Erlang mean is 2 s"))?.report?.verdict, "UNDERSTOOD");
  const qaEr = engEr.tryAnswerFollowUp("What is the Erlang coefficient of variation?");
  assert.equal(qaEr?.route, "comprehension:admitted_erlang_cv_query");
  assert.match(qaEr?.answer ?? "", /0\.5/);

  // Live Audit #25: Vis-Viva km3/s2 + "Orbital velocity" natural phrasing & Socratic repair
  const engVv = new EpistemicComprehensionEngine();
  const rVv = await engVv.ingest(
    "A spacecraft orbit has gravitational parameter 398600.4418 km3/s2, radial distance 7000 km, and semi-major axis 7000 km. Orbital velocity is 9.2 km/s.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rVv.verdict, "UNDERSTOOD");
  assert.equal(rVv.symbolGroundingRate, 1);
  assert.equal((await engVv.tryResolveClarificationAsync("Orbital velocity is 7.5461 km/s"))?.report?.verdict, "UNDERSTOOD");
});

test("Wave 155.2: Erdos-Ko-Rado Intersecting Family Theorem & Nesbitt's Cyclic Inequality + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove the Erdos-Ko-Rado theorem").verdict, "HARD_VERIFIED");
  assert.equal(planner.proveMathGoal("prove the Erdos-Ko-Rado theorem for n = 5, k = 3").verdict, "FALSIFIED");
  assert.equal(planner.proveMathGoal("prove Nesbitt's inequality").verdict, "HARD_VERIFIED");
  assert.equal(planner.proveMathGoal("prove Nesbitt's inequality for negative real numbers").verdict, "FALSIFIED");
});

test("Wave 155.3: FibonacciZeckendorfCoder -> fib_stream_decode & Audit #25 .env / Normal CDF / Episodic Memory Revision", async () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `FibonacciZeckendorfCoder` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_fibonacci_zeckendorf_prefix_coder");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `fib_stream_decode(coder, bit_stream)` to FibonacciZeckendorfCoder",
    history: [
      { role: "user", text: "implement FibonacciZeckendorfCoder" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_fib_stream_decode");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    ["-I", "-c", `${code}\nc = FibonacciZeckendorfCoder(); assert fib_stream_decode(c, ''.join(c.encode_int(x) for x in [2, 9, 21])) == [2, 9, 21]`],
    { timeout: 4000 },
  );

  // Live Audit #25: Gaussian Normal(100, 15^2) CDF & two-sided interval
  const g1 = trySymbolicMathAndPuzzles("For X ~ Normal(100, 15^2), what is P(X <= 130)?");
  assert.equal(g1?.route, "math:normal_gaussian_cdf");
  assert.match(g1?.answer ?? "", /0\.97725/);
  const g2 = trySymbolicMathAndPuzzles("For X ~ Normal(100, 15^2), what is P(85 <= X <= 115)?");
  assert.equal(g2?.route, "math:normal_gaussian_cdf");
  assert.match(g2?.answer ?? "", /0\.682689/);

  // Live Audit #25: EpisodicMemory fact store -> belief revision -> derived per-unit arithmetic
  const m1 = resolveEpisodicMemory(
    "Remember that our staging cluster runs in us-west-2 on 12 ARM64 nodes with a $4,800 monthly budget.",
    [],
  );
  assert.equal(m1.route, "episodic_memory:fact_store");
  const m2 = resolveEpisodicMemory(
    "Actually update that: our staging cluster runs on 16 ARM64 nodes with a $5,600 monthly budget.",
    [
      { role: "user", text: "Remember that our staging cluster runs in us-west-2 on 12 ARM64 nodes with a $4,800 monthly budget." },
      { role: "assistant", text: m1.directAnswer },
    ],
  );
  assert.equal(m2.route, "episodic_memory:fact_update");
  const m3 = resolveEpisodicMemory("What is the per-node monthly cost of our staging cluster?", [
    { role: "user", text: "Remember that our staging cluster runs in us-west-2 on 12 ARM64 nodes with a $4,800 monthly budget." },
    { role: "assistant", text: m1.directAnswer },
    { role: "user", text: "Actually update that: our staging cluster runs on 16 ARM64 nodes with a $5,600 monthly budget." },
    { role: "assistant", text: m2.directAnswer },
  ]);
  assert.equal(m3.route, "episodic_memory:derived_fact_arithmetic");
  assert.match(m3.directAnswer ?? "", /\$350 per node[\s\S]*updated from \$4,800 \/ 12 nodes = \$400 per node/);

  // Live Audit #25: Dotfile `.env` workspace creation, update, and inspection
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "dick-w155-env-"));
  try {
    const ws = new ChatWorkspaceManager(tmpDir);
    const w1 = await runWorkspaceAgentTurn({
      workspaces: ws,
      chatId: "envtest",
      prompt: "create .env with PORT=8080 and LOG_LEVEL=info",
    });
    assert.equal(w1.handled, true);
    assert.deepEqual(w1.touchedFiles, [".env"]);
    const w2 = await runWorkspaceAgentTurn({
      workspaces: ws,
      chatId: "envtest",
      prompt: "set LOG_LEVEL to debug in .env",
      activeFile: ".env",
    });
    assert.equal(w2.handled, true);
    const envContent = ws.readFile("envtest", ".env")?.content ?? "";
    assert.match(envContent, /PORT=8080[\s\S]*LOG_LEVEL=debug/);
    const insp = analyzeWorkspaceOrUploadedFiles({
      prompt: "what is in .env?",
      newlyUploadedFiles: [],
      workspaceTextFiles: [{ path: ".env", content: envContent }],
    });
    assert.equal(insp?.route, "file_intel:yaml_config_inspect");
    assert.match(insp?.answer ?? "", /LOG_LEVEL[\s\S]*debug/);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("Wave 155.4: Linux SO_INCOMING_CPU, Oxia Sharded Metadata, Google SigLIP 2 & Froude Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `SO_INCOMING_CPU` socket steering", history: [] })?.route,
    "discourse:systems_linux_so_incoming_cpu_numa_locality",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `Oxia` replace ZooKeeper metadata coordination?", history: [] })?.route,
    "discourse:db_oxia_sharded_linearizable_metadata_coordination",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Google `SigLIP 2` LocCa and NaFlex pretraining", history: [] })?.route,
    "discourse:ml_siglip2_locca_self_distillation_naflex_vlm",
  );
  const cg = tryGeneralCognition("Compute the Froude number for flow speed 14 m/s and depth 5 m");
  assert.equal(cg?.route, "general:open_channel_froude_and_hydraulic_jump");
  assert.match(cg?.answer ?? "", /1\.9993[\s\S]*Supercritical/);
});
