import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { runWorkspaceAgentTurn } from "../dist/agent-loop.js";
import { decomposeGuiInstruction } from "../dist/computaco.js";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { ChatWorkspaceManager } from "../dist/workspace.js";

test("Wave 110.1: Sujatha Mean + Variance QA & AC Josephson Junction Frequency Conservation", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest("A Sujatha distribution has rate 2. Sujatha mean is 1.4.", {
    isKnownSymbol: () => true,
  });
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /0\.875/);

  const rep1 = await eng.tryResolveClarificationAsync("Sujatha mean is 0.875");
  assert.equal(rep1?.report?.verdict, "UNDERSTOOD");

  const qa1 = eng.tryAnswerFollowUp("Based on that Sujatha distribution, what is the Sujatha variance?");
  assert.equal(qa1?.handled, true);
  assert.equal(qa1?.route, "comprehension:admitted_sujatha_variance_query");
  assert.match(qa1?.answer ?? "", /0\.6094/);

  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest("A superconducting Josephson junction is biased at 0.5 mV. Josephson frequency is 310 GHz.", {
    isKnownSymbol: () => true,
  });
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  assert.match(r2.markdownSummary, /241\.8 GHz/);
  const rep2 = await eng2.tryResolveClarificationAsync("Josephson frequency is 241.8 GHz");
  assert.equal(rep2?.report?.verdict, "UNDERSTOOD");
});

test("Wave 110.2: Gordan Theorem of the Alternative & Landau Tournament Score-Sequence Proofs + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();

  const gOk = planner.proveMathGoal("prove Gordan's theorem of the alternative for homogeneous linear systems");
  assert.equal(gOk.verdict, "HARD_VERIFIED");
  assert.match(gOk.markdownSummary, /Δ_\{n−1\}/);

  const gBad = planner.proveMathGoal(
    "prove Gordan's theorem holds with non-strict inequality A^T y >= 0 and y != 0",
  );
  assert.equal(gBad.verdict, "FALSIFIED");
  assert.match(gBad.markdownSummary, /\[\[1, 0\], \[0, 0\]\]/);

  const lOk = planner.proveMathGoal("prove Landau's theorem characterizing tournament score sequences");
  assert.equal(lOk.verdict, "HARD_VERIFIED");
  assert.match(lOk.markdownSummary, /64 4-vertex tournaments/i);

  const lBad = planner.proveMathGoal(
    "prove by Landau's theorem that (0, 0, 3, 3) is a valid tournament score sequence",
  );
  assert.equal(lBad.verdict, "FALSIFIED");
  assert.match(lBad.markdownSummary, /s₁ \+ s₂ ≥ C\(2, 2\) = 1/);
});

test("Wave 110.3: Multi-Turn Huet TreeZipper -> zipper_preorder_map, uretprobe, GreptimeDB, EAGLE-3 & Josephson Solver", () => {
  const z1 = tryMultiTurnDiscourse({
    prompt: "implement Gerard Huet's functional `TreeZipper` in python with down, right, up, and replace_val",
    history: [],
  });
  assert.equal(z1?.handled, true);
  assert.equal(z1?.route, "discourse:code_huet_functional_tree_zipper");
  execFileSync("python3", ["-I", "-c", z1.pythonCodeToVerify], { timeout: 3000 });

  const z2 = tryMultiTurnDiscourse({
    prompt: "now extend TreeZipper with `zipper_preorder_map(z, fn)` transforming only the focused subtree",
    history: [
      { role: "user", text: "implement TreeZipper in python" },
      { role: "assistant", text: z1.answer },
    ],
  });
  assert.equal(z2?.handled, true);
  assert.equal(z2?.route, "discourse:code_multiturn_zipper_preorder_map");
  execFileSync("python3", ["-I", "-c", z2.pythonCodeToVerify], { timeout: 3000 });

  const ur = tryMultiTurnDiscourse({
    prompt: "how does Linux sys_uretprobe in Linux 6.11 replace int3 breakpoint traps on function return?",
    history: [],
  });
  assert.equal(ur?.route, "discourse:systems_linux_uretprobe_syscall_vs_int3");

  const gt = tryMultiTurnDiscourse({
    prompt: "how does GreptimeDB unify metrics and logs using Mito2 object-storage SSTs and Apache Puffin indexes?",
    history: [],
  });
  assert.equal(gt?.route, "discourse:db_greptimedb_mito2_object_storage_and_puffin_index");

  const eg = tryMultiTurnDiscourse({
    prompt: "how does EAGLE-3 eliminate the feature-regression bottleneck using Training-Time Test and multi-layer fusion?",
    history: [],
  });
  assert.equal(eg?.route, "discourse:ml_eagle3_training_time_test_speculative_decoding");

  const js = tryGeneralCognition(
    "Calculate the AC Josephson oscillation frequency of a superconducting junction biased at 0.5 mV",
  );
  assert.equal(js?.route, "general:josephson_junction_frequency");
  assert.match(js?.answer ?? "", /241\.80\\text\{ GHz\}/);
});

test("Wave 110.4 (Audit #13 Regressions): Compound EDA Add+Remove, Checklist Named Toggle+Append, SVG Co-Edit Isolation, 2x2 Linear Target Expr, Cross-Unit Head-Noun Bound, Multi-Line writeToFile & Voltage Divider", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "dick-audit13-"));
  try {
    const ws = new ChatWorkspaceManager(tmpDir);
    const chatId = "audit13_unit";

    await runWorkspaceAgentTurn({
      chatId,
      prompt: "create a schematic sensor_front_end.eda.json with an ESP32 MCU, a 10k pullup resistor R1, and an I2C temperature sensor",
      workspaces: ws,
    });
    const eda2 = await runWorkspaceAgentTurn({
      chatId,
      prompt: "in sensor_front_end.eda.json add a 100nF decoupling capacitor C1 and remove R1",
      workspaces: ws,
      activeFile: "sensor_front_end.eda.json",
    });
    assert.match(eda2.answer, /Removed \*\*R1[\s\S]*added \*\*C1/i);

    await runWorkspaceAgentTurn({
      chatId,
      prompt: "create a checklist preflight.md with items: Calibrate IMU, Test CAN bus, Verify E-stop",
      workspaces: ws,
    });
    const chk2 = await runWorkspaceAgentTurn({
      chatId,
      prompt: "mark Calibrate IMU as done in preflight.md and add Check battery cell balance",
      workspaces: ws,
      activeFile: "preflight.md",
    });
    assert.equal(chk2.focusedFile, "preflight.md");
    assert.match(chk2.answer, /1\/4 complete/);

    await runWorkspaceAgentTurn({
      chatId,
      prompt: "create an svg diagram block_diagram.svg with a blue rectangle labeled MCU and a green circle labeled Lidar",
      workspaces: ws,
    });
    const svg2 = await runWorkspaceAgentTurn({
      chatId,
      prompt: "add an orange rectangle labeled Motor Driver to block_diagram.svg",
      workspaces: ws,
      activeFile: "block_diagram.svg",
    });
    assert.equal(svg2.focusedFile, "block_diagram.svg");
    assert.match(ws.readFile(chatId, "block_diagram.svg").content, /Motor Driver/);

    const lin = tryGeneralCognition("If x + y = 14 and x - y = 4, what is x * y?");
    assert.equal(lin?.route, "math:linear_system_2x2");
    assert.match(lin?.answer ?? "", /\*\*x \* y = 45\*\*/);

    const vd = tryGeneralCognition(
      "What is the voltage divider output Vout when Vin = 12 V, R_top = 30 kohm, and R_bottom = 10 kohm?",
    );
    assert.equal(vd?.route, "general:resistive_voltage_divider");
    assert.match(vd?.answer ?? "", /3\\text\{ V\}/);

    const eng = new EpistemicComprehensionEngine();
    const rBad = await eng.ingest("Maximum bus current is 12 A. The servo bus operates at 14500 mA.", {
      isKnownSymbol: () => true,
    });
    assert.notEqual(rBad.verdict, "UNDERSTOOD");
    const rOk = await eng.tryResolveClarificationAsync("The servo bus operates at 8500 mA.");
    assert.equal(rOk?.report?.verdict, "UNDERSTOOD");

    const planner = new SoftHardProofPlanner();
    assert.equal(
      planner.proveMathGoal("Prove or disprove: every continuous bijection from [0, 1) onto the unit circle S^1 is a homeomorphism.").verdict,
      "FALSIFIED",
    );
    assert.equal(
      planner.proveMathGoal("Prove or disprove: every connected bipartite graph with equal part sizes |L| = |R| >= 2 has a perfect matching.").verdict,
      "FALSIFIED",
    );

    const sgs = decomposeGuiInstruction("write 'item,qty\\nbolt,12\\nnut,18\\n' to /tmp/parts.csv");
    const shellSg = sgs.find((g) => g.kind === "shell_command");
    assert.match(shellSg?.command ?? "", /base64 -d/);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});
