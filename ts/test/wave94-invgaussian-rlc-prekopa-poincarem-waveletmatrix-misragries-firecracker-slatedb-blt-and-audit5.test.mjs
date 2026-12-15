import test from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { ChatWorkspaceManager } from "../dist/workspace.js";
import { runWorkspaceAgentTurn } from "../dist/agent-loop.js";
import { decomposeGuiInstruction } from "../dist/computaco.js";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

test("Wave 94.1: Epistemic Inverse-Gaussian Variance + Mean QA & Series RLC Quality Factor Conservation", async () => {
  const eng1 = new EpistemicComprehensionEngine();
  const r1 = await eng1.ingest(
    "An inverse-Gaussian distribution has drift mean 4 and shape 8. Inverse-Gaussian variance is 14.",
    { isKnownSymbol: () => false },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.equal(r1.quarantinedClaims.length, 1);
  const fix1 = await eng1.tryResolveClarificationAsync("Inverse-Gaussian variance is 8");
  assert.equal(fix1?.report?.verdict, "UNDERSTOOD");
  const qa1 = eng1.tryAnswerFollowUp("Based on that inverse-Gaussian distribution, what is the inverse-Gaussian mean?");
  assert.equal(qa1?.route, "comprehension:admitted_inverse_gaussian_mean_query");
  assert.match(qa1?.answer ?? "", /\b4\b/);

  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "Series inductance is 10 mH. Series capacitance is 10 uF. Series resistance is 5 ohm. RLC quality factor is 12.",
    { isKnownSymbol: () => false },
  );
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  const fix2 = await eng2.tryResolveClarificationAsync("RLC quality factor is 6.3246");
  assert.equal(fix2?.report?.verdict, "UNDERSTOOD");
});

test("Wave 94.2: Prékopa-Leindler Log-Concave Inequality & Poincaré-Miranda Theorem (+ Falsifiers)", () => {
  const planner = new SoftHardProofPlanner();
  const plOk = planner.proveMathGoal("prove the Prekopa-Leindler log-concave integral inequality on R^n");
  assert.equal(plOk.verdict, "HARD_VERIFIED");
  const plBad = planner.proveMathGoal("prove the Prekopa-Leindler inequality holds for sign-changing functions without non-negativity");
  assert.equal(plBad.verdict, "FALSIFIED");

  const pmOk = planner.proveMathGoal("prove the Poincare-Miranda theorem on [-1, 1]^n");
  assert.equal(pmOk.verdict, "HARD_VERIFIED");
  const pmBad = planner.proveMathGoal("prove the Poincare-Miranda theorem on the punctured square [-1, 1]^2 minus the origin");
  assert.equal(pmBad.verdict, "FALSIFIED");
});

test("Wave 94.3: Multi-Turn WaveletMatrix -> wavelet_range_quantile & MisraGriesHeavyHitters in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "write Claude and Navarro's `WaveletMatrix` class in python with `access` and `rank`",
    history: [],
  });
  assert.equal(t1?.route, "discourse:code_claude_navarro_wavelet_matrix");
  execFileSync("python3", ["-I", "-c", t1.pythonCodeToVerify], { timeout: 4000 });

  const t2 = tryMultiTurnDiscourse({
    prompt: "now extend the WaveletMatrix with `wavelet_range_quantile(wm, l, r, k)`",
    history: [
      { role: "user", text: "write WaveletMatrix" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_wavelet_range_quantile");
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { timeout: 4000 });

  const mg = tryMultiTurnDiscourse({
    prompt: "write Misra and Gries's `MisraGriesHeavyHitters` streaming counter class in python",
    history: [],
  });
  assert.equal(mg?.route, "discourse:code_misra_gries_heavy_hitters");
  execFileSync("python3", ["-I", "-c", mg.pythonCodeToVerify], { timeout: 4000 });
});

test("Wave 94.4: AWS Firecracker, SlateDB S3 CAS LSM, Byte Latent Transformer, RLC Solver & Audit #5 Decomposition", async () => {
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "how does AWS Firecracker achieve fast MicroVM boot over KVM compared to QEMU?",
      history: [],
    })?.route,
    "discourse:systems_aws_firecracker_microvm_kvm_architecture",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "how does SlateDB run a zero-disk LSM-tree on S3 using If-None-Match CAS?",
      history: [],
    })?.route,
    "discourse:db_slatedb_s3_conditional_cas_zero_disk_lsm",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "how does LLaDA (Large Language Diffusion with mAsking) train bidirectional masked diffusion LMs and overcome the reversal curse?",
      history: [],
    })?.route,
    "discourse:ml_llada_bidirectional_masked_diffusion_lm",
  );
  const schw = tryGeneralCognition(
    "Calculate the Schwarzschild radius of a 10 solar-mass black hole",
  );
  assert.equal(schw?.route, "general:schwarzschild_event_horizon_radius");
  assert.match(schw?.answer ?? "", /29\.53/);

  const sgs = decomposeGuiInstruction("create a directory `app` and write a python script `app/healthcheck.py` that prints `{\"status\":\"ok\"}` and run it");
  assert.equal(sgs.length, 4);
  assert.match(sgs[3].command ?? "", /python3 'app\/healthcheck\.py'/);

  const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "dick-w94-"));
  try {
    const ws = new ChatWorkspaceManager(tmpRoot);
    const pyRes = await runWorkspaceAgentTurn({
      workspaces: ws,
      chatId: "w94",
      prompt: "write a python script `rover_power.py` in this workspace that prints daily watt-hours for a 120W panel over 6.5 peak sun hours and run it",
    });
    assert.equal(pyRes.handled, true);
    assert.match(pyRes.answer, /780\.0 Wh/);
  } finally {
    fs.rmSync(tmpRoot, { recursive: true, force: true });
  }
});
