import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { ChatWorkspaceManager, runWorkspaceAgentTurn } from "../dist/node.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { trySymbolicMathAndPuzzles } from "../dist/systems-and-life.js";

test("Wave 161.1: Sherwood Number + Diffusion QA, PERT Mean + Std QA, & Audit #26 Verb Disjunction Modus Tollens", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest(
    "A mass-transfer boundary layer has mass-transfer coefficient 2 mm/s, length 10 mm, and diffusivity 0.5 mm^2/s. Sherwood number is 25.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /40/);
  assert.equal((await eng.tryResolveClarificationAsync("Sherwood number is 40"))?.report?.verdict, "UNDERSTOOD");
  assert.match(eng.tryAnswerFollowUp("What is the pure-diffusion conductance?")?.answer ?? "", /0\.05 mm\/s/);

  const engPt = new EpistemicComprehensionEngine();
  const rPt = await engPt.ingest(
    "A PERT three-point distribution has optimistic bound 2, most-likely mode 5, and pessimistic bound 14. PERT mean is 9.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rPt.verdict, "UNDERSTOOD");
  assert.match(rPt.markdownSummary, /pert mean = 6\b/i);
  assert.equal((await engPt.tryResolveClarificationAsync("PERT mean is 6"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engPt.tryAnswerFollowUp("What is the PERT standard deviation?")?.answer ?? "", /\*\*2\*\*/);

  // Live Audit #26: Transitive Action-Verb Disjunction + Conditional + Modus Tollens Elimination -> 4/4 lifted + NOT_UNDERSTOOD
  const engMt = new EpistemicComprehensionEngine();
  const rMt = await engMt.ingest(
    "Either primary inverter or backup battery powers flight bus. If primary inverter powers flight bus, bus voltage exceeds 24 V. Bus voltage does not exceed 24 V. Backup battery does not power flight bus.",
    { isKnownSymbol: () => true },
  );
  assert.equal(rMt.structuralCoverage, 1);
  assert.equal(rMt.verdict, "NOT_UNDERSTOOD");
  assert.ok(rMt.quarantinedClaims.length >= 1);
});

test("Wave 161.2: Erdos-Mordell & Hadwiger-Finsler Triangle Inequalities + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove the Erdos-Mordell inequality").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove the Erdos-Mordell inequality for an exterior point outside the triangle").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove the Hadwiger-Finsler inequality").verdict, "HARD_VERIFIED");
  assert.equal(planner.proveMathGoal("prove the Hadwiger-Finsler inequality with constant 8").verdict, "FALSIFIED");
});

test("Wave 161.3: MoveToFrontTransform -> mtf_decode_and_zero_fraction & Audit #26 Python / Symbolic Derivative / Premise Refutation", async () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `MoveToFrontTransform` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_bentley_sleator_tarjan_move_to_front");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `mtf_decode_and_zero_fraction(mtf, codes)` to MoveToFrontTransform",
    history: [
      { role: "user", text: "implement MoveToFrontTransform" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_mtf_decode_and_zero_fraction");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    ["-I", "-c", `${code}\nm = MoveToFrontTransform('abc'); assert mtf_decode_and_zero_fraction(m, m.encode('aaab'))[0] == 'aaab'`],
    { timeout: 4000 },
  );

  // Live Audit #26: Recursive symbolic differentiation (product, quotient, chain) + finite-difference check
  const d1 = trySymbolicMathAndPuzzles("differentiate x^4 * sin(x) with respect to x");
  assert.equal(d1?.route, "math:symbolic_calculus");
  assert.match(d1?.answer ?? "", /4\*x\^3\*sin\(x\) \+ x\^4\*cos\(x\)/);
  const d2 = trySymbolicMathAndPuzzles("differentiate exp(2*x) / (x^2 + 1) with respect to x");
  assert.equal(d2?.route, "math:symbolic_calculus");
  assert.match(d2?.answer ?? "", /Finite-Difference Verification/);

  // Live Audit #26: Python 3.12 PEP 709 false-premise refutation
  const fp = tryGeneralCognition("Why did Python remove list comprehensions in Python 3.12?");
  assert.equal(fp?.route, "general:false_premise_refutation");
  assert.match(fp?.answer ?? "", /PEP 709/);

  // Live Audit #26: Unbackticked `create a python script check_ver.py that prints 42 * 17 and run it`
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "dick-w161-py-"));
  try {
    const ws = new ChatWorkspaceManager(tmpDir);
    const w = await runWorkspaceAgentTurn({
      workspaces: ws,
      chatId: "pytest",
      prompt: "create a python script check_ver.py that prints 42 * 17 and run it",
    });
    assert.equal(w.handled, true);
    assert.match(w.answer ?? "", /714/);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("Wave 161.4: Linux SO_COOKIE, Microsoft Garnet Tsavorite, Google Gemma 3 & Sherwood Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `SO_COOKIE` and `bpf_get_socket_cookie`", history: [] })?.route,
    "discourse:systems_linux_so_cookie_monotonic_64bit_socket_uid",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `Microsoft Garnet` leverage `Tsavorite`?", history: [] })?.route,
    "discourse:db_microsoft_garnet_tsavorite_epoch_tiered_cache",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Google `Gemma 3` 5:1 local-global KV cache and Pan & Scan", history: [] })?.route,
    "discourse:ml_google_gemma3_5to1_local_global_kv_and_pan_scan",
  );
  const cg = tryGeneralCognition("Compute the Sherwood number for coefficient 2 mm/s, length 10 mm, and diffusivity 0.5 mm^2/s");
  assert.equal(cg?.route, "general:sherwood_mass_transfer_number");
  assert.match(cg?.answer ?? "", /\*\*40\*\*/);
});
