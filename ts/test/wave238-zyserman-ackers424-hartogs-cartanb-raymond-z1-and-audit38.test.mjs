import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { trySymbolicMathAndPuzzles } from "../dist/systems-and-life.js";

test("Wave 238.1 (424 UNIQUE EPISTEMIC FAMILIES & 916TH TS TEST!!): Zyserman Sheet Flow (#423) & Ackers-White (#424)", async () => {
  const engZy = new EpistemicComprehensionEngine();
  const rZy = await engZy.ingest(
    "A sheet-flow Zyserman wave boundary layer has Shields mobility number 1.045. Zyserman bed concentration is 0.42.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rZy.verdict, "UNDERSTOOD");
  assert.match(rZy.markdownSummary, /0\.1924/);
  assert.equal(
    (await engZy.tryResolveClarificationAsync("Zyserman bed concentration is 0.1924"))?.report?.verdict,
    "UNDERSTOOD",
  );
  assert.match(engZy.tryAnswerFollowUp("What is the Zyserman excess Shields mobility?")?.answer ?? "", /\*\*1\*\*/);

  const engAc = new EpistemicComprehensionEngine();
  const rAc = await engAc.ingest(
    "A coarse-bed Ackers alluvial channel has sediment mobility number 0.54, critical mobility threshold 0.18, Ackers coefficient 0.025, and Ackers exponent 3. Ackers transport parameter is 0.75.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rAc.verdict, "UNDERSTOOD");
  assert.match(rAc.markdownSummary, /0\.2/);
  assert.equal((await engAc.tryResolveClarificationAsync("Ackers transport parameter is 0.2"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engAc.tryAnswerFollowUp("What is the Ackers excess mobility ratio?")?.answer ?? "", /\*\*2\*\*/);
});

test("Wave 238.2: Hartogs's Extension Theorem & Cartan's Theorem B on Stein Manifolds + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Hartogs's holomorphic extension theorem in dimension n >= 2").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Hartogs's extension theorem in complex dimension 1").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Cartan's Theorem B on Stein manifolds").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Cartan's Theorem B holds on punctured C^2").verdict,
    "FALSIFIED",
  );
});

test("Wave 238.3: Multi-Turn RaymondTreeTokenMutex -> verify_raymond_logarithmic_tree_mutex in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `RaymondTreeTokenMutex` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_raymond_1989_spanning_tree_logarithmic_token_mutex");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_raymond_logarithmic_tree_mutex()` to RaymondTreeTokenMutex",
    history: [
      { role: "user", text: "implement RaymondTreeTokenMutex" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_raymond_tree_pointer_reversal_mutex_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_raymond_logarithmic_tree_mutex() is True`], { timeout: 4000 });
});

test("Wave 238.4: PR_SET_CPUID, auth_delay, Z1 Test-Time Scaling, Zyserman/Ackers & Audit #38 Triple-Integral / SVD / Fourier-Series", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `PR_SET_CPUID` trapping CPUID with SIGSEGV for live migration", history: [] })?.route,
    "discourse:systems_linux_pr_set_cpuid_msr_misc_features_enables_sigsegv_virtualization",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `auth_delay` throttle password brute-force attacks?", history: [] })?.route,
    "discourse:db_postgres_auth_delay_clientauthentication_hook_bruteforce_throttling",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `Z1` Efficient Test-Time Scaling with Code and shifted thinking tokens", history: [] })
      ?.route,
    "discourse:ml_z1_efficient_test_time_scaling_code_trajectory_pruning_shifted_thinking",
  );
  const zy = tryGeneralCognition("Compute Zyserman bed concentration for Shields number 1.045");
  assert.equal(zy?.route, "general:zyserman_bed_concentration");
  assert.match(zy?.answer ?? "", /\*\*0\.1924\*\*/);
  const ac = tryGeneralCognition(
    "Compute Ackers transport parameter for mobility number 0.54, threshold 0.18, coefficient 0.025, and exponent 3",
  );
  assert.equal(ac?.route, "general:ackers_white_transport");
  assert.match(ac?.answer ?? "", /\*\*0\.2\*\*/);

  // Live Audit #38: 3D Triple Volume Integral (ball + box), Thin SVD + Condition Number, & Fourier Series + Bessel-Parseval Energy
  const trpBall = trySymbolicMathAndPuzzles("compute the triple integral of x^2 + y^2 + z^2 over the ball x^2 + y^2 + z^2 <= 4");
  assert.equal(trpBall?.route, "math:triple_integral_3d");
  assert.match(trpBall?.answer ?? "", /\(128\/5\)\*pi/);

  const trpBox = trySymbolicMathAndPuzzles("compute the triple integral of x * y * z over [0, 2] x [0, 2] x [0, 2]");
  assert.equal(trpBox?.route, "math:triple_integral_3d");
  assert.match(trpBox?.answer ?? "", /\*\*8\*\*/);

  const svd = trySymbolicMathAndPuzzles("compute the SVD and singular values of [[3, 2, 2], [2, 3, -2]]");
  assert.equal(svd?.route, "math:svd_decomposition");
  assert.match(svd?.answer ?? "", /\[5,\s*3\]/);
  assert.match(svd?.answer ?? "", /5\/3/);

  const fs = trySymbolicMathAndPuzzles("compute the first 3 Fourier series coefficients of f(x) = x^2 on [-pi, pi]");
  assert.equal(fs?.route, "math:fourier_series_coefficients");
  assert.match(fs?.answer ?? "", /\(1\/3\)\*pi\^2/);
  assert.match(fs?.answer ?? "", /-4\/9/);
});
