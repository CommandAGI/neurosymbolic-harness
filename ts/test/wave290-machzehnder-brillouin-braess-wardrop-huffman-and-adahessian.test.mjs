import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 290.1 (WAVE 290 MILESTONE!!): Mach-Zehnder Phase (#527) & Brillouin Frequency Shift (#528)", async () => {
  const engMz = new EpistemicComprehensionEngine();
  const rMz = await engMz.ingest(
    "A balanced Mach-Zehnder silicon-photonics interferometer has two-pi constant 6.28, arm index imbalance 0.005, active arm length 100 um, and carrier wavelength 1.57 um. Mach-Zehnder phase differential is 3.4.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rMz.verdict, "UNDERSTOOD");
  assert.match(rMz.markdownSummary, /\b2\b/);
  assert.equal((await engMz.tryResolveClarificationAsync("Mach-Zehnder phase differential is 2"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engMz.tryAnswerFollowUp("What is the Mach-Zehnder optical path difference?")?.answer ?? "", /\*\*0\.5 um\*\*/);

  const engBr = new EpistemicComprehensionEngine();
  const rBr = await engBr.ingest(
    "A stimulated Brillouin single-mode silica fiber has effective refractive index 1.45, longitudinal acoustic velocity 6 km/s, and pump wavelength 1.45 um. Brillouin frequency shift is 17.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rBr.verdict, "UNDERSTOOD");
  assert.match(rBr.markdownSummary, /12/);
  assert.equal((await engBr.tryResolveClarificationAsync("Brillouin frequency shift is 12"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engBr.tryAnswerFollowUp("What is the Brillouin acoustic grating period?")?.answer ?? "", /\*\*0\.5 um\*\*/);
});

test("Wave 290.2: Braess's Routing Paradox & Wardrop-Beckmann Convex Potential Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(
    planner.proveMathGoal("prove Braess's paradox theorem in selfish network routing").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Braess's paradox occurs in series-parallel single-commodity networks").verdict,
    "FALSIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Wardrop's user-equilibrium potential theorem").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Wardrop's user-equilibrium theorem holds for decreasing economies-of-scale edge latencies").verdict,
    "FALSIFIED",
  );
});

test("Wave 290.3: Multi-Turn HuffmanCanonicalCoder -> verify_huffman_kraft_equality_and_shannon_bound in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `HuffmanCanonicalCoder` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_huffman_optimal_prefix_free_codebook");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_huffman_kraft_equality_and_shannon_bound()` to HuffmanCanonicalCoder",
    history: [
      { role: "user", text: "implement HuffmanCanonicalCoder" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_huffman_kraft_shannon_sandwich_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_huffman_kraft_equality_and_shannon_bound() is True`], { timeout: 4000 });
});

test("Wave 290.4: tcp_fastopen_blackhole_timeout, PostgreSQL ssl_min_protocol_version, AdaHessian & Direct Calculators", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does Linux `tcp_fastopen_blackhole_timeout` detect middleboxes dropping TFO SYN data?", history: [] })?.route,
    "discourse:systems_linux_tcp_fastopen_blackhole_timeout_tfo_syn_data_fallback",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `ssl_min_protocol_version` harden SCRAM channel binding?", history: [] })?.route,
    "discourse:db_postgres_ssl_min_protocol_version_tls13_0rtt_channel_binding",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `AdaHessian` estimate diagonal curvature via Hutchinson Rademacher probes?", history: [] })?.route,
    "discourse:ml_adahessian_hutchinson_rademacher_spatial_diagonal_hessian",
  );
  const mz = tryGeneralCognition(
    "Compute Mach-Zehnder phase differential for two-pi constant 6.28, index imbalance 0.005, arm length 100 um, and wavelength 1.57 um",
  );
  assert.equal(mz?.route, "general:mach_zehnder_phase_differential");
  assert.match(mz?.answer ?? "", /\*\*2 rad\*\*/);
  const br = tryGeneralCognition(
    "Compute Brillouin frequency shift for refractive index 1.45, acoustic velocity 6 km/s, and pump wavelength 1.45 um",
  );
  assert.equal(br?.route, "general:brillouin_frequency_shift");
  assert.match(br?.answer ?? "", /\*\*12 GHz\*\*/);
});
