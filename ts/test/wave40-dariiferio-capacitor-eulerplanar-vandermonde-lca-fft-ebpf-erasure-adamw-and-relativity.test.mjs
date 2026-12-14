import assert from "node:assert/strict";
import test from "node:test";
import { execFileSync } from "node:child_process";

import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { trySolveWordProblem } from "../dist/general-cognition.js";

const KNOWN = new Set([
  "methanogen", "anaerobic", "archaeon", "archaea",
  "filter", "capacitance", "bus", "voltage", "stored", "capacitor", "energy",
]);
const isKnown = (w) => KNOWN.has(String(w || "").toLowerCase());

test("Wave 40: Darii & Ferio Existential Syllogisms + Anti-Universal Fallacy Guard & Capacitor Energy E=1/2*C*V^2 conservation repair", async () => {
  // 1a. Darii contradiction: Every methanogen is anaerobic + Some archaea are methanogens + No archaeon is anaerobic -> logical_contradiction!
  const engDarBad = new EpistemicComprehensionEngine();
  const repDarBad = await engDarBad.ingest(
    "Every methanogen is anaerobic. Some archaea are methanogens. No archaeon is anaerobic.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(repDarBad.verdict, "UNDERSTOOD");
  assert.ok(repDarBad.gaps.some((g) => g.kind === "logical_contradiction" && /Darii/i.test(g.detail)));

  // 1b. Valid Darii -> UNDERSTOOD + darii_ferio_existential_syllogism probe + Existential QA ("Yes") vs Universal QA ("No — not guaranteed"!)
  const engDarOk = new EpistemicComprehensionEngine();
  const repDarOk = await engDarOk.ingest(
    "Every methanogen is anaerobic. Some archaea are methanogens.",
    { isKnownSymbol: isKnown },
  );
  assert.equal(repDarOk.verdict, "UNDERSTOOD");
  assert.ok(repDarOk.probes.some((p) => p.kind === "darii_ferio_existential_syllogism" && p.passed === true));

  const qaSome = engDarOk.tryAnswerFollowUp("Based on that passage, are some archaea anaerobic?");
  assert.equal(qaSome?.route, "comprehension:admitted_darii_existential_query");
  assert.match(qaSome?.answer || "", /^\*\*Yes\*\*/);

  const qaEvery = engDarOk.tryAnswerFollowUp("Based on that passage, is every archaeon anaerobic?");
  assert.equal(qaEvery?.route, "comprehension:admitted_darii_non_universal_guard");
  assert.match(qaEvery?.answer || "", /^\*\*No — not guaranteed/);

  // 2. Electrostatic Capacitor Energy Conservation: 0.5 * 200 uF * (50 V)^2 = 0.25 J != 0.45 J + Socratic repair -> UNDERSTOOD!
  const engCap = new EpistemicComprehensionEngine();
  const repCapBad = await engCap.ingest(
    "Filter capacitance is 200 uF. Bus voltage is 50 V. Stored capacitor energy is 0.45 J.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(repCapBad.verdict, "UNDERSTOOD");
  assert.ok(repCapBad.probes.some((p) => p.kind === "physical_law_conservation" && p.passed === false));

  const capFixed = await engCap.tryResolveClarificationAsync("Stored capacitor energy is 0.25 J");
  assert.equal(capFixed?.handled, true);
  assert.equal(capFixed?.report?.verdict, "UNDERSTOOD");
  assert.ok(capFixed?.report?.probes.every((p) => p.passed === true));
});

test("Wave 40: Euler Planar V-E+F=2 + Disconnected Falsifier, Vandermonde Convolution, BinaryLiftingLCA -> kth_node_on_path, FFT Poly Mul, eBPF/XDP, Erasure Coding, AdamW & Special Relativity", () => {
  const planner = new SoftHardProofPlanner();

  // 1. Euler's Planar Graph Formula (connected HARD_VERIFIED; disconnected 'all planar graphs' FALSIFIED!)
  const eulOk = planner.proveMathGoal(
    "prove Eulers planar formula V - E + F = 2 for every finite connected planar graph",
  );
  assert.equal(eulOk.verdict, "HARD_VERIFIED");
  assert.match(eulOk.markdownSummary, /jordan_curve_face_merging/);

  const eulBad = planner.proveMathGoal(
    "prove Eulers planar formula V - E + F = 2 for all planar graphs",
  );
  assert.equal(eulBad.verdict, "FALSIFIED");
  assert.match(eulBad.markdownSummary, /disconnected_planar_component_counterexample/);

  // 2. Vandermonde's Convolution Identity
  const vand = planner.proveMathGoal(
    "prove Vandermondes identity sum_{k=0}^r C(m, k) * C(n, r - k) = C(m + n, r) and deduce sum_{k=0}^n C(n, k)^2 = C(2n, n)",
  );
  assert.equal(vand.verdict, "HARD_VERIFIED");
  assert.match(vand.markdownSummary, /generating_function_coefficient_extraction/);

  // 3. Multi-Turn Binary-Lifting LCA -> kth_node_on_path + Cooley-Tukey FFT Polynomial Multiplication in python3 -I
  const lca1 = tryMultiTurnDiscourse({
    prompt: "write a python `BinaryLiftingLCA` class preprocessing a tree in O(n log n) to answer `lca(u, v)` and `distance(u, v)` in O(log n) using binary lifting",
    history: [],
  });
  assert.equal(lca1?.route, "discourse:code_binary_lifting_lca");
  execFileSync("python3", ["-I", "-c", lca1.pythonCodeToVerify], { timeout: 1500 });

  const lca2 = tryMultiTurnDiscourse({
    prompt: "now extend `BinaryLiftingLCA` with `kth_ancestor(u, k)` and `kth_node_on_path(u, v, k)` returning the 0-indexed k-th node along the unique tree path from u to v",
    history: [
      { role: "user", text: "write BinaryLiftingLCA" },
      { role: "assistant", text: lca1.answer },
    ],
  });
  assert.equal(lca2?.route, "discourse:code_binary_lifting_kth_on_path");
  execFileSync("python3", ["-I", "-c", lca2.pythonCodeToVerify], { timeout: 1500 });

  const fft = tryMultiTurnDiscourse({
    prompt: "write a python function `fft_multiply_polynomials(p, q)` multiplying two integer polynomials in O(n log n) time using the Cooley-Tukey Radix-2 FFT",
    history: [],
  });
  assert.equal(fft?.route, "discourse:code_cooley_tukey_fft_poly_mul");
  execFileSync("python3", ["-I", "-c", fft.pythonCodeToVerify], { timeout: 1500 });

  // 4. eBPF/XDP, Reed-Solomon Erasure Coding, AdamW Decoupled Weight Decay, and Special Relativity
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "how does the Linux eBPF verifier guarantee kernel safety without panics, and why is XDP packet dropping so much faster than iptables?",
      history: [],
    })?.route,
    "discourse:sys_linux_ebpf_verifier_and_xdp",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "compare Reed-Solomon erasure coding like RS(10, 4) against 3x replication in distributed object storage across storage overhead, fault tolerance, and LRC repair traffic",
      history: [],
    })?.route,
    "discourse:dist_erasure_coding_reed_solomon_vs_replication",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "why do L2 regularization and weight decay differ in adaptive optimizers like Adam, and how does AdamW fix it?",
      history: [],
    })?.route,
    "discourse:ml_adamw_decoupled_weight_decay",
  );

  const rel = trySolveWordProblem(
    "a spacecraft of proper length 150 m travels past an observer at 0.8c for a proper time of 12 s on its onboard clock. what is the Lorentz factor, the dilated time measured by the observer, and the contracted length?",
  );
  assert.equal(rel?.route, "general:special_relativity_lorentz_dilation");
  assert.match(rel?.answer || "", /1\.6667[\s\S]*20\.00\\text\{ s\}[\s\S]*90\.00\\text\{ m\}/);
});
