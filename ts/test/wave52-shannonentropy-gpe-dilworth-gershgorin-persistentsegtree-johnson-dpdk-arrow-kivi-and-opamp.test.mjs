import assert from "node:assert/strict";
import test from "node:test";
import { execFileSync } from "node:child_process";

import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { trySolveWordProblem } from "../dist/general-cognition.js";

const isKnown = () => true;

test("Wave 52.1: Epistemic Shannon Discrete Entropy Reconciliation + QA & Gravitational Potential Energy U=m*g*h Conservation", async () => {
  const eng1 = new EpistemicComprehensionEngine();
  const r1 = await eng1.ingest(
    "Symbol A occurs with probability 50%. Symbol B occurs with probability 25%. Symbol C occurs with probability 25%. Shannon entropy is 1.9 bits.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.ok(r1.gaps.some((g) => g.kind === "quantitative_inconsistency" && /1\.5\s*bits/i.test(g.detail)));
  assert.ok(r1.probes.some((p) => p.kind === "shannon_entropy_reconciliation" && p.passed === false));

  const fix1 = await eng1.tryResolveClarificationAsync("Shannon entropy is 1.5 bits");
  assert.equal(fix1?.handled, true);
  assert.equal(fix1?.report?.verdict, "UNDERSTOOD");
  assert.ok(fix1?.report?.probes.some((p) => p.kind === "shannon_entropy_reconciliation" && p.passed === true));

  const qa1 = eng1.tryAnswerFollowUp("Based on that symbol distribution, what is the Shannon entropy?");
  assert.equal(qa1?.route, "comprehension:admitted_shannon_entropy_query");
  assert.match(qa1?.answer || "", /^\*\*1\.5 bits\*\*/);

  const engGpe = new EpistemicComprehensionEngine();
  const rGpe = await engGpe.ingest(
    "Payload mass is 10 kg. Elevation height is 20 m. Gravitational potential energy is 2500 J.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(rGpe.verdict, "UNDERSTOOD");
  assert.ok(rGpe.gaps.some((g) => g.kind === "quantitative_inconsistency" && /1962\s*J/i.test(g.detail)));

  const fixGpe = await engGpe.tryResolveClarificationAsync("Gravitational potential energy is 1962 J");
  assert.equal(fixGpe?.handled, true);
  assert.equal(fixGpe?.report?.verdict, "UNDERSTOOD");
});

test("Wave 52.2: ProofPlanner — Dilworth's Theorem & Gershgorin's Circle Theorem (+ Falsifiers)", () => {
  const planner = new SoftHardProofPlanner();

  const dilOk = planner.proveMathGoal("Prove Dilworth's theorem on chain decomposition of a finite poset.");
  assert.equal(dilOk.verdict, "HARD_VERIFIED");
  assert.match(dilOk.markdownSummary, /Fulkerson[\s\S]*Kőnig/i);

  const dilBad = planner.proveMathGoal("Prove Dilworth's theorem holds on every non-transitive reflexive antisymmetric relation.");
  assert.equal(dilBad.verdict, "FALSIFIED");
  assert.match(dilBad.markdownSummary, /T_3/);

  const gershOk = planner.proveMathGoal("Prove Gershgorin's circle theorem for complex matrix eigenvalues.");
  assert.equal(gershOk.verdict, "HARD_VERIFIED");
  assert.match(gershOk.markdownSummary, /Levy–Desplanques[\s\S]*6,090/);

  const gershBad = planner.proveMathGoal("Prove Gershgorin's circle theorem implies every Gershgorin disc contains at least one eigenvalue.");
  assert.equal(gershBad.verdict, "FALSIFIED");
  assert.match(gershBad.markdownSummary, /ZERO eigenvalues/);
});

test("Wave 52.3: Multi-Turn PersistentSegmentTree -> kth_smallest_in_subarray & Johnson APSP executed in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "Write a Python class `PersistentSegmentTree` supporting path-copying `update(version, idx, new_val)` and `range_sum(version, ql, qr)`.",
    history: [],
  });
  assert.ok(t1 && t1.handled && t1.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", t1.pythonCodeToVerify], { timeout: 4000 });

  const t2 = tryMultiTurnDiscourse({
    prompt: "Now extend it with `kth_smallest_in_subarray(arr, l, r, k)` returning the k-th smallest element in `arr[l..r]`.",
    history: [
      { role: "user", text: "Write PersistentSegmentTree" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2 && t2.handled && t2.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { timeout: 4000 });

  const john = tryMultiTurnDiscourse({
    prompt: "Write a Python function `johnson_all_pairs_shortest_paths(n, edges)` handling negative edge weights and detecting negative cycles.",
    history: [],
  });
  assert.ok(john && john.handled && john.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", john.pythonCodeToVerify], { timeout: 4000 });
});

test("Wave 52.4: DPDK PMD/VFIO/HugePages, Apache Arrow Flight, KIVI 2-Bit KV Quantization & Ideal Op-Amp Solver", () => {
  const dpdk = tryMultiTurnDiscourse({
    prompt: "How does DPDK achieve multi-Mpps packet processing via Poll-Mode Drivers (PMD), VFIO DMA, and HugePages compared to the Linux kernel sk_buff stack?",
    history: [],
  });
  assert.ok(dpdk && dpdk.handled);
  assert.match(dpdk.answer, /Poll-Mode Drivers[\s\S]*VFIO[\s\S]*HugePages/i);

  const arrow = tryMultiTurnDiscourse({
    prompt: "How do Apache Arrow zero-copy IPC memory buffers and Arrow Flight eliminate JSON and Protobuf row serialization overhead?",
    history: [],
  });
  assert.ok(arrow && arrow.handled);
  assert.match(arrow.answer, /validity bitmap[\s\S]*Arrow Flight/i);

  const kivi = tryMultiTurnDiscourse({
    prompt: "Why does KIVI 2-bit KV-cache quantization quantize Key tensors per-channel and Value tensors per-token?",
    history: [],
  });
  assert.ok(kivi && kivi.handled);
  assert.match(kivi.answer, /fixed-channel outliers[\s\S]*FP16 residual/i);

  const opamp = trySolveWordProblem(
    "An ideal inverting op-amp has feedback resistor Rf = 100 kΩ, input resistor Rin = 10 kΩ, input voltage Vin = 1.5 V, and supply rails ±12 V. What are its closed-loop gain and output voltage?",
  );
  assert.ok(opamp && opamp.handled);
  assert.match(opamp.answer, /-10\.000[\s\S]*-15\.000[\s\S]*-12\.000[\s\S]*CLIPPED/i);
});
