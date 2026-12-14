import assert from "node:assert/strict";
import test from "node:test";
import { execFileSync } from "node:child_process";

import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { trySolveWordProblem } from "../dist/general-cognition.js";

const isKnown = () => true;

test("Wave 65.1: Epistemic Jensen-Shannon Divergence + JS Metric QA & Biot-Savart Long-Wire Magnetic Field", async () => {
  const eng1 = new EpistemicComprehensionEngine();
  // Disjoint P=(1,0), Q=(0,1) => M=(0.5,0.5) => JSD = 1 bit != 1.5 bits!
  const r1 = await eng1.ingest(
    "Distribution P assigns 100% to Head and 0% to Tail. Distribution Q assigns 0% to Head and 100% to Tail. Jensen-Shannon divergence is 1.5 bits.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.ok(r1.gaps.some((g) => g.kind === "quantitative_inconsistency" && /= 1 bits/i.test(g.detail)));
  assert.ok(r1.probes.some((p) => p.kind === "jensen_shannon_divergence_reconciliation" && p.passed === false));

  const fix1 = await eng1.tryResolveClarificationAsync("Jensen-Shannon divergence is 1 bits");
  assert.equal(fix1?.handled, true);
  assert.equal(fix1?.report?.verdict, "UNDERSTOOD");

  const qa1 = eng1.tryAnswerFollowUp("Based on those distributions, what is the Jensen-Shannon distance?");
  assert.equal(qa1?.route, "comprehension:admitted_jensen_shannon_metric_query");
  assert.match(qa1?.answer || "", /JS Distance = 1\b/);

  // Biot-Savart Long Wire: I = 500 A, r = 10 cm (0.1 m) => B = 2e-7 * 500 / 0.1 = 1e-3 T = 1 mT != 3 mT!
  const engBs = new EpistemicComprehensionEngine();
  const rBs = await engBs.ingest(
    "Busbar current is 500 A. Sensor radial distance is 10 cm. Magnetic flux density is 3 mT.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(rBs.verdict, "UNDERSTOOD");
  assert.ok(rBs.gaps.some((g) => g.kind === "quantitative_inconsistency" && /1 mT/i.test(g.detail)));

  const fixBs = await engBs.tryResolveClarificationAsync("Magnetic flux density is 1 mT");
  assert.equal(fixBs?.handled, true);
  assert.equal(fixBs?.report?.verdict, "UNDERSTOOD");
});

test("Wave 65.2: ProofPlanner — Graham-Pollak Biclique Partition Theorem & Sylvester-Ostrowski Law of Inertia (+ Falsifiers)", () => {
  const planner = new SoftHardProofPlanner();

  const gpOk = planner.proveMathGoal("Prove the Graham-Pollak theorem that partitioning K_n into edge-disjoint bicliques requires at least n - 1 bicliques.");
  assert.equal(gpOk.verdict, "HARD_VERIFIED");
  assert.match(gpOk.markdownSummary, /3 \+ 2 \+ 1 = 6/);

  const gpBad = planner.proveMathGoal("Prove the Graham-Pollak theorem allows K_4 to be partitioned into n - 2 bicliques.");
  assert.equal(gpBad.verdict, "FALSIFIED");
  assert.match(gpBad.markdownSummary, /at least n − 1 = 3 bicliques/);

  const ostOk = planner.proveMathGoal("Prove Sylvester's law of inertia that S* A S and Hermitian A have identical inertia for nonsingular S.");
  assert.equal(ostOk.verdict, "HARD_VERIFIED");
  assert.match(ostOk.markdownSummary, /det = −6 < 0/);

  const ostBad = planner.proveMathGoal("Prove Sylvester's law of inertia preserves inertia under S* A S for singular S.");
  assert.equal(ostBad.verdict, "FALSIFIED");
  assert.match(ostBad.markdownSummary, /\(1, 0, 1\) ≠ \(1, 1, 0\)/);
});

test("Wave 65.3: Multi-Turn Boyer-Moore-Horspool -> Sunday Quick-Search & rANS Entropy Coder in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "Write a Python function `boyer_moore_horspool(text, pattern)` implementing Boyer-Moore-Horspool string search.",
    history: [],
  });
  assert.ok(t1 && t1.handled && t1.pythonCodeToVerify);
  assert.equal(t1.route, "discourse:code_boyer_moore_horspool");
  execFileSync("python3", ["-I", "-c", t1.pythonCodeToVerify], { timeout: 4000 });

  const t2 = tryMultiTurnDiscourse({
    prompt: "Now extend that with `sunday_quick_search(text, pattern)` using Sunday's m + 1 lookahead shift.",
    history: [
      { role: "user", text: "Write boyer_moore_horspool" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2 && t2.handled && t2.pythonCodeToVerify);
  assert.equal(t2.route, "discourse:code_sunday_quick_search_followup");
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { timeout: 4000 });

  const rans = tryMultiTurnDiscourse({
    prompt: "Write a Python function `rans_encode_decode(symbols, freqs)` implementing Range Asymmetric Numeral Systems.",
    history: [],
  });
  assert.ok(rans && rans.handled && rans.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", rans.pythonCodeToVerify], { timeout: 4000 });
});

test("Wave 65.4: Viewstamped Replication, ColBERTv2 & ColPali MaxSim, Zstandard FSE/tANS & Darcy's Law Solver", () => {
  const vr = tryMultiTurnDiscourse({
    prompt: "How does Viewstamped Replication (VR) use deterministic view numbers and RAM-quorum recovery compared to Raft?",
    history: [],
  });
  assert.ok(vr && vr.handled);
  assert.match(vr.answer, /view-number[\s\S]*DoViewChange/i);

  const colp = tryMultiTurnDiscourse({
    prompt: "How do ColBERTv2 residual token quantization and ColPali visual page-patch MaxSim late interaction eliminate fragile OCR RAG pipelines?",
    history: [],
  });
  assert.ok(colp && colp.handled);
  assert.match(colp.answer, /MaxSim[\s\S]*ColPali/);

  const zst = tryMultiTurnDiscourse({
    prompt: "How does Zstandard (zstd) use FSE tANS fractional-bit tables and 4-stream interleaved entropy decoding to beat gzip/DEFLATE?",
    history: [],
  });
  assert.ok(zst && zst.handled);
  assert.match(zst.answer, /tANS[\s\S]*4 independent interleaved streams/i);

  const darcy = trySolveWordProblem(
    "Using Darcy's law, calculate the volumetric seepage rate and pore velocity through a sand aquifer of hydraulic conductivity 0.0005 m/s, cross-sectional area 40 m^2, head drop 6 m over flow path length 120 m, and porosity 0.25.",
  );
  assert.ok(darcy && darcy.handled);
  assert.match(darcy.answer, /1\.000[\s\S]*0\.00010/);
});
