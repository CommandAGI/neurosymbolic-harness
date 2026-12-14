import assert from "node:assert/strict";
import test from "node:test";
import { execFileSync } from "node:child_process";

import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { trySolveWordProblem } from "../dist/general-cognition.js";

const isKnown = () => true;

test("Wave 55.1: Epistemic KL Divergence (Gibbs' Inequality) + QA & Fourier Thermal Conduction P=k*A*dT/L", async () => {
  const eng1 = new EpistemicComprehensionEngine();
  const r1 = await eng1.ingest(
    "Distribution P assigns 75% to Head and 25% to Tail. Distribution Q assigns 25% to Head and 75% to Tail. KL divergence is 1.4 bits.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.ok(r1.gaps.some((g) => g.kind === "quantitative_inconsistency" && /0\.7925 bits/i.test(g.detail)));
  assert.ok(r1.probes.some((p) => p.kind === "kl_divergence_gibbs_reconciliation" && p.passed === false));

  const fix1 = await eng1.tryResolveClarificationAsync("KL divergence is 0.7925 bits");
  assert.equal(fix1?.handled, true);
  assert.equal(fix1?.report?.verdict, "UNDERSTOOD");

  const qa1 = eng1.tryAnswerFollowUp("Based on those distributions, what is the KL divergence?");
  assert.equal(qa1?.route, "comprehension:admitted_kl_divergence_query");
  assert.match(qa1?.answer || "", /^\*\*0\.7925 bits\*\*/);

  // Fourier Thermal Conduction: k = 200 W/(m*K), A = 50 cm^2 = 0.005 m^2, L = 2 cm = 0.02 m, dT = 40 K => P = 2000 W = 2 kW!
  const engF = new EpistemicComprehensionEngine();
  const rF = await engF.ingest(
    "Aluminum thermal conductivity is 200 W/(m*K). Plate area is 50 cm^2. Slab thickness is 2 cm. Temperature difference is 40 K. Conducted heat power is 3.2 kW.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(rF.verdict, "UNDERSTOOD");
  assert.ok(rF.gaps.some((g) => g.kind === "quantitative_inconsistency" && /2 kW/i.test(g.detail)));

  const fixF = await engF.tryResolveClarificationAsync("Conducted heat power is 2 kW");
  assert.equal(fixF?.handled, true);
  assert.equal(fixF?.report?.verdict, "UNDERSTOOD");
});

test("Wave 55.2: ProofPlanner — Courant-Fischer Min-Max Theorem & Turán's Extremal Graph Theorem (+ Falsifiers)", () => {
  const planner = new SoftHardProofPlanner();

  const cfOk = planner.proveMathGoal("Prove the Courant-Fischer min-max eigenvalue theorem for Hermitian matrices.");
  assert.equal(cfOk.verdict, "HARD_VERIFIED");
  assert.match(cfOk.markdownSummary, /Grassmann[\s\S]*diag\(7, 4, 1\)/i);

  const cfBad = planner.proveMathGoal("Prove the Courant-Fischer min-max theorem holds for every non-Hermitian complex square matrix.");
  assert.equal(cfBad.verdict, "FALSIFIED");
  assert.match(cfBad.markdownSummary, /J = \[\[1, 2\], \[0, 1\]\]/);

  const turOk = planner.proveMathGoal("Prove Turán's extremal graph theorem bounding edges in a K_{r+1}-free n-vertex graph.");
  assert.equal(turOk.verdict, "HARD_VERIFIED");
  assert.match(turOk.markdownSummary, /Caro–Wei[\s\S]*K_\{2,2,2\}/);

  const turBad = planner.proveMathGoal("Prove Turán's theorem allows 13 edges on 6 vertices without K_4.");
  assert.equal(turBad.verdict, "FALSIFIED");
  assert.match(turBad.markdownSummary, /12 edges[\s\S]*13th edge/);
});

test("Wave 55.3: Multi-Turn LinkCutTree (link/cut/connected -> update_val/query_path_sum) & Gomory-Hu Tree executed in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "Write a Python class `LinkCutTree` supporting amortized O(log n) `link(u, v)`, `cut(u, v)`, and `connected(u, v)`.",
    history: [],
  });
  assert.ok(t1 && t1.handled && t1.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", t1.pythonCodeToVerify], { timeout: 4000 });

  const t2 = tryMultiTurnDiscourse({
    prompt: "Now extend `LinkCutTree` with `update_val(u, new_val)` and `query_path_sum(u, v)`.",
    history: [
      { role: "user", text: "Write LinkCutTree" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2 && t2.handled && t2.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { timeout: 4000 });

  const gh = tryMultiTurnDiscourse({
    prompt: "Write a Python function `gomory_hu_tree(n, edges)` building the all-pairs minimum-cut tree in n - 1 max-flow calls.",
    history: [],
  });
  assert.ok(gh && gh.handled && gh.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", gh.pythonCodeToVerify], { timeout: 4000 });
});

test("Wave 55.4: EPaxos Leaderless Consensus, ZeRO-1/2/3 FSDP Memory/Comm & Nernst Electrochemical Cell Solver", () => {
  const ep = tryMultiTurnDiscourse({
    prompt: "How does leaderless EPaxos achieve 1-RTT WAN commit on its fast path compared to single-leader Multi-Paxos and Raft?",
    history: [],
  });
  assert.ok(ep && ep.handled);
  assert.match(ep.answer, /PreAccept[\s\S]*SCC/i);

  const z3 = tryMultiTurnDiscourse({
    prompt: "Compare DeepSpeed ZeRO-1, ZeRO-2, and ZeRO-3 (PyTorch FSDP) per-GPU static memory and AllGather/ReduceScatter communication volume.",
    history: [],
  });
  assert.ok(z3 && z3.handled);
  assert.match(z3.answer, /16\\Psi[\s\S]*3\\Psi/i);

  const nernst = trySolveWordProblem(
    "Using the Nernst equation, calculate the cell potential and molar Gibbs free energy for a galvanic cell with standard potential 1.10 V transferring 2 electrons at reaction quotient 100 and temperature 298.15 K.",
  );
  assert.ok(nernst && nernst.handled);
  assert.match(nernst.answer, /1\.0408[\s\S]*-200\.85/i);
});
