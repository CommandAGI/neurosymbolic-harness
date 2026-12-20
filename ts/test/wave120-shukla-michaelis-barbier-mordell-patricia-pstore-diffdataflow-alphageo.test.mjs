import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 120.1: Shukla Mean + Variance QA & Michaelis-Menten Enzyme Reaction Velocity Conservation", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest("A Shukla distribution has rate 2 and mixing weight 3. Shukla mean is 1.4.", {
    isKnownSymbol: () => true,
  });
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /0\.8/);
  const rep1 = await eng.tryResolveClarificationAsync("Shukla mean is 0.8");
  assert.equal(rep1?.report?.verdict, "UNDERSTOOD");

  const qa1 = eng.tryAnswerFollowUp("Based on that Shukla distribution, what is the Shukla variance?");
  assert.equal(qa1?.handled, true);
  assert.equal(qa1?.route, "comprehension:admitted_shukla_variance_query");
  assert.match(qa1?.answer ?? "", /0\.46/);

  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "An enzyme with Vmax 120 umol/s and Km 4 mM reacts at substrate concentration 12 mM. Enzyme reaction rate is 65 umol/s.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  assert.match(r2.markdownSummary, /90 umol\/s/);
  const rep2 = await eng2.tryResolveClarificationAsync("Enzyme reaction rate is 90 umol/s");
  assert.equal(rep2?.report?.verdict, "UNDERSTOOD");
});

test("Wave 120.2: Barbier Constant-Width Perimeter & Erdos-Mordell Interior Point Inequality Proofs + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();

  const bOk = planner.proveMathGoal("prove Barbier's theorem that every curve of constant width w has perimeter pi * w");
  assert.equal(bOk.verdict, "HARD_VERIFIED");

  const bBad = planner.proveMathGoal("prove Barbier's theorem guarantees every curve of constant width w has equal area");
  assert.equal(bBad.verdict, "FALSIFIED");
  assert.match(bBad.markdownSummary, /Reuleaux/i);

  const emOk = planner.proveMathGoal("prove the Erdos-Mordell inequality PA + PB + PC >= 2(d_a + d_b + d_c)");
  assert.equal(emOk.verdict, "HARD_VERIFIED");

  const emBad = planner.proveMathGoal("prove the Erdos-Mordell inequality holds with factor 3 instead of 2");
  assert.equal(emBad.verdict, "FALSIFIED");
});

test("Wave 120.3: Multi-Turn Morrison PatriciaTrie -> patricia_prefix_keys & Michaelis-Menten Kinetics Solver", () => {
  const pt1 = tryMultiTurnDiscourse({
    prompt: "implement Morrison's path-compressed `PatriciaTrie` in python with `insert` and `get`",
    history: [],
  });
  assert.equal(pt1?.handled, true);
  assert.equal(pt1?.route, "discourse:code_morrison_patricia_trie");
  execFileSync("python3", ["-I", "-c", pt1.pythonCodeToVerify], { timeout: 3000 });

  const pt2 = tryMultiTurnDiscourse({
    prompt: "now extend PatriciaTrie with `patricia_prefix_keys(pt, prefix)`",
    history: [
      { role: "user", text: "implement PatriciaTrie in python" },
      { role: "assistant", text: pt1.answer },
    ],
  });
  assert.equal(pt2?.handled, true);
  assert.equal(pt2?.route, "discourse:code_multiturn_patricia_prefix_keys");
  execFileSync("python3", ["-I", "-c", pt2.pythonCodeToVerify], { timeout: 3000 });

  const mm = tryGeneralCognition(
    "Using Michaelis-Menten kinetics, calculate velocity for Vmax 120 umol/s, Km 4 mM, and substrate 12 mM",
  );
  assert.equal(mm?.route, "general:michaelis_menten_kinetics");
  assert.match(mm?.answer ?? "", /90\\text\{ umol\/s\}/);
});

test("Wave 120.4: Linux pstore/ramoops Panic Logs, Differential Dataflow Lattice IVM & AlphaGeometry DD+AR", () => {
  const ps = tryMultiTurnDiscourse({
    prompt: "how do Linux pstore and ramoops preserve kernel panic logs across warm resets without disk drivers?",
    history: [],
  });
  assert.equal(ps?.route, "discourse:systems_linux_pstore_and_ramoops_persistent_panic_logs");

  const dd = tryMultiTurnDiscourse({
    prompt: "how does Differential Dataflow maintain iterative fixed-point views incrementally over partially ordered timestamps?",
    history: [],
  });
  assert.equal(dd?.route, "discourse:db_differential_dataflow_partially_ordered_time_ivm");

  const ag = tryMultiTurnDiscourse({
    prompt: "how does AlphaGeometry combine symbolic DD+AR deduction with synthetic auxiliary-construction training?",
    history: [],
  });
  assert.equal(ag?.route, "discourse:ml_alphageometry_neurosymbolic_ddar_and_auxiliary_constructions");
});
