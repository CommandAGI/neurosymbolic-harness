import test from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { EpistemicComprehensionEngine, SoftHardProofPlanner, tryMultiTurnDiscourse } from "../dist/index.js";

test("Wave 23: Defeasible taxonomic specificity override passes closed-book probe & answers penguin vs bird QA, while integrated Power*Time > Wh catches energy overruns", async () => {
  const engine = new EpistemicComprehensionEngine();

  // 1. Defeasible default ("Normally, birds can fly") + Subclass exception ("However, penguins cannot fly") => UNDERSTOOD!
  const rep = await engine.ingest(
    "Normally, birds can fly. Every penguin is a bird. However, penguins cannot fly.",
    { isKnownSymbol: () => true },
  );
  assert.equal(rep.verdict, "UNDERSTOOD");
  assert.equal(rep.quarantinedClaims.length, 0);
  assert.ok(rep.probes.some((p) => p.kind === "defeasible_specificity_override" && p.passed));

  const qPenguin = engine.tryAnswerFollowUp("Based on that text, can a penguin fly?");
  assert.equal(qPenguin?.route, "comprehension:admitted_defeasible_tms_query");
  assert.match(qPenguin.answer, /^\*\*No\*\*[\s\S]*cannot/i);

  const qBird = engine.tryAnswerFollowUp("Can a bird fly?");
  assert.equal(qBird?.route, "comprehension:admitted_defeasible_tms_query");
  assert.match(qBird.answer, /^\*\*Yes\*\*[\s\S]*defeasible default/i);

  // Strict universal without default/exception qualifier MUST still fail-closed!
  const strictEngine = new EpistemicComprehensionEngine();
  const strictRep = await strictEngine.ingest(
    "Every bird can fly. Every penguin is a bird. Penguins cannot fly.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(strictRep.verdict, "UNDERSTOOD");
  assert.ok(strictRep.gaps.some((g) => g.kind === "logical_contradiction"));

  // 2. Integrated Power × Time vs Wh energy budget (40 W * 3 h = 120 Wh > 100 Wh => CAUGHT!)
  const eBad = new EpistemicComprehensionEngine();
  const repEnergyBad = await eBad.ingest(
    "Maximum battery energy is 100 Wh. The motor draws 40 W for 3 h.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(repEnergyBad.verdict, "UNDERSTOOD");
  assert.ok(repEnergyBad.gaps.some((g) => g.kind === "quantitative_inconsistency" && /120 Wh/i.test(g.detail)));

  // Valid integrated energy (25 W * 90 min = 37.5 Wh <= 100 Wh => UNDERSTOOD!)
  const eOk = new EpistemicComprehensionEngine();
  const repEnergyOk = await eOk.ingest(
    "Maximum battery energy is 100 Wh. The motor draws 25 W for 90 min.",
    { isKnownSymbol: () => true },
  );
  assert.equal(repEnergyOk.verdict, "UNDERSTOOD");
});

test("Wave 23: Field-closure rational+irrational proof vs sum/product of two irrationals falsifiers, merge_k_sorted_lists + heapq tiebreaker, Postgres isolation, gyroscope & SaaS MRR", () => {
  const planner = new SoftHardProofPlanner();

  const rPlusIrr = planner.proveMathGoal("prove that the sum of a rational number and an irrational number is always irrational");
  assert.equal(rPlusIrr.verdict, "HARD_VERIFIED");
  assert.match(rPlusIrr.markdownSummary, /field_closure_of_Q/i);

  const twoIrrSum = planner.proveMathGoal("prove that the sum of two irrational numbers is always irrational");
  assert.equal(twoIrrSum.verdict, "FALSIFIED");

  const twoIrrProd = planner.proveMathGoal("prove that the product of two irrational numbers is always irrational");
  assert.equal(twoIrrProd.verdict, "FALSIFIED");

  const mk1 = tryMultiTurnDiscourse({
    prompt: "write a python function `merge_k_sorted_lists(lists)` merging k sorted integer lists in O(N log k) time using `heapq`",
    history: [],
  });
  assert.equal(mk1?.route, "discourse:code_merge_k_sorted_lists");
  execFileSync("python3", ["-I", "-c", mk1.pythonCodeToVerify], { timeout: 4000, stdio: "pipe" });

  const mk2 = tryMultiTurnDiscourse({
    prompt: "what happens if two items have equal values and carry custom objects `(val, node)` — why does `heapq` raise `TypeError` and how do we fix it?",
    history: [
      { role: "user", text: "write merge_k_sorted_lists" },
      { role: "assistant", text: mk1.answer },
    ],
  });
  assert.equal(mk2?.route, "discourse:python_heapq_tuple_tiebreaker");
  execFileSync("python3", ["-I", "-c", mk2.pythonCodeToVerify], { timeout: 4000, stdio: "pipe" });

  const pgIso = tryMultiTurnDiscourse({
    prompt: "in PostgreSQL, what is the difference between READ COMMITTED, REPEATABLE READ, and SERIALIZABLE isolation levels (including write skew)?",
    history: [],
  });
  assert.equal(pgIso?.route, "discourse:db_postgres_isolation_levels");
  assert.match(pgIso.answer, /Write Skew[\s\S]*40001/i);

  const gyro = tryMultiTurnDiscourse({
    prompt: "why does a spinning gyroscope precess sideways at 90 degrees instead of tipping straight over under gravity?",
    history: [],
  });
  assert.equal(gyro?.route, "discourse:physics_gyroscope_precession");
  assert.match(gyro.answer, /mgr[\s\S]*I\\omega/);

  const saas = tryMultiTurnDiscourse({
    prompt:
      "if a SaaS startup has $80k MRR growing 12% month-over-month with $115k fixed monthly burn and $650k cash in the bank, in which month do they reach break-even and how much cash is left at break-even?",
    history: [],
  });
  assert.equal(saas?.route, "discourse:finance_saas_mrr_breakeven_sim");
  assert.match(saas.answer, /Month 4[\s\S]*\$618\.23k/);
});
