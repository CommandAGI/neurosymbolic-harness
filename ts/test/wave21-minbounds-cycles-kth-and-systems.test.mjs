import test from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { EpistemicComprehensionEngine, tryMultiTurnDiscourse } from "../dist/index.js";

test("Wave 21: EpistemicComprehensionEngine verifies MinBound unit conversion, catches empty min>max intervals, detects circular DAG cycles, and resolves cycle retractions", async () => {
  const engine = new EpistemicComprehensionEngine();

  // 1. MinBound violation after mV -> V conversion (9800 mV = 9.8 V < 11.5 V) + 3-node HasPrerequisite deadlock cycle!
  const rep1 = await engine.ingest(
    "Minimum battery voltage is 11.5 V. The battery voltage operates at 9800 mV. Module alpha requires module beta. Module beta requires module gamma. Module gamma requires module alpha.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rep1.verdict, "UNDERSTOOD");
  assert.ok(
    rep1.gaps.some((g) => g.kind === "quantitative_inconsistency" && /below minimum bound 11\.5 V/i.test(g.detail)),
    "Expected MinBound violation after 9800 mV -> 9.8 V conversion",
  );
  assert.ok(
    rep1.gaps.some((g) => g.kind === "logical_contradiction" && /Circular HasPrerequisite cycle/i.test(g.detail)),
    "Expected circular HasPrerequisite cycle detection",
  );

  // 2. Interactive Socratic repair: fix under-voltage AND retract cycle-closing edge!
  const fixed = await engine.tryResolveClarificationAsync(
    "The battery voltage operates at 12.2 V, and module gamma does not require module alpha.",
  );
  assert.ok(fixed?.handled);
  assert.equal(fixed.report?.verdict, "UNDERSTOOD");
  assert.equal(fixed.report?.quarantinedClaims.length, 0);

  // 3. Empty feasible interval (MinBound > MaxBound)
  const emptyEng = new EpistemicComprehensionEngine();
  const emptyRep = await emptyEng.ingest(
    "Minimum chamber pressure is 60 bar. Maximum chamber pressure is 40 bar.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(emptyRep.verdict, "UNDERSTOOD");
  assert.ok(emptyRep.gaps.some((g) => /Empty feasible interval/i.test(g.detail)));
});

test("Wave 21: Multi-turn Quickselect -> heapq min-heap kth-largest refactor executes cleanly, plus Python [[]] * 3, SQL 3VL NULL, Consistent Hashing & Everest boiling", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "write a python function `find_kth_largest(nums, k)`",
    history: [],
  });
  assert.equal(t1?.route, "discourse:code_quickselect_kth_largest");
  assert.ok(t1.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", t1.pythonCodeToVerify], { timeout: 4000, stdio: "pipe" });

  const t2 = tryMultiTurnDiscourse({
    prompt: "rewrite it using a min-heap of size k (`heapq`) so worst-case time is O(N log k)",
    history: [
      { role: "user", text: "write a python function `find_kth_largest(nums, k)`" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_refactor_kth_min_heap");
  assert.ok(t2.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { timeout: 4000, stdio: "pipe" });

  const pyList = tryMultiTurnDiscourse({
    prompt: "why does `a = [[]] * 3; a[0].append(1)` turn `a` into `[[1], [1], [1]]` in Python?",
    history: [],
  });
  assert.equal(pyList?.route, "discourse:python_shallow_list_multiplication");

  const sqlNull = tryMultiTurnDiscourse({
    prompt: "why does `SELECT * FROM orders WHERE status != 'cancelled'` miss rows where `status IS NULL` in SQL?",
    history: [],
  });
  assert.equal(sqlNull?.route, "discourse:sql_three_valued_null_logic");
  assert.match(sqlNull.answer, /IS DISTINCT FROM/i);

  const chash = tryMultiTurnDiscourse({
    prompt: "how does consistent hashing with virtual nodes minimize key remapping when a cache node joins or crashes?",
    history: [],
  });
  assert.equal(chash?.route, "discourse:distributed_consistent_hashing");

  const everest = tryMultiTurnDiscourse({
    prompt: "why does water boil faster on Mount Everest, yet cooking an egg in that boiling water takes longer?",
    history: [],
  });
  assert.equal(everest?.route, "discourse:thermo_altitude_boiling_cooking");
  assert.match(everest.answer, /70[\s\S]*Arrhenius/i);
});
