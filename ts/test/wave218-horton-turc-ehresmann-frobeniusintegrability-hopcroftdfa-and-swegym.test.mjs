import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 218.1: Horton Transient Excess Depth + Capacity Drop QA & Turc Evapotranspiration + Runoff Surplus QA", async () => {
  const engHo = new EpistemicComprehensionEngine();
  const rHo = await engHo.ingest(
    "A loamy Horton watershed plot has initial infiltration capacity 90 mm/hr, steady infiltration capacity 10 mm/hr, and decay rate 2 1/hr. Horton transient excess depth is 15.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rHo.verdict, "UNDERSTOOD");
  assert.match(rHo.markdownSummary, /\b40\b/);
  assert.equal((await engHo.tryResolveClarificationAsync("Horton transient excess depth is 40"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engHo.tryAnswerFollowUp("What is the Horton capacity drop?")?.answer ?? "", /\*\*80 mm\/hr\*\*/);

  const engTu = new EpistemicComprehensionEngine();
  const rTu = await engTu.ingest(
    "A semiarid Turc catchment has annual precipitation 1495 mm and potential evapotranspiration 2300 mm. Turc actual evapotranspiration is 950.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rTu.verdict, "UNDERSTOOD");
  assert.match(rTu.markdownSummary, /\b1300\b/);
  assert.equal((await engTu.tryResolveClarificationAsync("Turc actual evapotranspiration is 1300"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engTu.tryAnswerFollowUp("What is the Turc runoff surplus?")?.answer ?? "", /\*\*195 mm\*\*/);
});

test("Wave 218.2: Ehresmann Fibration Theorem & Frobenius Integrability Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Ehresmann's fibration theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Ehresmann's fibration theorem holds for non-proper submersions").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Frobenius's integrability theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Frobenius's integrability theorem integrates the non-involutive contact distribution").verdict,
    "FALSIFIED",
  );
});

test("Wave 218.3: Multi-Turn HopcroftDfaMinimization -> verify_hopcroft_equivalence_on_divisibility_dfa in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `HopcroftDfaMinimization` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_hopcroft_1971_smaller_half_dfa_minimization");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_hopcroft_equivalence_on_divisibility_dfa()` to HopcroftDfaMinimization",
    history: [
      { role: "user", text: "implement HopcroftDfaMinimization" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_hopcroft_myhill_nerode_mod3_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    ["-I", "-c", `${code}\nassert verify_hopcroft_equivalence_on_divisibility_dfa() is True`],
    { timeout: 4000 },
  );
});

test("Wave 218.4: MADV_KEEPONFORK, PostgreSQL pgrowlocks, SWE-Gym & Turc Evapotranspiration Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `MADV_KEEPONFORK` undoing MADV_WIPEONFORK", history: [] })?.route,
    "discourse:systems_linux_madv_keeponfork_clear_vm_wipeonfork_inheritance",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `pgrowlocks` inspect live row-level tuple lock modes?", history: [] })?.route,
    "discourse:db_postgres_pgrowlocks_live_tuple_xmax_multixact_lock_inspection",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `SWE-Gym` executable repository RL training environments", history: [] })?.route,
    "discourse:ml_swe_gym_executable_dockerized_repo_unit_test_verifier_rl_env",
  );
  const tu = tryGeneralCognition(
    "Compute Turc actual evapotranspiration for precipitation 1495 mm and potential evapotranspiration 2300 mm",
  );
  assert.equal(tu?.route, "general:turc_evapotranspiration");
  assert.match(tu?.answer ?? "", /\*\*1300 mm\*\*/);
});
