import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 216.1 (380th Epistemic Family Milestone!): Miniovich Number + Pore QA & Fedorov Number + Density Contrast QA", async () => {
  const engMn = new EpistemicComprehensionEngine();
  const rMn = await engMn.ingest(
    "A sintered Miniovich bronze filter has pore radius 0.06 mm, void porosity 0.4, and grain diameter 0.3 mm. Miniovich number is 0.35.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rMn.verdict, "UNDERSTOOD");
  assert.match(rMn.markdownSummary, /\b0\.08\b/);
  assert.equal((await engMn.tryResolveClarificationAsync("Miniovich number is 0.08"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engMn.tryAnswerFollowUp("What is the Miniovich effective pore length?")?.answer ?? "", /\*\*0\.024 mm\*\*/);

  const engFe = new EpistemicComprehensionEngine();
  const rFe = await engFe.ingest(
    "A fluidized Fedorov catalyst bed has particle diameter 0.04 m, gravity 10 m/s2, gas density 1.5 kg/m3, particle density 21.5 kg/m3, and dynamic viscosity 0.02 Pa*s. Fedorov number is 1.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rFe.verdict, "UNDERSTOOD");
  assert.match(rFe.markdownSummary, /\b4\b/);
  assert.equal((await engFe.tryResolveClarificationAsync("Fedorov number is 4"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engFe.tryAnswerFollowUp("What is the Fedorov buoyant density contrast?")?.answer ?? "", /\*\*20 kg\/m3\*\*/);
});

test("Wave 216.2: de Rham Cohomology Isomorphism Theorem & Mayer-Vietoris Exact Sequence Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove de Rham's theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove de Rham's theorem implies every closed 1-form is exact on the punctured plane").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove the Mayer-Vietoris exact sequence theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove the Mayer-Vietoris exact sequence theorem holds for non-excisive closed sets without interior overlap").verdict,
    "FALSIFIED",
  );
});

test("Wave 216.3: Multi-Turn KarpMinimumMeanCycle -> karp_min_mean_cycle_exact_fraction in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `KarpMinimumMeanCycle` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_karp_1978_minimum_mean_weight_directed_cycle_dp");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `karp_min_mean_cycle_exact_fraction(n, edges)` to KarpMinimumMeanCycle",
    history: [
      { role: "user", text: "implement KarpMinimumMeanCycle" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_karp_min_mean_cycle_exact_rational");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    ["-I", "-c", `${code}\ng = [(0, 1, 1), (1, 2, 3), (2, 0, 1), (2, 1, 1)]\nassert karp_min_mean_cycle_exact_fraction(3, g) == (5, 3)`],
    { timeout: 4000 },
  );
});

test("Wave 216.4: MADV_POPULATE_READ/WRITE, PostgreSQL intarray, LiveCodeBench & Fedorov Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `MADV_POPULATE_READ` and `MADV_POPULATE_WRITE` prefaulting", history: [] })?.route,
    "discourse:systems_linux_madv_populate_read_write_batch_pte_prefaulting",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `intarray` accelerate integer-set containment via `gist__intbig_ops`?", history: [] })?.route,
    "discourse:db_postgres_intarray_gist_intbig_ops_gin_fast_integer_set_containment",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `LiveCodeBench` contamination-free rolling benchmark", history: [] })?.route,
    "discourse:ml_livecodebench_temporal_cutoff_contamination_free_code_eval",
  );
  const fe = tryGeneralCognition(
    "Compute the Fedorov number for diameter 0.04 m, gravity 10 m/s2, gas density 1.5 kg/m3, particle density 21.5 kg/m3, and viscosity 0.02 Pa*s",
  );
  assert.equal(fe?.route, "general:fedorov_settling_number");
  assert.match(fe?.answer ?? "", /\*\*4\*\*/);
});
