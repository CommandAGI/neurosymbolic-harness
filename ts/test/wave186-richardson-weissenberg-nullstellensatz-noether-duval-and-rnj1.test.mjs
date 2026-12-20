import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 186.1: Gradient Richardson Number + KH Stability QA & Weissenberg Number + Normal-Stress Ratio QA", async () => {
  const engRi = new EpistemicComprehensionEngine();
  const rRi = await engRi.ingest(
    "A stratified atmospheric shear layer has Brunt-Vaisala buoyancy frequency 0.03 1/s and vertical wind shear 0.06 1/s. Gradient Richardson number is 0.8.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rRi.verdict, "UNDERSTOOD");
  assert.match(rRi.markdownSummary, /0\.25/);
  assert.equal((await engRi.tryResolveClarificationAsync("Gradient Richardson number is 0.25"))?.report?.verdict, "UNDERSTOOD");
  assert.match(
    engRi.tryAnswerFollowUp("What is the Richardson Kelvin-Helmholtz stability?")?.answer ?? "",
    /Miles-Howard shear-stable/,
  );

  const engWi = new EpistemicComprehensionEngine();
  const rWi = await engWi.ingest(
    "A viscoelastic polymer channel flow has longest relaxation time 0.08 s and wall shear rate 75 1/s. Weissenberg number is 2.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rWi.verdict, "UNDERSTOOD");
  assert.match(rWi.markdownSummary, /\b6\b/);
  assert.equal((await engWi.tryResolveClarificationAsync("Weissenberg number is 6"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engWi.tryAnswerFollowUp("What is the Weissenberg first normal stress ratio?")?.answer ?? "", /\*\*12\*\*/);
});

test("Wave 186.2: Hilbert's Nullstellensatz & Noether Normalization Lemma + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Hilbert's Nullstellensatz").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Hilbert's Nullstellensatz holds over R[x] for J = (x^2 + 1) over the reals").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove the Noether normalization lemma").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Noether normalization without changing generators so k[x, x^{-1}] is integral over k[x]").verdict,
    "FALSIFIED",
  );
});

test("Wave 186.3: Multi-Turn DuvalLyndonFactorization -> duval_minimum_cyclic_rotation in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `DuvalLyndonFactorization` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_jean_pierre_duval_1983_chen_fox_lyndon_factorization");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `duval_minimum_cyclic_rotation(s)` to DuvalLyndonFactorization",
    history: [
      { role: "user", text: "implement DuvalLyndonFactorization" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_duval_minimum_cyclic_rotation");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    ["-I", "-c", `${code}\nassert duval_minimum_cyclic_rotation('bcab') == 'abbc'`],
    { timeout: 4000 },
  );
});

test("Wave 186.4: Linux IP_UNICAST_IF, pg_cron, Essential AI Rnj-1 & Richardson/Weissenberg Solvers", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `IP_UNICAST_IF` per-socket outgoing interface override", history: [] })?.route,
    "discourse:systems_linux_ip_unicast_if_unprivileged_egress_interface_selection",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `pg_cron` schedule background worker SQL jobs inside PostgreSQL?", history: [] })?.route,
    "discourse:db_pg_cron_background_worker_transactional_job_scheduler",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `Essential AI` `Rnj-1` open code and STEM pretraining architecture", history: [] })?.route,
    "discourse:ml_essential_ai_rnj_1_stem_code_data_curated_open_foundation",
  );
  const cgRi = tryGeneralCognition("Compute the gradient Richardson number for buoyancy frequency 0.03 1/s and wind shear 0.06 1/s");
  assert.equal(cgRi?.route, "general:gradient_richardson_number");
  assert.match(cgRi?.answer ?? "", /\*\*0\.25\*\*/);
  const cgWi = tryGeneralCognition("Compute the Weissenberg number for relaxation time 0.08 s and shear rate 75 1/s");
  assert.equal(cgWi?.route, "general:weissenberg_viscoelastic_number");
  assert.match(cgWi?.answer ?? "", /\*\*6\*\*/);
});
