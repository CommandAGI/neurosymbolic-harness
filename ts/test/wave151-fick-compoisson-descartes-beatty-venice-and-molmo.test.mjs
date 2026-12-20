import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 151.1 (250th Family!): Fick Diffusive Flux + Permeability QA & COM-Poisson Ratio + Regime QA", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest(
    "A permeable membrane of thickness 2 mm with diffusivity 0.5 mm^2/s sustains concentration drop 12 mol/m3. Diffusive molar flux is 7 mmol/(m^2*s).",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /3 mmol/);
  assert.equal((await eng.tryResolveClarificationAsync("Diffusive molar flux is 3 mmol/(m^2*s)"))?.report?.verdict, "UNDERSTOOD");
  assert.match(eng.tryAnswerFollowUp("What is the Fick membrane diffusive permeability?")?.answer ?? "", /0\.25/);

  const engCp = new EpistemicComprehensionEngine();
  const rCp = await engCp.ingest(
    "A Conway-Maxwell-Poisson distribution with rate 6 and dispersion 2 is evaluated at count 2. COM-Poisson successive ratio is 3.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rCp.verdict, "UNDERSTOOD");
  assert.match(rCp.markdownSummary, /1\.5/);
  assert.equal((await engCp.tryResolveClarificationAsync("COM-Poisson successive ratio is 1.5"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engCp.tryAnswerFollowUp("What is the Conway-Maxwell-Poisson dispersion regime?")?.answer ?? "", /underdispersed/);
});

test("Wave 151.2: Descartes' Rule of Signs & Beatty's Irrational Partition Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Descartes' rule of signs").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Descartes' rule of signs always equals sign changes").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Beatty's partition theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Beatty's theorem for rational alpha = 3/2 and beta = 3").verdict,
    "FALSIFIED",
  );
});

test("Wave 151.3: Multi-Turn VeniceTechniqueSet -> venice_pop_min in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `VeniceTechniqueSet` global offset heap in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_venice_technique_global_offset_multiset");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `venice_pop_min(vs)` to VeniceTechniqueSet",
    history: [
      { role: "user", text: "implement VeniceTechniqueSet" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_venice_pop_min");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nvs = VeniceTechniqueSet(); vs.add(10); vs.add_to_all(5); assert venice_pop_min(vs) == 15`], {
    timeout: 4000,
  });
});

test("Wave 151.4: Linux PR_SET_PDEATHSIG, Neon Pageserver WAL Redo, AI2 Molmo & Fick Direct Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `PR_SET_PDEATHSIG` parent-thread exit caveat", history: [] })?.route,
    "discourse:systems_linux_pr_set_pdeathsig_parent_thread_caveat",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `Neon Pageserver` materialize Postgres pages on S3?", history: [] })?.route,
    "discourse:db_neon_pageserver_wal_redo_image_delta_layers_s3",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain AI2 `Molmo` and `PixMo` 2D pixel pointing", history: [] })?.route,
    "discourse:ml_ai2_molmo_pixmo_speech_grounded_2d_pointing",
  );
  const cg = tryGeneralCognition("Using Fick's law for thickness 2 mm, diffusivity 0.5 mm^2/s, and concentration drop 12 mol/m3, compute flux");
  assert.equal(cg?.route, "general:fick_diffusive_molar_flux");
  assert.match(cg?.answer ?? "", /3 mmol/);
});
