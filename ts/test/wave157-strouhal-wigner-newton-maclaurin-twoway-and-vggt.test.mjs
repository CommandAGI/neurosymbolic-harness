import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 157.1: Strouhal Vortex Number + Period QA & Wigner Semicircle Variance + 4th Moment QA", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest(
    "A cylinder wake sheds vortices at frequency 20 Hz across diameter 50 mm in freestream speed 5 m/s. Strouhal number is 0.45.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /0\.2/);
  assert.equal((await eng.tryResolveClarificationAsync("Strouhal number is 0.2"))?.report?.verdict, "UNDERSTOOD");
  assert.match(eng.tryAnswerFollowUp("What is the vortex shedding period?")?.answer ?? "", /0\.05 s/);

  const engKm = new EpistemicComprehensionEngine();
  const rKm = await engKm.ingest(
    "A Kesten-McKay spectral law models random regular graphs of degree 10. Kesten-McKay spectral edge is 9.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rKm.verdict, "UNDERSTOOD");
  assert.match(rKm.markdownSummary, /spectral edge = 6\b/i);
  assert.equal((await engKm.tryResolveClarificationAsync("Kesten-McKay spectral edge is 6"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engKm.tryAnswerFollowUp("What is the Ramanujan spectral gap?")?.answer ?? "", /\*\*4\*\*/);
});

test("Wave 157.2: Newton's Log-Concave & Maclaurin's Elementary Symmetric Inequalities + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Newton's elementary symmetric inequalities").verdict, "HARD_VERIFIED");
  assert.equal(planner.proveMathGoal("prove Newton's inequalities for complex roots of x^2 + 1").verdict, "FALSIFIED");
  assert.equal(planner.proveMathGoal("prove Maclaurin's inequality").verdict, "HARD_VERIFIED");
  assert.equal(planner.proveMathGoal("prove Maclaurin's inequality for mixed-sign reals").verdict, "FALSIFIED");
});

test("Wave 157.3: Multi-Turn TwoWayStringMatcher -> twoway_find_all in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement Crochemore-Perrin `TwoWayStringMatcher` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_crochemore_perrin_two_way_matcher");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `twoway_find_all(matcher, hay)` to TwoWayStringMatcher",
    history: [
      { role: "user", text: "implement TwoWayStringMatcher" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_twoway_find_all");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    ["-I", "-c", `${code}\nassert twoway_find_all(TwoWayStringMatcher('aba'), 'ababa_aba') == [0, 2, 6]`],
    { timeout: 4000 },
  );
});

test("Wave 157.4: Linux EPOLLWAKEUP, Chroma WAL3 S3 Log, VGGT 3D Vision & Strouhal Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `EPOLLWAKEUP` autosleep wakeup sources", history: [] })?.route,
    "discourse:systems_linux_epollwakeup_autosleep_inhibitor",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `Chroma` `WAL3` coordinate distributed storage on S3?", history: [] })?.route,
    "discourse:db_chroma_rust_distributed_wal3_s3_compactor",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `VGGT` single-pass 3D camera and depth reconstruction", history: [] })?.route,
    "discourse:ml_vggt_single_pass_feedforward_3d_geometry",
  );
  const cg = tryGeneralCognition("Compute the Strouhal number for frequency 20 Hz, diameter 50 mm, and speed 5 m/s");
  assert.equal(cg?.route, "general:strouhal_vortex_number");
  assert.match(cg?.answer ?? "", /0\.2/);
});
