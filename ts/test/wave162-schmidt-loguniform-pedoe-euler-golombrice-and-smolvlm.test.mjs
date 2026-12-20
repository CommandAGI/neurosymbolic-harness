import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 162.1: Schmidt Number + Regime QA & Log-Uniform Mean + Geometric Median QA", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest(
    "A solute-laden fluid has kinematic viscosity 1.5 mm^2/s and mass diffusivity 0.003 mm^2/s. Schmidt number is 200.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /500/);
  assert.equal((await eng.tryResolveClarificationAsync("Schmidt number is 500"))?.report?.verdict, "UNDERSTOOD");
  assert.match(eng.tryAnswerFollowUp("What is the Schmidt regime?")?.answer ?? "", /thinner concentration boundary layer/);

  const engLu = new EpistemicComprehensionEngine();
  const rLu = await engLu.ingest("A log-uniform distribution spans minimum 2 to maximum 8. Log-uniform mean is 5.", {
    isKnownSymbol: () => true,
  });
  assert.notEqual(rLu.verdict, "UNDERSTOOD");
  assert.match(rLu.markdownSummary, /4\.3281/);
  assert.equal((await engLu.tryResolveClarificationAsync("Log-uniform mean is 4.3281"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engLu.tryAnswerFollowUp("What is the log-uniform median?")?.answer ?? "", /\*\*4\*\*/);
});

test("Wave 162.2: Pedoe's Two-Triangle Inequality & Euler's R >= 2r Formula + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Pedoe's two-triangle inequality").verdict, "HARD_VERIFIED");
  assert.equal(planner.proveMathGoal("prove Pedoe's inequality with constant 20").verdict, "FALSIFIED");
  assert.equal(planner.proveMathGoal("prove Euler's triangle formula").verdict, "HARD_VERIFIED");
  assert.equal(planner.proveMathGoal("prove Euler's triangle formula allows R < 2r").verdict, "FALSIFIED");
});

test("Wave 162.3: Multi-Turn GolombRiceCoder -> golomb_rice_decode_stream in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `GolombRiceCoder` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_golomb_rice_geometric_entropy_coder");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `golomb_rice_decode_stream(coder, bits)` to GolombRiceCoder",
    history: [
      { role: "user", text: "implement GolombRiceCoder" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_golomb_rice_decode_stream");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    ["-I", "-c", `${code}\ng = GolombRiceCoder(3); assert golomb_rice_decode_stream(g, ''.join(g.encode_nonneg(x) for x in [0, 7, 22])) == [0, 7, 22]`],
    { timeout: 4000 },
  );
});

test("Wave 162.4: Linux SCM_TIMESTAMPING, Dolt Prolly Trees, HuggingFace SmolVLM & Schmidt Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `SO_TIMESTAMPING` and `SCM_TIMESTAMPING` PTP hardware clocks", history: [] })
      ?.route,
    "discourse:systems_linux_so_scm_timestamping_ptp_hardware_clock",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `Dolt` use Prolly Trees for Git-style SQL diff and merge?", history: [] })?.route,
    "discourse:db_dolt_prolly_tree_content_addressed_sql_branch_merge",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain HuggingFace `SmolVLM` pixel shuffle visual compression", history: [] })?.route,
    "discourse:ml_huggingface_smolvlm_pixel_shuffle_edge_compression",
  );
  const cg = tryGeneralCognition("Compute the Schmidt number for viscosity 1.5 mm^2/s and diffusivity 0.003 mm^2/s");
  assert.equal(cg?.route, "general:schmidt_mass_diffusivity_number");
  assert.match(cg?.answer ?? "", /\*\*500\*\*/);
});
