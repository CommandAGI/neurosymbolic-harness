import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 219.1: Kostiakov Cumulative Infiltration + Rate QA & Chezy Channel Velocity + Friction Product QA", async () => {
  const engKs = new EpistemicComprehensionEngine();
  const rKs = await engKs.ingest(
    "A furrow-irrigated Kostiakov field has infiltration prefactor 12, irrigation time 16 hr, and Kostiakov exponent 0.75. Kostiakov cumulative infiltration is 54.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rKs.verdict, "UNDERSTOOD");
  assert.match(rKs.markdownSummary, /\b96\b/);
  assert.equal((await engKs.tryResolveClarificationAsync("Kostiakov cumulative infiltration is 96"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engKs.tryAnswerFollowUp("What is the Kostiakov instantaneous rate?")?.answer ?? "", /\*\*4\.5 mm\/hr\*\*/);

  const engCz = new EpistemicComprehensionEngine();
  const rCz = await engCz.ingest(
    "A trapezoidal Chezy irrigation canal has Chezy coefficient 60 m0.5/s, hydraulic radius 2.25 m, and bed slope 0.0004. Chezy channel velocity is 3.4.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rCz.verdict, "UNDERSTOOD");
  assert.match(rCz.markdownSummary, /\b1\.8\b/);
  assert.equal((await engCz.tryResolveClarificationAsync("Chezy channel velocity is 1.8"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engCz.tryAnswerFollowUp("What is the Chezy friction product?")?.answer ?? "", /\*\*0\.0009 m\*\*/);
});

test("Wave 219.2: Liouville-Arnold Action-Angle Theorem & Chern-Gauss-Bonnet Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove the Liouville-Arnold integrable Hamiltonian theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove the Liouville-Arnold theorem yields tori on non-compact level sets").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove the Chern-Gauss-Bonnet theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove the Chern-Gauss-Bonnet theorem holds on a disk without boundary geodesic curvature").verdict,
    "FALSIFIED",
  );
});

test("Wave 219.3: Multi-Turn SchieberVishkinBitwiseLCA -> verify_schieber_vishkin_all_pairs_lca in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `SchieberVishkinBitwiseLCA` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_schieber_vishkin_1988_bitwise_inlabel_o1_lca");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_schieber_vishkin_all_pairs_lca()` to SchieberVishkinBitwiseLCA",
    history: [
      { role: "user", text: "implement SchieberVishkinBitwiseLCA" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_schieber_vishkin_bitwise_lca_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    ["-I", "-c", `${code}\nassert verify_schieber_vishkin_all_pairs_lca() is True`],
    { timeout: 4000 },
  );
});

test("Wave 219.4: PR_SET_CHILD_SUBREAPER, PostgreSQL dict_int, Logic-RL & Chezy Velocity Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `PR_SET_CHILD_SUBREAPER` user-space orphan process subreaping", history: [] })?.route,
    "discourse:systems_linux_pr_set_child_subreaper_userspace_supervisor_orphan_reaping",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `dict_int` prevent full-text tsearch dictionary bloat on numeric tokens?", history: [] })?.route,
    "discourse:db_postgres_dict_int_tsearch_numeric_lexeme_maxlen_bloat_control",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `Logic-RL` Knights-and-Knaves rule-based RL reasoning transfer", history: [] })?.route,
    "discourse:ml_logic_rl_procedural_knights_and_knaves_cross_domain_math_transfer",
  );
  const cz = tryGeneralCognition(
    "Compute Chezy channel velocity for coefficient 60 m0.5/s, hydraulic radius 2.25 m, and slope 0.0004",
  );
  assert.equal(cz?.route, "general:chezy_channel_velocity");
  assert.match(cz?.answer ?? "", /\*\*1\.8 m\/s\*\*/);
});
