import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 187.1: Bingham Viscoplastic Number + Viscous Stress QA & Sommerfeld Journal-Bearing Number + Petroff Friction QA", async () => {
  const engBn = new EpistemicComprehensionEngine();
  const rBn = await engBn.ingest(
    "A viscoplastic drilling-mud duct flow has yield stress 30 Pa, duct width 0.04 m, plastic viscosity 0.2 Pa*s, and mean velocity 1.5 m/s. Bingham number is 9.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rBn.verdict, "UNDERSTOOD");
  assert.match(rBn.markdownSummary, /\b4\b/);
  assert.equal((await engBn.tryResolveClarificationAsync("Bingham number is 4"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engBn.tryAnswerFollowUp("What is the Bingham viscous shear stress?")?.answer ?? "", /\*\*7\.5 Pa\*\*/);

  const engSm = new EpistemicComprehensionEngine();
  const rSm = await engSm.ingest(
    "A hydrodynamic journal bearing has radius-to-clearance ratio 500, lubricant viscosity 0.04 Pa*s, shaft speed 25 rev/s, and bearing pressure 2000000 Pa. Sommerfeld number is 0.4.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rSm.verdict, "UNDERSTOOD");
  assert.match(rSm.markdownSummary, /0\.125/);
  assert.equal((await engSm.tryResolveClarificationAsync("Sommerfeld number is 0.125"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engSm.tryAnswerFollowUp("What is the Sommerfeld Petroff friction?")?.answer ?? "", /0\.004935/);
});

test("Wave 187.2: Cohen-Seidenberg Going-Up & Lasker-Noether Primary Decomposition Theorems + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove the Cohen-Seidenberg going-up theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove the Cohen-Seidenberg going-up theorem for Z[1/2] over Z").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove the Lasker-Noether primary decomposition theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove by Lasker-Noether that embedded primary components are unique").verdict,
    "FALSIFIED",
  );
});

test("Wave 187.3: Multi-Turn ManacherPalindromicSubstring -> manacher_count_all_palindromic_substrings in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `ManacherPalindromicSubstring` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_glenn_manacher_1975_linear_time_palindrome_mirror_radii");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `manacher_count_all_palindromic_substrings(s)` to ManacherPalindromicSubstring",
    history: [
      { role: "user", text: "implement ManacherPalindromicSubstring" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_manacher_count_all_palindromic_substrings");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    ["-I", "-c", `${code}\nassert manacher_count_all_palindromic_substrings('aaa') == 6`],
    { timeout: 4000 },
  );
});

test("Wave 187.4: Linux TCP_LINGER2, pg_squeeze, DeepSeek-Prover-V2 & Bingham/Sommerfeld Solvers", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `TCP_LINGER2` orphaned FIN_WAIT2 lifetime override", history: [] })?.route,
    "discourse:systems_linux_tcp_linger2_orphaned_fin_wait2_socket_reclamation",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `pg_squeeze` rebuild bloated Postgres heap tables online?", history: [] })?.route,
    "discourse:db_pg_squeeze_logical_decoding_online_lockfree_table_compaction",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `DeepSeek-Prover-V2` subgoal decomposition formal Lean-4 proof search", history: [] })?.route,
    "discourse:ml_deepseek_prover_v2_recursive_subgoal_lean4_curriculum_rl",
  );
  const cgBn = tryGeneralCognition(
    "Compute the Bingham number for yield stress 30 Pa, width 0.04 m, viscosity 0.2 Pa*s, and velocity 1.5 m/s",
  );
  assert.equal(cgBn?.route, "general:bingham_viscoplastic_number");
  assert.match(cgBn?.answer ?? "", /\*\*4\*\*/);
  const cgSm = tryGeneralCognition(
    "Compute the Sommerfeld number for ratio 500, viscosity 0.04 Pa*s, speed 25 rev/s, and pressure 2000000 Pa",
  );
  assert.equal(cgSm?.route, "general:sommerfeld_bearing_number");
  assert.match(cgSm?.answer ?? "", /\*\*0\.125\*\*/);
});
