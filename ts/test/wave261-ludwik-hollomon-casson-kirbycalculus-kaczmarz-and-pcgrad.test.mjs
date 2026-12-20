import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 261.1: Ludwik Flow Stress (#469) & Hollomon Power-Law Plasticity (#470) Epistemic Audit, Repair & Follow-Ups", async () => {
  const engLw = new EpistemicComprehensionEngine();
  const rLw = await engLw.ingest(
    "A cold-worked Ludwik copper bar has initial yield stress 90 MPa, hardening coefficient 400 MPa, true plastic strain 0.25, and hardening exponent 0.5. Ludwik flow stress is 185.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rLw.verdict, "UNDERSTOOD");
  assert.match(rLw.markdownSummary, /290/);
  assert.equal((await engLw.tryResolveClarificationAsync("Ludwik flow stress is 290"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engLw.tryAnswerFollowUp("What is the Ludwik strain hardening increment?")?.answer ?? "", /\*\*200 MPa\*\*/);

  const engHo = new EpistemicComprehensionEngine();
  const rHo = await engHo.ingest(
    "An annealed Hollomon sheet-metal blank has strength coefficient 640 MPa, true plastic strain 0.0625, and strain-hardening exponent 0.25. Hollomon true flow stress is 495.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rHo.verdict, "UNDERSTOOD");
  assert.match(rHo.markdownSummary, /320/);
  assert.equal((await engHo.tryResolveClarificationAsync("Hollomon true flow stress is 320"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engHo.tryAnswerFollowUp("What is the Hollomon necking instability strain?")?.answer ?? "", /\*\*0\.25\*\*/);
});

test("Wave 261.2: Casson Invariant Surgery Formula & Kirby Framed Link Calculus Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(
    planner.proveMathGoal("prove Casson's invariant surgery formula for integral homology 3-spheres").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Casson's invariant vanishes for every integral homology 3-sphere").verdict,
    "FALSIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Kirby's calculus theorem relating framed link surgeries of 3-manifolds").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Kirby's calculus theorem shows handle slides K_2 alone without blow-ups K_1 suffice").verdict,
    "FALSIFIED",
  );
});

test("Wave 261.3: Multi-Turn KaczmarzRandomizedRowProjector -> verify_kaczmarz_hyperplane_projection in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `KaczmarzRandomizedRowProjector` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_kaczmarz_1937_strohmer_vershynin_hyperplane_projection");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_kaczmarz_hyperplane_projection()` to KaczmarzRandomizedRowProjector",
    history: [
      { role: "user", text: "implement KaczmarzRandomizedRowProjector" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_kaczmarz_overdetermined_hyperplane_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_kaczmarz_hyperplane_projection() is True`], { timeout: 4000 });
});

test("Wave 261.4: Linux compaction_proactiveness, PostgreSQL recursive_worktable_factor, PCGrad & Direct Solvers", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does Linux `vm.compaction_proactiveness` defragment pages for THP?", history: [] })?.route,
    "discourse:systems_linux_vm_compaction_proactiveness_kcompactd_thp",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `recursive_worktable_factor` estimate recursive CTE rows?", history: [] })?.route,
    "discourse:db_postgres_recursive_worktable_factor_cte_join_cardinality",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `PCGrad` project conflicting multi-task gradients?", history: [] })?.route,
    "discourse:ml_pcgrad_projecting_conflicting_multitask_gradients",
  );
  const lw = tryGeneralCognition(
    "Compute Ludwik flow stress for yield stress 90 MPa, coefficient 400 MPa, plastic strain 0.25, and exponent 0.5",
  );
  assert.equal(lw?.route, "general:ludwik_flow_stress");
  assert.match(lw?.answer ?? "", /\*\*290 MPa\*\*/);
  const ho = tryGeneralCognition(
    "Compute Hollomon true flow stress for coefficient 640 MPa, plastic strain 0.0625, and exponent 0.25",
  );
  assert.equal(ho?.route, "general:hollomon_true_stress");
  assert.match(ho?.answer ?? "", /\*\*320 MPa\*\*/);
});
