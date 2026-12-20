import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 266.1 (480TH EPISTEMIC FAMILY MILESTONE!!): Paris-Erdogan Crack Growth (#479) & Gurson Void Yield (#480)", async () => {
  const engPe = new EpistemicComprehensionEngine();
  const rPe = await engPe.ingest(
    "A cracked Paris-Erdogan wing spar has growth coefficient 0.0005, stress-intensity range 10 MPa*sqrt_m, and Paris exponent 3. Paris-Erdogan crack growth rate is 0.85.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rPe.verdict, "UNDERSTOOD");
  assert.match(rPe.markdownSummary, /0\.5/);
  assert.equal((await engPe.tryResolveClarificationAsync("Paris-Erdogan crack growth rate is 0.5"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engPe.tryAnswerFollowUp("What is the Paris-Erdogan 1000-cycle crack advance?")?.answer ?? "", /\*\*500 um\*\*/);

  const engGu = new EpistemicComprehensionEngine();
  const rGu = await engGu.ingest(
    "A porous Gurson ductile weldment has matrix yield strength 500 MPa, Tvergaard interaction factor 1.5, void volume fraction 0.12, and triaxiality hyperbolic factor 1. Gurson porous yield stress is 470.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rGu.verdict, "UNDERSTOOD");
  assert.match(rGu.markdownSummary, /410/);
  assert.equal((await engGu.tryResolveClarificationAsync("Gurson porous yield stress is 410"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engGu.tryAnswerFollowUp("What is the Gurson yield loss?")?.answer ?? "", /\*\*90 MPa\*\*/);
});

test("Wave 266.2: Ozsvath-Szabo Knot Floer Genus Detection & Kronheimer-Mrowka Khovanov Unknot Detection + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(
    planner.proveMathGoal("prove the Ozsvath-Szabo knot Floer genus detection theorem").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Ozsvath-Szabo knot Floer genus theorem implies Alexander polynomial Delta_K(t) = 1 detects the unknot").verdict,
    "FALSIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Kronheimer-Mrowka Khovanov homology unknot detection theorem").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Kronheimer-Mrowka Khovanov unknot theorem implies Jones polynomial V_L(t) detects all unlinks").verdict,
    "FALSIFIED",
  );
});

test("Wave 266.3: Multi-Turn SuccessiveOverRelaxationSor -> verify_sor_optimal_omega_acceleration in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `SuccessiveOverRelaxationSor` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_young_1950_successive_over_relaxation_sor");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_sor_optimal_omega_acceleration()` to SuccessiveOverRelaxationSor",
    history: [
      { role: "user", text: "implement SuccessiveOverRelaxationSor" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_sor_kahan_young_relaxation_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_sor_optimal_omega_acceleration() is True`], { timeout: 4000 });
});

test("Wave 266.4: extfrag_threshold, PostgreSQL autovacuum_work_mem, Nash-MTL & Paris-Erdogan/Gurson Calculators", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does Linux `extfrag_threshold` decide between memory compaction and page reclaim?", history: [] })?.route,
    "discourse:systems_linux_vm_extfrag_threshold_compaction_vs_reclaim",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `autovacuum_work_mem` avoid multi-pass B-tree index vacuuming?", history: [] })?.route,
    "discourse:db_postgres_autovacuum_work_mem_dead_tid_single_index_pass",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `Nash-MTL` achieve scale-invariant multi-task gradient bargaining?", history: [] })?.route,
    "discourse:ml_nashmtl_scale_invariant_nash_bargaining_multitask_gradients",
  );
  const pe = tryGeneralCognition(
    "Compute Paris-Erdogan crack growth rate for growth coefficient 0.0005, stress-intensity range 10 MPa*sqrt_m, and Paris exponent 3",
  );
  assert.equal(pe?.route, "general:paris_erdogan_crack_growth");
  assert.match(pe?.answer ?? "", /\*\*0\.5 um\/cycle\*\*/);
  const gu = tryGeneralCognition(
    "Compute Gurson porous yield stress for matrix yield strength 500 MPa, Tvergaard interaction factor 1.5, void volume fraction 0.12, and triaxiality hyperbolic factor 1",
  );
  assert.equal(gu?.route, "general:gurson_porous_yield");
  assert.match(gu?.answer ?? "", /\*\*410 MPa\*\*/);
});
