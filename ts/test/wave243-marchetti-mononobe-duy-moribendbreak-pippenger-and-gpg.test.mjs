import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 243.1: Marchetti Flat Dilatometer Index (#433) & Mononobe-Okabe Seismic Thrust (#434) Epistemic Audit", async () => {
  const engMc = new EpistemicComprehensionEngine();
  const rMc = await engMc.ingest(
    "An in-situ Marchetti flat dilatometer sounding has lift-off pressure 220 kPa, expansion pressure 460 kPa, and equilibrium pore pressure 60 kPa. Marchetti material index is 0.45.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rMc.verdict, "UNDERSTOOD");
  assert.match(rMc.markdownSummary, /1\.5/);
  assert.equal((await engMc.tryResolveClarificationAsync("Marchetti material index is 1.5"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engMc.tryAnswerFollowUp("What is the Marchetti dilatometer modulus?")?.answer ?? "", /\*\*8328 kPa\*\*/);

  const engMo = new EpistemicComprehensionEngine();
  const rMo = await engMo.ingest(
    "A seismic Mononobe retaining wall has backfill unit weight 20 kN/m3, wall height 6 m, dynamic active coefficient 0.45, and vertical seismic coefficient 0.1. Mononobe seismic thrust is 82.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rMo.verdict, "UNDERSTOOD");
  assert.match(rMo.markdownSummary, /145\.8/);
  assert.equal((await engMo.tryResolveClarificationAsync("Mononobe seismic thrust is 145.8"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engMo.tryAnswerFollowUp("What is the Mononobe hydrostatic wall scale?")?.answer ?? "", /\*\*360 kN\/m\*\*/);
});

test("Wave 243.2: Donaldson-Uhlenbeck-Yau Theorem & Mori's Bend-and-Break Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove the Donaldson-Uhlenbeck-Yau theorem on Hermitian-Einstein metrics").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove the Donaldson-Uhlenbeck-Yau theorem says a non-split semistable extension admits Hermitian-Einstein")
      .verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Mori's bend-and-break rational curve theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Mori's rational curve theorem on an Abelian variety when K_X is trivial").verdict,
    "FALSIFIED",
  );
});

test("Wave 243.3: Multi-Turn PippengerBucketMultiScalarMul -> verify_pippenger_bucket_msm_equivalence in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `PippengerBucketMultiScalarMul` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_pippenger_1976_bucket_suffix_sum_multiscalar_multiplication");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_pippenger_bucket_msm_equivalence()` to PippengerBucketMultiScalarMul",
    history: [
      { role: "user", text: "implement PippengerBucketMultiScalarMul" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_pippenger_window_bucket_suffix_sum_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_pippenger_bucket_msm_equivalence() is True`], { timeout: 4000 });
});

test("Wave 243.4: PR_SET_UNALIGN, PostgreSQL dict_xsyn, GPG Group Policy Gradient & Marchetti/Mononobe Solvers", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `PR_SET_UNALIGN` (`PR_UNALIGN_SIGBUS` vs `PR_UNALIGN_NOPRINT`)", history: [] })?.route,
    "discourse:systems_linux_pr_set_unalign_sigbus_vs_kernel_fixup_emulation",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `dict_xsyn` Extended Synonym Dictionary expand full-text tokens?", history: [] })
      ?.route,
    "discourse:db_postgres_dict_xsyn_asymmetric_index_vs_query_synonym_expansion",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `GPG` Group Policy Gradient minimalist unclipped KL-free RL", history: [] })?.route,
    "discourse:ml_gpg_group_policy_gradient_minimalist_unclipped_kl_free_rl",
  );
  const mc = tryGeneralCognition(
    "Compute Marchetti material index for lift-off pressure 220 kPa, expansion pressure 460 kPa, and pore pressure 60 kPa",
  );
  assert.equal(mc?.route, "general:marchetti_material_index");
  assert.match(mc?.answer ?? "", /\*\*1\.5\*\*/);
  const mo = tryGeneralCognition(
    "Compute Mononobe seismic thrust for unit weight 20 kN/m3, wall height 6 m, active coefficient 0.45, and seismic coefficient 0.1",
  );
  assert.equal(mo?.route, "general:mononobe_okabe_thrust");
  assert.match(mo?.answer ?? "", /\*\*145\.8 kN\/m\*\*/);
});
