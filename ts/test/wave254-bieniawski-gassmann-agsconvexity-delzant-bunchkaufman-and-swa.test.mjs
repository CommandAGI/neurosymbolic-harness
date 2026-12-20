import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 254.1: Bieniawski RMR Modulus (#455) & Gassmann Fluid-Substitution Bulk Modulus (#456) Epistemic Audit, Repair & Follow-Ups", async () => {
  const engBw = new EpistemicComprehensionEngine();
  const rBw = await engBw.ingest(
    "A jointed Bieniawski tunnel rock mass has base classification score 82 and unfavorable orientation penalty 7. Bieniawski rock mass modulus is 92.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rBw.verdict, "UNDERSTOOD");
  assert.match(rBw.markdownSummary, /\b50\b/);
  assert.equal((await engBw.tryResolveClarificationAsync("Bieniawski rock mass modulus is 50"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engBw.tryAnswerFollowUp("What is the Bieniawski adjusted RMR score?")?.answer ?? "", /\*\*75\*\*/);

  const engGs = new EpistemicComprehensionEngine();
  const rGs = await engGs.ingest(
    "A porous Gassmann sandstone reservoir has dry frame bulk modulus 16 GPa, mineral grain bulk modulus 40 GPa, porosity 0.2, and pore fluid bulk modulus 2.5 GPa. Gassmann saturated bulk modulus is 31.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rGs.verdict, "UNDERSTOOD");
  assert.match(rGs.markdownSummary, /\b20\b/);
  assert.equal((await engGs.tryResolveClarificationAsync("Gassmann saturated bulk modulus is 20"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engGs.tryAnswerFollowUp("What is the Gassmann fluid stiffening increment?")?.answer ?? "", /\*\*4 GPa\*\*/);
});

test("Wave 254.2: Atiyah-Guillemin-Sternberg Convexity Theorem & Delzant Classification Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(
    planner.proveMathGoal("prove the Atiyah-Guillemin-Sternberg convexity theorem for Hamiltonian torus moment maps").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal(
      "prove the Atiyah-Guillemin-Sternberg convexity theorem implies non-abelian SU(2) or SO(3) full moment map image is always convex",
    ).verdict,
    "FALSIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Delzant's classification theorem for symplectic toric manifolds").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Delzant's classification theorem implies every rational convex polytope gives a smooth symplectic manifold").verdict,
    "FALSIFIED",
  );
});

test("Wave 254.3: Multi-Turn BunchKaufmanPivotLdlt -> verify_bunch_kaufman_indefinite_ldlt in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `BunchKaufmanPivotLdlt` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_bunch_kaufman_1977_symmetric_indefinite_block_ldlt");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_bunch_kaufman_indefinite_ldlt()` to BunchKaufmanPivotLdlt",
    history: [
      { role: "user", text: "implement BunchKaufmanPivotLdlt" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_bunch_kaufman_saddle_block_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_bunch_kaufman_indefinite_ldlt() is True`], { timeout: 4000 });
});

test("Wave 254.4: Linux watermark_boost_factor, PostgreSQL logical_decoding_work_mem, SWA & Direct Solvers", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does Linux `vm.watermark_boost_factor` trigger background kswapd reclaim?", history: [] })?.route,
    "discourse:systems_linux_vm_watermark_boost_factor_compaction_kswapd",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `logical_decoding_work_mem` bound ReorderBuffer memory?", history: [] })?.route,
    "discourse:db_postgres_logical_decoding_work_mem_reorderbuffer_spill",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `Stochastic Weight Averaging` find wider flat minima?", history: [] })?.route,
    "discourse:ml_stochastic_weight_averaging_izmailov_flat_minima",
  );
  const bw = tryGeneralCognition(
    "Compute Bieniawski rock mass modulus for base score 82 and penalty 7",
  );
  assert.equal(bw?.route, "general:bieniawski_rmr_modulus");
  assert.match(bw?.answer ?? "", /\*\*50 GPa\*\*/);
  const gs = tryGeneralCognition(
    "Compute Gassmann saturated bulk modulus for dry frame bulk modulus 16 GPa, mineral grain bulk modulus 40 GPa, porosity 0.2, and pore fluid bulk modulus 2.5 GPa",
  );
  assert.equal(gs?.route, "general:gassmann_bulk_modulus");
  assert.match(gs?.answer ?? "", /\*\*20 GPa\*\*/);
});
