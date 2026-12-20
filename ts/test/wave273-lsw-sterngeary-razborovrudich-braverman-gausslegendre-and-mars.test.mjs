import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 273.1: LSW Ostwald Coarsening (#493) & Stern-Geary Corrosion Current (#494)", async () => {
  const engLs = new EpistemicComprehensionEngine();
  const rLs = await engLs.ingest(
    "An aged LSW nickel-aluminum superalloy has initial precipitate radius 3 nm, LSW coarsening rate constant 4.9 nm3/h, and isothermal aging time 20 h. LSW mean precipitate radius is 8.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rLs.verdict, "UNDERSTOOD");
  assert.match(rLs.markdownSummary, /5/);
  assert.equal((await engLs.tryResolveClarificationAsync("LSW mean precipitate radius is 5"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engLs.tryAnswerFollowUp("What is the LSW mean cubed radius?")?.answer ?? "", /\*\*125 nm3\*\*/);

  const engSg = new EpistemicComprehensionEngine();
  const rSg = await engSg.ingest(
    "A corroding Stern-Geary marine steel coupon has natural anodic Tafel slope 60 mV, natural cathodic Tafel slope 120 mV, and polarization resistance 200 ohm*cm2. Stern-Geary corrosion current density is 0.48.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rSg.verdict, "UNDERSTOOD");
  assert.match(rSg.markdownSummary, /0\.2/);
  assert.equal((await engSg.tryResolveClarificationAsync("Stern-Geary corrosion current density is 0.2"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engSg.tryAnswerFollowUp("What is the Stern-Geary proportionality voltage?")?.answer ?? "", /\*\*40 mV\*\*/);
});

test("Wave 273.2: Razborov-Rudich Natural Proofs Barrier & Braverman AC^0 Independence + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(
    planner.proveMathGoal("prove the Razborov-Rudich natural proofs barrier theorem").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Razborov-Rudich natural proofs barrier implies monotone circuit lower bounds cannot exist").verdict,
    "FALSIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Braverman's polylogarithmic independence theorem for AC^0 circuits").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Braverman's AC^0 theorem implies constant-wise independence fools AC^0").verdict,
    "FALSIFIED",
  );
});

test("Wave 273.3: Multi-Turn GaussLegendreQuadratureRule -> verify_gauss_legendre_exact_polynomial_degree in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `GaussLegendreQuadratureRule` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_gauss_legendre_2n_minus_1_quadrature_nodes_weights");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_gauss_legendre_exact_polynomial_degree()` to GaussLegendreQuadratureRule",
    history: [
      { role: "user", text: "implement GaussLegendreQuadratureRule" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_gauss_legendre_2n_minus_1_degree_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_gauss_legendre_exact_polynomial_degree() is True`], { timeout: 4000 });
});

test("Wave 273.4: max_map_count, PostgreSQL checkpoint_completion_target, MARS & LSW/Stern-Geary Calculators", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does Linux `max_map_count` limit mmap virtual memory areas in Elasticsearch and JVMs?", history: [] })?.route,
    "discourse:systems_linux_vm_max_map_count_vma_rbtree_maple_tree_limit",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `checkpoint_completion_target` smooth checkpointer NVMe write bursts?", history: [] })?.route,
    "discourse:db_postgres_checkpoint_completion_target_dirty_buffer_io_pacing",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `MARS optimizer` combine STORM variance reduction with adaptive preconditioning?", history: [] })?.route,
    "discourse:ml_mars_make_variance_reduction_shine_preconditioned_storm_llm",
  );
  const ls = tryGeneralCognition(
    "Compute LSW mean precipitate radius for initial precipitate radius 3 nm, coarsening rate constant 4.9 nm3/h, and aging time 20 h",
  );
  assert.equal(ls?.route, "general:lsw_coarsening_radius");
  assert.match(ls?.answer ?? "", /\*\*5 nm\*\*/);
  const sg = tryGeneralCognition(
    "Compute Stern-Geary corrosion current density for anodic Tafel slope 60 mV, cathodic Tafel slope 120 mV, and polarization resistance 200 ohm*cm2",
  );
  assert.equal(sg?.route, "general:stern_geary_corrosion");
  assert.match(sg?.answer ?? "", /\*\*0\.2 mA\/cm2\*\*/);
});
