import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 269.1: Hall-Petch Grain-Boundary Yield (#485) & Cottrell Solute Pinning (#486)", async () => {
  const engHp = new EpistemicComprehensionEngine();
  const rHp = await engHp.ingest(
    "A fine-grained Hall-Petch low-carbon steel sheet has friction lattice stress 120 MPa, Hall-Petch locking coefficient 600 MPa*sqrt_um, and average grain diameter 9 um. Hall-Petch yield strength is 240.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rHp.verdict, "UNDERSTOOD");
  assert.match(rHp.markdownSummary, /320/);
  assert.equal((await engHp.tryResolveClarificationAsync("Hall-Petch yield strength is 320"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engHp.tryAnswerFollowUp("What is the Hall-Petch grain-boundary strengthening increment?")?.answer ?? "", /\*\*200 MPa\*\*/);

  const engCo = new EpistemicComprehensionEngine();
  const rCo = await engCo.ingest(
    "An aged Cottrell interstitial carbon-iron alloy has solute-dislocation binding energy 120 pN*nm and activation volume 0.4 nm3. Cottrell unpinning stress is 190.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rCo.verdict, "UNDERSTOOD");
  assert.match(rCo.markdownSummary, /300/);
  assert.equal((await engCo.tryResolveClarificationAsync("Cottrell unpinning stress is 300"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engCo.tryAnswerFollowUp("What is the Cottrell thermal activation energy at half unpinning stress?")?.answer ?? "", /\*\*60 pN\*nm\*\*/);
});

test("Wave 269.2: Selberg Trace Formula & Margulis Superrigidity Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(
    planner.proveMathGoal("prove the Selberg trace formula on compact hyperbolic surfaces").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Selberg trace formula implies isospectral compact hyperbolic surfaces are necessarily isometric").verdict,
    "FALSIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Margulis's superrigidity theorem for irreducible lattices in higher-rank semisimple Lie groups").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Margulis's superrigidity theorem holds for lattices in SL_2(R)").verdict,
    "FALSIFIED",
  );
});

test("Wave 269.3: Multi-Turn NelderMeadSimplexMinimizer -> verify_nelder_mead_rosenbrock_descent in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `NelderMeadSimplexMinimizer` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_nelder_mead_1965_downhill_simplex_minimizer");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_nelder_mead_rosenbrock_descent()` to NelderMeadSimplexMinimizer",
    history: [
      { role: "user", text: "implement NelderMeadSimplexMinimizer" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_nelder_mead_rosenbrock_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_nelder_mead_rosenbrock_descent() is True`], { timeout: 4000 });
});

test("Wave 269.4: tcp_max_orphans, PostgreSQL temp_file_limit, Adan & Hall-Petch/Cottrell Calculators", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does Linux `tcp_max_orphans` defend socket slab memory against FIN-hold attacks?", history: [] })?.route,
    "discourse:systems_linux_tcp_max_orphans_fin_wait_out_of_socket_memory",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `temp_file_limit` guard disk space against runaway sort spills?", history: [] })?.route,
    "discourse:db_postgres_temp_file_limit_runaway_hash_sort_spill_guard",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `Adan` achieve Nesterov momentum extrapolation without extra forward passes?", history: [] })?.route,
    "discourse:ml_adan_adaptive_nesterov_momentum_single_gradient_extrapolation",
  );
  const hp = tryGeneralCognition(
    "Compute Hall-Petch yield strength for friction lattice stress 120 MPa, Hall-Petch locking coefficient 600 MPa*sqrt_um, and average grain diameter 9 um",
  );
  assert.equal(hp?.route, "general:hall_petch_yield");
  assert.match(hp?.answer ?? "", /\*\*320 MPa\*\*/);
  const co = tryGeneralCognition("Compute Cottrell unpinning stress for solute-dislocation binding energy 120 pN*nm and activation volume 0.4 nm3");
  assert.equal(co?.route, "general:cottrell_unpinning_stress");
  assert.match(co?.answer ?? "", /\*\*300 MPa\*\*/);
});
