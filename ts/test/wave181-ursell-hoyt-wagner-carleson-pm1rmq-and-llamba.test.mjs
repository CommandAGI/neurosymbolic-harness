import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 181.1: Ursell Shallow-Water Wave Number + Regime QA & Hoyt Fading Major/Minor Quadrature Variance QA", async () => {
  const engUr = new EpistemicComprehensionEngine();
  const rUr = await engUr.ingest(
    "A shallow-water coastal wave has wave height 0.5 m, wavelength 20 m, and water depth 2 m. Ursell number is 12.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rUr.verdict, "UNDERSTOOD");
  assert.match(rUr.markdownSummary, /\b25\b/);
  assert.equal((await engUr.tryResolveClarificationAsync("Ursell number is 25"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engUr.tryAnswerFollowUp("What is the Ursell wave regime?")?.answer ?? "", /moderately nonlinear shallow-water/);

  const engHy = new EpistemicComprehensionEngine();
  const rHy = await engHy.ingest(
    "A Hoyt multipath fading envelope has fading severity parameter 0.5 and mean envelope power 10. Hoyt major quadrature variance is 5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rHy.verdict, "UNDERSTOOD");
  assert.match(rHy.markdownSummary, /\b8\b/);
  assert.equal((await engHy.tryResolveClarificationAsync("Hoyt major quadrature variance is 8"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engHy.tryAnswerFollowUp("What is the Hoyt minor quadrature variance?")?.answer ?? "", /\*\*2\*\*/);
});

test("Wave 181.2: Wagner's Planar Graph Minor & Carleson's L2 Fourier Convergence Theorems + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Wagner's planar graph minor theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove by Wagner's theorem that the Petersen graph contains a K_5 subdivision").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Carleson's L^2 Fourier convergence theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Carleson's theorem holds for every L^1([-pi, pi]) function").verdict,
    "FALSIFIED",
  );
});

test("Wave 181.3: Multi-Turn BenderFarachColtonPlusMinusOneRMQ -> rmq_range_argmin_and_min in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `BenderFarachColtonPlusMinusOneRMQ` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_bender_farach_colton_2000_four_russians_pm1_rmq");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `rmq_range_argmin_and_min(rmq, l, r)` to BenderFarachColtonPlusMinusOneRMQ",
    history: [
      { role: "user", text: "implement BenderFarachColtonPlusMinusOneRMQ" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_rmq_range_argmin_and_min");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    [
      "-I",
      "-c",
      `${code}\neuler = [0,1,2,1,2,3,2,1,0,1,2,1,0]; rmq = BenderFarachColtonPlusMinusOneRMQ(euler); assert rmq_range_argmin_and_min(rmq, 2, 7) == (3, 1)`,
    ],
    { timeout: 4000 },
  );
});

test("Wave 181.4: Linux SO_CNX_ADVICE, Mooncake pg_mooncake, Cartesia Llamba MOHAWK & Ursell Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `SO_CNX_ADVICE` negative routing cache feedback on retransmit", history: [] })?.route,
    "discourse:systems_linux_so_cnx_advice_negative_dst_route_rehash_feedback",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `pg_mooncake` mirror Postgres tables into Iceberg columnstores?", history: [] })?.route,
    "discourse:db_mooncake_pg_mooncake_duckdb_columnstore_iceberg_mirror",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Cartesia `Llamba` MOHAWK cross-architecture matrix orientation distillation", history: [] })?.route,
    "discourse:ml_cartesia_rene_llamba_mohawk_matrix_orientation_ssm_distillation",
  );
  const cg = tryGeneralCognition("Compute the Ursell number for wave height 0.5 m, wavelength 20 m, and water depth 2 m");
  assert.equal(cg?.route, "general:ursell_shallow_wave_number");
  assert.match(cg?.answer ?? "", /\*\*25\*\*/);
});
