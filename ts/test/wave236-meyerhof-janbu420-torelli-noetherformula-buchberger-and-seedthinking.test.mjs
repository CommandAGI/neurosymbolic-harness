import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 236.1: Meyerhof Eccentric Footing (#419) & Janbu Corrected Slices (#420!) Epistemic Audit", async () => {
  const engMy = new EpistemicComprehensionEngine();
  const rMy = await engMy.ingest(
    "An eccentrically-loaded Meyerhof strip footing has total width 4 m, load eccentricity 0.6 m, and ultimate bearing pressure 250 kPa. Meyerhof eccentric line capacity is 950.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rMy.verdict, "UNDERSTOOD");
  assert.match(rMy.markdownSummary, /\b700\b/);
  assert.equal(
    (await engMy.tryResolveClarificationAsync("Meyerhof eccentric line capacity is 700"))?.report?.verdict,
    "UNDERSTOOD",
  );
  assert.match(engMy.tryAnswerFollowUp("What is the Meyerhof effective footing width?")?.answer ?? "", /\*\*2\.8 m\*\*/);

  const engJb = new EpistemicComprehensionEngine();
  const rJb = await engJb.ingest(
    "A non-circular Janbu landslide profile has correction factor 1.08, horizontal shear resistance 450 kN/m, and horizontal driving force 300 kN/m. Janbu corrected safety factor is 0.95.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rJb.verdict, "UNDERSTOOD");
  assert.match(rJb.markdownSummary, /1\.62/);
  assert.equal((await engJb.tryResolveClarificationAsync("Janbu corrected safety factor is 1.62"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engJb.tryAnswerFollowUp("What is the Janbu uncorrected force ratio?")?.answer ?? "", /\*\*1\.5\*\*/);
});

test("Wave 236.2: Torelli's Theorem for Compact Riemann Surfaces & Noether's Surface Formula + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Torelli's theorem for compact Riemann surfaces").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Torelli's theorem for unpolarized Jacobian varieties without polarization").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Noether's surface formula on compact complex surfaces").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Noether's surface formula allows a compact complex surface with K^2 = 1 and c_2 = 1").verdict,
    "FALSIFIED",
  );
});

test("Wave 236.3: Multi-Turn BuchbergerGroebnerBasis2Var -> verify_buchberger_lex_elimination_ideal in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `BuchbergerGroebnerBasis2Var` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_buchberger_1965_spolynomial_groebner_basis");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_buchberger_lex_elimination_ideal()` to BuchbergerGroebnerBasis2Var",
    history: [
      { role: "user", text: "implement BuchbergerGroebnerBasis2Var" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_buchberger_lex_elimination_membership_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_buchberger_lex_elimination_ideal() is True`], { timeout: 4000 });
});

test("Wave 236.4: PR_SET_PTRACER, PostgreSQL sslinfo, Seed-Thinking-v1.5 & Meyerhof/Janbu Solvers", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `PR_SET_PTRACER` Yama LSM crash-handler ptrace delegation", history: [] })?.route,
    "discourse:systems_linux_pr_set_ptracer_yama_lsm_directed_crash_debugger_delegation",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `sslinfo` `ssl_client_dn` expose mTLS certificates?", history: [] })?.route,
    "discourse:db_postgres_sslinfo_mtls_x509_peer_certificate_sql_introspection",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain ByteDance `Seed-Thinking-v1.5` STEM verifiers and pairwise creative RM", history: [] })
      ?.route,
    "discourse:ml_seed_thinking_v15_stem_verifiers_plus_pairwise_creative_rm_moe_rl",
  );
  const my = tryGeneralCognition(
    "Compute Meyerhof eccentric line capacity for total width 4 m, eccentricity 0.6 m, and bearing pressure 250 kPa",
  );
  assert.equal(my?.route, "general:meyerhof_eccentric_capacity");
  assert.match(my?.answer ?? "", /\*\*700 kN\/m\*\*/);
  const jb = tryGeneralCognition(
    "Compute Janbu corrected safety factor for correction factor 1.08, shear resistance 450 kN/m, and driving force 300 kN/m",
  );
  assert.equal(jb?.route, "general:janbu_safety_factor");
  assert.match(jb?.answer ?? "", /\*\*1\.62\*\*/);
});
