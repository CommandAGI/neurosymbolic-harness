import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 301.1 (HISTORIC 550TH EPISTEMIC FAMILY MILESTONE!!): Hertzian Contact (#549) & Stribeck Lubrication (#550!)", async () => {
  const engHz = new EpistemicComprehensionEngine();
  const rHz = await engHz.ingest(
    "A pressed Hertzian ceramic ball-bearing contact has three-quarter load-radius product 216 mm3*N and reduced contact modulus 27 N/mm2. Hertzian contact radius is 3.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rHz.verdict, "UNDERSTOOD");
  assert.match(rHz.markdownSummary, /\b2\b/);
  assert.equal((await engHz.tryResolveClarificationAsync("Hertzian contact radius is 2"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engHz.tryAnswerFollowUp("What is the Hertzian contact circle area factor?")?.answer ?? "", /\*\*4 mm2\*\*/);

  const engSt = new EpistemicComprehensionEngine();
  const rSt = await engSt.ingest(
    "A lubricated Stribeck journal bearing film has dynamic oil viscosity 0.04 Pa*s, sliding surface speed 15 m/s, and nominal bearing pressure 1.2 MPa. Stribeck lubrication number is 0.85.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rSt.verdict, "UNDERSTOOD");
  assert.match(rSt.markdownSummary, /0\.5/);
  assert.equal((await engSt.tryResolveClarificationAsync("Stribeck lubrication number is 0.5"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engSt.tryAnswerFollowUp("What is the Stribeck viscous shear product?")?.answer ?? "", /\*\*0\.6 Pa\*m\*\*/);
});

test("Wave 301.2: Sipser-Gacs-Lautemann BPP-in-Sigma_2^p & Adleman's BPP-in-P/poly Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("Prove the Sipser-Gacs-Lautemann theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("Prove the Sipser-Lautemann theorem proves BPP is contained in NP").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("Prove Adleman's BPP non-uniform derandomization theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("Prove Adleman's theorem gives uniform P = BPP").verdict,
    "FALSIFIED",
  );
});

test("Wave 301.3: Multi-Turn SuffixArrayKasaiLcp -> verify_kasai_lcp_distinct_substring_count in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "Implement `SuffixArrayKasaiLcp` in Python", history: [] });
  assert.ok(t1?.handled && t1.pythonCodeToVerify);
  const t2 = tryMultiTurnDiscourse({
    prompt: "Add `verify_kasai_lcp_distinct_substring_count()` to SuffixArrayKasaiLcp",
    history: [
      { role: "user", text: "Implement `SuffixArrayKasaiLcp` in Python" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2?.handled && t2.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { stdio: "pipe" });
});

test("Wave 301.4: TCP_AO_ADD_KEY, PostgreSQL transaction_timeout, OrthoAdam & Direct Calculators", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does Linux `TCP_AO_ADD_KEY` enable hitless BGP key rotation?", history: [] })?.route,
    "discourse:systems_linux_tcp_ao_add_key_rfc5925_bgp_hitless_key_rotation",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does PostgreSQL `transaction_timeout` bound total transaction wall-clock lifespan?", history: [] })?.route,
    "discourse:db_postgres_transaction_timeout_pg17_active_plus_idle_bound",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does `OrthoAdam` decouple angular updates from radial norm drift?", history: [] })?.route,
    "discourse:ml_orthoadam_orthogonal_gradient_projection_adam_generalization",
  );
  assert.match(
    tryGeneralCognition("Compute Hertzian contact radius for three-quarter load-radius product 216 mm3*N and reduced contact modulus 27 N/mm2")?.answer ?? "",
    /\*\*2 mm\*\*/,
  );
  assert.match(
    tryGeneralCognition("Compute Stribeck lubrication number for dynamic oil viscosity 0.04 Pa*s, sliding surface speed 15 m/s, and nominal bearing pressure 1.2 MPa")?.answer ?? "",
    /\*\*0\.5\*\*/,
  );
});
