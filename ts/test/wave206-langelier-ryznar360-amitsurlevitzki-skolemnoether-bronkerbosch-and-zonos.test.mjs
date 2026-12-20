import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 206.1 (360th Epistemic Family Milestone!): Langelier Saturation Index + Tendency QA & Ryznar Stability Index + Delta QA", async () => {
  const engLa = new EpistemicComprehensionEngine();
  const rLa = await engLa.ingest(
    "A recirculating cooling-tower basin has measured water pH 8.4 and calcite saturation pH 7.6. Langelier saturation index is 0.2.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rLa.verdict, "UNDERSTOOD");
  assert.match(rLa.markdownSummary, /\b0\.8\b/);
  assert.equal((await engLa.tryResolveClarificationAsync("Langelier saturation index is 0.8"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engLa.tryAnswerFollowUp("What is the Langelier scaling tendency?")?.answer ?? "", /scale-forming/i);

  const engRy = new EpistemicComprehensionEngine();
  const rRy = await engRy.ingest(
    "A municipal boiler feedwater line has calcite saturation pH 7.5 and measured bulk pH 8.2. Ryznar stability index is 5.1.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rRy.verdict, "UNDERSTOOD");
  assert.match(rRy.markdownSummary, /\b6\.8\b/);
  assert.equal((await engRy.tryResolveClarificationAsync("Ryznar stability index is 6.8"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engRy.tryAnswerFollowUp("What is the Ryznar Langelier delta?")?.answer ?? "", /\*\*0\.7\*\*/);
});

test("Wave 206.2: Amitsur-Levitzki Polynomial Identity Theorem & Skolem-Noether Automorphism Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove the Amitsur-Levitzki polynomial identity theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove the Amitsur-Levitzki theorem holds at degree 2n - 1").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove the Skolem-Noether central simple algebra theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove the Skolem-Noether theorem holds for non-central complex conjugation on C over R").verdict,
    "FALSIFIED",
  );
});

test("Wave 206.3: Multi-Turn BronKerboschPivotMaximalCliques -> bron_kerbosch_clique_number in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `BronKerboschPivotMaximalCliques` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_bron_kerbosch_tomita_2006_pivoted_maximal_cliques");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `bron_kerbosch_clique_number(n, edges)` to BronKerboschPivotMaximalCliques",
    history: [
      { role: "user", text: "implement BronKerboschPivotMaximalCliques" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_bron_kerbosch_clique_number");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    ["-I", "-c", `${code}\nassert bron_kerbosch_clique_number(5, [(0,1),(1,2),(2,0),(2,3),(3,4),(4,2)]) == 3`],
    { timeout: 4000 },
  );
});

test("Wave 206.4: IP_TTL GTSM, pg_visibility, Zyphra Zonos & Direct Langelier / Ryznar Solvers", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux socket option `IP_TTL` and RFC 5082 GTSM BGP hop security", history: [] })?.route,
    "discourse:systems_linux_ip_ttl_ip_recvttl_gtsm_rfc5082_bgp_hop_security",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `pg_visibility` audit all-visible and all-frozen map bits?", history: [] })?.route,
    "discourse:db_postgres_pg_visibility_vm_all_visible_all_frozen_corruption_check",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `Zyphra Zonos` zero-shot speech synthesis architecture", history: [] })?.route,
    "discourse:ml_zyphra_zonos_dac_codec_ssm_transformer_zero_shot_tts",
  );
  const cg = tryGeneralCognition(
    "Compute the Ryznar stability index for calcite saturation pH 7.5 and measured bulk pH 8.2",
  );
  assert.equal(cg?.route, "general:ryznar_stability_index");
  assert.match(cg?.answer ?? "", /\*\*6\.8\*\*/);
});
