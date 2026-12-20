import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 188.1: Archard Sliding Wear Loss + Wear Rate QA & Wakeby Five-Parameter Flood Median + Lower Bound QA", async () => {
  const engAr = new EpistemicComprehensionEngine();
  const rAr = await engAr.ingest(
    "A sliding steel contact pair has Archard wear coefficient 0.0002, normal load 500 N, sliding distance 20 m, and indentation hardness 5000 MPa. Archard wear loss is 1.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rAr.verdict, "UNDERSTOOD");
  assert.match(rAr.markdownSummary, /0\.4/);
  assert.equal((await engAr.tryResolveClarificationAsync("Archard wear loss is 0.4"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engAr.tryAnswerFollowUp("What is the Archard linear wear rate?")?.answer ?? "", /\*\*0\.02 mm3\/m\*\*/);

  const engWk = new EpistemicComprehensionEngine();
  const rWk = await engWk.ingest(
    "A Wakeby flood-frequency distribution has threshold 10, left scale 16, left exponent 2, right scale 6, and right exponent 1. Wakeby median quantile is 14.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rWk.verdict, "UNDERSTOOD");
  assert.match(rWk.markdownSummary, /\b22\b/);
  assert.equal((await engWk.tryResolveClarificationAsync("Wakeby median quantile is 22"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engWk.tryAnswerFollowUp("What is the Wakeby lower bound?")?.answer ?? "", /\*\*10\*\*/);
});

test("Wave 188.2: Lindemann-Weierstrass & Gelfond-Schneider Transcendence Theorems + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove the Lindemann-Weierstrass transcendence theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Lindemann-Weierstrass without algebraic exponents for e^{ln(2)}").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove the Gelfond-Schneider theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Gelfond-Schneider for rational exponent beta = 1/2").verdict,
    "FALSIFIED",
  );
});

test("Wave 188.3: Multi-Turn KuhnMunkresHungarianAssignment -> hungarian_dual_optimality_slack_verified in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `KuhnMunkresHungarianAssignment` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_kuhn_munkres_1955_potentials_hungarian_o_n3_assignment");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `hungarian_dual_optimality_slack_verified(cost)` to KuhnMunkresHungarianAssignment",
    history: [
      { role: "user", text: "implement KuhnMunkresHungarianAssignment" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_hungarian_dual_optimality_slack_verified");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    ["-I", "-c", `${code}\nassert hungarian_dual_optimality_slack_verified([[9,2,7],[6,4,3],[5,8,1]]) == (9, True)`],
    { timeout: 4000 },
  );
});

test("Wave 188.4: Linux SO_NETNS_COOKIE, Xata pgroll Dual-Schema Migrations & Moonshot Kimi-VL MoonViT", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `SO_NETNS_COOKIE` immutable 64-bit network-namespace identifier", history: [] })?.route,
    "discourse:systems_linux_so_netns_cookie_immutable_64bit_namespace_id",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `pgroll` execute zero-downtime dual-schema versioned migrations?", history: [] })?.route,
    "discourse:db_pgroll_expand_contract_dual_versioned_view_schema_migrations",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `Moonshot` `Kimi-VL` native-resolution MoonViT multimodal architecture", history: [] })?.route,
    "discourse:ml_moonshot_kimi_vl_native_resolution_moonvit_moe_multimodal",
  );
});
