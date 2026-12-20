import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 176.1 (HISTORIC 300th EPISTEMIC FAMILY!!): Shields Parameter + Shear Velocity QA & Rouse Number + Transport Mode QA", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest(
    "A riverbed gravel layer has bed shear stress 8.25 Pa, grain density 2650 kg/m3, water density 1000 kg/m3, gravity 10 m/s^2, and grain diameter 0.01 m. Shields parameter is 0.2.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /0\.05/);
  assert.equal((await eng.tryResolveClarificationAsync("Shields parameter is 0.05"))?.report?.verdict, "UNDERSTOOD");
  assert.match(eng.tryAnswerFollowUp("What is the bed shear velocity?")?.answer ?? "", /0\.0908 m\/s/);

  const engRo = new EpistemicComprehensionEngine();
  const rRo = await engRo.ingest(
    "A suspended sediment plume has settling velocity 0.082 m/s, von Karman constant 0.41, and shear velocity 0.1 m/s. Rouse number is 0.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rRo.verdict, "UNDERSTOOD");
  assert.match(rRo.markdownSummary, /\b2\b/);
  assert.equal((await engRo.tryResolveClarificationAsync("Rouse number is 2"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engRo.tryAnswerFollowUp("What is the sediment transport mode?")?.answer ?? "", /50% suspended \/ saltation load/);
});

test("Wave 176.2: Kőnig's Bipartite Vertex-Cover Theorem & Higman's Subsequence WQO Lemma + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Konig's bipartite vertex-cover theorem").verdict, "HARD_VERIFIED");
  assert.equal(planner.proveMathGoal("prove Konig's vertex-cover theorem on non-bipartite odd cycle C_3").verdict, "FALSIFIED");
  assert.equal(planner.proveMathGoal("prove Higman's subsequence lemma").verdict, "HARD_VERIFIED");
  assert.equal(planner.proveMathGoal("prove Higman's lemma for contiguous substring order").verdict, "FALSIFIED");
});

test("Wave 176.3: Multi-Turn CockeYoungerKasamiCYKParser -> cyk_count_parse_trees in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `CockeYoungerKasamiCYKParser` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_cyk_chomsky_normal_form_dynamic_programming");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `cyk_count_parse_trees(rules, start, tokens)` to CockeYoungerKasamiCYKParser",
    history: [
      { role: "user", text: "implement CockeYoungerKasamiCYKParser" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_cyk_count_parse_trees");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    ["-I", "-c", `${code}\nr = [('E', ('E', 'E')), ('E', ('x',))]; assert cyk_count_parse_trees(r, 'E', ['x','x','x','x']) == 5`],
    { timeout: 4000 },
  );
});

test("Wave 176.4: Linux TCP_WINDOW_CLAMP, EloqKV Disaggregated TxService, Cohere Command A & Shields Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `TCP_WINDOW_CLAMP` advertised receive window cap", history: [] })?.route,
    "discourse:systems_linux_tcp_window_clamp_advertised_rwnd_bound",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `EloqKV` disaggregate TxService OCC compute from RocksDB?", history: [] })?.route,
    "discourse:db_eloqkv_disaggregated_txservice_occ_mvcc_redis",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `Cohere Command A` 111B 3:1 sliding-window and global attention", history: [] })?.route,
    "discourse:ml_cohere_command_a_111b_3to1_sliding_global_attention",
  );
  const cg = tryGeneralCognition(
    "Compute the Shields parameter for stress 8.25 Pa, grain density 2650 kg/m3, water density 1000 kg/m3, gravity 10 m/s^2, and diameter 0.01 m",
  );
  assert.equal(cg?.route, "general:shields_sediment_parameter");
  assert.match(cg?.answer ?? "", /\*\*0\.05\*\*/);
});
