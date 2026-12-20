import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 179.1: Morton Bubble Number + Capillary-Viscous Velocity QA & Rician Fading Power + K-Factor QA", async () => {
  const engMo = new EpistemicComprehensionEngine();
  const rMo = await engMo.ingest(
    "A rising gas bubble system has gravitational acceleration 10 m/s2, liquid viscosity 0.1 Pa*s, density difference 1000 kg/m3, liquid density 1000 kg/m3, and surface tension 0.05 N/m. Morton number is 0.04.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rMo.verdict, "UNDERSTOOD");
  assert.match(rMo.markdownSummary, /0\.008/);
  assert.equal((await engMo.tryResolveClarificationAsync("Morton number is 0.008"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engMo.tryAnswerFollowUp("What is the Morton capillary viscous velocity?")?.answer ?? "", /\*\*0\.5 m\/s\*\*/);

  const engRc = new EpistemicComprehensionEngine();
  const rRc = await engRc.ingest(
    "A Rician wireless fading channel has line-of-sight amplitude 6 and scatter standard deviation 1.5. Rician mean square power is 30.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rRc.verdict, "UNDERSTOOD");
  assert.match(rRc.markdownSummary, /40\.5/);
  assert.equal((await engRc.tryResolveClarificationAsync("Rician mean square power is 40.5"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engRc.tryAnswerFollowUp("What is the Rician K-factor?")?.answer ?? "", /\*\*8\*\*/);
});

test("Wave 179.2: Skolem-Mahler-Lech & Christol's Algebraic Power Series Theorems + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove the Skolem-Mahler-Lech theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove the Skolem-Mahler-Lech theorem holds in positive characteristic over F_p(t)").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Christol's algebraic power series theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove by Christol's theorem that sum x^{2^n} is transcendental over F_2(x)").verdict,
    "FALSIFIED",
  );
});

test("Wave 179.3: Multi-Turn GomoryHuCutTree -> gomory_hu_all_pairs_min_cut_matrix in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `GomoryHuCutTree` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_gomory_hu_gusfield_1990_all_pairs_cut_tree");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `gomory_hu_all_pairs_min_cut_matrix(n, tree_edges)` to GomoryHuCutTree",
    history: [
      { role: "user", text: "implement GomoryHuCutTree" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_gomory_hu_all_pairs_min_cut_matrix");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    [
      "-I",
      "-c",
      `${code}\ng_edges = [(0,1,10),(0,2,8),(1,2,5),(1,3,3),(2,3,7),(2,4,4),(3,4,6),(3,5,9),(4,5,5)]; tree = GomoryHuCutTree.build(6, g_edges); mat = gomory_hu_all_pairs_min_cut_matrix(6, tree); assert mat[0][5] == GomoryHuCutTree._min_cut(6, g_edges, 0, 5)[0]`,
    ],
    { timeout: 4000 },
  );
});

test("Wave 179.4: Linux TCP_REPAIR, PostgreSQL pg_ivm, AllenAI OLMoE-1B-7B & Morton Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `TCP_REPAIR` live container socket migration in CRIU", history: [] })?.route,
    "discourse:systems_linux_tcp_repair_criu_live_socket_state_migration",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `pg_ivm` maintain immediate incremental materialized views in PostgreSQL?", history: [] })?.route,
    "discourse:db_pg_ivm_immediate_after_trigger_transition_table_delta_views",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain AllenAI `OLMoE-1B-7B` dropless open sparse routing model", history: [] })?.route,
    "discourse:ml_allenai_olmoe_1b_7b_dropless_fine_grained_open_moe",
  );
  const cg = tryGeneralCognition(
    "Compute the Morton number for gravitational acceleration 10 m/s2, liquid viscosity 0.1 Pa*s, density difference 1000 kg/m3, liquid density 1000 kg/m3, and surface tension 0.05 N/m",
  );
  assert.equal(cg?.route, "general:morton_bubble_number");
  assert.match(cg?.answer ?? "", /\*\*0\.008\*\*/);
});
