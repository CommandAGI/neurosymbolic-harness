import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 172.1 (292nd Family!): Magnetic Reynolds Number + Diffusion Time QA & Lundquist Number + Sweet-Parker QA", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest(
    "A conducting dynamo flow has velocity 20 m/s, length scale 0.5 m, and magnetic diffusivity 0.025 m^2/s. Magnetic Reynolds number is 150.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /400/);
  assert.equal((await eng.tryResolveClarificationAsync("Magnetic Reynolds number is 400"))?.report?.verdict, "UNDERSTOOD");
  assert.match(eng.tryAnswerFollowUp("What is the magnetic diffusion time?")?.answer ?? "", /10 s/);

  const engLu = new EpistemicComprehensionEngine();
  const rLu = await engLu.ingest(
    "A magnetized current sheet has sheet length 2 m, Alfven speed 2000 m/s, and magnetic diffusivity 0.1 m^2/s. Lundquist number is 10000.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rLu.verdict, "UNDERSTOOD");
  assert.match(rLu.markdownSummary, /40000/);
  assert.equal((await engLu.tryResolveClarificationAsync("Lundquist number is 40000"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engLu.tryAnswerFollowUp("What is the Sweet-Parker reconnection rate?")?.answer ?? "", /0\.005/);
});

test("Wave 172.2: Ax–Katz & Furstenberg Multiple-Recurrence Theorems + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove the Ax-Katz theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove the Ax-Katz theorem with exponent n - d for degree d > 1").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Furstenberg's multiple-recurrence theorem").verdict, "HARD_VERIFIED");
  assert.equal(planner.proveMathGoal("prove Furstenberg's theorem on the powers of 2").verdict, "FALSIFIED");
});

test("Wave 172.3: Multi-Turn TarjanOfflineLCA -> tree_path_distance_queries in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `TarjanOfflineLCA` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_tarjan_offline_dsu_lowest_common_ancestor");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `tree_path_distance_queries(n, edges, queries)` to TarjanOfflineLCA",
    history: [
      { role: "user", text: "implement TarjanOfflineLCA" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_tree_path_distance_queries");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    ["-I", "-c", `${code}\ne = [(0,1),(0,2),(1,3),(1,4),(2,5)]; assert tree_path_distance_queries(6, e, [(3,4),(3,5),(4,2)]) == [2, 4, 3]`],
    { timeout: 4000 },
  );
});

test("Wave 172.4: Linux SO_BUSY_POLL_BUDGET, HStreamDB Loglets, Mistral Small 3 & Magnetic Reynolds Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `SO_BUSY_POLL_BUDGET` NAPI poll batching", history: [] })?.route,
    "discourse:systems_linux_so_busy_poll_budget_napi_batch_size",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `HStreamDB` separate streaming query nodes from HStore loglets?", history: [] })?.route,
    "discourse:db_hstreamdb_disaggregated_hstore_loglets_streaming_sql",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `Mistral Small 3` latency-optimized 24B pre-RL base architecture", history: [] })?.route,
    "discourse:ml_mistral_small_3_latency_optimized_24b_shallow_wide",
  );
  const cg = tryGeneralCognition(
    "Compute the magnetic Reynolds number for velocity 20 m/s, length scale 0.5 m, and diffusivity 0.025 m^2/s",
  );
  assert.equal(cg?.route, "general:magnetic_reynolds_mhd_number");
  assert.match(cg?.answer ?? "", /\*\*400\*\*/);
});
