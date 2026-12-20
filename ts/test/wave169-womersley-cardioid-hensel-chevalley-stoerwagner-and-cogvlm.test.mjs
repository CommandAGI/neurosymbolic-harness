import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 169.1: Womersley Number + Stokes Layer QA & Cardioid Circular Distribution + Peak-Trough QA", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest(
    "A pulsatile arterial vessel has radius 0.01 m, angular frequency 16 rad/s, density 1000 kg/m3, and dynamic viscosity 0.004 Pa*s. Womersley number is 8.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /20/);
  assert.equal((await eng.tryResolveClarificationAsync("Womersley number is 20"))?.report?.verdict, "UNDERSTOOD");
  assert.match(eng.tryAnswerFollowUp("What is the Stokes layer thickness?")?.answer ?? "", /0\.0005 m/);

  const engCa = new EpistemicComprehensionEngine();
  const rCa = await engCa.ingest(
    "A cardioid circular distribution has cosine concentration 0.4. Cardioid circular variance is 0.3.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rCa.verdict, "UNDERSTOOD");
  assert.match(rCa.markdownSummary, /0\.6/);
  assert.equal((await engCa.tryResolveClarificationAsync("Cardioid circular variance is 0.6"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engCa.tryAnswerFollowUp("What is the peak-to-trough density ratio?")?.answer ?? "", /\*\*9\*\*/);
});

test("Wave 169.2: Hensel's p-Adic Lemma & Chevalley–Warning Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Hensel's p-adic lemma").verdict, "HARD_VERIFIED");
  assert.equal(planner.proveMathGoal("prove Hensel's lemma lifts x^2 - 3 mod 2 without non-vanishing derivative").verdict, "FALSIFIED");
  assert.equal(planner.proveMathGoal("prove the Chevalley-Warning theorem").verdict, "HARD_VERIFIED");
  assert.equal(planner.proveMathGoal("prove the Chevalley-Warning theorem when sum of degrees equals n").verdict, "FALSIFIED");
});

test("Wave 169.3: Multi-Turn StoerWagnerGlobalMinCut -> stoer_wagner_is_k_edge_connected in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `StoerWagnerGlobalMinCut` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_stoer_wagner_maximum_adjacency_global_mincut");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `stoer_wagner_is_k_edge_connected(n, unweighted_edges, k)` to StoerWagnerGlobalMinCut",
    history: [
      { role: "user", text: "implement StoerWagnerGlobalMinCut" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_stoer_wagner_is_k_edge_connected");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    ["-I", "-c", `${code}\ne = [(0,1),(1,2),(2,0),(2,3),(3,4),(4,5),(5,3)]; assert stoer_wagner_is_k_edge_connected(6, e, 1) and not stoer_wagner_is_k_edge_connected(6, e, 2)`],
    { timeout: 4000 },
  );
});

test("Wave 169.4: Linux SO_RCVLOWAT, PowerSync WAL Buckets, CogVLM Visual Expert & Womersley Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `SO_RCVLOWAT` receive watermark coalescing", history: [] })?.route,
    "discourse:systems_linux_so_rcvlowat_receive_watermark_coalescing",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `PowerSync` stream Postgres WAL sync buckets to SQLite?", history: [] })?.route,
    "discourse:db_powersync_postgres_wal_sync_buckets_local_sqlite",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `CogVLM` deep per-layer Visual Expert QKV and FFN", history: [] })?.route,
    "discourse:ml_cogvlm_deep_per_layer_visual_expert_qkv_ffn",
  );
  const cg = tryGeneralCognition(
    "Compute the Womersley number for radius 0.01 m, frequency 16 rad/s, density 1000 kg/m3, and viscosity 0.004 Pa*s",
  );
  assert.equal(cg?.route, "general:womersley_pulsatile_number");
  assert.match(cg?.answer ?? "", /\*\*20\*\*/);
});
