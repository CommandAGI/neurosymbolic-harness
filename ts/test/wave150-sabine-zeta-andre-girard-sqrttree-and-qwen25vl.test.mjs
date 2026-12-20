import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 150.1: Sabine Reverberation + Decay-Rate QA & Zeta Power-Law Ratio + Slope QA", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest(
    "An auditorium hall of volume 2000 m^3 has total acoustic absorption 80.5 sabins. Reverberation time is 6.5 s.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /4 s/);
  assert.equal((await eng.tryResolveClarificationAsync("Reverberation time is 4 s"))?.report?.verdict, "UNDERSTOOD");
  assert.match(eng.tryAnswerFollowUp("What is the Sabine acoustic decay rate?")?.answer ?? "", /15 dB\/s/);

  const engZ = new EpistemicComprehensionEngine();
  const rZ = await engZ.ingest("A Zeta power-law distribution with exponent 3 is compared at rank 2. Zeta rank ratio is 25%.", {
    isKnownSymbol: () => true,
  });
  assert.notEqual(rZ.verdict, "UNDERSTOOD");
  assert.match(rZ.markdownSummary, /12\.5%/);
  assert.equal((await engZ.tryResolveClarificationAsync("Zeta rank ratio is 12.5%"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engZ.tryAnswerFollowUp("What is the Zeta log-log tail slope?")?.answer ?? "", /-3/);
});

test("Wave 150.2: Andre's Reflection Principle & Girard's Spherical Excess Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Andre's reflection principle for Catalan Dyck paths").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Andre's reflection principle gives Catalan count binom(2n, n)/n").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Girard's spherical triangle area theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Girard's spherical theorem that A + B + C = 180 degrees on S^2").verdict,
    "FALSIFIED",
  );
});

test("Wave 150.3: Multi-Turn SqrtTree -> sqrt_tree_point_rebuild in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `SqrtTree` block prefix-suffix range query in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_sqrt_tree_associative_range_query");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `sqrt_tree_point_rebuild(st, idx, new_val)` to SqrtTree",
    history: [
      { role: "user", text: "implement SqrtTree" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_sqrt_tree_point_rebuild");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nst = SqrtTree([1,2,3,4,5,6]); sqrt_tree_point_rebuild(st, 2, 10); assert st.query_sum(0, 5) == 28`], {
    timeout: 4000,
  });
});

test("Wave 150.4: Linux FAN_FS_ERROR, Hydra Postgres Columnar TAM, Qwen2.5-VL & Sabine Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `FAN_FS_ERROR` superblock error monitoring", history: [] })?.route,
    "discourse:systems_linux_fanotify_fan_fs_error_superblock_monitoring",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `Hydra Postgres` embed columnar vectorized OLAP?", history: [] })?.route,
    "discourse:db_hydra_postgres_columnar_vectorized_htap_extension",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `Qwen2.5-VL` windowed ViT and absolute-time MRoPE", history: [] })?.route,
    "discourse:ml_qwen25_vl_windowed_vit_mrope_absolute_time_grounding",
  );
  const cg = tryGeneralCognition("Using Sabine's equation for room volume 2000 m^3 and absorption 80.5 sabins, compute reverberation time");
  assert.equal(cg?.route, "general:sabine_reverberation_time_rt60");
});
