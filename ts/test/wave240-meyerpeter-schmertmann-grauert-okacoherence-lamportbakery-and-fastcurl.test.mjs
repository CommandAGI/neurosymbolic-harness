import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 240.1 (WAVE 240 MILESTONE!!): Meyer-Peter-Muller Bedload (#427) & Schmertmann Sand Settlement (#428)", async () => {
  const engMp = new EpistemicComprehensionEngine();
  const rMp = await engMp.ingest(
    "A gravel-bed MeyerPeter mountain stream has effective Shields stress 0.137 and critical Shields threshold 0.047. MeyerPeter bedload intensity is 0.75.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rMp.verdict, "UNDERSTOOD");
  assert.match(rMp.markdownSummary, /0\.216/);
  assert.equal((await engMp.tryResolveClarificationAsync("MeyerPeter bedload intensity is 0.216"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engMp.tryAnswerFollowUp("What is the MeyerPeter excess Shields stress?")?.answer ?? "", /\*\*0\.09\*\*/);

  const engSm = new EpistemicComprehensionEngine();
  const rSm = await engSm.ingest(
    "A sandy Schmertmann spread footing has embedment factor 0.8, creep factor 1.25, net bearing pressure 160 kPa, and compliance integral 0.0005 m/kPa. Schmertmann footing settlement is 0.28.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rSm.verdict, "UNDERSTOOD");
  assert.match(rSm.markdownSummary, /0\.08/);
  assert.equal((await engSm.tryResolveClarificationAsync("Schmertmann footing settlement is 0.08"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engSm.tryAnswerFollowUp("What is the Schmertmann combined correction product?")?.answer ?? "", /\*\*1\*\*/);
});

test("Wave 240.2: Grauert's Direct Image Coherence Theorem & Oka's Coherence Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Grauert's direct image theorem for proper holomorphic maps").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Grauert's direct image theorem for non-proper projection C^2 to C").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Oka's coherence theorem for the structure sheaf of C^n").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Oka's coherence theorem holds for smooth real functions").verdict,
    "FALSIFIED",
  );
});

test("Wave 240.3: Multi-Turn LamportBakeryTicketMutex -> verify_lamport_bakery_tie_breaking_fcfs in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `LamportBakeryTicketMutex` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_lamport_1974_bakery_non_atomic_register_fcfs_mutex");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_lamport_bakery_tie_breaking_fcfs()` to LamportBakeryTicketMutex",
    history: [
      { role: "user", text: "implement LamportBakeryTicketMutex" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_lamport_bakery_doorway_collision_fcfs_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_lamport_bakery_tie_breaking_fcfs() is True`], { timeout: 4000 });
});

test("Wave 240.4: PR_SET_TIMING, PostgreSQL uuid-ossp v5, FastCuRL & MeyerPeter/Schmertmann Solvers", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `PR_SET_TIMING` statistical vs timestamp process accounting", history: [] })?.route,
    "discourse:systems_linux_pr_set_timing_statistical_tick_vs_timestamp_accounting",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `uuid-ossp` `uuid_generate_v5(` hash deterministic UUIDs?", history: [] })?.route,
    "discourse:db_postgres_uuid_ossp_v5_sha1_namespace_idempotency_vs_v4_v7",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `FastCuRL` progressive context-window curriculum reasoning RL", history: [] })?.route,
    "discourse:ml_fastcurl_progressive_context_window_curriculum_reasoning_rl",
  );
  const mp = tryGeneralCognition("Compute MeyerPeter bedload intensity for Shields stress 0.137 and critical threshold 0.047");
  assert.equal(mp?.route, "general:meyerpeter_muller_bedload");
  assert.match(mp?.answer ?? "", /\*\*0\.216\*\*/);
  const sm = tryGeneralCognition(
    "Compute Schmertmann footing settlement for embedment factor 0.8, creep factor 1.25, pressure 160 kPa, and compliance integral 0.0005 m/kPa",
  );
  assert.equal(sm?.route, "general:schmertmann_settlement");
  assert.match(sm?.answer ?? "", /\*\*0\.08 m\*\*/);
});
