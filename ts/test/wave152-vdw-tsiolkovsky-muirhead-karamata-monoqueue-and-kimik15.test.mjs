import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 152.1: Van der Waals Real-Gas Pressure + Ideal QA & Tsiolkovsky Rocket Delta-v + Propellant Fraction QA", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest(
    "A van der Waals gas of 2 mol occupies volume 5 L at 300 K with attraction 3.5 L^2*bar/mol^2 and covolume 0.05 L/mol. Van der Waals pressure is 12.5 bar.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /9\.621 bar/);
  assert.equal((await eng.tryResolveClarificationAsync("Van der Waals pressure is 9.621 bar"))?.report?.verdict, "UNDERSTOOD");
  assert.match(eng.tryAnswerFollowUp("What is the corresponding ideal-gas pressure?")?.answer ?? "", /9\.9774/);

  const engRk = new EpistemicComprehensionEngine();
  const rRk = await engRk.ingest(
    "A rocket stage with exhaust velocity 3000 m/s burns from wet mass 4000 kg to dry mass 1000 kg. Rocket delta-v is 5500 m/s.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rRk.verdict, "UNDERSTOOD");
  assert.match(rRk.markdownSummary, /4158\.8831/);
  assert.equal((await engRk.tryResolveClarificationAsync("Rocket delta-v is 4158.8831 m/s"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engRk.tryAnswerFollowUp("What is the Tsiolkovsky propellant mass fraction?")?.answer ?? "", /75%/);
});

test("Wave 152.2: Muirhead's Symmetric Inequality & Karamata's Convexity Majorization + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Muirhead's inequality").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Muirhead's inequality when sum of exponents differs").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Karamata's inequality").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Karamata's inequality sum f(x_i) >= sum f(y_i) for concave f").verdict,
    "FALSIFIED",
  );
});

test("Wave 152.3: Multi-Turn MonotoneMinQueue -> sliding_window_minima in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `MonotoneMinQueue` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_monotone_min_queue_amortized_o1");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `sliding_window_minima(arr, k)` to MonotoneMinQueue",
    history: [
      { role: "user", text: "implement MonotoneMinQueue" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_sliding_window_minima");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert sliding_window_minima([4, 2, 12, 3, 1, 6], 3) == [2, 2, 1, 1]`], {
    timeout: 4000,
  });
});

test("Wave 152.4: Linux O_TMPFILE, OrioleDB Undo MVCC, Kimi k1.5 Long2Short & Van der Waals Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `O_TMPFILE` and `linkat`", history: [] })?.route,
    "discourse:systems_linux_o_tmpfile_unnamed_inode_atomic_linkat",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `OrioleDB` eliminate Postgres VACUUM bloat?", history: [] })?.route,
    "discourse:db_orioledb_undo_log_mvcc_lockless_page_swizzling_postgres",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `Kimi k1.5` Long2Short RL", history: [] })?.route,
    "discourse:ml_kimi_k15_long2short_rl_and_online_mirror_descent",
  );
  const cg = tryGeneralCognition(
    "For a van der Waals gas of 2 mol in volume 5 L at 300 K with attraction 3.5 and covolume 0.05, compute pressure",
  );
  assert.equal(cg?.route, "general:van_der_waals_pressure");
  assert.match(cg?.answer ?? "", /9\.621 bar/);
});
