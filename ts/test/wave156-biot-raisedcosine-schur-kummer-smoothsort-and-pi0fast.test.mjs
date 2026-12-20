import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 156.1: Biot Lumped-Capacitance Number + Validity QA & Raised-Cosine Variance + Support QA", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest(
    "A convectively cooled solid has heat-transfer coefficient 50 W/(m^2*K), characteristic length 4 mm, and thermal conductivity 4 W/(m*K). Biot number is 0.4.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /0\.05/);
  assert.equal((await eng.tryResolveClarificationAsync("Biot number is 0.05"))?.report?.verdict, "UNDERSTOOD");
  assert.equal(
    eng.tryAnswerFollowUp("Is lumped-capacitance valid?")?.route,
    "comprehension:admitted_biot_lumped_validity_query",
  );

  const engRc = new EpistemicComprehensionEngine();
  const rRc = await engRc.ingest("A raised-cosine distribution has mean 5 and half-width 3. Raised-cosine variance is 2.5.", {
    isKnownSymbol: () => true,
  });
  assert.notEqual(rRc.verdict, "UNDERSTOOD");
  assert.match(rRc.markdownSummary, /1\.1762/);
  assert.equal((await engRc.tryResolveClarificationAsync("Raised-cosine variance is 1.1762"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engRc.tryAnswerFollowUp("What is the compact support interval?")?.answer ?? "", /\[2, 8\]/);
});

test("Wave 156.2: Schur's Symmetric Inequality & Kummer's Binomial Carry Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Schur's inequality").verdict, "HARD_VERIFIED");
  assert.equal(planner.proveMathGoal("prove Schur's inequality for arbitrary negative real numbers").verdict, "FALSIFIED");
  assert.equal(planner.proveMathGoal("prove Kummer's binomial carry theorem").verdict, "HARD_VERIFIED");
  assert.equal(planner.proveMathGoal("prove Kummer's theorem for composite base p = 6").verdict, "FALSIFIED");
});

test("Wave 156.3: Multi-Turn SmoothSortLeonardoHeap -> smooth_is_adaptive_presorted in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement Dijkstra's `SmoothSortLeonardoHeap` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_dijkstra_smoothsort_leonardo_heaps");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `smooth_is_adaptive_presorted(values)` to SmoothSortLeonardoHeap",
    history: [
      { role: "user", text: "implement SmoothSortLeonardoHeap" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_smooth_is_adaptive_presorted");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    ["-I", "-c", `${code}\nassert smooth_is_adaptive_presorted([1, 2, 3, 4, 5]) == ([1, 2, 3, 4, 5], 0)`],
    { timeout: 4000 },
  );
});

test("Wave 156.4: Linux IP_LOCAL_PORT_RANGE, Moonlink Real-Time Iceberg, pi0-FAST & Biot Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `IP_LOCAL_PORT_RANGE` per-socket ephemeral ports", history: [] })?.route,
    "discourse:systems_linux_ip_local_port_range_per_socket",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `Moonlink` ingest real-time OLTP rows into Apache Iceberg?", history: [] })?.route,
    "discourse:db_moonlink_realtime_row_buffer_to_iceberg_puffin",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `pi0-FAST` DCT and BPE robot action tokenization", history: [] })?.route,
    "discourse:ml_pi0_fast_dct_bpe_frequency_action_tokenization",
  );
  const cg = tryGeneralCognition("Compute the Biot number for coefficient 50 W/(m^2*K), length 4 mm, and conductivity 4 W/(m*K)");
  assert.equal(cg?.route, "general:biot_lumped_capacitance_number");
  assert.match(cg?.answer ?? "", /0\.05/);
});
