import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 160.1 (268th Family!): Peclet Number + Diffusive Time QA & Nusselt Number + Conduction Baseline QA", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest(
    "A microfluidic solute transport has length 4 mm, advection speed 5 mm/s, and diffusivity 0.2 mm^2/s. Peclet number is 40.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /100/);
  assert.equal((await eng.tryResolveClarificationAsync("Peclet number is 100"))?.report?.verdict, "UNDERSTOOD");
  assert.match(eng.tryAnswerFollowUp("What is the diffusive timescale?")?.answer ?? "", /80 s/);

  const engNu = new EpistemicComprehensionEngine();
  const rNu = await engNu.ingest(
    "A convective boundary layer has film coefficient 120 W/(m^2*K), plate length 50 mm, and fluid conductivity 0.6 W/(m*K). Nusselt number is 18.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rNu.verdict, "UNDERSTOOD");
  assert.match(rNu.markdownSummary, /nusselt number = 10\b/i);
  assert.equal((await engNu.tryResolveClarificationAsync("Nusselt number is 10"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engNu.tryAnswerFollowUp("What is the pure-conduction coefficient?")?.answer ?? "", /12 W\/\(m\^2\*K\)/);
});

test("Wave 160.2: Carlson's Multiplicative Inequality & Carleman's Series Inequality + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Carlson's multiplicative inequality").verdict, "HARD_VERIFIED");
  assert.equal(planner.proveMathGoal("prove Carlson's inequality if we replace pi^2 with 9").verdict, "FALSIFIED");
  assert.equal(planner.proveMathGoal("prove Carleman's inequality").verdict, "HARD_VERIFIED");
  assert.equal(planner.proveMathGoal("prove Carleman's inequality if we replace e with 2.5").verdict, "FALSIFIED");
});

test("Wave 160.3: Multi-Turn KahanBabuskaKleinSum -> kbk_two_pass_variance in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement Klein's second-order `KahanBabuskaKleinSum` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_klein_second_order_kahan_babuska_sum");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `kbk_two_pass_variance(values)` to KahanBabuskaKleinSum",
    history: [
      { role: "user", text: "implement KahanBabuskaKleinSum" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_kbk_two_pass_variance");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    ["-I", "-c", `${code}\nassert abs(kbk_two_pass_variance([1e12 + 1.0, 1e12 + 2.0, 1e12 + 3.0]) - (2.0 / 3.0)) < 1e-12`],
    { timeout: 4000 },
  );
});

test("Wave 160.4: Linux SO_PREFER_BUSY_POLL, PolarDB/PolarFS RDMA, Meta SAM 2 & Nusselt Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `SO_PREFER_BUSY_POLL` and `napi_defer_hard_irqs`", history: [] })?.route,
    "discourse:systems_linux_so_prefer_busy_poll_napi_defer_irqs",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `PolarDB` and `PolarFS` share RDMA storage with ParallelRaft?", history: [] })?.route,
    "discourse:db_polardb_polarfs_rdma_shared_storage_raft",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Meta `SAM 2` streaming memory attention and occlusion head", history: [] })?.route,
    "discourse:ml_meta_sam2_streaming_memory_attention_occlusion",
  );
  const cg = tryGeneralCognition(
    "Compute the Nusselt number for coefficient 120 W/(m^2*K), length 50 mm, and conductivity 0.6 W/(m*K)",
  );
  assert.equal(cg?.route, "general:nusselt_convective_number");
  assert.match(cg?.answer ?? "", /\*\*10\*\*/);
});
