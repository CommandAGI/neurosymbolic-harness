import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 171.1 (290th Family!): Eckert Number + Stagnation Rise QA & Galilei Number + Reynolds Scale QA", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest(
    "A high-speed thermal boundary layer has freestream speed 200 m/s, specific heat 1000 J/(kg*K), and temperature difference 80 K. Eckert number is 1.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /0\.5/);
  assert.equal((await eng.tryResolveClarificationAsync("Eckert number is 0.5"))?.report?.verdict, "UNDERSTOOD");
  assert.match(eng.tryAnswerFollowUp("What is the adiabatic stagnation temperature rise?")?.answer ?? "", /20 K/);

  const engGa = new EpistemicComprehensionEngine();
  const rGa = await engGa.ingest(
    "A gravity-driven film column has gravity 9.8 m/s^2, length scale 0.01 m, and kinematic viscosity 0.00001 m^2/s. Galilei number is 25000.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rGa.verdict, "UNDERSTOOD");
  assert.match(rGa.markdownSummary, /98000/);
  assert.equal((await engGa.tryResolveClarificationAsync("Galilei number is 98000"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engGa.tryAnswerFollowUp("What is the gravitational Reynolds scale?")?.answer ?? "", /313\.0495/);
});

test("Wave 171.2: Gallai–Witt & Poincaré–Hopf Theorems + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove the Gallai-Witt theorem").verdict, "HARD_VERIFIED");
  assert.equal(planner.proveMathGoal("prove the Gallai-Witt theorem for unit scale translation only").verdict, "FALSIFIED");
  assert.equal(planner.proveMathGoal("prove the Poincare-Hopf theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove the Poincare-Hopf theorem implies every closed smooth 2-manifold forces a zero").verdict,
    "FALSIFIED",
  );
});

test("Wave 171.3: Multi-Turn KnuthDancingLinksDLX -> dlx_count_all_exact_covers in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `KnuthDancingLinksDLX` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_knuth_algorithm_x_exact_cover");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `dlx_count_all_exact_covers(num_cols, rows)` to KnuthDancingLinksDLX",
    history: [
      { role: "user", text: "implement KnuthDancingLinksDLX" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_dlx_count_all_exact_covers");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    ["-I", "-c", `${code}\nassert dlx_count_all_exact_covers(4, [[0,1],[2,3],[0,2],[1,3]]) == 2`],
    { timeout: 4000 },
  );
});

test("Wave 171.4: Linux SO_BINDTOIFINDEX, Turso Limbo Rust DST SQLite, PaliGemma 2 & Eckert Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `SO_BINDTOIFINDEX` lockless interface pinning", history: [] })?.route,
    "discourse:systems_linux_so_bindtoifindex_lockless_netdev_pinning",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `Turso Limbo` rewrite SQLite in pure Rust with io_uring and DST?", history: [] })?.route,
    "discourse:db_turso_limbo_rust_async_io_uring_dst_sqlite",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Google `PaliGemma 2` multi-resolution VLM transfer", history: [] })?.route,
    "discourse:ml_google_paligemma2_siglip_gemma2_multires_transfer",
  );
  const cg = tryGeneralCognition(
    "Compute the Eckert number for speed 200 m/s, specific heat 1000 J/(kg*K), and difference 80 K",
  );
  assert.equal(cg?.route, "general:eckert_kinetic_enthalpy_number");
  assert.match(cg?.answer ?? "", /\*\*0\.5\*\*/);
});
