import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 278.1: Sand's Chronopotentiometric Transition Time (#503) & Levich Rotating-Disk Current (#504)", async () => {
  const engSd = new EpistemicComprehensionEngine();
  const rSd = await engSd.ingest(
    "A galvanostatic Sand chronopotentiometric electrode has Sand constant 8, bulk analyte concentration 3 mM, and applied current density 6 mA/cm2. Sand chronopotentiometric transition time is 25.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rSd.verdict, "UNDERSTOOD");
  assert.match(rSd.markdownSummary, /16/);
  assert.equal((await engSd.tryResolveClarificationAsync("Sand chronopotentiometric transition time is 16"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engSd.tryAnswerFollowUp("What is the Sand transition product?")?.answer ?? "", /\*\*24\*\*/);

  const engLv = new EpistemicComprehensionEngine();
  const rLv = await engLv.ingest(
    "A hydrodynamic Levich rotating-disk platinum electrode has Levich geometric factor 2.5, analyte concentration 4 mM, transport diffusivity factor 1.2, and angular rotation speed 25 rad/s. Levich limiting current is 82.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rLv.verdict, "UNDERSTOOD");
  assert.match(rLv.markdownSummary, /60/);
  assert.equal((await engLv.tryResolveClarificationAsync("Levich limiting current is 60"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engLv.tryAnswerFollowUp("What is the Levich Koutecky rotation slope?")?.answer ?? "", /\*\*12\*\*/);
});

test("Wave 278.2: Harper's Hypercube Vertex-Isoperimetric Theorem & Kelley-Meka Quasi-Polynomial 3-AP Bound + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(
    planner.proveMathGoal("prove Harper's hypercube vertex-isoperimetric theorem").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Harper's vertex-isoperimetric theorem shows subcubes minimize vertex boundary").verdict,
    "FALSIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Kelley-Meka quasi-polynomial 3-AP density bound").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Kelley-Meka 3-AP theorem achieves polynomial power-saving N^(1-epsilon)").verdict,
    "FALSIFIED",
  );
});

test("Wave 278.3: Multi-Turn SavitzkyGolayPolynomialFilter -> verify_savgol_polynomial_moment_preservation in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `SavitzkyGolayPolynomialFilter` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_savitzky_golay_least_squares_fir_filter");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_savgol_polynomial_moment_preservation()` to SavitzkyGolayPolynomialFilter",
    history: [
      { role: "user", text: "implement SavitzkyGolayPolynomialFilter" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_savitzky_golay_moment_preservation_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_savgol_polynomial_moment_preservation() is True`], { timeout: 4000 });
});

test("Wave 278.4: tcp_child_ehash_entries, PostgreSQL wal_summary_keep_time, LOMO Optimizer & Direct Calculators", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does Linux `tcp_child_ehash_entries` size per-netns TCP hash tables?", history: [] })?.route,
    "discourse:systems_linux_tcp_child_ehash_entries_per_netns_table_sizing",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `wal_summary_keep_time` retain incremental backup manifests?", history: [] })?.route,
    "discourse:db_postgres_wal_summary_keep_time_incremental_backup_retention",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `DeMo optimizer` slash cross-node LLM AllReduce communication via DCT Top-k momentum?", history: [] })?.route,
    "discourse:ml_demo_decoupled_momentum_dct_topk_low_bandwidth_distributed_llm",
  );
  const sd = tryGeneralCognition(
    "Compute Sand chronopotentiometric transition time for Sand constant 8, analyte concentration 3 mM, and applied current density 6 mA/cm2",
  );
  assert.equal(sd?.route, "general:sand_transition_time");
  assert.match(sd?.answer ?? "", /\*\*16 s\*\*/);
  const lv = tryGeneralCognition(
    "Compute Levich limiting current for geometric factor 2.5, analyte concentration 4 mM, diffusivity factor 1.2, and rotation speed 25 rad/s",
  );
  assert.equal(lv?.route, "general:levich_limiting_current");
  assert.match(lv?.answer ?? "", /\*\*60\*\*/);
});
