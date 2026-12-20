import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 144.1: Optical Critical Angle + NA QA & Negative-Hypergeometric Mean + Variance QA", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest(
    "Light in a dense optical core of refractive index 1.5 strikes cladding of refractive index 1.2. Critical angle is 40 deg.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /53\.1301 deg/);
  const rep1 = await eng.tryResolveClarificationAsync("Critical angle is 53.1301 deg");
  assert.equal(rep1?.report?.verdict, "UNDERSTOOD");
  const qaNa = eng.tryAnswerFollowUp("What is the optical fiber numerical aperture?");
  assert.equal(qaNa?.route, "comprehension:admitted_critical_angle_na_query");
  assert.match(qaNa?.answer ?? "", /0\.9/);

  const engNh = new EpistemicComprehensionEngine();
  const rNh = await engNh.ingest(
    "A negative-hypergeometric distribution draws from population 20 with 9 success states until 3 successes. Negative-hypergeometric mean is 5.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rNh.verdict, "UNDERSTOOD");
  assert.match(rNh.markdownSummary, /3\.3/);
  const repNh = await engNh.tryResolveClarificationAsync("Negative-hypergeometric mean is 3.3");
  assert.equal(repNh?.report?.verdict, "UNDERSTOOD");
  const qaNh = engNh.tryAnswerFollowUp("What is the negative-hypergeometric variance?");
  assert.equal(qaNh?.route, "comprehension:admitted_neg_hypergeom_variance_query");
  assert.match(qaNh?.answer ?? "", /4\.41/);
});

test("Wave 144.2: Enestrom-Kakeya Polynomial Bound & Grace-Walsh-Szego Coincidence Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove the Enestrom-Kakeya theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove the Enestrom-Kakeya theorem for non-monotone positive coefficients").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove the Grace-Walsh-Szego coincidence theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove the Grace-Walsh-Szego theorem on a disconnected two-point set").verdict,
    "FALSIFIED",
  );
});

test("Wave 144.3: Multi-Turn PatienceSortingLIS -> patience_reconstruct_lis in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "implement `PatienceSortingLIS` solitaire piles in Python",
    history: [],
  });
  assert.equal(t1?.route, "discourse:code_aldous_diaconis_patience_sorting_lis");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `patience_reconstruct_lis(ps)` to PatienceSortingLIS",
    history: [
      { role: "user", text: "implement PatienceSortingLIS" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_patience_reconstruct_lis");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    ["-I", "-c", `${code}\nps = PatienceSortingLIS([10, 9, 2, 5, 3, 7, 101, 18])\nlis = patience_reconstruct_lis(ps)\nassert len(lis) == 4 and lis == sorted(lis)`],
    { timeout: 4000 },
  );
});

test("Wave 144.4: Linux SO_TXTIME/ETF, WarpStream Zero-Disk Kafka, DuoAttention & Critical Angle Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `SO_TXTIME` and `ETF qdisc` launch pacing", history: [] })?.route,
    "discourse:systems_linux_so_txtime_etf_hardware_launch_pacing",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `PeerDB` stream Postgres CDC via `ctid` and `pgoutput`?", history: [] })?.route,
    "discourse:db_peerdb_rust_postgres_ctid_snapshot_and_pgoutput_cdc",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `DuoAttention` retrieval vs streaming heads", history: [] })?.route,
    "discourse:ml_duoattention_retrieval_vs_streaming_head_kv_compression",
  );
  const cg = tryGeneralCognition(
    "Compute the critical angle from refractive index 1.5 to refractive index 1.2",
  );
  assert.equal(cg?.route, "general:optical_critical_angle");
  assert.match(cg?.answer ?? "", /53\.1301 deg/);
});
