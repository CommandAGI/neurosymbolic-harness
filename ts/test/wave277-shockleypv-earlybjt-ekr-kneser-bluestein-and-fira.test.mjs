import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 277.1: Shockley Photovoltaic Max Power (#501) & Early BJT Collector Current (#502)", async () => {
  const engPv = new EpistemicComprehensionEngine();
  const rPv = await engPv.ingest(
    "An illuminated Shockley perovskite solar cell has short-circuit current density 25 mA/cm2, open-circuit voltage 1.2 V, and fill factor 0.8. Shockley peak power density is 29.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rPv.verdict, "UNDERSTOOD");
  assert.match(rPv.markdownSummary, /24/);
  assert.equal((await engPv.tryResolveClarificationAsync("Shockley peak power density is 24"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engPv.tryAnswerFollowUp("What is the Shockley fill-factor power loss?")?.answer ?? "", /\*\*6 mW\/cm2\*\*/);

  const engEr = new EpistemicComprehensionEngine();
  const rEr = await engEr.ingest(
    "An active-mode Early silicon-germanium heterojunction transistor has zero-bias extrapolated current 5 mA, collector-emitter voltage 12 V, and Early voltage 40 V. Early modulated collector current is 8.4.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rEr.verdict, "UNDERSTOOD");
  assert.match(rEr.markdownSummary, /6\.5/);
  assert.equal((await engEr.tryResolveClarificationAsync("Early modulated collector current is 6.5"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engEr.tryAnswerFollowUp("What is the Early output conductance?")?.answer ?? "", /\*\*0\.125 mS\*\*/);
});

test("Wave 277.2: Ahlswede-Khachatrian Complete Intersection & Lovasz-Barany Topological Kneser Chromatic Number + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(
    planner.proveMathGoal("prove the Ahlswede-Khachatrian complete intersection theorem on t-intersecting k-uniform families").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Ahlswede-Khachatrian theorem shows t-stars are always optimal for all n >= 2k - t").verdict,
    "FALSIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Lovasz-Barany Kneser chromatic number theorem").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Kneser graph chromatic number equals ceiling of n/k").verdict,
    "FALSIFIED",
  );
});

test("Wave 277.3: Multi-Turn BluesteinChirpZFft -> verify_bluestein_prime_length_dft in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `BluesteinChirpZFft` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_bluestein_chirp_z_arbitrary_length_fft");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_bluestein_prime_length_dft()` to BluesteinChirpZFft",
    history: [
      { role: "user", text: "implement BluesteinChirpZFft" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_bluestein_prime_length_dft_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_bluestein_prime_length_dft() is True`], { timeout: 4000 });
});

test("Wave 277.4: tcp_migrate_req, PostgreSQL client_connection_check_interval, FIRA Optimizer & Direct Calculators", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does Linux `tcp_migrate_req` drain SO_REUSEPORT SYN/accept queues without RSTs?", history: [] })?.route,
    "discourse:systems_linux_tcp_migrate_req_so_reuseport_syn_drain_failover",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `client_connection_check_interval` abort orphaned queries on socket disconnect?", history: [] })?.route,
    "discourse:db_postgres_client_connection_check_interval_epoll_pollrdhup_cancel",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `FIRA optimizer` restore full-rank LLM training under low-rank GaLore memory constraints?", history: [] })?.route,
    "discourse:ml_fira_norm_growth_limited_full_rank_residual_galore_llm",
  );
  const pv = tryGeneralCognition(
    "Compute Shockley maximum power density for short-circuit current density 25 mA/cm2, open-circuit voltage 1.2 V, and fill factor 0.8",
  );
  assert.equal(pv?.route, "general:shockley_pv_max_power");
  assert.match(pv?.answer ?? "", /\*\*24 mW\/cm2\*\*/);
  const er = tryGeneralCognition(
    "Compute Early modulated collector current for extrapolated current 5 mA, collector-emitter voltage 12 V, and Early voltage 40 V",
  );
  assert.equal(er?.route, "general:early_bjt_collector_current");
  assert.match(er?.answer ?? "", /\*\*6\.5 mA\*\*/);
});
