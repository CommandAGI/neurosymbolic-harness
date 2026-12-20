import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 204.1: Saville EHD Number + Maxwell Stress QA & Cross Apparent Viscosity + Span QA", async () => {
  const engSa = new EpistemicComprehensionEngine();
  const rSa = await engSa.ingest(
    "A leaky-dielectric Taylor drop has permittivity 0.000000001 F/m, electric field 10000 V/m, drop radius 0.004 m, dynamic viscosity 0.001 Pa*s, and electroconvective speed 0.08 m/s. Saville number is 1.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rSa.verdict, "UNDERSTOOD");
  assert.match(rSa.markdownSummary, /\b5\b/);
  assert.equal((await engSa.tryResolveClarificationAsync("Saville number is 5"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engSa.tryAnswerFollowUp("What is the Saville Maxwell stress?")?.answer ?? "", /\*\*0\.1 Pa\*\*/);

  const engCr = new EpistemicComprehensionEngine();
  const rCr = await engCr.ingest(
    "A polymeric Cross dispersion has infinite-shear viscosity 0.2 Pa*s, zero-shear viscosity 2.2 Pa*s, Cross time constant 0.5 s, shear rate 4 1/s, and Cross exponent 2. Cross apparent viscosity is 1.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rCr.verdict, "UNDERSTOOD");
  assert.match(rCr.markdownSummary, /\b0\.6\b/);
  assert.equal((await engCr.tryResolveClarificationAsync("Cross apparent viscosity is 0.6"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engCr.tryAnswerFollowUp("What is the Cross viscosity span?")?.answer ?? "", /\*\*2 Pa\*s\*\*/);
});

test("Wave 204.2: Milnor-Wolf Solvable Growth Theorem & Selberg's Upper-Bound Sieve Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove the Milnor-Wolf theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove the Milnor-Wolf theorem means Baumslag-Solitar BS(1, 2) has polynomial growth").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Selberg's sieve theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Selberg's sieve theorem gives a positive lower bound for twin primes").verdict,
    "FALSIFIED",
  );
});

test("Wave 204.3: Multi-Turn DialBucketShortestPaths -> dial_shortest_path_dag_indegrees in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `DialBucketShortestPaths` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_dial_1969_circular_bucket_queue_integer_shortest_paths");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `dial_shortest_path_dag_indegrees(n, max_w, src, edges)` to DialBucketShortestPaths",
    history: [
      { role: "user", text: "implement DialBucketShortestPaths" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_dial_shortest_path_dag_indegrees");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    [
      "-I",
      "-c",
      `${code}\ne = [(0,1,2),(0,2,5),(1,2,3),(1,3,4),(2,3,1)]\nassert dial_shortest_path_dag_indegrees(4, 5, 0, e) == [0, 1, 2, 2]`,
    ],
    { timeout: 4000 },
  );
});

test("Wave 204.4: IP_RECVERR, amcheck B-Tree Verification, Liquid AI LFM2 & Direct Saville / Cross Solvers", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux socket option `IP_RECVERR` MSG_ERRQUEUE extended ICMP errors", history: [] })?.route,
    "discourse:systems_linux_ip_recverr_msg_errqueue_icmp_sock_extended_err",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `amcheck` verify Lehman-Yao B-tree invariants?", history: [] })?.route,
    "discourse:db_postgres_amcheck_bt_index_parent_check_lehman_yao_invariants",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `Liquid AI LFM2` gated short-convolution hybrid architecture", history: [] })?.route,
    "discourse:ml_liquid_ai_lfm2_hybrid_gated_short_conv_multiplicative_attention",
  );
  const cg = tryGeneralCognition(
    "Compute the Cross apparent viscosity for infinite-shear viscosity 0.2 Pa*s, zero-shear viscosity 2.2 Pa*s, constant 0.5 s, shear rate 4 1/s, and exponent 2",
  );
  assert.equal(cg?.route, "general:cross_apparent_viscosity");
  assert.match(cg?.answer ?? "", /\*\*0\.6 Pa·s\*\*/);
});
