import assert from "node:assert/strict";
import test from "node:test";
import { execFileSync } from "node:child_process";

import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { trySolveWordProblem } from "../dist/general-cognition.js";

const isKnown = () => true;

test("Wave 44.1: Fréchet Conjunction Probability Bound (Conjunction Fallacy) + Independence Product Law + Pipe Continuity Conservation", async () => {
  // 1a. Conjunction Fallacy: P(A)=15%, P(B)=8%, P(A & B)=20% > min(15%, 8%) = 8% -> quarantined + Socratic repair!
  const eng1 = new EpistemicComprehensionEngine();
  const r1 = await eng1.ingest(
    "The probability of power outage is 15%. The probability of backup failure is 8%. The joint probability of power outage and backup failure is 20%.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.ok(r1.gaps.some((g) => g.kind === "quantitative_inconsistency" && /Fréchet|Conjunction-fallacy/i.test(g.detail)));
  assert.ok(r1.probes.some((p) => p.kind === "frechet_conjunction_probability_bound" && p.passed === false));

  const fix1 = await eng1.tryResolveClarificationAsync(
    "Joint probability of power outage and backup failure is 5%",
  );
  assert.equal(fix1?.handled, true);
  assert.equal(fix1?.report?.verdict, "UNDERSTOOD");
  assert.ok(fix1?.report?.probes.some((p) => p.kind === "frechet_conjunction_probability_bound" && p.passed === true));

  // 1b. Statistical Independence: P(A)=20%, P(B)=10%, independent => P(A & B) = 2%, not 8%!
  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "Packet loss and disk fault are statistically independent. The probability of packet loss is 20%. The probability of disk fault is 10%. The probability of both packet loss and disk fault is 8%.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  assert.ok(r2.gaps.some((g) => g.kind === "quantitative_inconsistency" && /2%/i.test(g.detail)));

  const fix2 = await eng2.tryResolveClarificationAsync(
    "Probability of both packet loss and disk fault is 2%",
  );
  assert.equal(fix2?.handled, true);
  assert.equal(fix2?.report?.verdict, "UNDERSTOOD");

  // 1c. Incompressible Pipe Continuity Conservation: A1*v1 = A2*v2 (20 cm^2 * 3 m/s = 5 cm^2 * 12 m/s != 18 m/s)
  const eng3 = new EpistemicComprehensionEngine();
  const r3 = await eng3.ingest(
    "The inlet area is 20 cm^2. The inlet flow speed is 3 m/s. The nozzle area is 5 cm^2. The nozzle outlet speed is 18 m/s.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(r3.verdict, "UNDERSTOOD");
  assert.ok(r3.gaps.some((g) => g.kind === "quantitative_inconsistency" && /12 m\/s/i.test(g.detail)));

  const fix3 = await eng3.tryResolveClarificationAsync("Nozzle outlet speed is 12 m/s");
  assert.equal(fix3?.handled, true);
  assert.equal(fix3?.report?.verdict, "UNDERSTOOD");
});

test("Wave 44.2: Ramsey's Party Theorem R(3,3)=6 (K_6 HARD_VERIFIED + K_5 C_5 falsifier) & Jensen's Finite Convex Inequality", () => {
  const planner = new SoftHardProofPlanner();

  const ramsey6 = planner.proveMathGoal(
    "Prove Ramsey's theorem R(3, 3) = 6: every 2-coloring of the edges of K_6 contains a monochromatic triangle.",
  );
  assert.equal(ramsey6.verdict, "HARD_VERIFIED");
  assert.match(ramsey6.markdownSummary, /32,768|pigeonhole/i);

  const ramsey5False = planner.proveMathGoal(
    "Prove that every 2-coloring of K_5 contains a monochromatic triangle.",
  );
  assert.equal(ramsey5False.verdict, "FALSIFIED");
  assert.match(ramsey5False.markdownSummary, /pentagram|C_5/i);

  const jensen = planner.proveMathGoal(
    "Prove Jensen's convex inequality f(sum lambda_i x_i) <= sum lambda_i f(x_i) for convex functions by induction.",
  );
  assert.equal(jensen.verdict, "HARD_VERIFIED");
  assert.match(jensen.markdownSummary, /barycentric|convex/i);
});

test("Wave 44.3: Multi-Turn Weighted Interval Scheduling -> Job Reconstruction & O(1)-Space Morris In-Order Traversal executed in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "Implement weighted interval scheduling in Python with binary search and O(n log n) DP.",
    history: [],
  });
  assert.equal(t1?.route, "discourse:code_weighted_interval_scheduling");
  execFileSync("python3", ["-I", "-c", t1.pythonCodeToVerify], { timeout: 5000 });

  const t2 = tryMultiTurnDiscourse({
    prompt: "Now extend it to also reconstruct the exact subset of non-overlapping jobs selected (`weighted_interval_schedule_with_jobs`).",
    history: [
      { role: "user", text: "Implement weighted interval scheduling in Python with binary search and O(n log n) DP." },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_weighted_interval_reconstruct");
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { timeout: 5000 });

  const morris = tryMultiTurnDiscourse({
    prompt: "Implement Morris O(1) auxiliary space threaded binary tree in-order traversal (`morris_inorder`) in Python without recursion or a stack.",
    history: [],
  });
  assert.equal(morris?.route, "discourse:code_morris_o1_space_inorder");
  execFileSync("python3", ["-I", "-c", morris.pythonCodeToVerify], { timeout: 5000 });
});

test("Wave 44.4: TCP Nagle + Delayed ACK Deadlock, Transactional Outbox + CDC, YaRN/NTK-Aware RoPE & M/M/1 Queueing Solver", () => {
  const nagle = tryMultiTurnDiscourse({
    prompt: "Explain why Nagle's algorithm combined with TCP Delayed ACK causes 40ms-200ms latency spikes on write-write-read RPCs and when to enable TCP_NODELAY.",
    history: [],
  });
  assert.equal(nagle?.route, "discourse:sys_tcp_nagle_delayed_ack_stall");
  assert.match(nagle?.answer || "", /TCP_NODELAY[\s\S]*TCP_CORK|writev/i);

  const outbox = tryMultiTurnDiscourse({
    prompt: "Why is dual-writing to Postgres and Kafka unsafe, and how does the Transactional Outbox pattern with Debezium CDC solve it?",
    history: [],
  });
  assert.equal(outbox?.route, "discourse:dist_transactional_outbox_vs_dual_write");
  assert.match(outbox?.answer || "", /idempotent[\s\S]*WAL[\s\S]*ON CONFLICT DO NOTHING/i);

  const yarn = tryMultiTurnDiscourse({
    prompt: "Compare Position Interpolation, NTK-aware RoPE scaling, and YaRN for extending LLM context windows.",
    history: [],
  });
  assert.equal(yarn?.route, "discourse:ml_yarn_ntk_rope_context_extrapolation");
  assert.match(yarn?.answer || "", /wavelength[\s\S]*temperature/i);

  const mm1 = trySolveWordProblem(
    "An M/M/1 server has an arrival rate of 80 requests/s and a service rate of 100 requests/s. Compute utilization, mean requests in system L, and mean response time W.",
  );
  assert.equal(mm1?.route, "general:mm1_queueing_steady_state");
  assert.match(mm1?.answer || "", /80\.00\\?%[\s\S]*4\.00[\s\S]*50\.00 ms/);
});
