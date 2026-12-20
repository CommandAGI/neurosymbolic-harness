import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 185.1: Hatta Reactive Absorption Number + Enhancement QA & Lockhart-Martinelli Parameter + Chisholm Multiplier QA", async () => {
  const engHa = new EpistemicComprehensionEngine();
  const rHa = await engHa.ingest(
    "A gas-liquid reactive absorption film has second-order rate constant 400 L/(mol*s), bulk reactant concentration 0.25 mol/L, liquid diffusivity 0.000004 m2/s, and liquid mass-transfer coefficient 0.005 m/s. Hatta number is 1.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rHa.verdict, "UNDERSTOOD");
  assert.match(rHa.markdownSummary, /\b4\b/);
  assert.equal((await engHa.tryResolveClarificationAsync("Hatta number is 4"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engHa.tryAnswerFollowUp("What is the Hatta enhancement factor?")?.answer ?? "", /4\.0027/);

  const engLm = new EpistemicComprehensionEngine();
  const rLm = await engLm.ingest(
    "A two-phase gas-liquid pipe flow has superficial liquid pressure gradient 400 Pa/m and superficial gas pressure gradient 100 Pa/m. Lockhart-Martinelli parameter is 5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rLm.verdict, "UNDERSTOOD");
  assert.match(rLm.markdownSummary, /\b2\b/);
  assert.equal((await engLm.tryResolveClarificationAsync("Lockhart-Martinelli parameter is 2"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engLm.tryAnswerFollowUp("What is the Chisholm two-phase multiplier?")?.answer ?? "", /\*\*11\.25\*\*/);
});

test("Wave 185.2: Chebotarev's Density Theorem & Schur's Representation Lemma + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Chebotarev's density theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Chebotarev's theorem gives equal density 1/|G| for every conjugacy class").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Schur's representation lemma").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Schur's lemma over the reals guarantees every equivariant endomorphism is a real scalar").verdict,
    "FALSIFIED",
  );
});

test("Wave 185.3: Multi-Turn HopcroftKarpBipartiteMatching -> hopcroft_karp_konig_minimum_vertex_cover in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `HopcroftKarpBipartiteMatching` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_hopcroft_karp_1973_shortest_disjoint_augmenting_bipartite_matching");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `hopcroft_karp_konig_minimum_vertex_cover(n_left, n_right, edges)` to HopcroftKarpBipartiteMatching",
    history: [
      { role: "user", text: "implement HopcroftKarpBipartiteMatching" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_hopcroft_karp_konig_minimum_vertex_cover");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    [
      "-I",
      "-c",
      `${code}\ne = [(0,0),(0,1),(1,1),(2,1)]; cl, cr = hopcroft_karp_konig_minimum_vertex_cover(3, 2, e); assert len(cl) + len(cr) == 2`,
    ],
    { timeout: 4000 },
  );
});

test("Wave 185.4: Linux TCP_FASTOPEN_CONNECT, pg_partman, Pleias-RAG & Hatta Direct Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `TCP_FASTOPEN_CONNECT` deferred SYN-on-write client connect", history: [] })?.route,
    "discourse:systems_linux_tcp_fastopen_connect_zero_rtt_syn_on_write",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `pg_partman` automate declarative time-series range partition maintenance?", history: [] })?.route,
    "discourse:db_pg_partman_declarative_range_partition_precreation_retention",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `Pleias-RAG` native citation-grounded small retrieval reasoning model", history: [] })?.route,
    "discourse:ml_pleias_rag_native_citation_span_grounded_sub_1b_reasoning",
  );
  const cg = tryGeneralCognition(
    "Compute the Hatta number for rate constant 400 L/(mol*s), concentration 0.25 mol/L, diffusivity 0.000004 m2/s, and coefficient 0.005 m/s",
  );
  assert.equal(cg?.route, "general:hatta_reactive_absorption_number");
  assert.match(cg?.answer ?? "", /\*\*4\*\*/);
});
