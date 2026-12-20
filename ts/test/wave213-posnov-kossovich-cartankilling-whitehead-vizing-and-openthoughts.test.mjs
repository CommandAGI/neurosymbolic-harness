import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 213.1: Posnov Number + Thermomoisture Shift QA & Kossovich Number + Latent Load QA", async () => {
  const engPn = new EpistemicComprehensionEngine();
  const rPn = await engPn.ingest(
    "A thermogradient Posnov clay brick has Soret moisture coefficient 0.004 1/K, temperature drop 50 K, and moisture-content span 0.1. Posnov number is 0.7.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rPn.verdict, "UNDERSTOOD");
  assert.match(rPn.markdownSummary, /\b2\b/);
  assert.equal((await engPn.tryResolveClarificationAsync("Posnov number is 2"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engPn.tryAnswerFollowUp("What is the Posnov thermomoisture shift?")?.answer ?? "", /\*\*0\.2\*\*/);

  const engKo = new EpistemicComprehensionEngine();
  const rKo = await engKo.ingest(
    "A porous Kossovich grain bed has vaporization enthalpy 2500 kJ/kg, moisture loss fraction 0.08, specific heat 2 kJ/(kg*K), and heating span 25 K. Kossovich number is 1.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rKo.verdict, "UNDERSTOOD");
  assert.match(rKo.markdownSummary, /\b4\b/);
  assert.equal((await engKo.tryResolveClarificationAsync("Kossovich number is 4"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engKo.tryAnswerFollowUp("What is the Kossovich evaporative latent load?")?.answer ?? "", /\*\*200 kJ\/kg\*\*/);
});

test("Wave 213.2: Cartan's Killing-Form Solvability Criterion & Whitehead's CW Homotopy Equivalence Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Cartan's Killing-form solvability criterion").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Cartan's Killing-form solvability criterion holds in positive characteristic").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Whitehead's weak homotopy CW-complex theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Whitehead's theorem holds on non-CW spaces like the Warsaw circle").verdict,
    "FALSIFIED",
  );
});

test("Wave 213.3: Multi-Turn KempeChainVizingEdgeColoring -> verify_vizing_bound_and_proper in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `KempeChainVizingEdgeColoring` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_misra_gries_vizing_1992_fan_kempe_chain_edge_coloring");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_vizing_bound_and_proper(n, edges)` to KempeChainVizingEdgeColoring",
    history: [
      { role: "user", text: "implement KempeChainVizingEdgeColoring" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_vizing_edge_coloring_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    [
      "-I",
      "-c",
      `${code}\nk4 = [(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)]\nc5 = [(0,1),(1,2),(2,3),(3,4),(4,0)]\nassert verify_vizing_bound_and_proper(4, k4) is True and verify_vizing_bound_and_proper(5, c5) is True`,
    ],
    { timeout: 4000 },
  );
});

test("Wave 213.4: SO_LOCK_FILTER, PostgreSQL tcn, OpenThoughts-114k & Direct Posnov / Kossovich Solvers", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux socket option `SO_LOCK_FILTER` immutable BPF filter locking", history: [] })?.route,
    "discourse:systems_linux_so_lock_filter_immutable_socket_bpf_sandbox",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `tcn` emit primary-key LISTEN/NOTIFY change payloads?", history: [] })?.route,
    "discourse:db_postgres_tcn_triggered_change_notification_primary_key_listen_notify",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `OpenThoughts-114k` verified synthetic reasoning dataset", history: [] })?.route,
    "discourse:ml_openthoughts_114k_verified_synthetic_math_code_puzzle_reasoning_corpus",
  );
  const cg = tryGeneralCognition(
    "Compute the Kossovich number for enthalpy 2500 kJ/kg, fraction 0.08, specific heat 2 kJ/(kg*K), and span 25 K",
  );
  assert.equal(cg?.route, "general:kossovich_drying_number");
  assert.match(cg?.answer ?? "", /\*\*4\*\*/);
});
