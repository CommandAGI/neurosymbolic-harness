import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 191.1: Frank-Kamenetskii Conductive Ignition + Slab Ignition QA & Markstein Flame Stretch Number + Cellular Stability QA", async () => {
  const engFk = new EpistemicComprehensionEngine();
  const rFk = await engFk.ingest(
    "A self-heating reactive solid slab has volumetric heat release 8000 W/m3, half-thickness 0.05 m, Arrhenius activation number 24, thermal conductivity 0.8 W/(m*K), and boundary temperature 300 K. Frank-Kamenetskii parameter is 0.6.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rFk.verdict, "UNDERSTOOD");
  assert.match(rFk.markdownSummary, /\b2\b/);
  assert.equal((await engFk.tryResolveClarificationAsync("Frank-Kamenetskii parameter is 2"))?.report?.verdict, "UNDERSTOOD");
  assert.match(
    engFk.tryAnswerFollowUp("What is the Frank-Kamenetskii slab ignition?")?.answer ?? "",
    /supercritical conductive thermal ignition/,
  );

  const engMk = new EpistemicComprehensionEngine();
  const rMk = await engMk.ingest(
    "A stretched premixed flame front has Markstein length 0.0012 m and laminar flame thickness 0.0004 m. Markstein number is 1.2.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rMk.verdict, "UNDERSTOOD");
  assert.match(rMk.markdownSummary, /\b3\b/);
  assert.equal((await engMk.tryResolveClarificationAsync("Markstein number is 3"))?.report?.verdict, "UNDERSTOOD");
  assert.match(
    engMk.tryAnswerFollowUp("What is the Markstein cellular stability?")?.answer ?? "",
    /thermo-diffusively stable/,
  );
});

test("Wave 191.2: Faltings's Finiteness Theorem (Mordell's Conjecture) & Mazur's Rational Elliptic Torsion Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Faltings's finiteness theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Faltings's theorem holds for genus 1 curves").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Mazur's torsion theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove by Mazur's torsion theorem that an elliptic curve over Q can have a point of order 11").verdict,
    "FALSIFIED",
  );
});

test("Wave 191.3: Multi-Turn VuilleminBinomialHeap -> binomial_heap_tree_degrees in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `VuilleminBinomialHeap` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_jean_vuillemin_1978_binary_carry_binomial_heap");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `binomial_heap_tree_degrees(bh)` to VuilleminBinomialHeap",
    history: [
      { role: "user", text: "implement VuilleminBinomialHeap" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_binomial_heap_tree_degrees");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    ["-I", "-c", `${code}\nbh = VuilleminBinomialHeap()\nfor x in range(13): bh.push(x)\nassert binomial_heap_tree_degrees(bh) == [0, 2, 3]`],
    { timeout: 4000 },
  );
});

test("Wave 191.4: Linux SO_RCVBUFFORCE, pg_stat_statements, Cohere Aya Vision & Markstein Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `SO_RCVBUFFORCE` overriding rmem_max socket receive limits", history: [] })?.route,
    "discourse:systems_linux_so_rcvbufforce_cap_net_admin_rmem_max_override",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `pg_stat_statements` normalize query jumble hashes in PostgreSQL?", history: [] })?.route,
    "discourse:db_pg_stat_statements_ast_query_jumble_fingerprint_shared_memory",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `Cohere` `Aya Vision` cross-lingual multimodal adapter alignment", history: [] })?.route,
    "discourse:ml_cohere_aya_vision_pixel_shuffle_multilingual_connector_merging",
  );
  const cg = tryGeneralCognition("Compute the Markstein number for Markstein length 0.0012 m and flame thickness 0.0004 m");
  assert.equal(cg?.route, "general:markstein_flame_number");
  assert.match(cg?.answer ?? "", /\*\*3\*\*/);
});
