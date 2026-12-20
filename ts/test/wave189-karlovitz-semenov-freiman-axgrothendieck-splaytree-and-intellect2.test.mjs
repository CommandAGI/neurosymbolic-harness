import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 189.1: Karlovitz Turbulent Flame Number + Borghi Regime QA & Semenov Thermal-Runaway Number + Stability QA", async () => {
  const engKa = new EpistemicComprehensionEngine();
  const rKa = await engKa.ingest(
    "A turbulent premixed combustion front has laminar flame thickness 0.0006 m, laminar burning velocity 0.4 m/s, and Kolmogorov eddy timescale 0.0003 s. Karlovitz number is 1.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rKa.verdict, "UNDERSTOOD");
  assert.match(rKa.markdownSummary, /\b5\b/);
  assert.equal((await engKa.tryResolveClarificationAsync("Karlovitz number is 5"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engKa.tryAnswerFollowUp("What is the Karlovitz Borghi flame regime?")?.answer ?? "", /thin reaction zones/);

  const engSe = new EpistemicComprehensionEngine();
  const rSe = await engSe.ingest(
    "An exothermic Semenov batch reactor has baseline heat generation 450 W, Arrhenius activation number 30, overall cooling conductance 50 W/K, and ambient coolant temperature 300 K. Semenov number is 0.25.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rSe.verdict, "UNDERSTOOD");
  assert.match(rSe.markdownSummary, /0\.9/);
  assert.equal((await engSe.tryResolveClarificationAsync("Semenov number is 0.9"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engSe.tryAnswerFollowUp("What is the Semenov runaway stability?")?.answer ?? "", /supercritical thermal-explosion/);
});

test("Wave 189.2: Freiman's Sumset GAP Theorem & Ax-Grothendieck Polynomial Injectivity Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Freiman's sumset theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Freiman's theorem yields a 1-dimensional arithmetic progression for all small-doubling sets").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove the Ax-Grothendieck polynomial injectivity theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Ax-Grothendieck holds for smooth maps on R^n such as arctan").verdict,
    "FALSIFIED",
  );
});

test("Wave 189.3: Multi-Turn SleatorTarjanSplayTree -> splay_tree_inorder_and_split_count in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `SleatorTarjanSplayTree` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_sleator_tarjan_1985_top_down_self_adjusting_splay_tree");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `splay_tree_inorder_and_split_count(tree, pivot)` to SleatorTarjanSplayTree",
    history: [
      { role: "user", text: "implement SleatorTarjanSplayTree" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_splay_tree_inorder_and_split_count");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    [
      "-I",
      "-c",
      `${code}\nst = SleatorTarjanSplayTree()\nfor k in [5, 2, 8, 1, 3]: st.insert(k)\nassert splay_tree_inorder_and_split_count(st, 3) == ([1, 2, 3, 5, 8], 3)`,
    ],
    { timeout: 4000 },
  );
});

test("Wave 189.4: Linux TCP_TX_DELAY, Supabase Supavisor, Prime Intellect INTELLECT-2 & Karlovitz Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `TCP_TX_DELAY` per-socket microsecond wire transmission delay", history: [] })?.route,
    "discourse:systems_linux_tcp_tx_delay_per_socket_edt_microsecond_shaping",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `Supavisor` multiplex million-client Postgres connection pools in Elixir?", history: [] })?.route,
    "discourse:db_supavisor_elixir_beam_multi_tenant_postgres_transaction_pooler",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `Prime Intellect` `INTELLECT-2` globally distributed asynchronous RL reasoning training", history: [] })?.route,
    "discourse:ml_prime_intellect_intellect2_globally_distributed_async_rl_reasoning",
  );
  const cg = tryGeneralCognition(
    "Compute the Karlovitz number for flame thickness 0.0006 m, burning velocity 0.4 m/s, and eddy timescale 0.0003 s",
  );
  assert.equal(cg?.route, "general:karlovitz_flame_number");
  assert.match(cg?.answer ?? "", /\*\*5\*\*/);
});
