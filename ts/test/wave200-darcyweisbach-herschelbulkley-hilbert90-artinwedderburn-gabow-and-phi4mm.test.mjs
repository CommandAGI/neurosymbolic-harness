import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 200.1 (MILESTONE WAVE 200!): Darcy-Weisbach Head Loss + Velocity Head QA & Herschel-Bulkley Apparent Viscosity + Stress QA", async () => {
  const engDw = new EpistemicComprehensionEngine();
  const rDw = await engDw.ingest(
    "A pressurized penstock conduit has Darcy friction factor 0.02, conduit length 100 m, conduit diameter 0.5 m, flow velocity 4 m/s, and gravity 10 m/s2. Darcy-Weisbach head loss is 1.2.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rDw.verdict, "UNDERSTOOD");
  assert.match(rDw.markdownSummary, /\b3\.2\b/);
  assert.equal((await engDw.tryResolveClarificationAsync("Darcy-Weisbach head loss is 3.2"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engDw.tryAnswerFollowUp("What is the Darcy-Weisbach velocity head?")?.answer ?? "", /\*\*0\.8 m\*\*/);

  const engHb = new EpistemicComprehensionEngine();
  const rHb = await engHb.ingest(
    "A drilling-mud Herschel-Bulkley slurry has yield stress 12 Pa, shear rate 4 1/s, consistency index 6, and flow index 0.5. Herschel-Bulkley apparent viscosity is 2.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rHb.verdict, "UNDERSTOOD");
  assert.match(rHb.markdownSummary, /\b6\b/);
  assert.equal((await engHb.tryResolveClarificationAsync("Herschel-Bulkley apparent viscosity is 6"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engHb.tryAnswerFollowUp("What is the Herschel-Bulkley total shear stress?")?.answer ?? "", /\*\*24 Pa\*\*/);
});

test("Wave 200.2: Hilbert's Theorem 90 & Artin-Wedderburn Semisimple Ring Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Hilbert's Theorem 90").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Hilbert's Theorem 90 holds over the ring of integers units unit group Z[i]").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove the Artin-Wedderburn structure theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove the Artin-Wedderburn theorem holds for Artinian rings with nonzero Jacobson radical like dual numbers k[x]/(x^2)").verdict,
    "FALSIFIED",
  );
});

test("Wave 200.3: Multi-Turn GabowPathBasedSCC -> gabow_source_sink_scc_counts in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `GabowPathBasedSCC` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_gabow_2000_cheriyan_mehlhorn_two_stack_path_based_scc");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `gabow_source_sink_scc_counts(n, edges)` to GabowPathBasedSCC",
    history: [
      { role: "user", text: "implement GabowPathBasedSCC" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_gabow_source_sink_scc_counts");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    ["-I", "-c", `${code}\nassert gabow_source_sink_scc_counts(5, [(0,1),(1,2),(2,0),(2,3),(3,4),(4,3)]) == (1, 1)`],
    { timeout: 4000 },
  );
});

test("Wave 200.4: IP_MULTICAST_LOOP, btree_gist, Phi-4-multimodal & Direct Darcy-Weisbach / Herschel-Bulkley Solvers", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux socket option `IP_MULTICAST_LOOP` local loopback suppression", history: [] })?.route,
    "discourse:systems_linux_ip_multicast_loop_local_sender_echo_suppression",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `btree_gist` enable EXCLUDE USING gist constraints?", history: [] })?.route,
    "discourse:db_postgres_btree_gist_scalar_equality_plus_range_overlap_exclusion_constraint",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `Phi-4-multimodal` frozen backbone Mixture-of-LoRAs architecture", history: [] })?.route,
    "discourse:ml_microsoft_phi_4_multimodal_mixture_of_loras_frozen_backbone",
  );
  const cg = tryGeneralCognition(
    "Compute the Herschel-Bulkley apparent viscosity for yield stress 12 Pa, shear rate 4 1/s, consistency index 6, and flow index 0.5",
  );
  assert.equal(cg?.route, "general:herschel_bulkley_viscosity");
  assert.match(cg?.answer ?? "", /\*\*6 Pa·s\*\*/);
});
