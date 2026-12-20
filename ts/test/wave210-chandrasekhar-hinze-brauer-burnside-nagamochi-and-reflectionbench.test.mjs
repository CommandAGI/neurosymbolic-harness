import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 210.1: Chandrasekhar Magnetoconvection Number + Hartmann QA & Hinze Drop Diameter + Millimeter QA", async () => {
  const engCh = new EpistemicComprehensionEngine();
  const rCh = await engCh.ingest(
    "A liquid-gallium magnetoconvection cell has electrical conductivity 1000000 S/m, magnetic field 0.3 T, layer depth 0.02 m, fluid density 2000 kg/m3, and kinematic viscosity 0.00002 m2/s. Chandrasekhar number is 350.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rCh.verdict, "UNDERSTOOD");
  assert.match(rCh.markdownSummary, /\b900\b/);
  assert.equal((await engCh.tryResolveClarificationAsync("Chandrasekhar number is 900"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engCh.tryAnswerFollowUp("What is the Chandrasekhar Hartmann number?")?.answer ?? "", /\*\*30\*\*/);

  const engHi = new EpistemicComprehensionEngine();
  const rHi = await engHi.ingest(
    "A turbulent Hinze emulsifier has Hinze prefactor 1, interfacial tension 0.32 N/m, continuous density 1000 kg/m3, and dissipation rate 32 m2/s3. Hinze breakup diameter is 0.007.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rHi.verdict, "UNDERSTOOD");
  assert.match(rHi.markdownSummary, /\b0\.002\b/);
  assert.equal((await engHi.tryResolveClarificationAsync("Hinze breakup diameter is 0.002"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engHi.tryAnswerFollowUp("What is the Hinze millimeter diameter?")?.answer ?? "", /\*\*2 mm\*\*/);
});

test("Wave 210.2: Brauer's Character Induction Theorem & Burnside's p^a q^b Solvability Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Brauer's character induction theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Brauer's character induction theorem holds as an integer linear combination from cyclic subgroups").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Burnside's p^a q^b solvability theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Burnside's p^a q^b solvability theorem extends to three primes like A_5 of order 60").verdict,
    "FALSIFIED",
  );
});

test("Wave 210.3: Multi-Turn NagamochiIbarakiSparseCertificate -> nagamochi_ibaraki_retained_ratio in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `NagamochiIbarakiSparseCertificate` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_nagamochi_ibaraki_1992_disjoint_spanning_forest_k_connectivity_certificate");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `nagamochi_ibaraki_retained_ratio(n, edges, k_conn)` to NagamochiIbarakiSparseCertificate",
    history: [
      { role: "user", text: "implement NagamochiIbarakiSparseCertificate" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_nagamochi_ibaraki_retained_ratio");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    [
      "-I",
      "-c",
      `${code}\nk5 = [(i, j) for i in range(5) for j in range(i + 1, 5)]\nassert nagamochi_ibaraki_retained_ratio(5, k5, 2) == 0.7`,
    ],
    { timeout: 4000 },
  );
});

test("Wave 210.4: IPV6_TCLASS, pg_surgery, Reflection-Bench & Direct Chandrasekhar / Hinze Solvers", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux socket option `IPV6_TCLASS` DSCP and ECN marking", history: [] })?.route,
    "discourse:systems_linux_ipv6_tclass_traffic_class_dscp_ecn_marking",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `pg_surgery` salvage tables via heap_force_kill?", history: [] })?.route,
    "discourse:db_postgres_pg_surgery_heap_force_kill_freeze_emergency_salvage",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `Reflection-Bench` epistemic belief revision evaluation", history: [] })?.route,
    "discourse:ml_reflection_bench_epistemic_belief_revision_vs_overthinking",
  );
  const cg = tryGeneralCognition(
    "Compute the Chandrasekhar number for conductivity 1000000 S/m, field 0.3 T, depth 0.02 m, density 2000 kg/m3, and viscosity 0.00002 m2/s",
  );
  assert.equal(cg?.route, "general:chandrasekhar_mhd_number");
  assert.match(cg?.answer ?? "", /\*\*900\*\*/);
});
