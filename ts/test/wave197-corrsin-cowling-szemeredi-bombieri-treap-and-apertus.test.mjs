import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 197.1: Corrsin Shear Parameter + Isotropy QA & Cowling MHD Number + Alfven Mach QA", async () => {
  const engCo = new EpistemicComprehensionEngine();
  const rCo = await engCo.ingest(
    "A sheared turbulent mixing layer has dissipation rate 1.2 m2/s3, kinematic viscosity 0.001 m2/s, and mean shear rate 20 1/s. Corrsin shear parameter is 0.8.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rCo.verdict, "UNDERSTOOD");
  assert.match(rCo.markdownSummary, /\b3\b/);
  assert.equal((await engCo.tryResolveClarificationAsync("Corrsin shear parameter is 3"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engCo.tryAnswerFollowUp("What is the Corrsin small-scale isotropy regime?")?.answer ?? "", /locally isotropic/i);

  const engCw = new EpistemicComprehensionEngine();
  const rCw = await engCw.ingest(
    "A liquid-metal MHD channel has magnetic flux density 0.6 T, magnetic permeability 0.001 H/m, fluid density 1000 kg/m3, and flow velocity 0.3 m/s. Cowling number is 1.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rCw.verdict, "UNDERSTOOD");
  assert.match(rCw.markdownSummary, /\b4\b/);
  assert.equal((await engCw.tryResolveClarificationAsync("Cowling number is 4"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engCw.tryAnswerFollowUp("What is the Cowling Alfven Mach number?")?.answer ?? "", /\*\*0\.5\*\*/);
});

test("Wave 197.2: Szemeredi's k-AP Theorem & Bombieri-Vinogradov Prime Distribution Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Szemerédi's k-AP theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Szemerédi's theorem holds for subsets of zero upper density like the Behrend set").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove the Bombieri-Vinogradov theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove the Bombieri-Vinogradov theorem holds for non-coprime residue classes gcd(a, q) > 1").verdict,
    "FALSIFIED",
  );
});

test("Wave 197.3: Multi-Turn AragonSeidelRandomizedTreap -> treap_kth_smallest in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `AragonSeidelRandomizedTreap` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_aragon_seidel_1989_split_merge_randomized_treap");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `treap_kth_smallest(t, k)` to AragonSeidelRandomizedTreap",
    history: [
      { role: "user", text: "implement AragonSeidelRandomizedTreap" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_aragon_seidel_treap_kth_smallest");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    [
      "-I",
      "-c",
      `${code}\nt = AragonSeidelRandomizedTreap()\nfor v in [40, 10, 30, 20, 50, 30]: t.insert(v)\nassert [treap_kth_smallest(t, i) for i in range(5)] == [10, 20, 30, 40, 50]`,
    ],
    { timeout: 4000 },
  );
});

test("Wave 197.4: IP_TOS, pgBackRest, Swiss AI Apertus & Direct Corrsin / Cowling Solvers", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux socket option `IP_TOS` DSCP and ECN marking", history: [] })?.route,
    "discourse:systems_linux_ip_tos_dscp_diffserv_ecn_setsockopt",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `pgBackRest` accelerate PostgreSQL delta backup and PITR?", history: [] })?.route,
    "discourse:db_pgbackrest_parallel_delta_page_checksum_wal_archive_pitr",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `Swiss AI Apertus` open multilingual pretraining", history: [] })?.route,
    "discourse:ml_swiss_ai_apertus_fully_open_compliant_multilingual_pretraining",
  );
  const cg = tryGeneralCognition(
    "Compute the Cowling number for flux density 0.6 T, permeability 0.001 H/m, density 1000 kg/m3, and velocity 0.3 m/s",
  );
  assert.equal(cg?.route, "general:cowling_mhd_number");
  assert.match(cg?.answer ?? "", /\*\*4\*\*/);
});
