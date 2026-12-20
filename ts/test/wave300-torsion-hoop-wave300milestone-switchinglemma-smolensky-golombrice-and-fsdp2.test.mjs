import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 300.1 (HISTORIC WAVE 300 MILESTONE!!): Torsion Shaft Twist (#547) & Cylinder Hoop Stress (#548)", async () => {
  const engTs = new EpistemicComprehensionEngine();
  const rTs = await engTs.ingest(
    "A cylindrical Torsion hollow drive shaft has applied torque 240 N*m, shaft length 1.5 m, shear modulus 80 GPa, and polar inertia factor 3. Torsion twist angle is 2.4.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rTs.verdict, "UNDERSTOOD");
  assert.match(rTs.markdownSummary, /1\.5/);
  assert.equal((await engTs.tryResolveClarificationAsync("Torsion twist angle is 1.5"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engTs.tryAnswerFollowUp("What is the Torsion torsional stiffness?")?.answer ?? "", /\*\*160\*\*/);

  const engHc = new EpistemicComprehensionEngine();
  const rHc = await engHc.ingest(
    "A pressurized Hoop carbon-overwrapped tank has internal gauge pressure 6 MPa, cylinder mean radius 250 mm, and wall thickness 5 mm. Cylinder hoop stress is 420.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rHc.verdict, "UNDERSTOOD");
  assert.match(rHc.markdownSummary, /300/);
  assert.equal((await engHc.tryResolveClarificationAsync("Cylinder hoop stress is 300"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engHc.tryAnswerFollowUp("What is the Cylinder axial longitudinal stress?")?.answer ?? "", /\*\*150 MPa\*\*/);
});

test("Wave 300.2: Furst-Saxe-Sipser / Hastad Switching Lemma (PARITY not in AC^0) & Smolensky's AC^0[p] Lower Bound + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("Prove the Furst-Saxe-Sipser Parity not in AC0 theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("Prove Hastad's switching-lemma theorem proves PARITY is not in NC1").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("Prove Smolensky's AC0[p] polynomial-approximation theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("Prove Smolensky's theorem proves MAJORITY not in AC0[6]").verdict,
    "FALSIFIED",
  );
});

test("Wave 300.3: Multi-Turn GolombRiceParametricCoder -> verify_golomb_rice_geometric_stream_roundtrip in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "Implement `GolombRiceParametricCoder` in Python", history: [] });
  assert.ok(t1?.handled && t1.pythonCodeToVerify);
  const t2 = tryMultiTurnDiscourse({
    prompt: "Add `verify_golomb_rice_geometric_stream_roundtrip()` to GolombRiceParametricCoder",
    history: [
      { role: "user", text: "Implement `GolombRiceParametricCoder` in Python" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.ok(t2?.handled && t2.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", t2.pythonCodeToVerify], { stdio: "pipe" });
});

test("Wave 300.4: tcp_ehash_entries, PostgreSQL vacuum_truncate, PyTorch FSDP2 / SimpleFSDP & Direct Calculators", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does Linux `tcp_ehash_entries` size global TCP socket lookup buckets?", history: [] })?.route,
    "discourse:systems_linux_tcp_ehash_entries_boot_socket_lookup_buckets",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does PostgreSQL `vacuum_truncate` prevent AccessExclusiveLock spikes?", history: [] })?.route,
    "discourse:db_postgres_vacuum_truncate_access_exclusive_lock_standby_spike_fix",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "How does PyTorch `SimpleFSDP` replace FlatParameter with per-parameter DTensor?", history: [] })?.route,
    "discourse:ml_pytorch_fsdp2_simplefsdp_per_parameter_dtensor_sharding",
  );
  assert.match(
    tryGeneralCognition("Compute Torsion twist angle for applied torque 240 N*m, shaft length 1.5 m, shear modulus 80 GPa, and polar inertia factor 3")?.answer ?? "",
    /\*\*1\.5 rad\*\*/,
  );
  assert.match(
    tryGeneralCognition("Compute Cylinder hoop stress for internal gauge pressure 6 MPa, cylinder mean radius 250 mm, and wall thickness 5 mm")?.answer ?? "",
    /\*\*300 MPa\*\*/,
  );
});
