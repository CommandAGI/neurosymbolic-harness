import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 135.1: Henry Dissolved-Gas Solubility & Yule-Simon Mean + Variance QA", async () => {
  // kH = 1.25 mmol/(L*bar), P = 3.2 bar -> C = 4 mmol/L
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest(
    "An aqueous gas absorber with Henry constant 1.25 mmol/(L*bar) equilibrates at partial pressure 3.2 bar. Dissolved gas concentration is 6.4 mmol/L.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /4 mmol\/L/);
  const rep1 = await eng.tryResolveClarificationAsync("Dissolved gas concentration is 4 mmol/L");
  assert.equal(rep1?.report?.verdict, "UNDERSTOOD");

  // Yule-Simon(rho=3): E[K] = 3/2 = 1.5, Var(K) = 9 / (4 * 1) = 2.25
  const eng2 = new EpistemicComprehensionEngine();
  const r2 = await eng2.ingest(
    "A Yule-Simon distribution has tail exponent 3. Yule-Simon mean is 2.4.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r2.verdict, "UNDERSTOOD");
  assert.match(r2.markdownSummary, /1\.5/);
  const rep2 = await eng2.tryResolveClarificationAsync("Yule-Simon mean is 1.5");
  assert.equal(rep2?.report?.verdict, "UNDERSTOOD");
  const qa2 = eng2.tryAnswerFollowUp("What is the Yule-Simon variance?");
  assert.equal(qa2?.route, "comprehension:admitted_yule_simon_variance_query");
  assert.match(qa2?.answer ?? "", /2\.25/);
});

test("Wave 135.2: Heine-Borel Compactness & Lester's Four-Center Concyclicity Proofs + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove the Heine-Borel compactness theorem in R^d").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Heine-Borel compactness holds on half-open (0, 1]").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Lester's four-point circle theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Lester's theorem holds when replacing F_2 by the incenter").verdict,
    "FALSIFIED",
  );
});

test("Wave 135.3: Multi-Turn XorFilter -> xor_batch_membership_rate & Henry Solubility Solver", () => {
  const x1 = tryMultiTurnDiscourse({
    prompt: "implement Graf and Lemire's `XorFilter` in python using hypergraph peeling",
    history: [],
  });
  assert.equal(x1?.route, "discourse:code_graf_lemire_xor_filter");
  execFileSync("python3", ["-I", "-c", x1.pythonCodeToVerify], { timeout: 3000 });

  const x2 = tryMultiTurnDiscourse({
    prompt: "now extend XorFilter with `xor_batch_membership_rate(xf, probes)`",
    history: [
      { role: "user", text: "implement XorFilter in python" },
      { role: "assistant", text: x1.answer },
    ],
  });
  assert.equal(x2?.route, "discourse:code_multiturn_xor_batch_membership_rate");
  execFileSync("python3", ["-I", "-c", x2.pythonCodeToVerify], { timeout: 3000 });

  const hn = tryGeneralCognition(
    "Using Henry's law with Henry constant 1.25 mmol/(L*bar) at partial pressure 3.2 bar, calculate dissolved concentration",
  );
  assert.equal(hn?.route, "general:henry_gas_solubility");
  assert.match(hn?.answer ?? "", /4\\text\{ mmol\/L\}/);
});

test("Wave 135.4: Linux MAP_DROPPABLE, PGlite WASM Postgres & HyenaDNA/Caduceus", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does Linux `MAP_DROPPABLE` avoid OOM kills for ephemeral caches?", history: [] })?.route,
    "discourse:systems_linux_map_droppable_zero_oom_caches",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `PGlite` run PostgreSQL inside WASM using single-user mode and OPFS?", history: [] })?.route,
    "discourse:db_pglite_wasm_single_user_postgres_opfs",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how do `HyenaDNA` and `Caduceus` model RC-equivariant DNA sequences?", history: [] })?.route,
    "discourse:ml_hyenadna_and_caduceus_rc_equivariant_genomic_ssms",
  );
});
