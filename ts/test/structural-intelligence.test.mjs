import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { spawnSync } from "node:child_process";
import test from "node:test";

import {
  StructuralCognitiveRuntime,
  ProbabilisticLogicTMS,
  StructuralCausalModel,
  parseBeliefAssertion,
  synthesizeVerifiedPythonProgram,
  synthesizeDomainExecutionChecklist,
  extractFormatConstraints,
  formatGroundedComparison,
  canonicalJson,
  sha256Hex,
  makeQuantity,
  addQuantities,
  DimensionalMismatchError,
  breakEvenCalls,
  createHeldOutSciencePack,
  PackedCsrGraphIndex,
  SparseOperatorRoutingIndex,
  synthesizeTypedOperatorChain,
  openPack,
  openSession,
  observe,
  propose,
  execute,
  verify,
  learn,
  snapshot,
  restore,
  inspect,
} from "../dist/index.js";

test("TS <-> Python canonical JSON and SHA-256 deterministic parity", () => {
  const sample = { b: [3, { z: "hello", a: 1 }], a: true, n: null };
  const tsCanon = canonicalJson(sample);
  const tsHash = sha256Hex(tsCanon);

  const py = spawnSync(
    ".venv/bin/python",
    [
      "-c",
      `import json, hashlib; obj = {'b':[3,{'z':'hello','a':1}],'a':True,'n':None}; s = json.dumps(obj, sort_keys=True, separators=(',',':'), ensure_ascii=False); print(s); print(hashlib.sha256(s.encode('utf-8')).hexdigest())`,
    ],
    { encoding: "utf-8" }
  );
  assert.equal(py.status, 0, py.stderr);
  const [pyCanon, pyHash] = py.stdout.trim().split("\n");
  assert.equal(tsCanon, pyCanon);
  assert.equal(tsHash, pyHash);
});

test("All registered Operators, Bridges, and Claims validate against Draft 2020-12 JSON Schemas", () => {
  const rt = new StructuralCognitiveRuntime({ includeHeldOutPack: true });
  const ops = rt.definitionGraph.listAdmittedOperators().map((o) => o.contract);
  const bridges = rt.definitionGraph.listAdmittedBridges().map((b) => b.contract);
  const claims = rt.claimGraph.listClaims();

  assert.ok(ops.length >= 31);
  assert.ok(bridges.length >= 2);
  assert.ok(claims.length >= 8);

  const payload = JSON.stringify({ ops, bridges, claims });
  const py = spawnSync(
    ".venv/bin/python",
    [
      "-c",
      `import json, sys
from pathlib import Path
from jsonschema import Draft202012Validator
data = json.loads(sys.stdin.read())
op_s = json.loads(Path('contracts/specs/operator.schema.json').read_text())
br_s = json.loads(Path('contracts/specs/bridge.schema.json').read_text())
cl_s = json.loads(Path('contracts/specs/knowledge.schema.json').read_text())
for o in data['ops']: Draft202012Validator(op_s).validate(o)
for b in data['bridges']: Draft202012Validator(br_s).validate(b)
for c in data['claims']: Draft202012Validator(cl_s).validate(c)
print('VALIDATED', len(data['ops']), len(data['bridges']), len(data['claims']))`,
    ],
    { input: payload, encoding: "utf-8" }
  );
  assert.equal(py.status, 0, `Schema validation failed: ${py.stderr}`);
  assert.match(py.stdout, /VALIDATED/);
});

test("Fail-closed 8-dimension SI + Currency Quantity algebra & unit mismatch rejection", async () => {
  const q1 = makeQuantity(150, "cm", 1);
  const q2 = makeQuantity(0.5, "m", 0.01);
  const sum = addQuantities(q1, q2);
  assert.ok(Math.abs(sum.siValue - 2.0) < 1e-12);
  assert.throws(
    () => addQuantities(makeQuantity(5, "kg"), makeQuantity(2, "m")),
    DimensionalMismatchError
  );

  // Pendulum with length = 5 kg MUST fail closed with status === "invalid"!
  const rt = new StructuralCognitiveRuntime();
  const badRes = await rt.runTurn({
    sessionId: "unit-err-test",
    prompt: "Compute the period of a simple pendulum with length = 5 kg and angle = 10 deg",
  });
  assert.equal(badRes.outcome.status, "invalid");
  assert.match(badRes.responseText, /Dimensional mismatch/i);
});

test("Pendulum cross-resolution bridge: small-angle fast path, high-angle AGM/RK4 refinement, damped ODE, and missing length", async () => {
  const rt = new StructuralCognitiveRuntime();

  // 1. Small angle 10 deg -> stays within 0.5% linearized bridge guard!
  const small = await rt.runTurn({
    sessionId: "pend-1",
    prompt: "What is the period of a 1.0 m pendulum released at 10 deg?",
  });
  assert.equal(small.outcome.status, "ok");
  assert.equal(small.outcome.verified, true);
  assert.equal(small.outcome.bridge_used?.id, "mechanics.bridge.pendulum.linearized");
  assert.equal(small.outcome.value?.model_used, "small_angle_linearized");
  assert.ok(Math.abs(Number(small.outcome.value?.period_s) - 2.0064) < 0.005);

  // 2. Large angle 75 deg -> exceeds 0.5% guard -> automatically refines to nonlinear AGM + RK4 reference!
  const large = await rt.runTurn({
    sessionId: "pend-2",
    prompt: "What is the period of a 1.0 m pendulum released at 75 deg?",
  });
  assert.equal(large.outcome.status, "ok");
  assert.equal(large.outcome.verified, true);
  assert.equal(large.outcome.refined_from_bridge?.id, "mechanics.bridge.pendulum.linearized");
  assert.equal(large.outcome.value?.model_used, "nonlinear_elliptic_agm_and_rk4");
  assert.ok(Number(large.outcome.value?.period_s) > 2.22); // ~2.240 s (+11.65% nonlinear lengthening!)

  // 3. Damped pendulum -> guard rejects conservative small-angle bridge -> refines to damped RK4 ODE!
  const damped = await rt.runTurn({
    sessionId: "pend-3",
    prompt: "Compute the period of a damped pendulum with length = 1.0 m, angle = 10 deg, damping = 0.4",
  });
  assert.equal(damped.outcome.status, "ok");
  assert.equal(damped.outcome.value?.model_used, "nonlinear_damped_driven_rk4");

  // 4. Missing length -> returns status 'unknown' with symbolic formulas (never guesses a fake number!)
  const missing = await rt.runTurn({
    sessionId: "pend-4",
    prompt: "What is the period of a pendulum released at 8 deg?",
  });
  assert.equal(missing.outcome.status, "unknown");
  assert.ok(missing.outcome.missing_premises?.includes("length"));
  assert.match(missing.responseText, /2\\pi\\sqrt/);
});

test("Adversarial formal proof certificate checker rejects sorry, circular premises, goal mismatch, and false theorems", () => {
  const rt = new StructuralCognitiveRuntime();
  const bg = rt.getSessionBeliefGraph("proof-test");

  // Valid proof
  const goodCert = {
    theorem_id: "induction_sum_1_to_n",
    goal: "forall n : Nat, 2 * sum(1..n) = n * (n + 1)",
    formal_theory: "PeanoArithmetic",
    allowed_axioms: ["PA_0", "PA_succ"],
    steps: [
      { id: "s1", rule: "induction_base", claim: "2 * sum(1..0) = 0 * 1", premises: ["PA_0"] },
      {
        id: "s2",
        rule: "induction_step",
        claim: "forall k, 2*sum(1..k)=k*(k+1) -> 2*sum(1..k+1)=(k+1)*(k+2)",
        premises: ["s1", "PA_succ"],
      },
      {
        id: "s3",
        rule: "algebraic_identity",
        claim: "forall n : Nat, 2 * sum(1..n) = n * (n + 1)",
        premises: ["s1", "s2"],
      },
    ],
  };
  const goodRes = rt.executionGraph.executeSingle(
    "foundation.proof.certificate_checker",
    { certificate: goodCert },
    bg
  );
  assert.equal(goodRes.finalOutcome.status, "ok");
  assert.equal(goodRes.finalOutcome.verified, true);

  // Adversarial 1: sorry placeholder
  const sorryRes = rt.executionGraph.executeSingle(
    "foundation.proof.certificate_checker",
    {
      certificate: {
        ...goodCert,
        steps: [...goodCert.steps.slice(0, 2), { id: "s3", rule: "premise", claim: "sorry" }],
      },
    },
    bg
  );
  assert.equal(sorryRes.finalOutcome.status, "invalid");

  // Adversarial 2: proves A, claims B (goal mismatch)
  const mismatchRes = rt.executionGraph.executeSingle(
    "foundation.proof.certificate_checker",
    {
      certificate: {
        ...goodCert,
        goal: "forall n : Nat, 2 * sum(1..n) = n * (n + 2)",
      },
    },
    bg
  );
  assert.equal(mismatchRes.finalOutcome.status, "invalid");

  // Adversarial 3: Euler prime-generating polynomial false theorem (fails at n=40)
  const falseThmRes = rt.executionGraph.executeSingle(
    "foundation.proof.certificate_checker",
    {
      certificate: {
        theorem_id: "euler_poly",
        goal: "forall n : Nat, n^2 + n + 41 is prime",
        formal_theory: "PeanoArithmetic",
        allowed_axioms: ["PA_0"],
        steps: [
          {
            id: "s1",
            rule: "premise",
            claim: "forall n : Nat, n^2 + n + 41 is prime",
            premises: ["PA_0"],
          },
        ],
      },
    },
    bg
  );
  assert.equal(falseThmRes.finalOutcome.status, "invalid");
});

test("Quarantined hypothesis governance & dependency-directed revocation cascade", async () => {
  const rt = new StructuralCognitiveRuntime();

  // Querying Poincare homology sphere EM identification surfaces quarantined hypothesis status
  const poincare = await rt.runTurn({
    sessionId: "epistemic-1",
    prompt: "Is physical electromagnetic space identical to the Poincare homology sphere Maxwell construction?",
  });
  assert.equal(poincare.abstained, true);
  assert.equal(poincare.outcome.epistemic_kind, "hypothesis");
  assert.equal(poincare.quarantinedClaimsMatched[0]?.admission, "quarantined");

  // Cache an item depending on frictionless assumption, then revoke frictionless premise!
  rt.claimGraph.cacheMaterialized("pendulum_small_angle_table", { t: 2.006 }, [
    "mechanics.pendulum.zero-damping-premise",
  ]);
  assert.ok(rt.claimGraph.getCachedMaterialized("pendulum_small_angle_table"));

  const revReport = rt.revokeClaim(
    "mechanics.pendulum.zero-damping-premise",
    "Wind-tunnel pivot friction measured above threshold"
  );
  assert.ok(revReport.affectedOperators.includes("mechanics.pendulum.small-angle-period"));
  assert.ok(revReport.affectedBridges.includes("mechanics.bridge.pendulum.linearized"));
  assert.equal(revReport.invalidatedCacheEntries, 1);
  assert.equal(rt.claimGraph.getCachedMaterialized("pendulum_small_angle_table"), undefined);
});

test("Policy-visible UI workflow, oracle stripping, ambiguity refusal, and Wake-Compile-Sleep macro promotion", () => {
  const rt = new StructuralCognitiveRuntime();
  const bg = rt.getSessionBeliefGraph("ui-wake-sleep");

  // World contains hidden oracle fields -> BeliefWorldGraph MUST strip them!
  bg.ingestWorldState({
    oracle_target_control_id: "email_box",
    _hidden_reward: 100,
    controls: [
      { id: "email_box", role: "textbox", label: "Contact Email", section: "signup" },
      { id: "submit_btn", role: "button", label: "Submit Form", section: "signup" },
    ],
  });
  assert.equal(bg.getPolicyVisibleWorld().oracle_target_control_id, undefined);
  assert.equal(bg.getBlockedOracleKeys().length, 2);

  const seq = ["computer.ui.find_control", "computer.ui.fill_input", "computer.ui.click_submit"];
  const r1 = rt.executionGraph.executeSequence(
    seq,
    { query_label: "Contact Email", text_value: "alice@computaco.ai", submit_label: "Submit Form" },
    bg
  );
  assert.equal(r1.finalOutcome.status, "ok");
  rt.abstractionCompiler.recordVerifiedTrace(
    seq,
    { query_label: "Contact Email", text_value: "alice@computaco.ai", submit_label: "Submit Form" },
    r1,
    {
      controls: [
        { id: "email_box", role: "textbox", label: "Contact Email", section: "signup" },
        { id: "submit_btn", role: "button", label: "Submit Form", section: "signup" },
      ],
    }
  );

  // Second distinct episode for anti-unification
  const bg2 = rt.getSessionBeliefGraph("ui-wake-sleep-2");
  bg2.ingestWorldState({
    controls: [
      { id: "work_email", role: "textbox", label: "Work Email", section: "checkout" },
      { id: "confirm_btn", role: "button", label: "Confirm Order", section: "checkout" },
    ],
  });
  const r2 = rt.executionGraph.executeSequence(
    seq,
    { query_label: "Work Email", text_value: "bob@commandagi.com", submit_label: "Confirm Order" },
    bg2
  );
  assert.equal(r2.finalOutcome.status, "ok");
  rt.abstractionCompiler.recordVerifiedTrace(
    seq,
    { query_label: "Work Email", text_value: "bob@commandagi.com", submit_label: "Confirm Order" },
    r2,
    {
      controls: [
        { id: "work_email", role: "textbox", label: "Work Email", section: "checkout" },
        { id: "confirm_btn", role: "button", label: "Confirm Order", section: "checkout" },
      ],
    }
  );

  // Sleep-phase abstraction compilation!
  const induced = rt.runSleepAbstractionPass(20);
  assert.equal(induced.length, 1);
  assert.equal(induced[0].admitted, true);
  assert.ok(induced[0].mdlBitsSaved > 0);
  assert.equal(induced[0].breakEvenCallCount, breakEvenCalls(4, 3, 1));
  assert.ok(rt.definitionGraph.getOperator(induced[0].operatorId));

  // Ambiguous duplicate controls MUST fail-closed with status === "unknown"!
  const bgAmb = rt.getSessionBeliefGraph("ui-ambiguous");
  bgAmb.ingestWorldState({
    controls: [
      { id: "email_1", role: "textbox", label: "Email", section: "billing" },
      { id: "email_2", role: "textbox", label: "Email", section: "shipping" },
    ],
  });
  const ambRes = rt.executionGraph.executeSingle(
    "computer.ui.find_control",
    { query_label: "Email" },
    bgAmb
  );
  assert.equal(ambRes.finalOutcome.status, "unknown");
});

test("Zero-retrain test-time pack injection (pack.heldout.science) & multi-turn BCI financial deck workflow", async () => {
  const rt = new StructuralCognitiveRuntime({ includeHeldOutPack: false });
  // Dynamically inject unseen science pack at test time!
  rt.registerPack(createHeldOutSciencePack());

  const gas = await rt.runTurn({
    sessionId: "heldout-1",
    prompt: "Using ideal gas stoichiometry, find pressure for 2.0 mol at 300 K in a 10 L volume",
  });
  assert.equal(gas.outcome.status, "ok");
  assert.equal(gas.outcome.verified, true);
  assert.ok(Math.abs(Number(gas.outcome.value?.pressure_kpa) - 498.8678) < 0.05);

  // Multi-turn exact replay of failed user workflow:
  // Turn 1: "model my financials for a bci hardware startup. you can estimate them"
  const t1 = await rt.runTurn({
    sessionId: "chat-bci-replay",
    prompt: "model my financials for a bci hardware startup. you can estimate them",
  });
  assert.equal(t1.outcome.status, "ok");
  assert.equal(t1.outcome.verified, true);
  assert.equal(t1.workspaceMutations.length, 1);
  assert.equal(t1.workspaceMutations[0].path, "bci-financial-model.csv");
  assert.equal(t1.outcome.value?.grounded_from_document, false);

  // Turn 2: Upload 3.08 MB HTML pitch deck (if present on local machine, else synthetic 500KB base64-padded HTML deck!)
  const realDeckPath = "/Users/jacob/Downloads/exocortex-pitch-deck-final.html";
  const htmlContent = fs.existsSync(realDeckPath)
    ? fs.readFileSync(realDeckPath, "utf-8")
    : `<!doctype html><html><head><title>NeuroWeave — Pitch Deck</title><style>@font-face{src:url(data:font/otf;base64,${"A".repeat(320_000)})}</style></head><body><h1>NeuroWeave</h1><div>Unit Economics @ 100</div><div>$5,000</div><div>Retail price</div><div>$2,024</div><div>Fully loaded COGS</div><div>59.5%</div><div>Gross margin</div><div>Raising $250k</div></body></html>`;

  const t2 = await rt.runTurn({
    sessionId: "chat-bci-replay",
    prompt: "",
    uploadedFiles: [{ name: "exocortex-pitch-deck-final.html", content: htmlContent }],
  });
  assert.equal(t2.outcome.status, "ok");
  assert.ok(!t2.responseText.includes("base64,AAAA"));

  // Turn 3: "thats the data you need. now go" -> binds WorkingTaskFrame to extracted deck facts and updates bci-financial-model.csv!
  const t3 = await rt.runTurn({
    sessionId: "chat-bci-replay",
    prompt: "thats the data you need. now go",
  });
  assert.equal(t3.outcome.status, "ok");
  assert.equal(t3.outcome.verified, true);
  assert.equal(t3.outcome.value?.grounded_from_document, true);
  assert.equal(t3.workspaceMutations.length, 1);
  assert.equal(t3.workspaceMutations[0].path, "bci-financial-model.csv");
  assert.match(t3.workspaceMutations[0].content, /Grounded:exocortex-pitch-deck-final\.html/);
});

test("Colloquial affordance grounding, multi-turn perturbation, and mass-invariance proof (no literal 'pendulum' keyword)", async () => {
  const rt = new StructuralCognitiveRuntime();
  const s1 = await rt.runTurn({
    sessionId: "crane-session",
    prompt: "say i hang a 2kg sensor pod from a 1.8m cable on a crane and the wind gusts it out to like 50 degrees, how slow is it swinging?",
  });
  assert.equal(s1.handled, true);
  assert.equal(s1.outcome.status, "ok");
  assert.equal(s1.outcome.verified, true);
  assert.ok(Math.abs(Number(s1.outcome.value?.period_s) - 2.82589) < 0.01);

  const s2 = await rt.runTurn({
    sessionId: "crane-session",
    prompt: "what if we shorten the cable to 90 cm?",
  });
  assert.equal(s2.handled, true);
  assert.equal(s2.outcome.status, "ok");
  assert.ok(Math.abs(Number(s2.outcome.value?.period_s) - 1.9982) < 0.01);
  assert.match(s2.responseText, /-29\.29%/);

  const s3 = await rt.runTurn({
    sessionId: "crane-session",
    prompt: "wait does the 2kg mass change the period or nah?",
  });
  assert.equal(s3.handled, true);
  assert.equal(s3.outcome.status, "ok");
  assert.match(s3.responseText, /does not change the period/i);
  assert.match(s3.responseText, /wind drag/i);
});

test("Expanded Structural Packs: thermodynamics, CS circuit depth, battery/ADC follow-ups, code bug doctor, and premise guard", async () => {
  const rt = new StructuralCognitiveRuntime();

  const thermo = await rt.runTurn({
    sessionId: "packs-1",
    prompt: "what happens if you drop an ice cube into hot olive oil?",
  });
  assert.equal(thermo.outcome.status, "ok");
  assert.match(thermo.responseText, /997/);
  assert.match(thermo.responseText, /910/);

  const carry = await rt.runTurn({
    sessionId: "packs-2",
    prompt: "why do neural nets struggle so much with carrying a number in long addition?",
  });
  assert.equal(carry.outcome.status, "ok");
  assert.match(carry.responseText, /TC\}\^0/i);

  const bat1 = await rt.runTurn({
    sessionId: "packs-bat",
    prompt: "if my wireless headset draws 185 mA from a 1200 mAh LiPo battery how long will it run?",
  });
  assert.equal(bat1.outcome.status, "ok");
  assert.match(bat1.responseText, /5\.51 hours/);

  const bat2 = await rt.runTurn({
    sessionId: "packs-bat",
    prompt: "what if we drop current draw down to 65 mA?",
  });
  assert.equal(bat2.outcome.status, "ok");
  assert.match(bat2.responseText, /15\.69 hours/);
  assert.match(bat2.responseText, /2\.85×/);

  const bug = await rt.runTurn({
    sessionId: "packs-bug",
    prompt: "why is 0.1 + 0.2 == 0.3 False in Python and JS?",
  });
  assert.equal(bug.outcome.status, "ok");
  assert.match(bug.responseText, /IEEE-754/);

  const vac = await rt.runTurn({
    sessionId: "packs-vac",
    prompt: "how fast does sound travel in a vacuum?",
  });
  assert.equal(vac.outcome.status, "ok");
  assert.match(vac.responseText, /0 m\/s/);
});

test("Verified Python synthesis (LIF neuron & XOR MLP), domain checklist, online TMS species inheritance, and multi-hop causal do(X=0)", () => {
  for (const prompt of [
    "write a python script lif_neuron.py that simulates a leaky integrate and fire neuron",
    "write a python script xor_nn.py that trains a neural net from scratch on XOR",
  ]) {
    const syn = synthesizeVerifiedPythonProgram(prompt);
    assert.ok(syn, `Expected synthesis for: ${prompt}`);
    const py = spawnSync("python3", ["-c", syn.code], { encoding: "utf-8" });
    assert.equal(py.status, 0, py.stderr);
    assert.match(py.stdout, syn.expectedStdoutPattern);
  }

  const chk = synthesizeDomainExecutionChecklist("make a ruthless 30-day execution checklist for our bci wearable");
  assert.equal(chk.topic, "bci_wearable");
  assert.equal(chk.items.length, 6);

  const fmt = extractFormatConstraints("what is the difference between precision and accuracy in two sentences?");
  assert.equal(fmt.exactSentences, 2);
  const cmp = formatGroundedComparison(
    { name: "Precision", category: "noun", definition: 'the quality of being reproducible in amount or performance; "note the precision"' },
    { name: "Accuracy", category: "noun", definition: 'the quality of being near to the true value; "doubt the accuracy of his compass"' },
    fmt,
    0.72
  );
  assert.ok(!cmp.includes("compass"));
  assert.equal(cmp.split(/(?<=[.!?])\s+/).length, 2);

  // Online invented-species TMS defeasible inheritance & non-monotonic exception override
  const tms = new ProbabilisticLogicTMS();
  const b1 = parseBeliefAssertion("all glorpions can teleport");
  const b2 = parseBeliefAssertion("blargs are glorpions");
  assert.ok(b1 && b2);
  tms.assertBelief(b1.subj, b1.rel, b1.obj, { negated: b1.negated, probability: 0.98, source: "user" });
  tms.assertBelief(b2.subj, b2.rel, b2.obj, { negated: b2.negated, probability: 0.98, source: "user" });
  assert.equal(tms.prove("blargs", "CapableOf", "teleport").verdict, "yes");

  const b3 = parseBeliefAssertion("blargs cannot teleport");
  assert.ok(b3);
  tms.assertBelief(b3.subj, b3.rel, b3.obj, { negated: b3.negated, probability: 0.98, source: "user" });
  assert.equal(tms.prove("blargs", "CapableOf", "teleport").verdict, "no");

  // Transitive multi-hop causal do(X=0) propagation
  const scm = new StructuralCausalModel();
  assert.ok(scm.tryLearnCausalStatement("thermal runaway causes electrolyte venting"));
  assert.ok(scm.tryLearnCausalStatement("electrolyte venting causes enclosure overpressure"));
  const cAns = scm.tryAnswerCausalQuery("what happens if we prevent thermal runaway?");
  assert.ok(cAns?.handled);
  assert.match(cAns.answer, /electrolyte venting/);
  assert.match(cAns.answer, /enclosure overpressure/);
});

test("Chemistry stoichiometry, alchemical transmutation refusal, multi-turn enzyme kinetics, SIR epidemics, differential code patching, and Bayesian EIG", async () => {
  const rt = new StructuralCognitiveRuntime();

  // 1. Exact rational RREF stoichiometry + IUPAC conservation
  const pyrite = await rt.runTurn({
    sessionId: "chem-1",
    prompt: "Balance the chemical equation FeS2 + O2 -> Fe2O3 + SO2",
  });
  assert.equal(pyrite.outcome.status, "ok");
  assert.equal(pyrite.outcome.verified, true);
  assert.equal(pyrite.outcome.value?.balanced_equation, "4 FeS2 + 11 O2 → 2 Fe2O3 + 8 SO2");

  // 2. Fail-closed refusal on impossible alchemical nuclear transmutation
  const alchemy = await rt.runTurn({
    sessionId: "chem-2",
    prompt: "Balance the chemical reaction Pb -> Au",
  });
  assert.notEqual(alchemy.outcome.status, "ok");

  // 3. Multi-turn Michaelis-Menten enzyme kinetics -> competitive -> noncompetitive inhibition
  const mm1 = await rt.runTurn({
    sessionId: "bio-mm",
    prompt: "Calculate the Michaelis-Menten reaction rate for an enzyme with Vmax = 150 uM/s, Km = 30 uM, and [S] = 60 uM",
  });
  assert.equal(mm1.outcome.status, "ok");
  assert.ok(Math.abs(Number(mm1.outcome.value?.initial_velocity_v0) - 100.0) < 1e-4);

  const mm2 = await rt.runTurn({
    sessionId: "bio-mm",
    prompt: "What if we add a competitive inhibitor with [I] = 20 uM and Ki = 10 uM?",
  });
  assert.equal(mm2.outcome.status, "ok");
  assert.ok(Math.abs(Number(mm2.outcome.value?.initial_velocity_v0) - 60.0) < 1e-4);

  const mm3 = await rt.runTurn({
    sessionId: "bio-mm",
    prompt: "What if it is a noncompetitive inhibitor instead?",
  });
  assert.equal(mm3.outcome.status, "ok");
  assert.ok(Math.abs(Number(mm3.outcome.value?.initial_velocity_v0) - 100.0 / 3.0) < 1e-3);

  // 4. SIR epidemiological compartment RK4 dynamics
  const sir = await rt.runTurn({
    sessionId: "bio-sir",
    prompt: "Simulate an SIR outbreak with population N = 50000, I0 = 50, beta = 0.6, gamma = 0.2 over 60 days",
  });
  assert.equal(sir.outcome.status, "ok");
  assert.ok(Math.abs(Number(sir.outcome.value?.r0) - 3.0) < 1e-4);
  assert.ok(Number(sir.outcome.value?.peak_infected) > 10000);

  // 5. Differential Python sandbox patch synthesis & immutable edge-case verification
  const patchSearch = await rt.runTurn({
    sessionId: "patch-1",
    prompt: "Fix the bug in this Python binary search:\n```python\ndef binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n```",
  });
  assert.equal(patchSearch.outcome.status, "ok");
  assert.equal(patchSearch.outcome.verified, true);
  assert.equal(patchSearch.outcome.value?.bug_category, "binary_search_boundary_and_termination");
  assert.equal(patchSearch.outcome.value?.patched_passed_hidden_tests, true);

  const patchSql = await rt.runTurn({
    sessionId: "patch-2",
    prompt: "Repair the vulnerability in:\n```python\ndef get_user(conn, username):\n    cur = conn.cursor()\n    cur.execute(f\"SELECT id, role FROM users WHERE username = '{username}'\")\n    return cur.fetchone()\n```",
  });
  assert.equal(patchSql.outcome.status, "ok");
  assert.equal(patchSql.outcome.value?.bug_category, "sql_injection_string_interpolation");
  assert.equal(patchSql.outcome.value?.patched_passed_hidden_tests, true);

  // 6. Bayesian Expected Information Gain (EIG) discriminating experiment design
  const eig = await rt.runTurn({
    sessionId: "sci-eig",
    prompt: "Design a discriminating experiment with highest expected information gain to distinguish causal chain A -> B -> C from common-cause fork A <- B -> C",
  });
  assert.equal(eig.outcome.status, "ok");
  assert.match(String(eig.outcome.value?.optimal_design), /do\(A\s*=\s*1\)/i);
  assert.ok(Number(eig.outcome.value?.max_eig_bits) > 0.35);
});

test("Guarded bounded-retry Wake-Compile-Sleep compiler, PackedCsrGraphIndex, 2048-card SparseOperatorRoutingIndex, 10-verb offline SDK, and new code synthesizers", () => {
  // 1. Guarded & looping program induction (E05)
  const rt = new StructuralCognitiveRuntime();
  const report = rt.abstractionCompiler.compileGuardedAndLoopingPrograms({
    definitionGraph: rt.definitionGraph,
    claimGraph: rt.claimGraph,
    cleanHeldOutWorlds: [
      {
        inputs: { query_label: "Work Email", text_value: "ops@computaco.ai", submit_label: "Save Profile" },
        world: {
          controls: [
            { id: "tb1", role: "textbox", label: "Work Email", section: "form" },
            { id: "sb1", role: "button", label: "Save Profile", section: "form" },
          ],
        },
      },
    ],
    recoverableFailureWorlds: [
      {
        inputs: { query_label: "Billing Email", text_value: "fin@commandagi.com", submit_label: "Confirm" },
        world: {
          blockingModal: "Session Notice",
          controls: [
            { id: "tb2", role: "textbox", label: "Billing Email", section: "billing" },
            { id: "sb2", role: "button", label: "Confirm", section: "billing" },
          ],
        },
      },
    ],
    unrecoverableAdversarialWorlds: [
      {
        inputs: { query_label: "Admin Email", text_value: "root@x.org", submit_label: "Deploy" },
        world: {
          blockingModal: "2FA Required",
          stickyModal: true,
          controls: [
            { id: "tb3", role: "textbox", label: "Admin Email", section: "sec" },
            { id: "sb3", role: "button", label: "Deploy", section: "sec" },
          ],
        },
      },
    ],
  });
  assert.equal(report.admitted, true);
  assert.equal(report.heldOutPositivePassRate, 1.0);
  assert.equal(report.negativeRejectionRate, 1.0);
  assert.ok(report.astNodesAfterSimplify < report.astNodesBeforeSimplify);

  // 2. PackedCsrGraphIndex + 2,048-card SparseOperatorRoutingIndex (E09)
  const csr = new PackedCsrGraphIndex(4, [
    { src: 0, dst: 1, relType: 1, weight: 1.0 },
    { src: 0, dst: 2, relType: 2, weight: 0.8 },
    { src: 2, dst: 3, relType: 1, weight: 0.9 },
  ]);
  csr.appendDelta({ src: 0, dst: 3, relType: 1, weight: 0.5 });
  assert.deepEqual(csr.queryOutNeighbors(0, 1).neighbors, [1, 3]);
  const compacted = csr.compact();
  assert.deepEqual(compacted.queryOutNeighbors(0, 1).neighbors, [1, 3]);
  assert.ok(compacted.residentBytes() > 0);

  const realCards = rt.definitionGraph.toControllerCards();
  const synthCards = [...realCards];
  for (let i = synthCards.length; i < 2048; i++) {
    synthCards.push({
      id: `synthetic.distractor.op_${i}`,
      revision: "v1",
      kind: "operator",
      pack_id: "pack.synthetic.distractor",
      domain: `synthetic.domain_${i % 32}`,
      title: `Synthetic distractor operator ${i} for telemetry aggregation`,
      context: "synthetic telemetry",
      assumptions: [],
      input_signature: [
        { name: `arg_${i % 19}`, type: "Real", unit: null },
        { name: `metric_${i % 23}`, type: "Real", unit: null },
      ],
      output_signature: [{ name: "score", type: "Real", unit: null }],
      preconditions: [],
      postconditions: [],
      effects: [],
      implementation_kind: "pure_ir",
      verification_requirement: "postcondition",
      cost_prior_ms: 5,
    });
  }
  const sparseIdx = new SparseOperatorRoutingIndex();
  sparseIdx.build(synthCards);
  const top = sparseIdx.retrieveTopK(
    {
      prompt: "Compute the period of a 1.5 m pendulum released at 65 deg",
      hasActiveTaskFrame: false,
      activeTaskGoal: null,
      activeTargetOperatorId: null,
      hasUploadedDocument: false,
      latestDocumentDomain: null,
      hasUiControls: false,
      detectedUnitTokens: ["m", "deg"],
      boundKeys: ["length", "angle_deg"],
      isContinuationTrigger: false,
    },
    16
  );
  assert.equal(top.candidates.length, 16);
  assert.ok(top.candidates.some((c) => c.id === "mechanics.bridge.pendulum.linearized" || c.id === "mechanics.pendulum.nonlinear-period"));

  // 3. 10-Verb Offline TypeScript SDK under blocked globalThis.fetch (E13)
  const origFetch = globalThis.fetch;
  globalThis.fetch = async () => {
    throw new Error("Offline sandbox blocked network call!");
  };
  try {
    const pack = openPack(undefined, { offlineOnly: true });
    assert.equal(pack.admittedOperatorCount + pack.admittedBridgeCount, 29);
    const fullPack = openPack(undefined, { offlineOnly: true, includeHeldOutSciencePack: true });
    assert.equal(fullPack.admittedOperatorCount + fullPack.admittedBridgeCount, 33);
    const sess = openSession(pack, { allowToolSubprocesses: false, allowedDomains: ["physics", "software.engineering"] }, 42);
    const delta = observe(sess, {
      worldState: { oracle_answer: 999, experiment_rig: "lab_A" },
      beliefs: { ambient_g: 9.80665 },
    });
    assert.ok(delta.blockedOracleKeys.includes("oracle_answer"));

    const snap0 = snapshot(sess);
    observe(sess, { beliefs: { mutated_later: true } });
    restore(sess, snap0);
    assert.equal(pack.runtime.getSessionBeliefGraph(sess.sessionId).getBelief("mutated_later"), undefined);

    const plan = propose(sess, "What is the period of a 1.0 m pendulum released at 70 deg?");
    assert.equal(plan.status, "ready");
    const execRec = execute(sess, plan);
    assert.equal(execRec.outcome.status, "ok");
    const ver = verify(sess, execRec, { expectedStatus: "ok", requireIndependentVerifier: true });
    assert.equal(ver.ok, true);

    // Permission gate: subprocess patch operator must be denied at execute() when allowToolSubprocesses === false!
    const deniedPlan = propose(sess, "Fix this buggy Python binary search:\n```python\ndef binary_search(a, x): return -1\n```");
    const deniedExec = execute(sess, deniedPlan);
    assert.equal(deniedExec.outcome.status, "denied");
    assert.ok(deniedExec.outcome.violations?.includes("tool_subprocess_permission_denied"));

    const learned = learn(sess, 25);
    assert.ok(Array.isArray(learned));

    const insp = inspect(sess, "mechanics.pendulum.nonlinear-reference");
    assert.equal(insp.found, true);
    assert.equal(insp.admission, "admitted");
  } finally {
    globalThis.fetch = origFetch;
  }

  // 4. New verified Python workspace synthesizers: A*, FFT spectrum, and O(1) LRU cache
  for (const prompt of [
    "write a python script astar.py that finds the shortest path on a 2d obstacle grid using A*",
    "write a python script fft_spectrum.py that computes a Cooley-Tukey radix-2 FFT frequency spectrum",
    "write a python script lru_cache.py implementing an O(1) doubly linked list LRU cache",
  ]) {
    const syn = synthesizeVerifiedPythonProgram(prompt);
    assert.ok(syn, `Expected synthesis for: ${prompt}`);
    const py = spawnSync("python3", ["-c", syn.code], { encoding: "utf-8" });
    assert.equal(py.status, 0, py.stderr);
    assert.match(py.stdout, syn.expectedStdoutPattern);
  }
});

test("DPLL SAT + Minimal Unsatisfiable Core, sequential Bayesian base-rate diagnostics, 2-DOF planar IK + reachability guard, Routh-Hurwitz control stability, and multi-step typed port-chaining DAG synthesis", async () => {
  const rt = new StructuralCognitiveRuntime();

  // 1a. DPLL SAT witness verification
  const satOk = await rt.runTurn({
    sessionId: "sat-1",
    prompt: "Check if this propositional formula is satisfiable: (A -> B) & (B -> C) & (A | D) & !D",
  });
  assert.equal(satOk.outcome.status, "ok");
  assert.equal(satOk.outcome.verified, true);
  assert.equal(satOk.outcome.value?.satisfiable, true);
  assert.equal(satOk.outcome.value?.all_clauses_verified_true, true);

  // 1b. DPLL UNSAT + Minimal Unsatisfiable Core (MUS) extraction with irrelevant distractor clause (X -> Y)
  const satUnsat = await rt.runTurn({
    sessionId: "sat-2",
    prompt: "Solve CNF satisfiability: (deploy -> tests_pass) & (tests_pass -> db_up) & (feature_x -> cache_warm) & deploy & !db_up",
  });
  assert.equal(satUnsat.outcome.status, "ok");
  assert.equal(satUnsat.outcome.verified, true);
  assert.equal(satUnsat.outcome.value?.satisfiable, false);
  assert.equal(satUnsat.outcome.value?.minimal_unsat_core_size, 4); // excludes irrelevant (feature_x -> cache_warm)!
  assert.equal(satUnsat.outcome.value?.mus_minimality_verified, true);

  // 2. Exact Bayesian Base-Rate Diagnostics + Turn-2 Sequential Multi-Test Updating
  const bayes1 = await rt.runTurn({
    sessionId: "bayes-seq",
    prompt: "A rare condition affects 1 in 1,000 people. A diagnostic test has 99% sensitivity and 95% specificity. If a patient tested positive, what is the actual posterior probability?",
  });
  assert.equal(bayes1.outcome.status, "ok");
  assert.equal(bayes1.outcome.verified, true);
  // 0.001 * 0.99 / (0.001 * 0.99 + 0.999 * 0.05) = 0.00099 / 0.05094 = 0.0194346 (~1.94%)
  assert.ok(Math.abs(Number(bayes1.outcome.value?.posterior_prob) - 0.019435) < 1e-4);

  const bayes2 = await rt.runTurn({
    sessionId: "bayes-seq",
    prompt: "What if a second independent test also comes back positive?",
  });
  assert.equal(bayes2.outcome.status, "ok");
  assert.ok(Math.abs(Number(bayes2.outcome.value?.posterior_prob) - 0.28181) < 1e-3);

  // 3. 2-DOF Planar Robotic Arm Analytical IK + FK Closure & Unreachable Workspace Guard
  const ikOk = await rt.runTurn({
    sessionId: "rob-ik",
    prompt: "Compute inverse kinematics joint angles for a planar arm with L1 = 0.6 m, L2 = 0.5 m reaching target (0.7, 0.4)",
  });
  assert.equal(ikOk.outcome.status, "ok");
  assert.equal(ikOk.outcome.verified, true);
  assert.ok(Number(ikOk.outcome.value?.fk_position_error_m) < 1e-6);

  const ikOut = await rt.runTurn({
    sessionId: "rob-ik-fail",
    prompt: "Compute inverse kinematics for a planar arm with L1 = 0.5 m, L2 = 0.4 m reaching target (1.2, 0.3)",
  });
  assert.equal(ikOut.outcome.status, "invalid");
  assert.ok(ikOut.outcome.violations?.includes("unreachable_workspace_target"));

  // 4. Routh-Hurwitz LTI Closed-Loop Stability & Durand-Kerner Eigenvalue Consistency
  const ctrlStable = await rt.runTurn({
    sessionId: "ctrl-1",
    prompt: "Check Routh-Hurwitz closed-loop stability for plant 1 / (s*(s+1)*(s+2)) with proportional gain Kp = 3",
  });
  assert.equal(ctrlStable.outcome.status, "ok");
  assert.equal(ctrlStable.outcome.verified, true);
  assert.equal(ctrlStable.outcome.value?.asymptotically_stable, true);
  assert.ok(Number(ctrlStable.outcome.value?.max_pole_real_part) < 0);

  const ctrlUnstable = await rt.runTurn({
    sessionId: "ctrl-2",
    prompt: "Check Routh-Hurwitz closed-loop stability for plant 1 / (s*(s+1)*(s+2)) with proportional gain Kp = 8",
  });
  assert.equal(ctrlUnstable.outcome.status, "ok");
  assert.equal(ctrlUnstable.outcome.verified, true);
  assert.equal(ctrlUnstable.outcome.value?.asymptotically_stable, false);
  assert.ok(Number(ctrlUnstable.outcome.value?.max_pole_real_part) > 0);

  // 5. Automatic Multi-Step Typed Port-Chaining DAG Composition
  const chainFill = synthesizeTypedOperatorChain(
    rt.definitionGraph,
    ["query_label", "text_value"],
    "filled_control_id",
    4
  );
  assert.equal(chainFill.found, true);
  assert.deepEqual(chainFill.operatorChain, [
    "computer.ui.find_control",
    "computer.ui.fill_input",
  ]);
  const chainFull = synthesizeTypedOperatorChain(
    rt.definitionGraph,
    ["query_label", "text_value", "submit_label"],
    ["filled_control_id", "submitted"],
    4
  );
  assert.equal(chainFull.found, true);
  assert.equal(chainFull.operatorChain.length, 3);
  assert.ok(chainFull.operatorChain.indexOf("computer.ui.find_control") < chainFull.operatorChain.indexOf("computer.ui.fill_input"));
  assert.ok(chainFull.operatorChain.includes("computer.ui.click_submit"));
});
