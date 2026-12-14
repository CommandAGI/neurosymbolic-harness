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

  assert.ok(ops.length >= 22);
  assert.ok(bridges.length >= 2);
  assert.ok(claims.length >= 6);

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
