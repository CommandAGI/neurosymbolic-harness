import assert from "node:assert/strict";
import test from "node:test";
import { execFileSync } from "node:child_process";

import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { decomposeGuiInstruction } from "../dist/computaco.js";

const KNOWN = new Set([
  "mammal", "whale", "cold-blooded", "fluid", "density", "tank", "volume", "mass",
]);
const isKnown = (w) => KNOWN.has(String(w || "").toLowerCase());

test("Wave 28: Aristotle Celarent universal exclusion ('No M is P') contradiction & QA + m=rho*V density conservation repair", async () => {
  // 1. Celarent contradiction: No mammal is cold-blooded + Every whale is a mammal + Whales are cold-blooded -> logical_contradiction!
  const engBad = new EpistemicComprehensionEngine();
  const repBad = await engBad.ingest(
    "No mammal is cold-blooded. Every whale is a mammal. Whales are cold-blooded.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(repBad.verdict, "UNDERSTOOD");
  assert.ok(repBad.gaps.some((g) => g.kind === "logical_contradiction"));

  // 2. Valid Celarent universal exclusion + closed-book follow-up QA
  const engOk = new EpistemicComprehensionEngine();
  const repOk = await engOk.ingest(
    "No mammal is cold-blooded. Every whale is a mammal.",
    { isKnownSymbol: isKnown },
  );
  assert.equal(repOk.verdict, "UNDERSTOOD");
  assert.ok(repOk.probes.some((p) => p.kind === "celarent_universal_exclusion" && p.passed === true));

  const qaWhale = engOk.tryAnswerFollowUp("Based on that passage, is a whale cold-blooded?");
  assert.equal(qaWhale?.handled, true);
  assert.match(qaWhale?.answer || "", /^\*\*No\*\*/);

  // 3. Density-mass-volume conservation m = rho * V (1.2 kg/L * 50 L = 60 kg != 85 kg) -> Socratic repair -> UNDERSTOOD!
  const engRho = new EpistemicComprehensionEngine();
  const repRhoBad = await engRho.ingest(
    "Fluid density is 1.2 kg/L. Tank volume is 50 L. Fluid mass is 85 kg.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(repRhoBad.verdict, "UNDERSTOOD");
  assert.ok(repRhoBad.probes.some((p) => p.kind === "physical_law_conservation" && p.passed === false));

  const rhoFixed = await engRho.tryResolveClarificationAsync("Fluid mass is 60 kg");
  assert.equal(rhoFixed?.handled, true);
  assert.equal(rhoFixed?.report?.verdict, "UNDERSTOOD");
  assert.ok(rhoFixed?.report?.probes.some((p) => p.kind === "physical_law_conservation" && p.passed === true));
});

test("Wave 28: Z/mZ Diophantine modular obstruction & witness falsifier, Graph Handshaking parity, Trie autocomplete, WAL, Priority Inversion & Na+/K+-ATPase", () => {
  const planner = new SoftHardProofPlanner();

  // 1. Modular Diophantine non-existence: x^2 + y^2 = 4*z + 3 mod 4 -> LHS in {0,1,2}, RHS in {3} -> HARD_VERIFIED!
  const diophNo = planner.proveMathGoal(
    "prove that the Diophantine equation x^2 + y^2 = 4*z + 3 has no integer solutions",
  );
  assert.equal(diophNo.verdict, "HARD_VERIFIED");
  assert.match(diophNo.markdownSummary, /modular_obstruction_certificate\(ℤ\/4ℤ\)/);

  // 2. False Diophantine non-existence claim: x^2 + y^2 = 13 -> FALSIFIED by explicit integer witness!
  const diophFalse = planner.proveMathGoal(
    "prove or disprove: the Diophantine equation x^2 + y^2 = 13 has no integer solutions",
  );
  assert.equal(diophFalse.verdict, "FALSIFIED");
  assert.match(diophFalse.markdownSummary, /= 13/);

  // 3. Graph Handshaking Lemma & odd-degree vertex parity -> HARD_VERIFIED
  const hs = planner.proveMathGoal(
    "prove that in any finite undirected graph, the number of vertices of odd degree is even",
  );
  assert.equal(hs.verdict, "HARD_VERIFIED");
  assert.match(hs.markdownSummary, /handshaking_double_counting/);

  // 4. Multi-turn Trie -> autocomplete(prefix, limit=5) executed in isolated python3 -I
  const trieAuto = tryMultiTurnDiscourse({
    prompt: "now add an `autocomplete(prefix, limit=5)` method returning up to `limit` matching words in lexicographical order",
    history: [
      { role: "user", text: "write a Trie class in python" },
      {
        role: "assistant",
        text: "```python\nclass Trie:\n    def __init__(self):\n        self.children = {}\n        self.is_end = False\n```",
      },
    ],
  });
  assert.equal(trieAuto?.route, "discourse:code_trie_autocomplete");
  execFileSync("python3", ["-I", "-c", trieAuto.pythonCodeToVerify], { timeout: 1500 });

  // 5. WAL/ARIES, RTOS Priority Inversion, and Na+/K+-ATPase resting membrane potential
  const wal = tryMultiTurnDiscourse({
    prompt: "how does a database Write-Ahead Log (WAL) guarantee crash durability while allowing fast sequential writes instead of random B-tree fsyncs?",
    history: [],
  });
  assert.equal(wal?.route, "discourse:db_wal_crash_recovery_aries");

  const prio = tryMultiTurnDiscourse({
    prompt: "what is priority inversion in a real-time OS (like Mars Pathfinder), and how does priority inheritance fix it?",
    history: [],
  });
  assert.equal(prio?.route, "discourse:rtos_priority_inversion_inheritance");

  const nak = tryMultiTurnDiscourse({
    prompt: "how does the sodium-potassium pump (Na+/K+-ATPase) maintain a neuron's -70 mV resting membrane potential alongside potassium leak channels?",
    history: [],
  });
  assert.equal(nak?.route, "discourse:bio_sodium_potassium_pump_resting_potential");

  // 6. Comma & Oxford-comma compound OS instruction decomposition
  const steps = decomposeGuiInstruction(
    'Create folder /root/wave28_macos, write "DARWIN_VERIFIED_28" to /root/wave28_macos/audit.txt, and read /root/wave28_macos/audit.txt.',
  );
  const shellSteps = steps.filter((s) => s.kind === "shell_command");
  assert.equal(shellSteps.length, 3);
  assert.equal(shellSteps[0].expectedDirectory, "/root/wave28_macos");
  assert.equal(shellSteps[1].expectedFile?.path, "/root/wave28_macos/audit.txt");
  assert.equal(shellSteps[2].expectedReadFile, "/root/wave28_macos/audit.txt");
});
