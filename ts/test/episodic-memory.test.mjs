import assert from "node:assert/strict";
import test from "node:test";
import { resolveEpisodicMemory, runParallelVerifierEnsemble } from "../dist/index.js";

test("EpisodicMemory resolves exact multi-turn transcript (cats & dogs -> those animals -> recall -> repeat)", () => {
  const history = [
    { role: "user", text: "hi" },
    { role: "assistant", text: "Ready." },
    { role: "user", text: "what do you know about cats and dogs" },
    { role: "assistant", text: "Cats and dogs are domesticated mammals." },
  ];

  // Turn 2: anaphora resolution ("those animals" -> "cats and dogs")
  const r1 = resolveEpisodicMemory("just what do YOU know about those animals?", history);
  assert.equal(r1.wasResolved, true);
  assert.deepEqual(r1.resolvedEntities, ["cats", "dogs"]);
  assert.ok(r1.resolvedPrompt.toLowerCase().includes("cats and dogs"));

  // Turn 3: meta-memory recall ("can you even recall what i just asked you?")
  history.push({ role: "user", text: "just what do YOU know about those animals?" });
  history.push({ role: "assistant", text: "Resolved to cats and dogs." });
  const r2 = resolveEpisodicMemory("can you even recall what i just asked you?", history);
  assert.ok(r2.directAnswer);
  assert.ok(r2.directAnswer.includes("just what do YOU know about those animals?"));

  // Turn 4: repeat prior question ("then repeat it:")
  history.push({ role: "user", text: "can you even recall what i just asked you?" });
  history.push({ role: "assistant", text: r2.directAnswer });
  const r3 = resolveEpisodicMemory("then repeat it:", history);
  assert.ok(r3.directAnswer);
  assert.ok(r3.directAnswer.includes("just what do YOU know about those animals?"));
});

test("V2 verifier blocks poisoned WordNet dictionary glosses on non-definitional prompts", async () => {
  const rep = await runParallelVerifierEnsemble({
    prompt: "then repeat it:",
    docs: [],
    candidates: [
      { source: "poisoned", text: 'an event that repeats; "the events today were a repeat of yesterday\'s"' },
    ],
  });
  assert.equal(rep.accepted, false);
  assert.ok(rep.summaryLine.includes("wordnet_gloss_parrot"));
});
