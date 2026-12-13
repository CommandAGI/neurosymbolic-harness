import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";

import {
  SoftHardProofPlanner,
  StructuralCausalModel,
  resolveEpisodicMemory,
  tryGeneralCognition,
} from "../dist/index.js";
import {
  BackgroundSubagentOrchestrator,
  ChatWorkspaceManager,
  createBlankArtifact,
  extractTopicFromPrompt,
  runWorkspaceAgentTurn,
} from "../dist/node.js";

test("User Chat 1 & 4 regressions: affective burnout turns + figurative idioms + architectural tradeoffs", () => {
  const t1 = tryGeneralCognition("why am i so sad all the time?");
  assert.equal(t1?.handled, true);
  assert.match(t1.answer, /sad|depletion|stress|therapist/i);
  assert.doesNotMatch(t1.answer, /literary setting|plot/i);

  const t2 = tryGeneralCognition("i feel like nothing i work on matters anymore and im burning out");
  assert.equal(t2?.handled, true);
  assert.match(t2.answer, /burnout|reward-circuit|depletion/i);

  const t3 = tryGeneralCognition("how do i even start climbing out of a rut like that when i barely have energy?");
  assert.equal(t3?.handled, true);
  assert.match(t3.answer, /activation cost|10 min|15 min/i);
  assert.doesNotMatch(t3.answer, /bowl|whisk|skillet|oven/i);

  const idiom1 = tryGeneralCognition("do you see why startups fail when founders stop talking to users?");
  assert.equal(idiom1?.handled, true);
  assert.match(idiom1.answer, /feedback loop|Proxy drift/i);

  const idiom2 = tryGeneralCognition("can you shed some light on how to prioritize features when everything feels urgent?");
  assert.equal(idiom2?.handled, true);
  assert.match(idiom2.answer, /triage|WIP = 1/i);

  const arch = tryGeneralCognition("my team is arguing about microservices vs a monolith for a 4-person startup, what should we do?");
  assert.equal(arch?.handled, true);
  assert.match(arch.answer, /modular monolith/i);
  assert.match(arch.answer, /With a 4-person team/);
});

test("User Chat 3 regressions: blank deck.slides.json -> baseball pitch deck -> subagent baseball topic extraction", async () => {
  assert.equal(extractTopicFromPrompt("spin up subagents to research about baseball and then make it"), "Baseball");
  assert.doesNotMatch(extractTopicFromPrompt("spin up subagents to research about baseball and then make it"), /Subagents/i);

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "dick-baseball-ws-"));
  try {
    const ws = new ChatWorkspaceManager(tmpDir);
    const blank = createBlankArtifact(ws, "chat-bb", "slides");
    assert.equal(blank.path, "deck.slides.json");

    const turn = await runWorkspaceAgentTurn({
      workspaces: ws,
      chatId: "chat-bb",
      prompt: "make a pitch deck for a baseball team",
      activeFile: "deck.slides.json",
      researchFn: () => [
        { name: "Baseball", category: "sport", definition: "Baseball is a bat-and-ball sport played between two teams of nine players." },
      ],
    });
    assert.equal(turn.handled, true);
    assert.deepEqual(turn.touchedFiles, ["deck.slides.json"]);
    const deck = JSON.parse(ws.readFile("chat-bb", "deck.slides.json").content);
    assert.match(deck.title, /Baseball/i);
    assert.equal(deck.slides.length, 6);

    const sub = new BackgroundSubagentOrchestrator(ws, undefined, (topic) => [
      { name: topic, category: "sport", definition: "Nine-inning diamond sport with strong regional ticket & sponsorship economics." },
    ]);
    sub.spawnMissionTeam("chat-bb", "spin up subagents to research about baseball and then make it");
    await new Promise((r) => setTimeout(r, 2500));

    const updatedDeck = JSON.parse(ws.readFile("chat-bb", "deck.slides.json").content);
    assert.match(updatedDeck.title, /Baseball/i);
    assert.doesNotMatch(updatedDeck.title, /Subagents/i);
    assert.ok(ws.readFile("chat-bb", "prototype.3d.tsx"));
    assert.ok(ws.readFile("chat-bb", "financial-model.csv"));
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("Hobbs intra-sentential anaphora guard, comparative episodic memory, compound SCM counterfactuals & MRR runway", async () => {
  // 1. Episodic comparative deduction + first-turn recall + intra-sentential 'them' guard
  const hist = [
    { role: "user", text: "what do you know about cats and dogs?" },
    {
      role: "assistant",
      text: "• **Cat:** Small carnivorous mammals.\n• **Dog:** Bred by humans from their ancestral wolves. They were the first animals to live with humans.",
    },
  ];
  const comp = resolveEpisodicMemory("which of those animals was domesticated earlier?", hist);
  assert.ok(comp.directAnswer);
  assert.match(comp.directAnswer, /Dogs/i);

  const first = resolveEpisodicMemory("what was the first message i sent in this chat?", hist);
  assert.match(first.directAnswer || "", /what do you know about cats and dogs\?/);

  const intra = resolveEpisodicMemory(
    "write and run a python script in this workspace that computes the first 10 fibonacci numbers and saves them to fib.json",
    [{ role: "user", text: "build a 6-dof robotic arm cell on an optical table" }],
  );
  assert.equal(intra.wasResolved, false);
  assert.doesNotMatch(intra.resolvedPrompt, /robotic/i);

  // 2. Compound causal learning + negated counterfactual ("hadn't rained" -> do(rain=0))
  const scm = new StructuralCausalModel();
  const learned = scm.tryLearnCausalStatement("rain causes wet pavement, and sprinklers also cause wet pavement");
  assert.ok(learned);
  const cf = scm.tryAnswerCausalQuery(
    "if it rained and the sprinkler was off, and the pavement is wet, would the pavement still be wet if it hadn't rained?",
  );
  assert.equal(cf?.handled, true);
  assert.match(cf.answer, /\*\*No\*\*.*do\(rain=0\)/);

  // 3. Compounding MRR financial runway + Euclid prime numbers proof
  const fin = tryGeneralCognition("we have $1.8M in the bank, $210k monthly burn, and $65k MRR growing 8% MoM. what is our net burn and runway?");
  assert.equal(fin?.handled, true);
  assert.match(fin.answer, /\$145,000\/mo/);
  assert.match(fin.answer, /default-alive/i);

  const proof = new SoftHardProofPlanner().proveMathGoal("prove that there are infinitely many prime numbers");
  assert.equal(proof.verdict, "HARD_VERIFIED");
});
