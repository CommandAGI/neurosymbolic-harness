import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { DatabaseSync } from "node:sqlite";
import {
  BpeTokenizer,
  MetacognitiveTracker,
  ProbabilisticLogicTMS,
  SpreadingActivationMemory,
  StructuralCausalModel,
  damerauLevenshtein,
  fuzzyGroundCodingPrompt,
  parseBeliefAssertion,
  parsePolarOrRelationalQuery,
  synthesizeElectronDesktopApp,
} from "../dist/index.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(__dirname, "../..");
const kgV2Path = path.join(root, "demo/artifacts/dick_knowledge_v2.sqlite");

function openKgAdapter() {
  if (!fs.existsSync(kgV2Path)) return null;
  const db = new DatabaseSync(kgV2Path, { readOnly: true });
  return {
    db,
    adapter: {
      queryTriples(src, rel, dst, limit = 20) {
        const s = String(src || "").toLowerCase();
        const d = dst ? String(dst).toLowerCase() : null;
        if (rel && d) {
          return db
            .prepare("SELECT src, rel, dst, weight, source FROM triples WHERE src = ? AND rel = ? AND dst = ? ORDER BY weight DESC LIMIT ?")
            .all(s, rel, d, limit);
        }
        if (rel) {
          return db
            .prepare("SELECT src, rel, dst, weight, source FROM triples WHERE src = ? AND rel = ? ORDER BY weight DESC LIMIT ?")
            .all(s, rel, limit);
        }
        if (d) {
          return db
            .prepare("SELECT src, rel, dst, weight, source FROM triples WHERE src = ? AND dst = ? ORDER BY weight DESC LIMIT ?")
            .all(s, d, limit);
        }
        return db
          .prepare("SELECT src, rel, dst, weight, source FROM triples WHERE src = ? ORDER BY weight DESC LIMIT ?")
          .all(s, limit);
      },
      queryRules(headRel, limit = 5) {
        return db
          .prepare("SELECT head_rel, r1, r2, pca_conf, human_readable FROM rules WHERE head_rel = ? ORDER BY pca_conf DESC LIMIT ?")
          .all(headRel, limit);
      },
    },
    querySenses(lemma) {
      return db
        .prepare("SELECT synset_id AS synsetId, lemma, pos, gloss, hypernyms, holonyms, context_bag AS contextBag, sense_rank AS senseRank FROM senses WHERE lemma = ? ORDER BY sense_rank ASC")
        .all(String(lemma || "").toLowerCase());
    },
  };
}

test("ProbabilisticLogicTMS: defeasible non-monotonic override & dependency-directed belief revision", () => {
  const kgWrap = openKgAdapter();
  const tms = new ProbabilisticLogicTMS();

  // Seed core defaults if KG isn't present in CI
  if (!kgWrap) {
    tms.assertBelief("elephant", "HasA", "trunk", { negated: false, probability: 0.96, source: "kg" });
    tms.assertBelief("bird", "CapableOf", "fly", { negated: false, probability: 0.9, source: "kg" });
    tms.assertBelief("penguin", "IsA", "bird", { negated: false, probability: 0.99, source: "kg" });
    tms.assertBelief("penguin", "CapableOf", "fly", { negated: true, probability: 0.99, source: "kg" });
    tms.assertBelief("whale", "IsA", "mammal", { negated: false, probability: 0.99, source: "kg" });
    tms.assertBelief("whale", "IsA", "fish", { negated: true, probability: 0.99, source: "kg" });
  }
  const kg = kgWrap?.adapter ?? null;

  // 1. Direct KG relation query ("do elephants have trunks?")
  const q1 = parsePolarOrRelationalQuery("do elephants have trunks?");
  assert.ok(q1 && q1.kind === "polar");
  assert.equal(q1.subj, "elephant");
  assert.equal(q1.rel, "HasA");
  assert.equal(q1.obj, "trunk");
  const r1 = tms.prove(q1.subj, q1.rel, q1.obj, kg);
  assert.equal(r1.verdict, "yes");
  assert.ok(r1.probability > 0.7);

  // 2. Defeasible exception override ("can penguins fly?" -> NO, overriding bird -> fly!)
  const q2 = parsePolarOrRelationalQuery("can penguins fly?");
  assert.ok(q2 && q2.kind === "polar");
  const r2 = tms.prove(q2.subj, q2.rel, q2.obj, kg);
  assert.equal(r2.verdict, "no");
  assert.ok(r2.overriddenDefaults.length >= 1, "should show overridden bird->fly default");

  // 3. Doyle TMS live belief revision ("remember that Tweety is a bird" -> "can Tweety fly?" YES -> "actually Tweety is a penguin" -> retracts fly -> NO!)
  const b1 = parseBeliefAssertion("remember that Tweety is a bird");
  assert.ok(b1);
  tms.assertBelief(b1.subj, b1.rel, b1.obj, { negated: b1.negated, probability: 0.98, source: "user", kg });
  const canFlyBefore = tms.prove("tweety", "CapableOf", "fly", kg);
  assert.equal(canFlyBefore.verdict, "yes", "Tweety inherits CapableOf(bird, fly)");

  const b2 = parseBeliefAssertion("actually Tweety is a penguin");
  assert.ok(b2);
  const rev = tms.assertBelief(b2.subj, b2.rel, b2.obj, { negated: b2.negated, probability: 0.99, source: "user", kg });
  assert.ok(
    rev.retracted.some((b) => b.subj === "tweety" && b.rel === "CapableOf" && b.obj === "fly"),
    "TMS should automatically retract derived CapableOf(tweety, fly)",
  );
  const canFlyAfter = tms.prove("tweety", "CapableOf", "fly", kg);
  assert.equal(canFlyAfter.verdict, "no", "After learning Tweety is a penguin, Tweety cannot fly");

  // 4. Negative taxonomy ("are whales fish?" -> NO; "is a whale a mammal?" -> YES)
  const rWhaleFish = tms.prove("whale", "IsA", "fish", kg);
  assert.equal(rWhaleFish.verdict, "no");
  const rWhaleMammal = tms.prove("whale", "IsA", "mammal", kg);
  assert.equal(rWhaleMammal.verdict, "yes");

  if (kgWrap) kgWrap.db.close();
});

test("StructuralCausalModel: exact Pearl 3-rung Ladder of Causation (Observe / Intervene / Counterfactual)", () => {
  const scm = new StructuralCausalModel();
  // Wet grass is observed true -> rain was likely, OR sprinkler was on.
  // Counterfactual: if do(rain=0) given wet_grass=1, sprinkler was abducted to be more likely!
  const cf = scm.counterfactual("slippery ground", { "wet grass": 1 }, { rain: 0 });
  assert.ok(cf.probObserved > 0.85, `Expected high observed slippery prob, got ${cf.probObserved}`);
  assert.ok(cf.probIntervened < 0.5, `Expected lower interventional slippery prob without rain, got ${cf.probIntervened}`);
  assert.ok(cf.probCounterfactual > cf.probIntervened, "Abduction of wet grass=1 raises counterfactual probability vs pure intervention");

  // Live causal learning ("overheating causes throttling")
  const learned = scm.tryLearnCausalStatement("overheating causes throttling");
  assert.ok(learned && learned.cause === "overheating" && learned.effect === "throttling");
  const pWith = scm.queryProbability("throttling", {}, { overheating: 1 });
  const pWithout = scm.queryProbability("throttling", {}, { overheating: 0 });
  assert.ok(pWith > pWithout + 0.5, `Expected do(overheating=1) >> do(overheating=0): ${pWith} vs ${pWithout}`);

  // Natural counterfactual query parsing
  const parsed = scm.tryAnswerCausalQuery("what happens to slippery ground if rain did not happen given wet grass is true?");
  assert.ok(parsed && parsed.answer.includes("Rung 3"));
});

test("SpreadingActivationMemory: contextual Word-Sense Disambiguation of 'trunk' (elephant vs tree vs car)", () => {
  const kgWrap = openKgAdapter();
  const trunkSenses = kgWrap
    ? kgWrap.querySenses("trunk")
    : [
        { synsetId: "tree.n.01", lemma: "trunk", pos: "n", gloss: "the main stem of a tree; usually covered with bark", hypernyms: "stalk stem", holonyms: "tree", contextBag: "tree bark wood forest", senseRank: 1 },
        { synsetId: "elephant.n.01", lemma: "trunk", pos: "n", gloss: "a long flexible snout as of an elephant", hypernyms: "snout proboscis", holonyms: "elephant", contextBag: "elephant tusk ivory mammal", senseRank: 5 },
        { synsetId: "car.n.01", lemma: "trunk", pos: "n", gloss: "compartment in an automobile that carries luggage", hypernyms: "compartment", holonyms: "automobile car", contextBag: "car automobile luggage vehicle", senseRank: 4 },
      ];
  assert.ok(trunkSenses.length >= 3);

  // Context 1: Elephant -> must choose proboscis / snout!
  const memElephant = new SpreadingActivationMemory();
  memElephant.activate(["elephant"], kgWrap?.adapter ?? null);
  const resElephant = memElephant.disambiguate("trunk", trunkSenses);
  assert.ok(resElephant && /elephant|snout|proboscis/i.test(resElephant.chosen.gloss), `Expected elephant trunk, got: ${resElephant?.chosen.gloss}`);

  // Context 2: Tree -> must choose tree stem!
  const memTree = new SpreadingActivationMemory();
  memTree.activate(["tree"], kgWrap?.adapter ?? null);
  const resTree = memTree.disambiguate("trunk", trunkSenses);
  assert.ok(resTree && /tree|stem/i.test(resTree.chosen.gloss), `Expected tree trunk, got: ${resTree?.chosen.gloss}`);

  // Context 3: Car -> must choose automobile luggage compartment!
  const memCar = new SpreadingActivationMemory();
  memCar.activate(["car", "automobile"], kgWrap?.adapter ?? null);
  const resCar = memCar.disambiguate("trunk", trunkSenses);
  assert.ok(resCar && /automobile|luggage|compartment/i.test(resCar.chosen.gloss), `Expected car trunk, got: ${resCar?.chosen.gloss}`);

  if (kgWrap) kgWrap.db.close();
});

test("Fuzzy Symbol Grounding & Electron Desktop App IR Synthesizer + Unknown-Target Honesty", () => {
  assert.equal(damerauLevenshtein("electorn", "electron"), 1);

  const g1 = fuzzyGroundCodingPrompt("write a electorn app for notetaking");
  assert.equal(g1.detectedKnownTarget, "electron");
  assert.equal(g1.detectedUnknownTarget, null);
  assert.ok(g1.corrections.some((c) => c.from === "electorn" && c.to === "electron"));

  const app = synthesizeElectronDesktopApp(g1.correctedPrompt, g1.corrections);
  assert.equal(app.entity, "note");
  assert.ok(app.files["package.json"] && app.files["main.js"] && app.files["preload.js"] && app.files["renderer/index.html"]);
  assert.ok(app.files["main.js"].includes("BrowserWindow") && app.files["main.js"].includes("ipcMain"));
  assert.ok(app.files["preload.js"].includes("contextBridge"));
  assert.ok(!app.markdownAnswer.includes("NextResponse"), "Must NEVER emit Next.js for Electron!");

  // Out-of-scope framework must be flagged as unknown, NEVER silently forced to Next.js
  const g2 = fuzzyGroundCodingPrompt("write a malbolge app for notes");
  assert.equal(g2.detectedUnknownTarget, "malbolge");
  assert.equal(g2.detectedKnownTarget, null);

  // Metacognitive tracker calibration
  const meta = new MetacognitiveTracker();
  meta.record("logic_tms", true, 1.2);
  meta.record("logic_tms", true, 0.8);
  meta.record("nslm_decoder", false, 80);
  const summary = meta.snapshot();
  assert.equal(summary.logic_tms.successRate, 1);
  assert.equal(summary.nslm_decoder.successRate, 0);
});

test("BpeTokenizer: clean encode/decode roundtrip", () => {
  const tok = new BpeTokenizer({
    model: {
      vocab: {
        "<|pad|>": 0, "<|ctx|>": 1, "<|user|>": 2, "<|assistant|>": 3, "<|end|>": 4,
        "h": 5, "i": 6, "hi": 7, " ": 8, "Ġ": 8,
      },
      merges: ["h i"],
    },
    added_tokens: [
      { id: 0, content: "<|pad|>", special: true },
      { id: 1, content: "<|ctx|>", special: true },
      { id: 2, content: "<|user|>", special: true },
      { id: 3, content: "<|assistant|>", special: true },
      { id: 4, content: "<|end|>", special: true },
    ],
  });
  const ids = tok.encode("<|user|>hi<|assistant|>");
  assert.deepEqual(ids, [2, 7, 3]);
  assert.equal(tok.decode([7]), "hi");
});
