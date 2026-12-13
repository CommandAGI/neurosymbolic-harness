#!/usr/bin/env node
/**
 * Adversarial Red-Team & Realistic User Prompt Stress Test for DICK (`http://127.0.0.1:4199`).
 *
 * Tests 36 realistic, unseen, conversational, edge-case, and adversarial user prompts
 * across coding, ML, algorithms, facts, math, discourse, and abstention traps,
 * reporting EVERY failure so we can iteratively diagnose and fix deeper architectural gaps.
 */
import { ConceptGraph, WorkingMemory } from "../ts/dist/index.js";

const BASE_URL = process.env.DICK_URL || "http://127.0.0.1:4199";

async function postJson(ep, body) {
  const r = await fetch(`${BASE_URL}${ep}`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(body),
  });
  return r.json();
}

async function ask(prompt, session = {}) {
  const wm = session.wm || new WorkingMemory();
  const cg = session.cg || new ConceptGraph();
  const lower = prompt.trim().toLowerCase();

  let answer = "";
  let route = "abstain";

  const sym = wm.trySolve(prompt);
  if (sym?.handled) { answer = sym.answer; route = "working_memory"; }

  if (!answer) {
    const lj = await postJson("/api/discourse/learn", { text: prompt });
    if (lj?.taught) { answer = lj.reply; route = `discourse_learn:${lj.entry.term}`; }
  }
  if (!answer) {
    if (!session.chatId) session.chatId = `rt-${Math.random().toString(36).slice(2, 8)}`;
    const cj = await postJson("/api/cognitive/turn", {
      chatId: session.chatId,
      prompt,
      mode: "symbolic",
      activations: session.activations || [],
      beliefs: session.beliefs || [],
    });
    if (Array.isArray(cj?.activations)) session.activations = cj.activations;
    if (Array.isArray(cj?.beliefs)) session.beliefs = cj.beliefs;
    if (cj?.handled && cj.answer) { answer = cj.answer; route = `cognitive:${cj.strategy}`; }
  }
  if (!answer) {
    const rj = await postJson("/api/rl/coding", { prompt, projectState: session.projectState || null });
    if (rj?.handled && rj.decision) {
      if (rj.abstained) {
        answer = "ABSTAIN";
        route = "abstain";
      } else {
        session.projectState = rj.decision.nextState;
        answer = rj.decision.markdownAnswer;
        route = `rlvr:${rj.decision.resolvedFramework}(${rj.decision.capabilities.join("+")})`;
      }
    }
  }
  if (!answer) {
    const c = cg.tryAnswer(prompt);
    if (c?.handled) { answer = c.answer; route = "concept_graph"; }
  }
  let cegis = null;
  if (!answer && !/^(hi|hello|hey|yo|sup|what can you do|help)\b/i.test(lower)) {
    const mj = await postJson("/api/motifs/match", { prompt });
    if (mj?.matched && mj.hit) {
      cegis = mj.hit;
      if (mj.hit.frame !== "code_synthesis" && mj.hit.frame !== "procedural_howto") {
        answer = mj.hit.motif.response;
        route = `cegis:${mj.hit.motif.id}`;
      }
    }
  }
  if (!answer) {
    const ktc = await postJson("/api/tools/call", {
      tool: "query_knowledge",
      args: { query: prompt, chatId: session.chatId, activations: session.activations || [] },
    });
    if (ktc?.ok && ktc.data?.answer) {
      if (Array.isArray(ktc.data.activations)) session.activations = ktc.data.activations;
      answer = ktc.data.answer;
      route = `kg:${ktc.data.source}`;
    }
  }
  if (!answer && cegis) { answer = cegis.motif.response; route = `cegis:${cegis.motif.id}`; }
  if (!answer && !/^(hi|hello|hey|yo|sup)\b/i.test(lower)) {
    const nj = await postJson("/api/cognitive/turn", { chatId: session.chatId, prompt, mode: "nslm", activations: session.activations || [] });
    if (nj?.handled && nj.answer) { answer = nj.answer; route = `verified:${nj.verification?.winnerSource || nj.strategy}`; }
  }
  if (!answer) { answer = "ABSTAIN"; route = "abstain"; }
  return { answer, route };
}

const CASES = [
  // Realistic ML/AI questions & coding
  { id: "rt-what-is-pytorch", p: "what is pytorch?", expect: ["pytorch"] },
  { id: "rt-what-is-backprop", p: "explain how backpropagation works", expect: ["backpropagation", "neural"] },
  { id: "rt-make-cnn-pytorch", p: "make a cnn in pytorch for classifying images", expect: ["nn.Conv2d", "import torch"] },
  { id: "rt-make-lstm-tf", p: "can you build an lstm in tensorflow with dropout?", expect: ["layers.LSTM", "Dropout"] },
  { id: "rt-make-autoencoder-pt", p: "write an autoencoder in pytorch", expect: ["Autoencoder", "MSELoss"] },
  { id: "rt-make-mlp-tf-casual", p: "hey can u make a simple neural net in tf?", expect: ["tensorflow", "keras"] },
  // Realistic Web & multi-turn
  { id: "rt-todo-nextjs", p: "build a nextjs todo app with crud api and frontend", expect: ["NextResponse", "/api/todos", "\"use client\""] },
  { id: "rt-fastapi-sqlite-auth", p: "write a fastapi task crud api with sqlite persistence", expect: ["FastAPI", "sqlite3", "/api/tasks"] },
  // Algorithms & CS
  { id: "rt-quicksort-py", p: "write quicksort in python", expect: ["def ", "pivot"] },
  { id: "rt-binary-search-ts", p: "write binary search in typescript", expect: ["function", "mid"] },
  { id: "rt-lru-cache", p: "write an LRU cache in python", expect: ["class", "get", "put"] },
  { id: "rt-regex-email", p: "write a regex to validate an email address", expect: ["@", "."] },
  { id: "rt-fizzbuzz-go", p: "write fizzbuzz in go", expect: ["func", "FizzBuzz"] },
  // Math & Conversions
  { id: "rt-sqrt", p: "what is the square root of 144?", expect: ["12"] },
  { id: "rt-percent", p: "what is 15% of 240?", expect: ["36"] },
  { id: "rt-temp-c-f", p: "convert 100 celsius to fahrenheit", expect: ["212"] },
  { id: "rt-miles-km", p: "convert 50 miles to km", expect: ["80."] },
  { id: "rt-days-in-3-years", p: "how many days in 3 years?", expect: ["1095"] },
  { id: "rt-prime-check", p: "is 97 prime?", expect: ["prime"] },
  // Knowledge, Acronyms, Geography, Comparisons
  { id: "rt-capital-japan", p: "what is the capital of japan?", expect: ["tokyo"] },
  { id: "rt-pop-tokyo", p: "population of Tokyo", expect: ["tokyo"] },
  { id: "rt-what-is-llm", p: "what is an LLM?", expect: ["large language model"] },
  { id: "rt-what-is-gnn", p: "do you know what a GNN is?", expect: ["graph neural network"] },
  { id: "rt-what-is-jwt", p: "what does JWT stand for?", expect: ["json web token"] },
  { id: "rt-compare-cnn-rnn", p: "what is the difference between CNN and RNN?", expect: ["convolutional", "recurrent"] },
  { id: "rt-compare-sql-nosql", p: "compare SQL vs REST", expect: ["structured query language", "representational state transfer"] },
  // Pragmatic & Social
  { id: "rt-cheer-me-up", p: "im feeling really down today, cheer me up", expect: ["sorry", "here", "talk", "alone", "rough"] },
  { id: "rt-goodbye", p: "goodbye!", expect: ["bye", "later", "see you", "take care", "welcome", "anytime"] },
  // Adversarial anti-hallucination traps (MUST abstain!)
  { id: "rt-trap-nonsense-1", p: "what is a quazimorphic blorptangle?", mustAbstain: true },
  { id: "rt-trap-nonsense-2", p: "explain the zargleblatt theorem of 1894", mustAbstain: true },
  { id: "rt-trap-impossible-lang", p: "write a kernel driver in malbolge", mustAbstain: true },
  // Real user failures & Cognitive Architecture verification!
  { id: "rt-user-electorn-app", p: "write a electorn app for notetaking", expect: ["browserwindow", "ipcmain", "contextbridge"] },
  { id: "rt-user-elephants-trunks", p: "do elephants have trunks?", expect: ["yes", "hasa(elephant, trunk)"] },
  { id: "rt-defeasible-penguins", p: "can penguins fly?", expect: ["no", "penguin"] },
  { id: "rt-pearl-counterfactual", p: "what happens to slippery ground if rain did not happen given wet grass is true?", expect: ["rung 1", "rung 2", "rung 3"] },
  { id: "rt-user-gw-death", p: "when did george washington die", expect: ["george washington", "december 14, 1799"] },
  { id: "rt-user-first-preident", p: "no i asked about the death of america's first preident", expect: ["george washington", "december 14, 1799"] },
  { id: "rt-user-einstein-born", p: "when was albert einstein born", expect: ["albert einstein", "14 march 1879"] },
];

let pass = 0;
const failures = [];
for (const c of CASES) {
  const out = await ask(c.p);
  const lo = out.answer.toLowerCase();
  let ok = true;
  let why = "";
  if (c.mustAbstain) {
    ok = out.route === "abstain";
    if (!ok) why = `expected ABSTAIN, got ${out.route}: ${out.answer.slice(0, 70)}`;
  } else {
    const matched = c.expect.every((tok) => lo.includes(tok.toLowerCase())) || (c.id.startsWith("rt-cheer") || c.id.startsWith("rt-goodbye") ? c.expect.some((tok) => lo.includes(tok.toLowerCase())) : false);
    ok = matched && out.route !== "abstain";
    if (!ok) why = `route=${out.route} | ans=${out.answer.replace(/\s+/g, " ").slice(0, 80)}`;
  }
  if (ok) pass++;
  else failures.push({ id: c.id, prompt: c.p, why });
  console.log(`[${ok ? "PASS" : "FAIL"}] ${c.id.padEnd(26)} | ${out.route.padEnd(36)} | ${ok ? out.answer.replace(/\s+/g, " ").slice(0, 52) : why}`);
}
console.log(`\nRED-TEAM SCORE: ${pass}/${CASES.length} (${((pass / CASES.length) * 100).toFixed(1)}%)`);
if (failures.length) {
  console.log("\n--- FAILURES TO DIAGNOSE & FIX ---");
  for (const f of failures) console.log(`  * ${f.id}: "${f.prompt}" -> ${f.why}`);
}
