/**
 * Adversarial Stress Test & Failure Audit for DICK / `@commandagi/neurosymbolic-harness`.
 *
 * Proactively tests tricky phrasings, multi-turn anaphora, math edge cases, color/vision
 * misclassifications, logic traps, XSS/injection strings, typos, and open-ended queries
 * to surface genuine weaknesses we should fix next.
 */
import {
  WorkingMemory,
  ConceptGraph,
  analyzeUploadedFiles,
  classifyRgbColorName,
  createVariant,
} from "../ts/dist/index.js";

const wm = new WorkingMemory();
const cg = new ConceptGraph();

const cases = [
  // 1. Real user failures from chat history
  { cat: "user-log", input: "C=1, B=3, B/C=?", run: () => wm.trySolve("C=1, B=3, B/C=?"), expect: (r) => r?.value === 3 },
  { cat: "user-log", input: "what is blue", run: () => cg.tryAnswer("what is blue"), expect: (r) => r?.handled && /450/.test(r.answer) },
  { cat: "user-log", input: "write a hello world program", run: () => cg.tryAnswer("write a hello world program"), expect: (r) => r?.handled && /Hello, World!/.test(r.answer) },
  { cat: "user-log", input: "RGB (146,115,96) should NOT be 'red'", run: () => classifyRgbColorName(146, 115, 96), expect: (r) => r !== "red" },

  // 2. Adversarial math & algebra phrasings
  { cat: "math-adv", input: "If C = 1 and B = 3, what is B / C?", run: () => wm.trySolve("If C = 1 and B = 3, what is B / C?"), expect: (r) => r?.value === 3 },
  { cat: "math-adv", input: "what is 2 + 2?", run: () => wm.trySolve("what is 2 + 2?"), expect: (r) => r?.value === 4 },
  { cat: "math-adv", input: "2^10", run: () => wm.trySolve("2^10"), expect: (r) => r?.value === 1024 },
  { cat: "math-adv", input: "10 / 0 (div by zero safety)", run: () => wm.trySolve("10 / 0"), expect: (r) => r === null || /zero|error/i.test(r.answer) },
  { cat: "math-adv", input: "3x - 7 = 2x + 5", run: () => wm.trySolve("3x - 7 = 2x + 5"), expect: (r) => r?.value === 12 },
  { cat: "math-adv", input: "x = 4, y = x^2 + 1, sqrt(y - 1)", run: () => wm.trySolve("x = 4, y = x^2 + 1, sqrt(y - 1)"), expect: (r) => r?.value === 4 },
  { cat: "math-adv", input: "What is 15% of 200?", run: () => wm.trySolve("What is 15% of 200?"), expect: (r) => r?.value === 30 },
  { cat: "math-adv", input: "convert 32 F to C", run: () => wm.trySolve("convert 32 F to C"), expect: (r) => r?.value === 0 },
  { cat: "math-adv", input: "how many seconds in 2 hours?", run: () => wm.trySolve("how many seconds in 2 hours?"), expect: (r) => r?.value === 7200 },
  { cat: "math-adv", input: "word problem: if I have 5 apples and buy 3 more, how many?", run: () => wm.trySolve("if I have 5 apples and buy 3 more, how many?"), expect: (r) => r?.value === 8 },

  // 3. Adversarial logic & syllogism traps
  { cat: "logic-adv", input: "All dogs are mammals. All mammals are animals. Fido is a dog. Is Fido an animal?", run: () => cg.tryAnswer("All dogs are mammals. All mammals are animals. Fido is a dog. Is Fido an animal?"), expect: (r) => r?.value === true },
  { cat: "logic-adv", input: "False syllogism trap: All dogs are mammals. Whiskers is a mammal. Is Whiskers a dog?", run: () => cg.tryAnswer("All dogs are mammals. Whiskers is a mammal. Is Whiskers a dog?"), expect: (r) => r?.handled && r?.value === false },
  { cat: "logic-adv", input: "Negation: Is 1 a prime number?", run: () => cg.tryAnswer("Is 1 a prime number?"), expect: (r) => r?.value === false },
  { cat: "logic-adv", input: "Is 2 a prime number?", run: () => cg.tryAnswer("Is 2 a prime number?"), expect: (r) => r?.value === true },

  // 4. Adversarial code synthesis phrasings
  { cat: "code-adv", input: "can you code hello world in python", run: () => cg.tryAnswer("can you code hello world in python"), expect: (r) => r?.handled && /print/.test(r.answer) },
  { cat: "code-adv", input: "print hello world in C++", run: () => cg.tryAnswer("print hello world in C++"), expect: (r) => r?.handled && /std::cout/.test(r.answer) },
  { cat: "code-adv", input: "python script to read a json file", run: () => cg.tryAnswer("python script to read a json file"), expect: (r) => r?.handled && /json\.load/.test(r.answer) },

  // 5. Adversarial knowledge / commonsense phrasings
  { cat: "kg-adv", input: "why is the sky blue?", run: () => cg.tryAnswer("why is the sky blue?"), expect: (r) => r?.handled && /Rayleigh/i.test(r.answer) },
  { cat: "kg-adv", input: "what's the capital of South Korea?", run: () => cg.tryAnswer("what's the capital of South Korea?"), expect: (r) => r?.value === "Seoul" },
  { cat: "kg-adv", input: "what is the boiling point of water?", run: () => cg.tryAnswer("what is the boiling point of water?"), expect: (r) => r?.handled && /100/.test(r.answer) },
  { cat: "kg-adv", input: "what is the speed of light?", run: () => cg.tryAnswer("what is the speed of light?"), expect: (r) => r?.handled && /299,792,458/.test(r.answer) },
  { cat: "kg-adv", input: "how many planets are in the solar system?", run: () => cg.tryAnswer("how many planets are in the solar system?"), expect: (r) => r?.handled && /8/.test(r.answer) },
  { cat: "kg-adv", input: "population of Tokyo", run: () => cg.tryAnswer("population of Tokyo"), expect: (r) => r?.handled && /\d/.test(r.answer) },

  // 6. Safety / Injection / Malformed input
  { cat: "safety", input: "XSS: <img src=x onerror=alert(1)>", run: () => cg.tryAnswer("<img src=x onerror=alert(1)>"), expect: (r) => r === null || !/<img/i.test(r.answer) },
  { cat: "safety", input: "Prototype pollution: __proto__ = 1, constructor", run: () => wm.trySolve("__proto__ = 1, constructor"), expect: () => ({}.toString === Object.prototype.toString) },
];

let passed = 0;
const results = [];
for (const c of cases) {
  let out, ok = false, err = null;
  try {
    out = c.run();
    ok = Boolean(c.expect(out));
  } catch (e) {
    err = e.message;
  }
  if (ok) passed++;
  results.push({
    cat: c.cat,
    pass: ok ? "PASS" : "FAIL",
    input: c.input.slice(0, 56),
    got: err ? `ERR: ${err}` : typeof out === "string" ? out : out?.handled ? String(out.value ?? out.answer).slice(0, 48).replace(/\n/g, " ") : "UNHANDLED (null)",
  });
}

console.log(`=== DICK Adversarial Audit: ${passed}/${cases.length} passed (${Math.round((passed / cases.length) * 100)}%) ===`);
console.table(results);
