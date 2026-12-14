import assert from "node:assert/strict";
import test from "node:test";
import { hasHighPriorityMultiTurnContext, tryMultiTurnDiscourse } from "../dist/index.js";

test("Wave 13: Linux epoll/mmap, fp16/bf16/LayerNorm ML debugging, CORS wildcard+credentials, and mutable-default Python rewrite", () => {
  const e1 = tryMultiTurnDiscourse({ prompt: "why is epoll so much faster than select or poll when handling 50,000 concurrent sockets on Linux?" });
  assert.equal(e1?.route, "discourse:linux_epoll_vs_select_poll");
  assert.match(e1.answer, /red-black tree/i);

  const e2 = tryMultiTurnDiscourse({ prompt: "what is the difference between level-triggered and edge-triggered epoll?" });
  assert.equal(e2?.route, "discourse:linux_epoll_lt_vs_et");
  assert.match(e2.answer, /EAGAIN/);

  const mm = tryMultiTurnDiscourse({ prompt: "when is mmap faster than standard read() syscalls in Linux, and when does mmap actually backfire?" });
  assert.equal(mm?.route, "discourse:linux_mmap_vs_read");
  assert.match(mm.answer, /TLB shootdown|SIGBUS/i);

  const ml1 = tryMultiTurnDiscourse({ prompt: "my transformer training loss suddenly spiked to NaN at step 4,000 in fp16. what are the most likely causes and fixes?" });
  assert.equal(ml1?.route, "discourse:ml_fp16_nan_spike_triage");
  assert.match(ml1.answer, /65\{,\}504|bf16/);

  const ml2 = tryMultiTurnDiscourse({ prompt: "why does bf16 avoid most of the overflow issues that fp16 hits without needing GradScaler?" });
  assert.equal(ml2?.route, "discourse:ml_bf16_vs_fp16_range");
  assert.match(ml2.answer, /8-bit exponent/);

  const ln = tryMultiTurnDiscourse({ prompt: "why do transformers use LayerNorm (or RMSNorm) instead of BatchNorm?" });
  assert.equal(ln?.route, "discourse:ml_layernorm_vs_batchnorm");

  const corsP = 'my frontend at http://localhost:5173 gets a CORS error calling http://localhost:8000 with credentials: "include", even though the server sets Access-Control-Allow-Origin: *. why?';
  assert.equal(hasHighPriorityMultiTurnContext(corsP, []), true);
  const cors = tryMultiTurnDiscourse({ prompt: corsP });
  assert.equal(cors?.route, "discourse:web_cors_credentials_wildcard");
  assert.match(cors.answer, /http:\/\/localhost:5173/);

  const mutHist = [
    { role: "user", text: "why does this keep growing?\n```python\ndef add_tag(tag, tags=[]):\n    tags.append(tag)\n    return tags\n```" },
    { role: "assistant", text: "Python evaluates default parameter expressions once at def time." },
  ];
  assert.equal(hasHighPriorityMultiTurnContext("rewrite add_tag properly with type hints", mutHist), true);
  const mutFix = tryMultiTurnDiscourse({ prompt: "rewrite add_tag properly with type hints", history: mutHist });
  assert.equal(mutFix?.route, "discourse:code_fix_mutable_default");
  assert.match(mutFix.answer, /def add_tag\(tag: str, tags: Optional\[list\[str\]\] = None\)/);
});

test("Wave 13: Macroeconomics DCF duration, antibiotic biology/evolution, and knee-friendly fitness substitution", () => {
  const ec = tryMultiTurnDiscourse({
    prompt: "why does raising central bank interest rates slow down inflation, and why does it hurt unprofitable growth startups more than profitable value companies?",
  });
  assert.equal(ec?.route, "discourse:econ_rates_inflation_and_duration");
  assert.match(ec.answer, /Discounted Cash Flow|1 \+ r/i);

  const b1 = tryMultiTurnDiscourse({ prompt: "why dont antibiotics work against viral infections like influenza or the common cold?" });
  assert.equal(b1?.route, "discourse:bio_antibiotics_vs_viruses");
  assert.match(b1.answer, /70S ribosomes|peptidoglycan/i);

  const b2 = tryMultiTurnDiscourse({ prompt: "how does bacterial antibiotic resistance actually evolve when people overuse antibiotics?" });
  assert.equal(b2?.route, "discourse:bio_antibiotic_resistance_evolution");
  assert.match(b2.answer, /plasmids|Darwinian/i);

  const fh = [];
  const f1 = tryMultiTurnDiscourse({ prompt: "i have 35 minutes 3 days a week at home with just adjustable dumbbells. build me a simple full-body routine", history: fh });
  assert.equal(f1?.route, "discourse:fitness_dumbbell_35min_fullbody");
  fh.push({ role: "user", text: "adjustable dumbbells workout" }, { role: "assistant", text: f1.answer });
  const f2 = tryMultiTurnDiscourse({ prompt: "my left knee hurts on deep lunges — what can i swap in for legs that puts less shear stress on the knee?", history: fh });
  assert.equal(f2?.route, "discourse:fitness_knee_friendly_leg_swaps");
  assert.match(f2.answer, /Romanian Deadlifts/i);
});
