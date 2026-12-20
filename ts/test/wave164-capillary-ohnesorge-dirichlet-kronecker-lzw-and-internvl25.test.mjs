import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 164.1: Capillary Number + Force QA & Ohnesorge Number + Inkjet Z-Printability QA", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest(
    "A pore-scale two-phase flow has viscosity 36 mPa*s, front speed 100 mm/s, and interfacial tension 0.072 N/m. Capillary number is 0.2.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /0\.05/);
  assert.equal((await eng.tryResolveClarificationAsync("Capillary number is 0.05"))?.report?.verdict, "UNDERSTOOD");
  assert.match(eng.tryAnswerFollowUp("What is the dominant capillary force?")?.answer ?? "", /surface tension dominates/);

  const engOh = new EpistemicComprehensionEngine();
  const rOh = await engOh.ingest(
    "A jetted ink droplet has viscosity 15 mPa*s, density 1000 kg/m3, surface tension 0.09 N/m, and diameter 1 mm. Ohnesorge number is 0.25.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rOh.verdict, "UNDERSTOOD");
  assert.match(rOh.markdownSummary, /0\.05/);
  assert.equal((await engOh.tryResolveClarificationAsync("Ohnesorge number is 0.05"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engOh.tryAnswerFollowUp("What is the inkjet Z number?")?.answer ?? "", /Z = 20/);
});

test("Wave 164.2: Dirichlet's Diophantine Approximation & Kronecker's Density Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Dirichlet's Diophantine approximation theorem").verdict, "HARD_VERIFIED");
  assert.equal(planner.proveMathGoal("prove Dirichlet's approximation theorem with exponent 3 for sqrt(2)").verdict, "FALSIFIED");
  assert.equal(planner.proveMathGoal("prove Kronecker's density theorem").verdict, "HARD_VERIFIED");
  assert.equal(planner.proveMathGoal("prove Kronecker's density theorem for rational alpha = 3/7").verdict, "FALSIFIED");
});

test("Wave 164.3: Multi-Turn LZWStringCompressor -> lzw_decompress_codes in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement Welch's `LZWStringCompressor` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_welch_lzw_dictionary_compressor");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `lzw_decompress_codes(codes)` to LZWStringCompressor",
    history: [
      { role: "user", text: "implement LZWStringCompressor" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_lzw_decompress_codes");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    ["-I", "-c", `${code}\nassert lzw_decompress_codes(LZWStringCompressor.compress('ABABABA_KwKwK')) == 'ABABABA_KwKwK'`],
    { timeout: 4000 },
  );
});

test("Wave 164.4: Linux TCP_NOTSENT_LOWAT, KeyDB Multithreaded MVCC, InternVL 2.5 & Ohnesorge Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `TCP_NOTSENT_LOWAT` socket bufferbloat reduction", history: [] })?.route,
    "discourse:systems_linux_tcp_notsent_lowat_bufferbloat_elimination",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `KeyDB` implement multithreaded spinlock MVCC and FLASH?", history: [] })?.route,
    "discourse:db_keydb_multithreaded_spinlock_mvcc_and_flash",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `InternVL 2.5` pixel unshuffle high-res tiling", history: [] })?.route,
    "discourse:ml_internvl25_dynamic_high_res_pixel_unshuffle",
  );
  const cg = tryGeneralCognition(
    "Compute the Ohnesorge number for viscosity 15 mPa*s, density 1000 kg/m3, surface tension 0.09 N/m, and diameter 1 mm",
  );
  assert.equal(cg?.route, "general:ohnesorge_droplet_number");
  assert.match(cg?.answer ?? "", /0\.05/);
});
