import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 275.1: Mott-Schottky Depletion Width (#497) & Ambipolar Carrier Diffusivity (#498)", async () => {
  const engMs = new EpistemicComprehensionEngine();
  const rMs = await engMs.ingest(
    "A reverse-biased Mott-Schottky gallium-nitride junction has permittivity factor 9, built-in potential 2 V, reverse bias voltage 6 V, and doping charge density 9. Mott-Schottky depletion width is 6.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rMs.verdict, "UNDERSTOOD");
  assert.match(rMs.markdownSummary, /\b4\b/);
  assert.equal((await engMs.tryResolveClarificationAsync("Mott-Schottky depletion width is 4"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engMs.tryAnswerFollowUp("What is the Mott-Schottky zero-bias depletion width?")?.answer ?? "", /\*\*2\*\*/);

  const engAmb = new EpistemicComprehensionEngine();
  const rAmb = await engAmb.ingest(
    "An injected Ambipolar silicon-carbide drift layer has electron density 3, hole density 1, electron diffusivity 30 cm2/s, and hole diffusivity 10 cm2/s. Ambipolar carrier diffusivity is 18.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rAmb.verdict, "UNDERSTOOD");
  assert.match(rAmb.markdownSummary, /12/);
  assert.equal((await engAmb.tryResolveClarificationAsync("Ambipolar carrier diffusivity is 12"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engAmb.tryAnswerFollowUp("What is the Ambipolar electron diffusivity ratio?")?.answer ?? "", /\*\*2\.5\*\*/);
});

test("Wave 275.2: Balog-Szemeredi-Gowers & Polynomial Freiman-Ruzsa (Marton's Conjecture) + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(
    planner.proveMathGoal("prove the Balog-Szemeredi-Gowers theorem on additive energy and small doubling").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Balog-Szemeredi-Gowers theorem forces the entire set A itself has small doubling without passing to a dense subset").verdict,
    "FALSIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Polynomial Freiman-Ruzsa theorem (Marton's conjecture) over F_2^n").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Polynomial Freiman-Ruzsa theorem implies A is covered by a single subspace H of size at most K |A|").verdict,
    "FALSIFIED",
  );
});

test("Wave 275.3: Multi-Turn CooleyTukeyRadix2Fft -> verify_fft_plancherel_and_convolution in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `CooleyTukeyRadix2Fft` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_cooley_tukey_radix2_in_place_fft");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_fft_plancherel_and_convolution()` to CooleyTukeyRadix2Fft",
    history: [
      { role: "user", text: "implement CooleyTukeyRadix2Fft" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_cooley_tukey_fft_plancherel_convolution_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_fft_plancherel_and_convolution() is True`], { timeout: 4000 });
});

test("Wave 275.4: tcp_pacing_ca_ratio, PostgreSQL max_pred_locks_per_page, Mechanic Optimizer & Direct Calculators", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does Linux `tcp_pacing_ca_ratio` pace TCP Congestion Avoidance packets?", history: [] })?.route,
    "discourse:systems_linux_tcp_pacing_ca_ratio_congestion_avoidance_edt",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `max_pred_locks_per_page` escalate SIREAD predicate locks?", history: [] })?.route,
    "discourse:db_postgres_max_pred_locks_per_page_ssi_siread_escalation",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `Mechanic optimizer` infer global learning-rate scale online via coin betting?", history: [] })?.route,
    "discourse:ml_mechanic_parameter_free_betting_scale_wrapper_optimizer",
  );
  const ms = tryGeneralCognition(
    "Compute Mott-Schottky depletion width for permittivity factor 9, built-in potential 2 V, reverse bias voltage 6 V, and doping charge density 9",
  );
  assert.equal(ms?.route, "general:mott_schottky_depletion_width");
  assert.match(ms?.answer ?? "", /\*\*4\*\*/);
  const amb = tryGeneralCognition(
    "Compute Ambipolar carrier diffusivity for electron density 3, hole density 1, electron diffusivity 30 cm2/s, and hole diffusivity 10 cm2/s",
  );
  assert.equal(amb?.route, "general:ambipolar_carrier_diffusivity");
  assert.match(amb?.answer ?? "", /\*\*12 cm2\/s\*\*/);
});
