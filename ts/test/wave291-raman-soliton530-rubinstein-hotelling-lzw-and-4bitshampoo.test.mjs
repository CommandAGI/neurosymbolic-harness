import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 291.1: Raman Stokes Photon Energy (#529) & Soliton Dispersion Length (#530!)", async () => {
  const engRm = new EpistemicComprehensionEngine();
  const rRm = await engRm.ingest(
    "An inelastic Raman diamond crystal scatterer has incident pump photon energy 2.5 eV and optical phonon energy 0.165 eV. Raman Stokes photon energy is 2.11.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rRm.verdict, "UNDERSTOOD");
  assert.match(rRm.markdownSummary, /2\.335/);
  assert.equal((await engRm.tryResolveClarificationAsync("Raman Stokes photon energy is 2.335"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engRm.tryAnswerFollowUp("What is the Raman anti-Stokes photon energy?")?.answer ?? "", /\*\*2\.665 eV\*\*/);

  const engSl = new EpistemicComprehensionEngine();
  const rSl = await engSl.ingest(
    "A fundamental Soliton anomalous-dispersion fiber pulse has pulse width 4 ps and group-velocity dispersion magnitude 20 ps2/km. Soliton dispersion length is 1.45.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rSl.verdict, "UNDERSTOOD");
  assert.match(rSl.markdownSummary, /0\.8/);
  assert.equal((await engSl.tryResolveClarificationAsync("Soliton dispersion length is 0.8"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engSl.tryAnswerFollowUp("What is the Soliton four-dispersion propagation distance?")?.answer ?? "", /\*\*3\.2 km\*\*/);
});

test("Wave 291.2: Rubinstein's Alternating-Offers Bargaining & Hotelling-Downs Median-Voter Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(
    planner.proveMathGoal("prove Rubinstein's alternating-offers bargaining theorem").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Rubinstein's bargaining theorem shows unrefined Nash equilibrium is also unique").verdict,
    "FALSIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Hotelling-Downs median-voter convergence theorem").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove the Hotelling-Downs theorem shows 3 office-seeking candidates also converge to a pure Nash equilibrium at the median").verdict,
    "FALSIFIED",
  );
});

test("Wave 291.3: Multi-Turn LempelZivWelchLzw -> verify_lzw_kwkwk_special_case_roundtrip in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `LempelZivWelchLzw` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_lempel_ziv_welch_lzw_dictionary_codec");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_lzw_kwkwk_special_case_roundtrip()` to LempelZivWelchLzw",
    history: [
      { role: "user", text: "implement LempelZivWelchLzw" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_lzw_kwkwk_lookahead_roundtrip_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_lzw_kwkwk_special_case_roundtrip() is True`], { timeout: 4000 });
});

test("Wave 291.4: tcp_abort_on_overflow, PostgreSQL huge_page_size, 4-bit Shampoo & Direct Calculators", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does Linux `tcp_abort_on_overflow` choose between dropping ACK and sending RST?", history: [] })?.route,
    "discourse:systems_linux_tcp_abort_on_overflow_accept_queue_rst_vs_drop",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `huge_page_size` eliminate shared_buffers dTLB misses with 1GB pages?", history: [] })?.route,
    "discourse:db_postgres_huge_page_size_2mb_vs_1gb_tlb_pagetable_savings",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `4-bit Shampoo` quantize preconditioner eigenvectors without condition-number loss?", history: [] })?.route,
    "discourse:ml_4bit_shampoo_cholesky_eigenvector_quantized_preconditioner",
  );
  const rm = tryGeneralCognition(
    "Compute Raman Stokes photon energy for pump photon energy 2.5 eV and phonon energy 0.165 eV",
  );
  assert.equal(rm?.route, "general:raman_stokes_energy");
  assert.match(rm?.answer ?? "", /\*\*2\.335 eV\*\*/);
  const sl = tryGeneralCognition(
    "Compute Soliton dispersion length for pulse width 4 ps and dispersion magnitude 20 ps2/km",
  );
  assert.equal(sl?.route, "general:soliton_dispersion_length");
  assert.match(sl?.answer ?? "", /\*\*0\.8 km\*\*/);
});
