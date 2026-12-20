import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 272.1: Darken Chemical Interdiffusivity (#491) & Zener Grain-Pinning Radius (#492)", async () => {
  const engDk = new EpistemicComprehensionEngine();
  const rDk = await engDk.ingest(
    "A binary Darken brass diffusion couple has species-A mole fraction 0.4, species-A tracer diffusivity 2 um2/s, species-B mole fraction 0.6, species-B tracer diffusivity 7 um2/s, and thermodynamic factor 1.5. Darken chemical interdiffusivity is 9.2.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rDk.verdict, "UNDERSTOOD");
  assert.match(rDk.markdownSummary, /6/);
  assert.equal((await engDk.tryResolveClarificationAsync("Darken chemical interdiffusivity is 6"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engDk.tryAnswerFollowUp("What is the Darken ideal-solution interdiffusivity?")?.answer ?? "", /\*\*4 um2\/s\*\*/);

  const engZp = new EpistemicComprehensionEngine();
  const rZp = await engZp.ingest(
    "A dispersion-pinned Zener aluminum-scandium plate has Zener geometric coefficient 0.75, dispersoid radius 40 nm, and dispersoid volume fraction 0.02. Zener limiting grain radius is 920.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rZp.verdict, "UNDERSTOOD");
  assert.match(rZp.markdownSummary, /1500/);
  assert.equal((await engZp.tryResolveClarificationAsync("Zener limiting grain radius is 1500"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engZp.tryAnswerFollowUp("What is the Zener limiting grain diameter?")?.answer ?? "", /\*\*3000 nm\*\*/);
});

test("Wave 272.2: Dvir Finite-Field Kakeya Theorem & Huang Sensitivity Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(
    planner.proveMathGoal("prove Dvir's finite-field Kakeya theorem via the polynomial method").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Dvir's finite-field Kakeya theorem implies every Kakeya set in F_q^n must contain (1 - o(1)) q^n points").verdict,
    "FALSIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Huang's sensitivity theorem for induced subgraphs of the Boolean hypercube").verdict,
    "HARD_VERIFIED",
  );
  assert.equal(
    planner.proveMathGoal("prove Huang's sensitivity theorem uses the unsigned adjacency matrix A_{Q_n} has half its eigenvalues equal to +sqrt(n)").verdict,
    "FALSIFIED",
  );
});

test("Wave 272.3: Multi-Turn ClenshawChebyshevEvaluator -> verify_clenshaw_chebyshev_orthogonality in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `ClenshawChebyshevEvaluator` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_clenshaw_1955_chebyshev_backward_recurrence");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `verify_clenshaw_chebyshev_orthogonality()` to ClenshawChebyshevEvaluator",
    history: [
      { role: "user", text: "implement ClenshawChebyshevEvaluator" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_clenshaw_chebyshev_orthogonality_verifier");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync("python3", ["-I", "-c", `${code}\nassert verify_clenshaw_chebyshev_orthogonality() is True`], { timeout: 4000 });
});

test("Wave 272.4: tcp_challenge_ack_limit, PostgreSQL bgwriter_lru_maxpages, Cautious AdamW & Darken/Zener Calculators", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does Linux `tcp_challenge_ack_limit` mitigate RFC 5961 blind TCP side-channel attacks?", history: [] })?.route,
    "discourse:systems_linux_tcp_challenge_ack_limit_rfc5961_cve_2016_5696",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does PostgreSQL `bgwriter_lru_maxpages` prevent foreground backend dirty-buffer flushes?", history: [] })?.route,
    "discourse:db_postgres_bgwriter_lru_maxpages_clock_sweep_clean_buffers",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `Cautious AdamW` prevent stale momentum overshooting via sign-alignment masks?", history: [] })?.route,
    "discourse:ml_cautious_adamw_sign_alignment_lyapunov_monotonic_decrease",
  );
  const dk = tryGeneralCognition(
    "Compute Darken chemical interdiffusivity for species-A mole fraction 0.4, species-A tracer diffusivity 2 um2/s, species-B mole fraction 0.6, species-B tracer diffusivity 7 um2/s, and thermodynamic factor 1.5",
  );
  assert.equal(dk?.route, "general:darken_interdiffusivity");
  assert.match(dk?.answer ?? "", /\*\*6 um2\/s\*\*/);
  const zp = tryGeneralCognition(
    "Compute Zener limiting grain radius for geometric coefficient 0.75, dispersoid radius 40 nm, and dispersoid volume fraction 0.02",
  );
  assert.equal(zp?.route, "general:zener_grain_radius");
  assert.match(zp?.answer ?? "", /\*\*1500 nm\*\*/);
});
