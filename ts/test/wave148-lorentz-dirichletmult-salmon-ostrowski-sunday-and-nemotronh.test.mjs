import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 148.1: Lorentz Time-Dilation + Length-Contraction QA & Dirichlet-Multinomial Variance + Overdispersion QA", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest(
    "A relativistic spacecraft cruises at velocity fraction 0.8 of light speed. Lorentz factor is 2.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /1\.6667/);
  const rep1 = await eng.tryResolveClarificationAsync("Lorentz factor is 1.6667");
  assert.equal(rep1?.report?.verdict, "UNDERSTOOD");
  const qaLc = eng.tryAnswerFollowUp("What is the Lorentz relativistic length-contraction ratio?");
  assert.equal(qaLc?.route, "comprehension:admitted_lorentz_length_contraction_query");
  assert.match(qaLc?.answer ?? "", /0\.6/);

  const engDm = new EpistemicComprehensionEngine();
  const rDm = await engDm.ingest(
    "A Dirichlet-multinomial distribution with 10 trials and concentration sum 4 has category probability 0.5. Dirichlet-multinomial variance is 2.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rDm.verdict, "UNDERSTOOD");
  assert.match(rDm.markdownSummary, /\b7\b/);
  const repDm = await engDm.tryResolveClarificationAsync("Dirichlet-multinomial variance is 7");
  assert.equal(repDm?.report?.verdict, "UNDERSTOOD");
  const qaDm = engDm.tryAnswerFollowUp("What is the Dirichlet-multinomial overdispersion factor?");
  assert.equal(qaDm?.route, "comprehension:admitted_dirichlet_multinomial_overdispersion_query");
  assert.match(qaDm?.answer ?? "", /2\.8/);
});

test("Wave 148.2: Salmon's Circle Pole-Polar Theorem & Ostrowski's Valuation Classification + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Salmon's circle pole-polar theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Salmon's theorem gives equal distances d(P, polar(Q)) = d(Q, polar(P))").verdict,
    "FALSIFIED",
  );
  assert.equal(planner.proveMathGoal("prove Ostrowski's valuation theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Ostrowski's theorem allows a 6-adic absolute value for composite modulus 6").verdict,
    "FALSIFIED",
  );
});

test("Wave 148.3: Multi-Turn SundayQuickSearch -> sunday_find_all_overlapping in Python", () => {
  const t1 = tryMultiTurnDiscourse({
    prompt: "implement Daniel Sunday's `SundayQuickSearch` string matcher in Python",
    history: [],
  });
  assert.equal(t1?.route, "discourse:code_sunday_quick_search_lookahead");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `sunday_find_all_overlapping(qs, text)` to SundayQuickSearch",
    history: [
      { role: "user", text: "implement SundayQuickSearch" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_sunday_find_all_overlapping");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    ["-I", "-c", `${code}\nqs = SundayQuickSearch('aba')\nassert sunday_find_all_overlapping(qs, 'ababa_aba') == [0, 2, 6]`],
    { timeout: 4000 },
  );
});

test("Wave 148.4: Linux TCP_FASTOPEN, Eventual Daft Multimodal DataFrame, NVIDIA Nemotron-H & Lorentz Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `TCP_FASTOPEN` and `TFO cookie` 0-RTT security", history: [] })
      ?.route,
    "discourse:systems_linux_tcp_fastopen_hmac_cookie_0rtt_syn_data",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `Eventual Daft` execute multimodal Arrow pipelines on S3?", history: [] })
      ?.route,
    "discourse:db_daft_multimodal_rust_arrow_streaming_dataframe_engine",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain NVIDIA `Nemotron-H` Mamba-2 sparse attention hybrid", history: [] })?.route,
    "discourse:ml_nvidia_nemotron_h_mamba2_sparse_attention_minipuzzle_nas",
  );
  const cg = tryGeneralCognition("Compute the Lorentz factor at velocity fraction 0.8");
  assert.equal(cg?.route, "general:lorentz_time_dilation");
  assert.match(cg?.answer ?? "", /1\.6667/);
});
