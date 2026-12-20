import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { trySymbolicMathAndPuzzles } from "../dist/systems-and-life.js";

test("Wave 173.1: Stuart Number + Damping Length QA & Elsasser Number + Magnetostrophic Regime QA", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest(
    "A magnetized liquid-metal jet has conductivity 5000 S/m, magnetic field 2 T, length 0.04 m, density 1000 kg/m3, and speed 0.8 m/s. Stuart number is 4.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /\b1\b/);
  assert.equal((await eng.tryResolveClarificationAsync("Stuart number is 1"))?.report?.verdict, "UNDERSTOOD");
  assert.match(eng.tryAnswerFollowUp("What is the magnetic damping length?")?.answer ?? "", /0\.04 m/);

  const engEl = new EpistemicComprehensionEngine();
  const rEl = await engEl.ingest(
    "A planetary core dynamo has conductivity 400000 S/m, magnetic field 0.002 T, density 10000 kg/m3, and rotation rate 0.00008 rad/s. Elsasser number is 0.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rEl.verdict, "UNDERSTOOD");
  assert.match(rEl.markdownSummary, /\b2\b/);
  assert.equal((await engEl.tryResolveClarificationAsync("Elsasser number is 2"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engEl.tryAnswerFollowUp("What is the magnetostrophic balance regime?")?.answer ?? "", /magnetostrophic balance/);
});

test("Wave 173.2: Stone–Weierstrass & Arzelà–Ascoli Theorems + Falsifiers + Live Audit #28 Calculus/Matrix", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove the Stone-Weierstrass theorem").verdict, "HARD_VERIFIED");
  assert.equal(planner.proveMathGoal("prove the Stone-Weierstrass theorem on the whole real line R").verdict, "FALSIFIED");
  assert.equal(planner.proveMathGoal("prove the Arzela-Ascoli theorem").verdict, "HARD_VERIFIED");
  assert.equal(planner.proveMathGoal("prove the Arzela-Ascoli theorem without equicontinuity for sin(n*x)").verdict, "FALSIFIED");

  const pd = trySymbolicMathAndPuzzles("find the partial derivatives df/dx and df/dy of x^3 * y^2 - 4*x*y + y^3 at (1, 2)");
  assert.equal(pd?.route, "math:partial_derivatives");
  assert.match(pd?.answer ?? "", /3\*x\^2\*y\^2 - 4\*y[\s\S]*\[4, 12\]/);

  const lap = trySymbolicMathAndPuzzles("find the Laplace transform of 3*exp(-2*t) + 5*cos(4*t)");
  assert.equal(lap?.route, "math:laplace_transform");
  assert.match(lap?.answer ?? "", /3\/\(s \+ 2\) \+ 5\*s\/\(s\^2 \+ 16\)/);

  const rk = trySymbolicMathAndPuzzles("find the determinant and rank of [[1, 2, 3], [4, 5, 6], [7, 8, 9]]");
  assert.match(rk?.answer ?? "", /rank\}\(A\)\s*=\$\s*\*\*2\*\*/);
});

test("Wave 173.3: Multi-Turn ZivLempelLZ78Compressor -> lz78_decode_and_phrase_count in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `ZivLempelLZ78Compressor` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_ziv_lempel_1978_lz78_trie_compressor");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `lz78_decode_and_phrase_count(tokens)` to ZivLempelLZ78Compressor",
    history: [
      { role: "user", text: "implement ZivLempelLZ78Compressor" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_lz78_decode_and_phrase_count");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    ["-I", "-c", `${code}\nt = ZivLempelLZ78Compressor.compress('abababab'); s, c = lz78_decode_and_phrase_count(t); assert s == 'abababab' and c < 8`],
    { timeout: 4000 },
  );
});

test("Wave 173.4: Linux TCP_DEFER_ACCEPT, Apache Kvrocks, Tencent Hunyuan-Large & Stuart Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `TCP_DEFER_ACCEPT` SYN-ACK data piggybacking", history: [] })?.route,
    "discourse:systems_linux_tcp_defer_accept_synack_payload_piggyback",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `Apache Kvrocks` implement Redis protocol over RocksDB?", history: [] })?.route,
    "discourse:db_apache_kvrocks_redis_resp_over_rocksdb_column_families",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Tencent `Hunyuan-Large` recycled KV-cache MoE", history: [] })?.route,
    "discourse:ml_tencent_hunyuan_large_recycled_kv_cache_389b_moe",
  );
  const cg = tryGeneralCognition(
    "Compute the Stuart number for conductivity 5000 S/m, field 2 T, length 0.04 m, density 1000 kg/m3, and speed 0.8 m/s",
  );
  assert.equal(cg?.route, "general:stuart_mhd_interaction_number");
  assert.match(cg?.answer ?? "", /\*\*1\*\*/);
});
