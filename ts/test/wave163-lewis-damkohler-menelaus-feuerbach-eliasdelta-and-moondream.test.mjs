import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 163.1: Lewis Number + Thermal/Mass QA & Damkohler Number + CSTR Conversion QA", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest(
    "A reacting gas mixture has thermal diffusivity 21 mm^2/s and mass diffusivity 15 mm^2/s. Lewis number is 2.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /1\.4/);
  assert.equal((await eng.tryResolveClarificationAsync("Lewis number is 1.4"))?.report?.verdict, "UNDERSTOOD");
  assert.match(eng.tryAnswerFollowUp("How does thermal vs mass diffusion compare?")?.answer ?? "", /thermal diffusion outpaces/);

  const engDa = new EpistemicComprehensionEngine();
  const rDa = await engDa.ingest(
    "A continuous flow reactor has first-order rate constant 0.4 1/s and residence time 5 s. Damkohler number is 4.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rDa.verdict, "UNDERSTOOD");
  assert.match(rDa.markdownSummary, /damkohler number = 2\b/i);
  assert.equal((await engDa.tryResolveClarificationAsync("Damkohler number is 2"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engDa.tryAnswerFollowUp("What is the CSTR conversion?")?.answer ?? "", /66\.67%/);
});

test("Wave 163.2: Menelaus's Collinearity Theorem & Feuerbach's Nine-Point Tangency Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove Menelaus's collinearity theorem").verdict, "HARD_VERIFIED");
  assert.equal(planner.proveMathGoal("prove Menelaus's theorem for three internal side points").verdict, "FALSIFIED");
  assert.equal(planner.proveMathGoal("prove Feuerbach's nine-point theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Feuerbach's theorem implies nine-point circle is concentric in every scalene triangle").verdict,
    "FALSIFIED",
  );
});

test("Wave 163.3: Multi-Turn EliasGammaDeltaCoder -> elias_delta_decode_stream in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement `EliasGammaDeltaCoder` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_elias_gamma_delta_universal_prefix_codes");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `elias_delta_decode_stream(bits)` to EliasGammaDeltaCoder",
    history: [
      { role: "user", text: "implement EliasGammaDeltaCoder" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_elias_delta_decode_stream");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    ["-I", "-c", `${code}\nassert elias_delta_decode_stream(''.join(EliasGammaDeltaCoder.encode_delta(x) for x in [1, 7, 42])) == [1, 7, 42]`],
    { timeout: 4000 },
  );
});

test("Wave 163.4: Linux IP_FREEBIND, BadgerDB WiscKey, Moondream 2 & Damkohler Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `IP_FREEBIND` nonlocal VIP binding", history: [] })?.route,
    "discourse:systems_linux_ip_freebind_nonlocal_vip_binding",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `BadgerDB` implement `WiscKey` key-value separation?", history: [] })?.route,
    "discourse:db_badgerdb_wisckey_key_value_log_separation",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain `Moondream` tiled-crop edge VLM 2D pointing", history: [] })?.route,
    "discourse:ml_moondream2_tiled_crop_edge_vlm_pointing",
  );
  const cg = tryGeneralCognition("Compute the Damkohler number for rate constant 0.4 1/s and residence time 5 s");
  assert.equal(cg?.route, "general:damkohler_reactor_number");
  assert.match(cg?.answer ?? "", /\*\*2\*\*/);
});
