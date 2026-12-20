import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { tryGeneralCognition } from "../dist/general-cognition.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";

test("Wave 159.1: Bond Number + Capillary Length QA & Knudsen Number + Rarefaction Regime QA", async () => {
  const eng = new EpistemicComprehensionEngine();
  const r1 = await eng.ingest(
    "A meniscus interface has density difference 1000 kg/m3, length scale 3 mm, and surface tension 0.0441 N/m. Bond number is 4.5.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(r1.verdict, "UNDERSTOOD");
  assert.match(r1.markdownSummary, /bond number = 2\b/i);
  assert.equal((await eng.tryResolveClarificationAsync("Bond number is 2"))?.report?.verdict, "UNDERSTOOD");
  assert.match(eng.tryAnswerFollowUp("What is the capillary length?")?.answer ?? "", /2\.1213 mm/);

  const engKn = new EpistemicComprehensionEngine();
  const rKn = await engKn.ingest(
    "A microchannel gas flow has mean free path 50 um and channel width 1 mm. Knudsen number is 0.25.",
    { isKnownSymbol: () => true },
  );
  assert.notEqual(rKn.verdict, "UNDERSTOOD");
  assert.match(rKn.markdownSummary, /0\.05/);
  assert.equal((await engKn.tryResolveClarificationAsync("Knudsen number is 0.05"))?.report?.verdict, "UNDERSTOOD");
  assert.match(engKn.tryAnswerFollowUp("What is the Knudsen flow regime?")?.answer ?? "", /velocity-slip/);
});

test("Wave 159.2: Polya-Szego Reverse Inequality & Polya's Cycle-Index Enumeration Theorem + Falsifiers", () => {
  const planner = new SoftHardProofPlanner();
  assert.equal(planner.proveMathGoal("prove the Polya-Szego reverse inequality").verdict, "HARD_VERIFIED");
  assert.equal(planner.proveMathGoal("prove the Polya-Szego inequality for unbounded ratio a_i >= 0").verdict, "FALSIFIED");
  assert.equal(planner.proveMathGoal("prove Polya's enumeration theorem").verdict, "HARD_VERIFIED");
  assert.equal(
    planner.proveMathGoal("prove Polya's enumeration theorem for an arbitrary subset of permutations").verdict,
    "FALSIFIED",
  );
});

test("Wave 159.3: Multi-Turn CoalescedHashTable -> coalesced_cellar_utilization in Python", () => {
  const t1 = tryMultiTurnDiscourse({ prompt: "implement Vitter's `CoalescedHashTable` in Python", history: [] });
  assert.equal(t1?.route, "discourse:code_vitter_cellar_coalesced_hashing");
  const t2 = tryMultiTurnDiscourse({
    prompt: "add `coalesced_cellar_utilization(ht)` to CoalescedHashTable",
    history: [
      { role: "user", text: "implement CoalescedHashTable" },
      { role: "assistant", text: t1.answer },
    ],
  });
  assert.equal(t2?.route, "discourse:code_multiturn_coalesced_cellar_utilization");
  const code = /```python\n([\s\S]*?)```/.exec(t2?.answer ?? "")[1];
  execFileSync(
    "python3",
    ["-I", "-c", `${code}\nht = CoalescedHashTable(4, 2); ht.put(0, 1); ht.put(4, 2); assert coalesced_cellar_utilization(ht) == (1, 1)`],
    { timeout: 4000 },
  );
});

test("Wave 159.4: Linux TCP_SAVE_SYN, JuiceFS POSIX Metadata, Apple FastVLM & Bond Solver", () => {
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Linux `TCP_SAVE_SYN` and `TCP_SAVED_SYN`", history: [] })?.route,
    "discourse:systems_linux_tcp_save_syn_raw_header_capture",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "how does `JuiceFS` structure Chunks, Slices, and Blocks over S3?", history: [] })?.route,
    "discourse:db_juicefs_posix_metadata_chunk_slice_block_s3",
  );
  assert.equal(
    tryMultiTurnDiscourse({ prompt: "explain Apple `FastVLM` and `FastViTHD` TTFT acceleration", history: [] })?.route,
    "discourse:ml_apple_fastvlm_fastvithd_hybrid_vision_encoder",
  );
  const cg = tryGeneralCognition(
    "Compute the Bond number for density difference 1000 kg/m3, length scale 3 mm, and surface tension 0.0441 N/m",
  );
  assert.equal(cg?.route, "general:bond_capillary_number");
  assert.match(cg?.answer ?? "", /\*\*2\*\*/);
});
