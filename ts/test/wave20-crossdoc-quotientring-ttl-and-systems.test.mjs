import test from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { EpistemicComprehensionEngine, SoftHardProofPlanner, tryMultiTurnDiscourse } from "../dist/index.js";

test("Wave 20: Persistent Cross-Passage Epistemic Memory catches cross-document bound & causal contradictions and supports superseding revision", async () => {
  const engine = new EpistemicComprehensionEngine();

  // Document 1: Valid specification admitted into persistent session memory
  const ing1 = await engine.ingest(
    "Maximum turbine speed is 3600 Hz. Coolant pump increases thermal dissipation. Thermal dissipation stabilizes bearing life.",
    { isKnownSymbol: () => true },
  );
  assert.equal(ing1.verdict, "UNDERSTOOD");
  assert.equal(ing1.quarantinedClaims.length, 0);

  // Document 2: Internally non-contradictory update that violates Document 1's MaxBound (4200 Hz > 3600 Hz) AND causal edge!
  const ing2 = await engine.ingest(
    "The turbine speed operates at 4200 Hz. Coolant pump decreases thermal dissipation.",
    { isKnownSymbol: () => true },
  );
  assert.equal(ing2.verdict, "NOT_UNDERSTOOD");
  assert.equal(ing2.quarantinedClaims.length, 2);
  assert.ok(ing2.gaps.some((g) => g.kind === "quantitative_inconsistency" && /ing_1/.test(g.location)));
  assert.ok(ing2.gaps.some((g) => g.kind === "logical_contradiction" && /ing_1/.test(g.location)));

  // Turn 3: Explicit superseding directive overrides ing_1 via dependency-directed belief revision!
  const rev = await engine.tryResolveClarificationAsync(
    "Yes, this update supersedes ing_1 — override the previous spec.",
  );
  assert.ok(rev?.handled);
  assert.equal(rev.report?.verdict, "UNDERSTOOD");
  assert.equal(rev.report?.quarantinedClaims.length, 0);
});

test("Wave 20: SoftHardProofPlanner quotient-ring ℤ/mℤ residue exhaustion proves primes > 3 are 6k±1 & polynomial divisibility and falsifies false claims", () => {
  const planner = new SoftHardProofPlanner();

  const p6 = planner.proveMathGoal("prove or disprove: every prime number greater than 3 can be written in the form 6k + 1 or 6k - 1");
  assert.equal(p6.verdict, "HARD_VERIFIED");
  assert.match(p6.markdownSummary, /quotient_ring_residue_exhaustion/i);

  const pDiv6 = planner.proveMathGoal("prove that n^3 - n is always divisible by 6");
  assert.equal(pDiv6.verdict, "HARD_VERIFIED");
  assert.match(pDiv6.markdownSummary, /quotient_ring_homomorphism/i);

  const pOdd8 = planner.proveMathGoal("prove that for every odd integer n, n^2 - 1 is divisible by 8");
  assert.equal(pOdd8.verdict, "HARD_VERIFIED");

  const pFalse = planner.proveMathGoal("prove that n^2 + n is divisible by 3");
  assert.equal(pFalse.verdict, "FALSIFIED");
  assert.match(pFalse.markdownSummary, /n = 1/);
});

test("Wave 20: Multi-turn LRUCache -> TTL expiration refactor executes deterministically, plus POSIX open-FD, L1/L2 sparsity & mRNA mechanism", () => {
  const history = [
    { role: "user", text: "write an LRUCache class in python" },
    {
      role: "assistant",
      text: "```python\nfrom collections import OrderedDict\nclass LRUCache:\n    def __init__(self, capacity: int):\n        self.capacity = capacity\n        self.cache = OrderedDict()\n```",
    },
  ];
  const ttlTurn = tryMultiTurnDiscourse({
    prompt: "now add TTL expiration (in seconds) to each cache key",
    history,
  });
  assert.ok(ttlTurn?.handled);
  assert.equal(ttlTurn.route, "discourse:code_refactor_cache_ttl");
  assert.ok(ttlTurn.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", ttlTurn.pythonCodeToVerify], { timeout: 4000, stdio: "pipe" });

  const linuxFd = tryMultiTurnDiscourse({
    prompt: "what happens in Linux if a process opens a 10 GB log file and i run rm app.log while the process is still running? why didnt disk space free up?",
    history: [],
  });
  assert.equal(linuxFd?.route, "discourse:linux_unlinked_open_fd");
  assert.match(linuxFd.answer, /unlink\(2\)[\s\S]*lsof \+L1[\s\S]*truncate -s 0/i);

  const l1l2 = tryMultiTurnDiscourse({
    prompt: "what is the difference between L1 (Lasso) and L2 (Ridge) regularization, and why does L1 produce exact zeros?",
    history: [],
  });
  assert.equal(l1l2?.route, "discourse:ml_l1_vs_l2_regularization");
  assert.match(l1l2.answer, /soft-thresholding/i);

  const mrna = tryMultiTurnDiscourse({
    prompt: "how do mRNA vaccines train the immune system without containing live virus?",
    history: [],
  });
  assert.equal(mrna?.route, "discourse:bio_mrna_vaccine_mechanism");
  assert.match(mrna.answer, /ribosom[\s\S]*MHC/i);
});
