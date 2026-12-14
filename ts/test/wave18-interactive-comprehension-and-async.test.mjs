import assert from "node:assert/strict";
import test from "node:test";
import { EpistemicComprehensionEngine, tryMultiTurnDiscourse } from "../dist/index.js";

const KNOWN = new Set([
  "chamber", "pressure", "relief", "valve", "exothermic", "catalyst",
  "photosynthesis", "plants", "carbohydrates", "chloroplasts", "sunlight",
  "light", "reaction", "carbon", "dioxide", "glucose", "north", "south",
  "region", "revenue",
]);
const isKnown = (w) => KNOWN.has(w.toLowerCase());

test("Wave 18: Interactive clarification resolves quarantined symbols + numeric errors, upgrades verdict to UNDERSTOOD, and unlocks 2-hop causal inference", async () => {
  const engine = new EpistemicComprehensionEngine();

  // Turn 1: Ingest passage with undefined Xenolith-99 AND max-bound violation (78 bar > 50 bar)
  const r1 = await engine.ingest(
    "Xenolith-99 triggers chamber pressure. Chamber pressure activates relief valve. Maximum chamber pressure is 50 bar. The chamber pressure operates at 78 bar.",
    { isKnownSymbol: isKnown },
  );
  assert.equal(r1.verdict, "NOT_UNDERSTOOD");
  assert.ok(r1.ungroundedSymbols.includes("xenolith-99"));
  assert.equal(r1.quarantinedClaims.length, 2);

  // Turn 2: User answers DICK's clarifying questions with the missing definition + numeric typo fix!
  const r2 = await engine.tryResolveClarificationAsync(
    "Xenolith-99 is defined as an exothermic catalyst, and 78 bar was a typo — the chamber pressure operates at 44 bar.",
  );
  assert.equal(r2?.handled, true);
  assert.equal(r2?.route, "comprehension:quarantine_resolved");
  assert.equal(r2?.report?.verdict, "UNDERSTOOD");
  assert.equal(r2?.report?.quarantinedClaims.length, 0);

  // Turn 3: Closed-book 2-hop causal intervention over the newly unlocked Xenolith-99 -> chamber pressure -> relief valve chain!
  const r3 = engine.tryAnswerFollowUp("now if xenolith-99 happens, what happens to relief valve?");
  assert.equal(r3?.route, "comprehension:admitted_causal_inference");
  assert.match(r3.answer, /do\(xenolith-99 = 1\)[\s\S]*relief valve/i);
});

test("Wave 18: Markdown table vs. prose quantitative cross-checking and natural-prose scientific sentence lifting", async () => {
  const engine = new EpistemicComprehensionEngine();

  // 1. Table rows sum to $75M while prose claims $95M -> caught deterministically!
  const tblRep = await engine.ingest(
    "| Region | Revenue |\n|---|---|\n| North | $40M |\n| South | $35M |\nTotal revenue reached $95M.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(tblRep.verdict, "UNDERSTOOD");
  assert.ok(tblRep.gaps.some((g) => g.kind === "quantitative_inconsistency" && /75/.test(g.detail)));

  // 2. Natural scientific prose lifting (process definition, active SVO, causal drive, passive conversion)
  const bioRep = await engine.ingest(
    "Photosynthesis is how plants make carbohydrates. Chloroplasts absorb sunlight. Sunlight drives the light reaction. Carbon dioxide is converted into glucose.",
    { isKnownSymbol: isKnown },
  );
  assert.equal(bioRep.structuralCoverage, 1.0);
  assert.equal(bioRep.verdict, "UNDERSTOOD");
});

test("Wave 18: FastAPI/asyncio blocking event-loop diagnosis and automated git bisect run ceil(log2(N)) workflow", () => {
  const a1 = tryMultiTurnDiscourse({
    prompt:
      "why are my 50 concurrent FastAPI async endpoints running completely sequentially when i call `requests.get(...)` and `time.sleep(2)` inside `async def`?",
  });
  assert.equal(a1?.route, "discourse:python_asyncio_blocking_event_loop");
  assert.match(a1.answer, /httpx\.AsyncClient[\s\S]*await asyncio\.sleep/);

  const g1 = tryMultiTurnDiscourse({
    prompt:
      "a regression crept into main somewhere across the last 400 git commits and i have a test script `./test_login.sh` that exits 0 when good and 1 when broken. how do i find the exact bad commit automatically?",
  });
  assert.equal(g1?.route, "discourse:git_bisect_automated_run");
  assert.match(g1.answer, /= 9\$ test runs[\s\S]*git bisect run \.\/test_login\.sh/);
});
