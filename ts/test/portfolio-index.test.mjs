import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(__dirname, "../..");

test("Cross-portfolio symbolic & neurosymbolic research index, compounded lessons, and catalog tracks validate cleanly", () => {
  const atlasPath = path.join(root, "research/references/PORTFOLIO_INDEX.md");
  const jsonlPath = path.join(root, "research/references/portfolio_index.jsonl");
  const lessonsPath = path.join(root, "research/LESSONS.md");
  const catalogPath = path.join(root, "research/techniques/CATALOG.md");
  const studyIndexPath = path.join(root, "research/index.jsonl");

  assert.ok(fs.existsSync(atlasPath), "PORTFOLIO_INDEX.md must exist");
  assert.ok(fs.existsSync(jsonlPath), "portfolio_index.jsonl must exist");

  const atlasText = fs.readFileSync(atlasPath, "utf8");
  for (const pillar of ["Pillar P1", "Pillar P2", "Pillar P3", "Pillar P4", "Pillar P5", "Pillar P6", "Pillar P7", "Pillar P8"]) {
    assert.ok(atlasText.includes(pillar), `PORTFOLIO_INDEX.md missing ${pillar}`);
  }

  const lines = fs
    .readFileSync(jsonlPath, "utf8")
    .split("\n")
    .map((l) => l.trim())
    .filter(Boolean);

  assert.ok(lines.length >= 59, `Expected >= 59 indexed portfolio works, got ${lines.length}`);

  const ids = new Set();
  const pillars = new Set();
  const owners = new Set();
  const requiredKeys = [
    "id",
    "pillar",
    "title",
    "owner",
    "repo_or_url",
    "year",
    "visibility",
    "primitives",
    "key_finding",
    "negative_or_boundary_finding",
    "dick_track",
    "dick_integration_hypothesis",
  ];

  for (const line of lines) {
    const rec = JSON.parse(line);
    for (const k of requiredKeys) {
      assert.ok(rec[k] !== undefined && rec[k] !== null && rec[k] !== "", `Record ${rec.id} missing required key ${k}`);
    }
    assert.ok(!ids.has(rec.id), `Duplicate portfolio record id: ${rec.id}`);
    ids.add(rec.id);
    pillars.add(rec.pillar);
    owners.add(rec.owner);
    assert.ok(Array.isArray(rec.primitives) && rec.primitives.length >= 2, `Record ${rec.id} must declare >=2 primitives`);
    assert.match(rec.dick_track, /^T[1-6](,T[1-6])*$/, `Record ${rec.id} has invalid dick_track ${rec.dick_track}`);
  }

  for (const p of ["P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8"]) {
    assert.ok(pillars.has(p), `Missing pillar ${p} in portfolio_index.jsonl`);
  }
  for (const expectedOwner of ["TensaCo", "CommandAGI", "ComputaCo", "Super-Cognition-Labs", "Limboid", "BrainChainAI", "ExocortexAI", "JacobFV"]) {
    assert.ok(owners.has(expectedOwner), `Missing org/owner ${expectedOwner} in portfolio_index.jsonl`);
  }

  const lessonsText = fs.readFileSync(lessonsPath, "utf8");
  for (const lessonId of ["## L08", "## L09", "## L10", "## L11", "## L12", "## L13", "## L14", "## L15"]) {
    assert.ok(lessonsText.includes(lessonId), `LESSONS.md missing compounded lesson ${lessonId}`);
  }

  const catalogText = fs.readFileSync(catalogPath, "utf8");
  for (const arm of [
    "T1.alg2_structural_bias",
    "T1.bsbr_esgs",
    "T2.eggroll_hybrid_es",
    "T3.tcn_typed_crystallizer",
    "T4.aperture_belief_sourcing",
    "T5.rsi_verifier_ratchet",
    "T6.jev_and_lazy_world",
  ]) {
    assert.ok(catalogText.includes(arm), `CATALOG.md missing portfolio-harvested arm ${arm}`);
  }

  const studyLines = fs
    .readFileSync(studyIndexPath, "utf8")
    .split("\n")
    .map((l) => l.trim())
    .filter(Boolean)
    .map((l) => JSON.parse(l));
  assert.ok(
    studyLines.some((s) => s.id === "STUDY-20261220-CROSS-PORTFOLIO-NEUROSYMBOLIC-INDEX"),
    "research/index.jsonl missing STUDY-20261220-CROSS-PORTFOLIO-NEUROSYMBOLIC-INDEX",
  );
});
