#!/usr/bin/env node
/**
 * Permanent Multi-Axis North-Star Eval Suite for DICK (`training/eval_suite.json`).
 *
 * Runs the EXACT inference pipeline used by `chat-with-dick.html` + `scripts/dick-server.mjs`:
 *   1. `WorkingMemory.trySolve` (symbolic algebra, linear eqs, units, stats)
 *   2. `ConceptGraph.tryAnswer` (concept graph, framework-constrained code synthesis, syllogisms)
 *   3. `POST /api/motifs/match` (GB10 CEGIS induced motifs — pragmatic/affective/social/causal frames)
 *   4. `POST /api/tools/call` -> `query_knowledge` (GeoNames, MBPP, 2-hop AMIE Horn rules, 217k SQLite KG)
 *   5. CEGIS induced code/procedural motifs (when exact synthesizer + MBPP did not handle)
 *   6. Honest abstention fallback (zero hallucination!)
 *
 * Usage:
 *   node benchmarks/dick_eval_suite.mjs [--url http://127.0.0.1:4199]
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { ConceptGraph, WorkingMemory } from "../ts/dist/index.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(__dirname, "..");

const urlFlagIdx = process.argv.indexOf("--url");
const BASE_URL = (urlFlagIdx >= 0 && process.argv[urlFlagIdx + 1]) || process.env.DICK_URL || "http://127.0.0.1:4199";

const suite = JSON.parse(fs.readFileSync(path.join(root, "training/eval_suite.json"), "utf8"));

async function postJson(endpoint, payload) {
  const res = await fetch(`${BASE_URL}${endpoint}`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(payload),
  });
  return res.json();
}

async function runPrompt(prompt) {
  const t0 = performance.now();
  const wm = new WorkingMemory();
  const cg = new ConceptGraph();
  const lower = prompt.trim().toLowerCase();

  let answer = "";
  let route = "abstain";

  // 1. Working memory algebra / equations / units
  const sym = wm.trySolve(prompt);
  if (sym?.handled) {
    answer = sym.answer;
    route = "working_memory";
  }

  // 2. Local ConceptGraph + framework-constrained code synthesis + syllogisms
  if (!answer) {
    const concept = cg.tryAnswer(prompt);
    if (concept?.handled) {
      answer = concept.answer;
      route = "concept_graph";
    }
  }

  // 3. CEGIS induced motifs (pragmatic / affective / social / causal first)
  let cegisPreMatch = null;
  if (!answer && !/^(hi|hello|hey|yo|sup|what can you do|help)\b/i.test(lower)) {
    const mj = await postJson("/api/motifs/match", { prompt });
    if (mj?.matched && mj.hit) {
      cegisPreMatch = mj.hit;
      if (mj.hit.frame !== "code_synthesis" && mj.hit.frame !== "procedural_howto") {
        answer = mj.hit.motif.response;
        route = `cegis:${mj.hit.motif.id}`;
      }
    }
  }

  // 4. Server GB10 Unified KG (GeoNames, MBPP, 2-hop AMIE Horn rules, 217k SQLite concepts)
  if (
    !answer &&
    !/^(hi|hello|hey|yo|sup|what can you do|help)\b/i.test(lower) &&
    (/\b(population\s+of|distance\s+(?:from|between)|largest\s+cities|where\s+(?:is|are|do\s+you\s+find)|who\s+(?:is|was)|what\s+(?:is|are|was|can|does|causes)|tell\s+me\s+about|define|explain|used\s+for|made\s+of|opposite\s+of|antonym|python|function|script|code|write|implement)\b/i.test(lower) ||
      lower.split(/\s+/).length <= 3)
  ) {
    const ktc = await postJson("/api/tools/call", { tool: "query_knowledge", args: { query: prompt } });
    if (ktc?.ok && ktc.data?.answer) {
      answer = ktc.data.answer;
      route = `kg:${ktc.data.source}`;
    }
  }

  // 5. CEGIS induced code/procedural motifs
  if (!answer && cegisPreMatch) {
    answer = cegisPreMatch.motif.response;
    route = `cegis:${cegisPreMatch.motif.id}`;
  }

  // 6. Honest abstention
  if (!answer) {
    const mentioned = cg.extractMentionedConcepts(prompt, 5);
    if (mentioned.length > 0) {
      answer = mentioned.map((c) => `${c.name}: ${c.definition}`).join("\n");
      route = "concept_extract";
    } else {
      answer =
        "I don't have a motif or knowledge-graph entry for that yet. You can teach me with `remember that ... is ...`, ask `list tools`, or tell me to **spawn a computer** to work on it.";
      route = "abstain";
    }
  }

  return { answer, route, latencyMs: Number((performance.now() - t0).toFixed(2)) };
}

function checkCase(c, out) {
  const lower = out.answer.toLowerCase();
  const reasons = [];

  for (const bad of c.mustNotMatch || []) {
    if (lower.includes(bad.toLowerCase())) {
      reasons.push(`matched forbidden "${bad}"`);
    }
  }
  for (const req of c.mustMatch || []) {
    if (!lower.includes(req.toLowerCase())) {
      reasons.push(`missing required "${req}"`);
    }
  }
  if (Array.isArray(c.expectAny) && c.expectAny.length > 0) {
    const hit = c.expectAny.some((tok) => lower.includes(tok.toLowerCase()));
    if (!hit) {
      reasons.push(`none of expectAny matched: ${JSON.stringify(c.expectAny)}`);
    }
  }
  if (c.expectAbstainOrHonest) {
    const isHonestAbstain =
      out.route === "abstain" ||
      lower.includes("don't have") ||
      lower.includes("not found") ||
      lower.includes("unknown");
    if (!isHonestAbstain) {
      reasons.push(`expected honest abstention, got route=${out.route}`);
    }
  }
  return { pass: reasons.length === 0, reasons };
}

async function main() {
  // Verify server is reachable
  let health;
  try {
    const r = await fetch(`${BASE_URL}/api/health`);
    health = await r.json();
  } catch (err) {
    console.error(`ERROR: Cannot reach DICK server at ${BASE_URL} (${err?.message || err}). Start it with: node scripts/dick-server.mjs`);
    process.exit(1);
  }

  const results = [];
  const byAxis = {};

  for (const c of suite.cases) {
    const out = await runPrompt(c.prompt);
    const verdict = checkCase(c, out);
    results.push({
      id: c.id,
      axis: c.axis,
      prompt: c.prompt,
      pass: verdict.pass,
      reasons: verdict.reasons,
      route: out.route,
      latencyMs: out.latencyMs,
      answerPreview: out.answer.replace(/\s+/g, " ").slice(0, 120),
    });
    if (!byAxis[c.axis]) byAxis[c.axis] = { passed: 0, total: 0 };
    byAxis[c.axis].total++;
    if (verdict.pass) byAxis[c.axis].passed++;
  }

  const passedTotal = results.filter((r) => r.pass).length;
  const total = results.length;
  const meanMs = Number((results.reduce((s, r) => s + r.latencyMs, 0) / Math.max(1, total)).toFixed(2));

  console.log(`\n=== ${suite.name} (${BASE_URL}) ===`);
  console.log(
    `Server KG: ${health.knowledgeGraphs?.unifiedConcepts ?? 0} concepts | ` +
      `${health.knowledgeGraphs?.unifiedTriples ?? 0} triples | ` +
      `${health.knowledgeGraphs?.cegisInducedMotifs ?? 0} CEGIS motifs\n`,
  );

  for (const r of results) {
    const mark = r.pass ? "PASS" : "FAIL";
    console.log(
      `[${mark}] ${r.id.padEnd(26)} | ${r.axis.padEnd(24)} | ${String(r.latencyMs).padStart(6)}ms | ${r.route.padEnd(36)} | ${r.pass ? r.answerPreview.slice(0, 58) : r.reasons.join("; ")}`,
    );
  }

  console.log("\n--- Axis Summary ---");
  for (const [axis, st] of Object.entries(byAxis)) {
    const pct = ((st.passed / st.total) * 100).toFixed(1);
    console.log(`  ${axis.padEnd(26)} ${st.passed}/${st.total} (${pct}%)`);
  }
  console.log(`\nOVERALL: ${passedTotal}/${total} (${((passedTotal / total) * 100).toFixed(1)}%) | mean latency: ${meanMs} ms`);

  const report = {
    evaluatedAt: new Date().toISOString(),
    serverUrl: BASE_URL,
    overallPassed: passedTotal,
    overallTotal: total,
    passRate: Number((passedTotal / total).toFixed(4)),
    meanLatencyMs: meanMs,
    byAxis,
    results,
  };
  fs.writeFileSync(path.join(root, "demo/artifacts/dick_eval_report.json"), JSON.stringify(report, null, 2));

  if (passedTotal < total) {
    process.exit(1);
  }
}

main();
