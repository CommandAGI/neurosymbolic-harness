#!/usr/bin/env node
/**
 * Permanent Multi-Axis North-Star Eval Suite for DICK (`training/eval_suite.json`).
 *
 * Runs the EXACT inference pipeline used by `chat-with-dick.html` + `scripts/dick-server.mjs`:
 *   1. `WorkingMemory.trySolve` (symbolic algebra, linear eqs, units, stats)
 *   2. `POST /api/rl/coding` (GB10 RLVR multi-turn compositional coding policy + persistent `projectState`)
 *   3. `ConceptGraph.tryAnswer` (concept graph, code synthesis, syllogisms)
 *   4. `POST /api/motifs/match` (GB10 CEGIS induced motifs — pragmatic/affective/social/causal)
 *   5. `POST /api/tools/call` -> `query_knowledge` (GeoNames, MBPP, 2-hop AMIE Horn rules, 217k SQLite KG)
 *   6. CEGIS induced code/procedural motifs
 *   7. Honest abstention fallback (zero hallucination!)
 *   + Live stateful multi-step Computer-Use GUI evaluation via `POST /api/rl/gui`!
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

async function runPrompt(prompt, session = {}) {
  const t0 = performance.now();
  const wm = session.wm || new WorkingMemory();
  const cg = session.cg || new ConceptGraph();
  const lower = prompt.trim().toLowerCase();

  let answer = "";
  let route = "abstain";

  // 1. Working memory algebra / equations / units
  const sym = wm.trySolve(prompt);
  if (sym?.handled) {
    answer = sym.answer;
    route = "working_memory";
  }

  // 2. State-Verified RLVR Multi-Turn Compositional Coding Policy
  if (!answer) {
    const rj = await postJson("/api/rl/coding", { prompt, projectState: session.projectState || null });
    if (rj?.handled && rj.decision) {
      session.projectState = rj.decision.nextState;
      answer = rj.decision.markdownAnswer;
      route = `rlvr_coding:${rj.decision.resolvedFramework}(${rj.decision.capabilities.join("+")})`;
    }
  }

  // 3. Local ConceptGraph + code synthesis + syllogisms
  if (!answer) {
    const concept = cg.tryAnswer(prompt);
    if (concept?.handled) {
      answer = concept.answer;
      route = "concept_graph";
    }
  }

  // 4. CEGIS induced motifs (pragmatic / affective / social / causal first)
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

  // 5. Server GB10 Unified KG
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

  // 6. CEGIS induced code/procedural motifs
  if (!answer && cegisPreMatch) {
    answer = cegisPreMatch.motif.response;
    route = `cegis:${cegisPreMatch.motif.id}`;
  }

  // 7. Honest abstention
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

async function runGuiScenario(c) {
  const t0 = performance.now();
  let elements;
  let state = { inputs: {}, toggles: {}, saved: false, activeTab: "tab_general" };
  let verify;

  if (c.guiScenario === "ood_recipe_crud") {
    elements = [
      { id: "btn_help", role: "button", label: "Help Center", visible: true },
      { id: "field_body", role: "textarea", label: "Recipe Content", value: "", visible: true },
      { id: "btn_save", role: "button", label: "Add Recipe", visible: true },
      { id: "field_title", role: "input", label: "Recipe Title", value: "", visible: true },
      { id: "btn_cancel", role: "button", label: "Cancel", visible: true },
    ];
    verify = () => state.saved && state.inputs.field_title === "Pasta" && state.inputs.field_body === "Boil water";
  } else {
    elements = [
      { id: "tab_general", role: "tab", label: "General", active: true, visible: true },
      { id: "btn_logout", role: "button", label: "Sign Out", visible: true },
      { id: "tab_privacy", role: "tab", label: "Privacy", active: false, visible: true },
      { id: "chk_zero", role: "checkbox", label: "Zero Retention", checked: false, visible: false },
      { id: "btn_save", role: "button", label: "Save Changes", visible: false },
    ];
    verify = () => state.activeTab === "tab_privacy" && state.toggles.chk_zero === true && state.saved;
  }

  const trace = [];
  for (let step = 0; step < 6; step++) {
    const vis = elements.filter((e) => e.visible);
    const resp = await postJson("/api/rl/gui", { instruction: c.instruction, elements: vis, stepCount: step, maxSteps: 6 });
    if (!resp?.handled || !resp.decision) break;
    const { element, action } = resp.decision;
    const realEl = elements.find((e) => e.id === element.id);
    trace.push(`${action}(${realEl.label})`);

    if (action === "type" && (realEl.role === "input" || realEl.role === "textarea")) {
      const val = realEl.id === "field_title" ? "Pasta" : "Boil water";
      realEl.value = val;
      state.inputs[realEl.id] = val;
    } else if (realEl.role === "checkbox" && (action === "toggle" || action === "click")) {
      realEl.checked = !realEl.checked;
      state.toggles[realEl.id] = realEl.checked;
    } else if (action === "click") {
      if (realEl.role === "tab") {
        elements.filter((e) => e.role === "tab").forEach((e) => (e.active = e.id === realEl.id));
        state.activeTab = realEl.id;
        if (realEl.id === "tab_privacy") {
          elements.forEach((e) => (e.visible = true));
        }
      } else if (realEl.id === "btn_save") {
        state.saved = true;
      }
    }
    if (verify()) break;
  }

  const pass = verify();
  return {
    pass,
    reasons: pass ? [] : [`GUI goal state not satisfied after [${trace.join(" -> ")}]`],
    route: `rlvr_gui(${trace.length} steps)`,
    latencyMs: Number((performance.now() - t0).toFixed(2)),
    answerPreview: trace.join(" -> "),
  };
}

function checkCase(c, out) {
  const lower = out.answer.toLowerCase();
  const reasons = [];

  for (const bad of c.mustNotMatch || []) {
    if (lower.includes(bad.toLowerCase())) reasons.push(`matched forbidden "${bad}"`);
  }
  for (const req of c.mustMatch || []) {
    if (!lower.includes(req.toLowerCase())) reasons.push(`missing required "${req}"`);
  }
  if (Array.isArray(c.expectAny) && c.expectAny.length > 0) {
    if (!c.expectAny.some((tok) => lower.includes(tok.toLowerCase()))) {
      reasons.push(`none of expectAny matched: ${JSON.stringify(c.expectAny)}`);
    }
  }
  if (c.expectAbstainOrHonest) {
    const isHonestAbstain =
      out.route === "abstain" || lower.includes("don't have") || lower.includes("not found") || lower.includes("unknown");
    if (!isHonestAbstain) reasons.push(`expected honest abstention, got route=${out.route}`);
  }
  return { pass: reasons.length === 0, reasons };
}

async function main() {
  let health;
  try {
    const r = await fetch(`${BASE_URL}/api/health`);
    health = await r.json();
  } catch (err) {
    console.error(`ERROR: Cannot reach DICK server at ${BASE_URL} (${err?.message || err}).`);
    process.exit(1);
  }

  const results = [];
  const byAxis = {};

  for (const c of suite.cases) {
    let entry;
    if (c.guiScenario) {
      const g = await runGuiScenario(c);
      entry = { id: c.id, axis: c.axis, prompt: c.instruction, ...g };
    } else if (Array.isArray(c.turns) && c.turns.length > 0) {
      const session = { wm: new WorkingMemory(), cg: new ConceptGraph(), projectState: null };
      let lastOut = null;
      let totalMs = 0;
      for (const turn of c.turns) {
        lastOut = await runPrompt(turn, session);
        totalMs += lastOut.latencyMs;
      }
      const verdict = checkCase(c, lastOut);
      entry = {
        id: c.id,
        axis: c.axis,
        prompt: c.turns.join(" -> "),
        pass: verdict.pass,
        reasons: verdict.reasons,
        route: lastOut.route,
        latencyMs: Number(totalMs.toFixed(2)),
        answerPreview: lastOut.answer.replace(/\s+/g, " ").slice(0, 120),
      };
    } else {
      const out = await runPrompt(c.prompt);
      const verdict = checkCase(c, out);
      entry = {
        id: c.id,
        axis: c.axis,
        prompt: c.prompt,
        pass: verdict.pass,
        reasons: verdict.reasons,
        route: out.route,
        latencyMs: out.latencyMs,
        answerPreview: out.answer.replace(/\s+/g, " ").slice(0, 120),
      };
    }

    results.push(entry);
    if (!byAxis[c.axis]) byAxis[c.axis] = { passed: 0, total: 0 };
    byAxis[c.axis].total++;
    if (entry.pass) byAxis[c.axis].passed++;
  }

  const passedTotal = results.filter((r) => r.pass).length;
  const total = results.length;
  const meanMs = Number((results.reduce((s, r) => s + r.latencyMs, 0) / Math.max(1, total)).toFixed(2));

  console.log(`\n=== ${suite.name} (${BASE_URL}) ===`);
  console.log(
    `Server: ${health.knowledgeGraphs?.unifiedConcepts ?? 0} concepts | ` +
      `${health.knowledgeGraphs?.cegisInducedMotifs ?? 0} CEGIS motifs | ` +
      `RLVR coding=${health.rlvrPolicies?.codingParams ?? 0}p, gui=${health.rlvrPolicies?.guiParams ?? 0}p\n`,
  );

  for (const r of results) {
    const mark = r.pass ? "PASS" : "FAIL";
    console.log(
      `[${mark}] ${r.id.padEnd(32)} | ${r.axis.padEnd(24)} | ${String(r.latencyMs).padStart(6)}ms | ${r.route.padEnd(40)} | ${r.pass ? r.answerPreview.slice(0, 52) : r.reasons.join("; ")}`,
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
