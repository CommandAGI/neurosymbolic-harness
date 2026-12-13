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
import { ConceptGraph, WorkingMemory, resolveTopicCoreference } from "../ts/dist/index.js";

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

  // 1b. Live Discourse Teaching ("NN means neural network", "ZQX means quantum flux capacitor")
  if (!answer) {
    const lj = await postJson("/api/discourse/learn", { text: prompt });
    if (lj?.taught) {
      answer = lj.reply;
      route = `discourse_learn:${lj.entry.term}`;
    }
  }

  // 1c. Unified Neurosymbolic Cognitive Kernel (TMS Belief Revision + Pearl 3-Rung SCM + Defeasible Logic)
  if (!answer) {
    if (!session.chatId) session.chatId = `eval-${Math.random().toString(36).slice(2, 8)}`;
    const cj = await postJson("/api/cognitive/turn", {
      chatId: session.chatId,
      prompt,
      mode: "symbolic",
      activations: session.activations || [],
      beliefs: session.beliefs || [],
    });
    if (Array.isArray(cj?.activations)) session.activations = cj.activations;
    if (Array.isArray(cj?.beliefs)) session.beliefs = cj.beliefs;
    if (cj?.handled && cj.answer) {
      answer = cj.answer;
      route = `cognitive:${cj.strategy}`;
    }
  }

  // 2. State-Verified RLVR v3 + Fuzzy Symbol-Grounded Program IR (Electron Desktop + 14 Web/ML/Systems Stacks)
  if (!answer) {
    const rj = await postJson("/api/rl/coding", {
      prompt,
      projectState: session.projectState || null,
      activeTopic: session.activeTopic || null,
    });
    if (rj?.handled && rj.decision) {
      if (rj.abstained) {
        answer = rj.decision.markdownAnswer;
        route = "abstain";
      } else {
        session.projectState = rj.decision.nextState;
        session.activeTopic = rj.decision.resolvedFramework;
        answer = rj.decision.markdownAnswer;
        route = `rlvr_coding:${rj.decision.resolvedFramework}(${rj.decision.capabilities.join("+")})`;
      }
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

  // 5. Server GB10 Unified KG + Acronyms + Concept Comparator + Coreference
  let kgQ = prompt;
  if (!answer && session.activeTopic && /\bit\b/i.test(lower)) {
    const cr = resolveTopicCoreference(prompt, session.activeTopic, Boolean(session.projectState?.framework && session.projectState.framework !== "none"));
    if (cr.replaced) kgQ = cr.resolved;
  }
  const kgLo = kgQ.toLowerCase();
  if (
    !answer &&
    !/^(hi|hello|hey|yo|sup|what can you do|help)\b/i.test(kgLo) &&
    (/\b(population\s+of|distance\s+(?:from|between)|largest\s+cities|where\s+(?:is|are|do\s+you\s+find)|who\s+(?:is|was)|what(?:'s|s|\s+is|\s+are|\s+was|\s+can|\s+does|\s+causes)|do\s+you\s+know|have\s+you\s+heard|stand\s+for|difference\s+between|compare|versus|\bvs\.?\b|how\s+(?:does|do)\s+.+\s+work|tell\s+me\s+about|define|explain|used\s+for|made\s+of|opposite\s+of|antonym|python|function|script|code|write|implement)\b/i.test(kgLo) ||
      kgLo.split(/\s+/).length <= 3)
  ) {
    if (!session.chatId) session.chatId = `eval-${Math.random().toString(36).slice(2, 8)}`;
    const ktc = await postJson("/api/tools/call", {
      tool: "query_knowledge",
      args: { query: kgQ, chatId: session.chatId, activations: session.activations || [] },
    });
    if (ktc?.ok && ktc.data?.answer) {
      if (ktc.data.concept && typeof ktc.data.concept === "string") session.activeTopic = ktc.data.concept;
      if (Array.isArray(ktc.data.activations)) session.activations = ktc.data.activations;
      answer = ktc.data.answer;
      route = `kg:${ktc.data.source}`;
    }
  }

  // 6. CEGIS induced code/procedural motifs
  if (!answer && cegisPreMatch) {
    answer = cegisPreMatch.motif.response;
    route = `cegis:${cegisPreMatch.motif.id}`;
  }

  // 6b. Parallel Best-of-N DICK-NS-LM + 7-Verifier System-2 Ensemble
  if (!answer && !/^(hi|hello|hey|yo|sup|good\s+(morning|afternoon|evening)|what can you do|help)\b/i.test(lower)) {
    if (!session.chatId) session.chatId = `eval-${Math.random().toString(36).slice(2, 8)}`;
    const nj = await postJson("/api/cognitive/turn", {
      chatId: session.chatId,
      prompt,
      mode: "nslm",
      activations: session.activations || [],
    });
    if (nj?.handled && nj.answer) {
      if (Array.isArray(nj.activations)) session.activations = nj.activations;
      answer = nj.answer;
      route = `verified:${nj.verification?.winnerSource || nj.strategy}`;
    }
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
  let state = { inputs: {}, toggles: {}, clicked: new Set(), activeTab: "tab_general", activeIcon: "" };
  let verify;

  if (c.guiScenario === "ood_recipe_crud") {
    elements = [
      { id: "btn_help", role: "button", label: "Help Center", visible: true },
      { id: "field_body", role: "textarea", label: "Recipe Content", value: "", visible: true },
      { id: "btn_save", role: "button", label: "Add Recipe", visible: true },
      { id: "field_title", role: "input", label: "Recipe Title", value: "", visible: true },
      { id: "btn_cancel", role: "button", label: "Cancel", visible: true },
    ];
    verify = () => state.clicked.has("btn_save") && state.inputs.field_title === "Pasta" && state.inputs.field_body === "Boil water";
  } else if (c.guiScenario === "ood_privacy_settings") {
    elements = [
      { id: "tab_general", role: "tab", label: "General", active: true, visible: true },
      { id: "btn_logout", role: "button", label: "Sign Out", visible: true },
      { id: "tab_privacy", role: "tab", label: "Privacy", active: false, visible: true },
      { id: "chk_zero", role: "checkbox", label: "Zero Retention", checked: false, visible: false },
      { id: "btn_save", role: "button", label: "Save Changes", visible: false },
    ];
    verify = () => state.activeTab === "tab_privacy" && state.toggles.chk_zero === true && state.clicked.has("btn_save");
  } else if (c.guiScenario === "ood_modal_purge") {
    elements = [
      { id: "btn_cancel", role: "button", label: "Cancel", visible: true },
      { id: "btn_purge", role: "button", label: "Purge Cache", visible: true },
      { id: "chk_risk", role: "checkbox", label: "Understand Risk", checked: false, visible: false },
      { id: "btn_confirm", role: "button", label: "Confirm Action", visible: false },
    ];
    verify = () => state.clicked.has("btn_purge") && state.toggles.chk_risk === true && state.clicked.has("btn_confirm");
  } else {
    elements = [
      { id: "btn_help", role: "button", label: "Help Docs", visible: true },
      { id: "icon_shell", role: "icon", label: "Shell Console", active: false, visible: true },
      { id: "in_cmd", role: "input", label: "Command Input", value: "", visible: false },
      { id: "btn_run", role: "button", label: "Run Command", visible: false },
    ];
    verify = () => state.activeIcon === "icon_shell" && state.inputs.in_cmd === "pytest" && state.clicked.has("btn_run");
  }

  const trace = [];
  for (let step = 0; step < 8; step++) {
    const vis = elements.filter((e) => e.visible).map((e) => ({ ...e, clicked: state.clicked.has(e.id) }));
    const resp = await postJson("/api/rl/gui", { instruction: c.instruction, elements: vis, stepCount: step, maxSteps: 9 });
    if (!resp?.handled || !resp.decision) break;
    const { element, action } = resp.decision;
    const realEl = elements.find((e) => e.id === element.id);
    trace.push(`${action}(${realEl.label})`);

    if (action === "type" && (realEl.role === "input" || realEl.role === "textarea")) {
      const val = realEl.id === "field_title" ? "Pasta" : realEl.id === "in_cmd" ? "pytest" : "Boil water";
      realEl.value = val;
      state.inputs[realEl.id] = val;
    } else if (realEl.role === "checkbox" && (action === "toggle" || action === "click")) {
      realEl.checked = !realEl.checked;
      state.toggles[realEl.id] = realEl.checked;
    } else if (action === "click") {
      if (realEl.role === "tab") {
        elements.filter((e) => e.role === "tab").forEach((e) => (e.active = e.id === realEl.id));
        state.activeTab = realEl.id;
        if (realEl.id === "tab_privacy") elements.forEach((e) => (e.visible = true));
      } else if (realEl.role === "icon") {
        realEl.active = true;
        state.activeIcon = realEl.id;
        if (realEl.id === "icon_shell") elements.forEach((e) => (e.visible = true));
      } else if (realEl.role === "button") {
        if (realEl.id === "btn_purge") {
          state.clicked.add(realEl.id);
          elements.forEach((e) => (e.visible = true));
        } else {
          // Strict causal temporal order: terminal save/confirm/run button ONLY commits if preconditions are ALREADY met!
          const ready =
            (c.guiScenario === "ood_recipe_crud" && state.inputs.field_title === "Pasta" && state.inputs.field_body === "Boil water") ||
            (c.guiScenario === "ood_privacy_settings" && state.activeTab === "tab_privacy" && state.toggles.chk_zero === true) ||
            (c.guiScenario === "ood_modal_purge" && state.clicked.has("btn_purge") && state.toggles.chk_risk === true) ||
            (c.guiScenario === "ood_terminal_cmd" && state.activeIcon === "icon_shell" && state.inputs.in_cmd === "pytest");
          if (ready) state.clicked.add(realEl.id);
        }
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
    if (c.toolCheck) {
      const t0 = performance.now();
      let pass = false;
      let preview = "";
      let route = `tool:${c.toolCheck}`;
      if (c.toolCheck === "verify_code_py") {
        const r = await postJson("/api/tools/call", { tool: "verify_code", args: { language: "python", code: "print(sum(i*i for i in range(1, 6)))" } });
        pass = Boolean(r?.ok && String(r.data?.stdout || "").trim() === "55");
        preview = `stdout=${String(r.data?.stdout || r.error).trim()}`;
      } else if (c.toolCheck === "verify_code_js") {
        const r = await postJson("/api/tools/call", { tool: "verify_code", args: { language: "javascript", code: "console.log([1,2,3,4].reduce((a,b)=>a+b,0));" } });
        pass = Boolean(r?.ok && String(r.data?.stdout || "").trim() === "10");
        preview = `stdout=${String(r.data?.stdout || r.error).trim()}`;
      } else if (c.toolCheck === "semantics_v2_fastapi") {
        const r = await fetch(`${BASE_URL}/api/semantics?q=fastapi`).then((x) => x.json());
        const words = (r.nearest || []).map((x) => x.word);
        pass = words.includes("pydantic") && words.includes("uvicorn");
        preview = `v${r.version} nearest=[${words.slice(0, 5).join(", ")}]`;
      } else if (c.toolCheck === "nslm_live_c_int8") {
        const r = await postJson("/api/nslm/generate", {
          context: "",
          prompt: "write a python function to reverse a string",
          maxNew: 48,
          temperature: 0.1,
          topK: 10,
        });
        pass = Boolean(r?.ok && /def\s+\w+/.test(r.text || "") && r.tokensGenerated > 4);
        preview = `${r.tokPerSec ?? 0} tok/s | ${(r.text || r.error || "").replace(/\s+/g, " ").slice(0, 56)}`;
      } else if (c.toolCheck === "parallel_verifiers_api") {
        const r = await postJson("/api/verify", {
          prompt: "when did george washington die",
          candidates: [
            { source: "bad_temp", text: "A small cube with 1.2% of the total temperature." },
            { source: "bad_year", text: "George Washington died in 2013 at Marie Lake." },
            { source: "good_fact", text: "George Washington died on December 14, 1799." },
          ],
        });
        const rep = r?.report;
        pass = Boolean(
          rep?.accepted &&
            rep?.winner?.source === "good_fact" &&
            rep.candidates.find((x) => x.source === "bad_temp")?.passedCritical === false &&
            rep.candidates.find((x) => x.source === "bad_year")?.passedCritical === false,
        );
        preview = rep?.summaryLine || JSON.stringify(r).slice(0, 60);
      } else if (c.toolCheck === "studio_cad_collab") {
        const cr = await postJson("/api/tools/call", { tool: "create_cad_file", args: { name: "Eval Gearbox", spec: "gearbox" } });
        const docId = cr?.data?.doc?.id;
        const beforeParts = cr?.data?.doc?.data?.parts?.length || 0;
        const ed = docId ? await postJson("/api/tools/call", { tool: "edit_studio_document", args: { docId, instruction: "add a cyan gear" } }) : null;
        const del = docId ? await postJson("/api/tools/call", { tool: "delete_studio_document", args: { docId } }) : null;
        pass = Boolean(cr?.ok && ed?.ok && del?.ok && ed.data.doc.data.parts.length === beforeParts + 1 && ed.data.doc.data.sourceTsx.includes("<Gear "));
        preview = `cad parts ${beforeParts}->${ed?.data?.doc?.data?.parts?.length ?? 0}, v${ed?.data?.doc?.version ?? 0}, deleted=${Boolean(del?.ok)}`;
      } else if (c.toolCheck === "studio_music_daw") {
        const cr = await postJson("/api/tools/call", { tool: "create_music_project", args: { title: "Eval Synthwave", spec: "128 bpm" } });
        const docId = cr?.data?.doc?.id;
        const ed = docId ? await postJson("/api/tools/call", { tool: "edit_studio_document", args: { docId, instruction: "set tempo to 144 bpm" } }) : null;
        const del = docId ? await postJson("/api/tools/call", { tool: "delete_studio_document", args: { docId } }) : null;
        pass = Boolean(cr?.ok && ed?.ok && del?.ok && cr.data.doc.data.bpm === 128 && ed.data.doc.data.bpm === 144);
        preview = `daw bpm ${cr?.data?.doc?.data?.bpm}->${ed?.data?.doc?.data?.bpm}, tracks=${ed?.data?.doc?.data?.tracks?.length ?? 0}`;
      } else if (c.toolCheck === "studio_video_timeline") {
        const cr = await postJson("/api/tools/call", { tool: "create_video_project", args: { title: "Eval Launch Video" } });
        const docId = cr?.data?.doc?.id;
        const prevDur = cr?.data?.doc?.data?.durationSec || 0;
        const ed = docId ? await postJson("/api/tools/call", { tool: "edit_studio_document", args: { docId, instruction: 'add clip saying "Zero Cloud APIs"' } }) : null;
        const del = docId ? await postJson("/api/tools/call", { tool: "delete_studio_document", args: { docId } }) : null;
        pass = Boolean(cr?.ok && ed?.ok && del?.ok && ed.data.doc.data.durationSec === prevDur + 3);
        preview = `video dur ${prevDur}s->${ed?.data?.doc?.data?.durationSec ?? 0}s, clips=${ed?.data?.doc?.data?.clips?.length ?? 0}`;
      } else if (c.toolCheck === "studio_world_robot_sim") {
        const cr = await postJson("/api/tools/call", { tool: "create_3d_world", args: { title: "Eval Robotics World" } });
        const docId = cr?.data?.doc?.id;
        const prevEnts = cr?.data?.doc?.data?.entities?.length || 0;
        const ed = docId ? await postJson("/api/tools/call", { tool: "spawn_sim_robot", args: { docId, robotModel: "DeskAssistant-002" } }) : null;
        const del = docId ? await postJson("/api/tools/call", { tool: "delete_studio_document", args: { docId } }) : null;
        pass = Boolean(cr?.ok && ed?.ok && del?.ok && ed.data.doc.data.entities.length === prevEnts + 1);
        preview = `3d-world entities ${prevEnts}->${ed?.data?.doc?.data?.entities?.length ?? 0}`;
      } else if (c.toolCheck === "workspace_blank_and_agent") {
        const cid = `eval-ws-${Date.now().toString(36)}`;
        const b3d = await postJson(`/api/workspaces/${cid}/blank`, { kind: "3d" });
        const bvse = await postJson(`/api/workspaces/${cid}/blank`, { kind: "vse" });
        const t1 = await postJson(`/api/workspaces/${cid}/agent-turn`, {
          activeFile: b3d?.file?.path,
          prompt: "Add a pedestal with a cyan sphere and halo ring, and document the parts in notes.md",
        });
        const t2 = await postJson(`/api/workspaces/${cid}/agent-turn`, {
          activeFile: bvse?.file?.path,
          prompt: 'Add a 3s title clip "Hello Glass" starting at 0s',
        });
        const f3d = await fetch(`${BASE_URL}/api/workspaces/${cid}/file?path=${encodeURIComponent(b3d?.file?.path || "scene.3d.tsx")}`).then((x) => x.json());
        pass = Boolean(b3d?.ok && bvse?.ok && t1?.handled && t2?.handled && /<sphere\b/i.test(f3d?.content || "") && (t1.touchedFiles || []).includes("notes.md"));
        preview = `files=${(t2?.files || []).length}, touched=[${(t1?.touchedFiles || []).join(",")}]`;
      } else if (c.toolCheck === "workspace_write_run_py") {
        const cid = `eval-py-${Date.now().toString(36)}`;
        const r = await postJson(`/api/workspaces/${cid}/agent-turn`, { prompt: "Write a prime sieve in sieve.py" });
        pass = Boolean(r?.handled && String(r.answer || "").includes("Found 25 primes <= 100"));
        preview = String(r?.answer || "").replace(/\s+/g, " ").slice(0, 64);
      } else if (c.toolCheck === "general_usability_suite") {
        const cid = `eval-gen-${Date.now().toString(36)}`;
        const q1 = await postJson("/api/cognitive/turn", { chatId: cid, prompt: "what is the average temperature of a warm cup of coffee?" });
        const q2 = await postJson("/api/cognitive/turn", { chatId: cid, prompt: "how about we have a chat" });
        const q3 = await postJson("/api/cognitive/turn", { chatId: cid, prompt: "if i have $50,000 saved and spend $4,200 per month, how many months of runway do i have?" });
        const q4 = await postJson("/api/cognitive/turn", { chatId: cid, prompt: "summarize this: Our Q3 revenue rose 18% to $2.4M driven by enterprise renewals, though cloud GPU costs grew 32%." });
        pass = Boolean(
          q1?.handled && /130|155|175/.test(q1.answer || "") &&
          q2?.handled && /mind|chat|here/i.test(q2.answer || "") &&
          q3?.handled && /11\.90/.test(q3.answer || "") &&
          q4?.handled && /\$2\.4M/.test(q4.answer || "") && /32%/.test(q4.answer || ""),
        );
        preview = `4/4 everyday checks: coffee=${Boolean(q1?.handled)} chat=${Boolean(q2?.handled)} runway=${Boolean(q3?.handled)} sum=${Boolean(q4?.handled)}`;
      } else if (c.toolCheck === "subagent_mission_team") {
        const cid = `eval-sub-${Date.now().toString(36)}`;
        const r = await postJson("/api/cognitive/turn", {
          chatId: cid,
          prompt: "can you help me start a robotics hardware business and spin up background agents to plan it?",
        });
        await new Promise((res) => setTimeout(res, 150));
        const st = await fetch(`${BASE_URL}/api/workspaces/${cid}/subagents`).then((x) => x.json());
        pass = Boolean(r?.handled && Array.isArray(r?.mission?.agents) && r.mission.agents.length === 4 && (st?.subagents || []).length === 4);
        preview = `spawned=${r?.mission?.agents?.length ?? 0}, domain=${r?.mission?.domain ?? "none"}`;
      }
      entry = {
        id: c.id,
        axis: c.axis,
        prompt: c.toolCheck,
        pass,
        reasons: pass ? [] : [`${c.toolCheck} failed: ${preview}`],
        route,
        latencyMs: Number((performance.now() - t0).toFixed(2)),
        answerPreview: preview,
      };
    } else if (c.guiScenario) {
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
