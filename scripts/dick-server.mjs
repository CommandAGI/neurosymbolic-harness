#!/usr/bin/env node
/**
 * Local persistent server for Chat with DICK (`http://127.0.0.1:4199`).
 *
 * Features:
 *   1. Serves `demo/chat-with-dick.html` with `Cache-Control: no-store`.
 *   2. Persists chat transcripts, tool calls, and active computer sessions to
 *      gitignored `demo/.dick-state.json` so refreshing never loses chats and
 *      agents/developers can inspect `GET /api/chats` directly to iterate.
 *   3. Exports chats cleanly as JSON or Markdown (`GET /api/chats/:id/export`).
 *   4. Executes uniform resource tool calls (`POST /api/tools/call`):
 *        - `spawn_computer`, `act_computer`, `screenshot_computer`,
 *          `list_computers`, `list_computer_templates`, `terminate_computer`
 *          against real ComputaCo VMs (`https://computaco.ai/v1`), auto-provisioning
 *          an API key into gitignored `demo/.dick-config.json` if none is configured.
 *        - Extensible CommandAGI resource tools (`create_cad_file`, `create_simulation`,
 *          `spawn_sim_robot`, `create_sim_company`).
 */
import crypto from "node:crypto";
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  ComputaCoClient,
  ToolRegistry,
  createVariant,
  registerCommandAgiResourceStubs,
} from "../ts/dist/index.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(__dirname, "..");
const htmlPath = path.join(root, "demo/chat-with-dick.html");
const statePath = path.join(root, "demo/.dick-state.json");
const configPath = path.join(root, "demo/.dick-config.json");

const PORT = Number(process.env.PORT || 4199);
const HOST = process.env.HOST || "127.0.0.1";

// ─── Persistent State & Config ───────────────────────────────────────────────

function readJsonSafe(p, fallback) {
  try {
    if (!fs.existsSync(p)) return fallback;
    return JSON.parse(fs.readFileSync(p, "utf8"));
  } catch {
    return fallback;
  }
}

function writeJsonAtomic(p, data) {
  const tmp = `${p}.tmp`;
  fs.writeFileSync(tmp, JSON.stringify(data, null, 2), "utf8");
  fs.renameSync(tmp, p);
}

let state = readJsonSafe(statePath, {
  chats: [{ id: 1, title: "New chat", createdAt: new Date().toISOString(), messages: [] }],
  activeChatId: 1,
  computers: [], // Persisted ComputaCoVmSession[]
  updatedAt: new Date().toISOString(),
});
if (!Array.isArray(state.chats) || state.chats.length === 0) {
  state.chats = [{ id: 1, title: "New chat", createdAt: new Date().toISOString(), messages: [] }];
  state.activeChatId = 1;
}
if (!Array.isArray(state.computers)) state.computers = [];

function saveState() {
  state.updatedAt = new Date().toISOString();
  writeJsonAtomic(statePath, state);
}

let config = readJsonSafe(configPath, {
  computacoBaseUrl: process.env.COMPUTACO_BASE_URL || "https://computaco.ai",
  computacoApiKey: process.env.COMPUTACO_API_KEY || process.env.CW_API_KEY || "",
});
if (process.env.COMPUTACO_BASE_URL) config.computacoBaseUrl = process.env.COMPUTACO_BASE_URL;
if (process.env.COMPUTACO_API_KEY || process.env.CW_API_KEY) {
  config.computacoApiKey = process.env.COMPUTACO_API_KEY || process.env.CW_API_KEY;
}

/**
 * Ensure a working ComputaCo API key exists. If none is configured via env or
 * `demo/.dick-config.json`, automatically provision an account + API key on
 * `computacoBaseUrl` (open signup) and save privately in gitignored `.dick-config.json`.
 */
async function ensureComputaCoClient() {
  const baseUrl = (config.computacoBaseUrl || "https://computaco.ai").replace(/\/$/, "");
  if (!config.computacoApiKey) {
    const username = `dick-${Date.now().toString(36)}-${crypto.randomBytes(3).toString("hex")}`;
    const password = crypto.randomBytes(18).toString("base64url");
    const signupRes = await fetch(`${baseUrl}/v1/auth/signup`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ username, password }),
    });
    if (!signupRes.ok) {
      const errText = await signupRes.text();
      throw new Error(`ComputaCo auto-provision failed (${signupRes.status}): ${errText.slice(0, 200)}`);
    }
    const setCookie = signupRes.headers.get("set-cookie") || "";
    const cookie = setCookie.split(";")[0];
    const keyRes = await fetch(`${baseUrl}/v1/keys`, {
      method: "POST",
      headers: { "content-type": "application/json", cookie },
      body: JSON.stringify({ name: "dick-local-server" }),
    });
    if (!keyRes.ok) {
      const errText = await keyRes.text();
      throw new Error(`ComputaCo key creation failed (${keyRes.status}): ${errText.slice(0, 200)}`);
    }
    const keyJson = await keyRes.json();
    config.computacoApiKey = keyJson.key;
    config.computacoUsername = username;
    writeJsonAtomic(configPath, config);
  }
  return new ComputaCoClient({ baseUrl, apiKey: config.computacoApiKey });
}

// ─── Unified Resource Tool Registry ──────────────────────────────────────────

const serverHarnesses = {
  small: createVariant("small"),
  medium: createVariant("medium"),
  large: createVariant("large"),
};

function findComputer(computerId) {
  if (computerId) {
    return state.computers.find((c) => c.environmentId === computerId || c.name === computerId) || null;
  }
  return state.computers[state.computers.length - 1] || null;
}

const registry = new ToolRegistry();

registry.register({
  name: "spawn_computer",
  category: "compute",
  description: "Spin up a new live ComputaCo virtual machine / environment on demand and capture its initial screen.",
  parameters: {
    template: { type: "string", description: "ComputaCo VM template (default: agent-desktop)" },
    name: { type: "string", description: "Optional computer name" },
    place: { type: "string", description: "Optional placement tier (lightning or heavy)" },
  },
  async execute(args) {
    const cc = await ensureComputaCoClient();
    const vm = await cc.spinUpVm({
      template: typeof args.template === "string" && args.template ? args.template : "agent-desktop",
      name: typeof args.name === "string" && args.name ? args.name : undefined,
      place: typeof args.place === "string" && args.place ? args.place : undefined,
    });
    state.computers.push(vm);
    saveState();

    let imageBase64;
    try {
      const png = await cc.renderScreen(vm);
      imageBase64 = Buffer.from(png).toString("base64");
    } catch {}

    return {
      ok: true,
      tool: "spawn_computer",
      args,
      data: {
        computerId: vm.environmentId,
        name: vm.name,
        template: vm.template,
        place: vm.place,
        bootMs: vm.bootMs ?? null,
      },
      imageBase64,
      imageMimeType: imageBase64 ? "image/png" : undefined,
      durationMs: 0,
    };
  },
});

registry.register({
  name: "act_computer",
  category: "compute",
  description: "Observe a running ComputaCo computer's live UX scene, run the neurosymbolic harness on an instruction, execute pointer/keyboard actions, and return the updated screen.",
  parameters: {
    instruction: { type: "string", description: "Action instruction (e.g. 'Click Text Editor', 'Type \"hello\"')", required: true },
    computerId: { type: "string", description: "Optional computer ID (defaults to most recently spawned computer)" },
    variant: { type: "string", description: "Harness variant: small | medium | large" },
  },
  async execute(args) {
    const cc = await ensureComputaCoClient();
    let vm = findComputer(args.computerId);
    if (!vm) {
      // Auto-spawn a computer on demand if none exists yet!
      vm = await cc.spinUpVm({ template: "agent-desktop" });
      state.computers.push(vm);
      saveState();
    }
    const vName = args.variant === "small" || args.variant === "medium" ? args.variant : "large";
    const res = await cc.actWithHarness(vm, serverHarnesses[vName], String(args.instruction || ""));
    const imageBase64 = res.screenshotPng ? Buffer.from(res.screenshotPng).toString("base64") : undefined;
    return {
      ok: true,
      tool: "act_computer",
      args,
      data: {
        computerId: vm.environmentId,
        template: vm.template,
        place: vm.place,
        sceneElementCount: res.sceneElementCount,
        matchedMotif: res.decision.output?.motifName ?? null,
        executedActions: res.executedActions,
        outcomes: res.outcomes,
      },
      imageBase64,
      imageMimeType: imageBase64 ? "image/png" : undefined,
      durationMs: 0,
    };
  },
});

registry.register({
  name: "screenshot_computer",
  category: "compute",
  description: "Render the live PNG screen of a running ComputaCo computer.",
  parameters: {
    computerId: { type: "string", description: "Optional computer ID (defaults to latest active computer)" },
  },
  async execute(args) {
    const cc = await ensureComputaCoClient();
    const vm = findComputer(args.computerId);
    if (!vm) {
      return { ok: false, tool: "screenshot_computer", args, error: "No active computer found. Spawn one first.", durationMs: 0 };
    }
    const png = await cc.renderScreen(vm);
    return {
      ok: true,
      tool: "screenshot_computer",
      args,
      data: { computerId: vm.environmentId, template: vm.template, place: vm.place, bytes: png.byteLength },
      imageBase64: Buffer.from(png).toString("base64"),
      imageMimeType: "image/png",
      durationMs: 0,
    };
  },
});

registry.register({
  name: "list_computers",
  category: "compute",
  description: "List running ComputaCo computers/environments.",
  parameters: {},
  async execute(args) {
    const cc = await ensureComputaCoClient();
    let remote = [];
    try {
      remote = await cc.listEnvironments();
    } catch {}
    return {
      ok: true,
      tool: "list_computers",
      args,
      data: {
        activeLocalSessions: state.computers.map((c) => ({
          computerId: c.environmentId,
          name: c.name,
          template: c.template,
          place: c.place,
        })),
        remoteEnvironments: remote,
      },
      durationMs: 0,
    };
  },
});

registry.register({
  name: "list_computer_templates",
  category: "compute",
  description: "List available ComputaCo VM templates.",
  parameters: {},
  async execute(args) {
    const cc = await ensureComputaCoClient();
    const templates = await cc.listTemplates();
    return { ok: true, tool: "list_computer_templates", args, data: { count: templates.length, templates }, durationMs: 0 };
  },
});

registry.register({
  name: "terminate_computer",
  category: "compute",
  description: "Terminate and delete a running ComputaCo computer/environment.",
  parameters: {
    computerId: { type: "string", description: "Optional computer ID (defaults to latest active computer; pass 'all' to terminate all)" },
  },
  async execute(args) {
    const cc = await ensureComputaCoClient();
    if (args.computerId === "all") {
      const ids = state.computers.map((c) => c.environmentId);
      for (const c of state.computers) {
        try {
          await cc.destroyVm(c);
        } catch {}
      }
      state.computers = [];
      saveState();
      return { ok: true, tool: "terminate_computer", args, data: { terminated: ids }, durationMs: 0 };
    }
    const vm = findComputer(args.computerId);
    if (!vm) {
      return { ok: false, tool: "terminate_computer", args, error: "No active computer to terminate.", durationMs: 0 };
    }
    try {
      await cc.destroyVm(vm);
    } catch {}
    state.computers = state.computers.filter((c) => c.environmentId !== vm.environmentId);
    saveState();
    return { ok: true, tool: "terminate_computer", args, data: { terminated: vm.environmentId, template: vm.template }, durationMs: 0 };
  },
});

// Register extensible CommandAGI resource tools (CAD, simulations, robots, companies)
registerCommandAgiResourceStubs(registry);

// ─── Local CommandAGI Knowledge Graph Mounts (Public Data Only) ──────────────

const commandAgiRoot = process.env.COMMANDAGI_ROOT || path.resolve(root, "../../../..");
const gazetteerPath = path.join(commandAgiRoot, "working/home+user-commandagi+assets/matrix/gazetteer/places.json");
const publicLibsDir = path.join(commandAgiRoot, "working/home+user-commandagi+libraries");

const placesByName = new Map();
const placesByCountry = new Map();
let totalPlacesLoaded = 0;

if (fs.existsSync(gazetteerPath)) {
  try {
    const raw = JSON.parse(fs.readFileSync(gazetteerPath, "utf8"));
    for (const row of raw.places || []) {
      const [name, ascii, region, country, lat, lon, pop] = row;
      const rec = { name, ascii: ascii || name, region: region || "", country: country || "", lat, lon, population: Number(pop || 0) };
      totalPlacesLoaded++;
      for (const k of [String(name).toLowerCase(), String(ascii || "").toLowerCase()]) {
        if (!k) continue;
        const prev = placesByName.get(k);
        if (!prev || rec.population > prev.population) placesByName.set(k, rec);
      }
      const ck = String(country || "").toLowerCase();
      if (ck) {
        let arr = placesByCountry.get(ck);
        if (!arr) { arr = []; placesByCountry.set(ck, arr); }
        arr.push(rec);
      }
    }
    for (const arr of placesByCountry.values()) arr.sort((a, b) => b.population - a.population);
  } catch {}
}

const libraryEntries = [];
if (fs.existsSync(publicLibsDir)) {
  try {
    for (const name of fs.readdirSync(publicLibsDir)) {
      const readme = path.join(publicLibsDir, name, "README.md");
      if (fs.existsSync(readme)) {
        const text = fs.readFileSync(readme, "utf8").trim();
        const firstLines = text.split(/\r?\n/).filter((l) => l.trim() && !l.startsWith("#")).slice(0, 3).join(" ").slice(0, 320);
        libraryEntries.push({ id: `lib:${name}`, name, summary: firstLines || `${name} library`, path: readme });
      }
    }
  } catch {}
}

function haversineKm(lat1, lon1, lat2, lon2) {
  const R = 6371;
  const toRad = (d) => (d * Math.PI) / 180;
  const dLat = toRad(lat2 - lat1);
  const dLon = toRad(lon2 - lon1);
  const a = Math.sin(dLat / 2) ** 2 + Math.cos(toRad(lat1)) * Math.cos(toRad(lat2)) * Math.sin(dLon / 2) ** 2;
  return 2 * R * Math.asin(Math.sqrt(a));
}

registry.register({
  name: "query_knowledge",
  category: "world",
  description: "Query CommandAGI's local public knowledge graphs (30k+ GeoNames cities, CommandAGI domain libraries) and Wikipedia REST summary API for grounded factual lookup.",
  parameters: {
    query: { type: "string", description: "Entity, city, distance query, or factual question", required: true },
  },
  async execute(args) {
    const raw = String(args.query || "").trim();
    const lower = raw.toLowerCase().replace(/[?!.]+$/, "").trim();

    // 1. Distance between two cities (GeoNames KG)
    const distM = /(?:distance\s+(?:from|between)\s+)([a-z\s.-]+?)\s+(?:to|and)\s+([a-z\s.-]+)$/i.exec(lower);
    if (distM && totalPlacesLoaded > 0) {
      const a = placesByName.get(distM[1].trim());
      const b = placesByName.get(distM[2].trim());
      if (a && b) {
        const km = haversineKm(a.lat, a.lon, b.lat, b.lon);
        const mi = km * 0.621371;
        return {
          ok: true,
          tool: "query_knowledge",
          args,
          data: {
            source: "CommandAGI GeoNames Gazetteer (cities15000)",
            from: a,
            to: b,
            distanceKm: Math.round(km),
            distanceMiles: Math.round(mi),
            answer: `Great-circle distance from **${a.name}, ${a.country}** to **${b.name}, ${b.country}**: **${Math.round(km).toLocaleString()} km** (${Math.round(mi).toLocaleString()} miles).`,
          },
          durationMs: 0,
        };
      }
    }

    // 2. Largest cities in <country> (GeoNames KG)
    const topCitiesM = /(?:largest|biggest|top)\s+cities\s+in\s+([a-z\s.-]+)$/i.exec(lower);
    if (topCitiesM && totalPlacesLoaded > 0) {
      const ck = topCitiesM[1].trim();
      const arr = placesByCountry.get(ck);
      if (arr?.length) {
        const top = arr.slice(0, 8);
        return {
          ok: true,
          tool: "query_knowledge",
          args,
          data: {
            source: "CommandAGI GeoNames Gazetteer (cities15000)",
            country: top[0].country,
            cities: top,
            answer: `Largest cities in **${top[0].country}** (GeoNames):\n` +
              top.map((c, i) => `${i + 1}. **${c.name}** — pop. ${c.population.toLocaleString()}`).join("\n"),
          },
          durationMs: 0,
        };
      }
    }

    // 3. City lookup: "population of Tokyo", "where is Kyoto", or bare city name
    const cityQ =
      /^(?:what\s+is\s+the\s+)?(?:population\s+of|where\s+is|coordinates\s+of|info\s+(?:on|about))\s+([a-z\s.-]+)$/i.exec(lower)?.[1]?.trim() ||
      lower;
    if (totalPlacesLoaded > 0 && placesByName.has(cityQ)) {
      const c = placesByName.get(cityQ);
      return {
        ok: true,
        tool: "query_knowledge",
        args,
        data: {
          source: "CommandAGI GeoNames Gazetteer (cities15000)",
          place: c,
          answer: `**${c.name}**${c.region ? `, ${c.region}` : ""}, **${c.country}** — population **${c.population.toLocaleString()}** (lat \`${c.lat}\`, lon \`${c.lon}\`).`,
        },
        durationMs: 0,
      };
    }

    // 4. CommandAGI public libraries lookup
    const libHit = libraryEntries.find((e) => lower.includes(e.name.replace(/-/g, " ")) || lower.includes(e.name));
    if (libHit) {
      return {
        ok: true,
        tool: "query_knowledge",
        args,
        data: {
          source: "CommandAGI Public Libraries",
          library: libHit.name,
          answer: `CommandAGI library **${libHit.name}**: ${libHit.summary}`,
        },
        durationMs: 0,
      };
    }

    // 5. Grounded Wikipedia REST Summary API (structured encyclopedic lookup — zero LLM!)
    const topic = lower
      .replace(/^(?:what\s+is|what's|who\s+is|who\s+was|where\s+is|explain|define|tell\s+me\s+about)\s+(?:a\s+|an\s+|the\s+)?/i, "")
      .trim();
    if (topic.length >= 2 && topic.split(/\s+/).length <= 5) {
      try {
        const title = encodeURIComponent(topic.replace(/\s+/g, "_"));
        const wr = await fetch(`https://en.wikipedia.org/api/rest_v1/page/summary/${title}`, {
          headers: { "user-agent": "CommandAGI-NeurosymbolicHarness/0.1 (MIT open source)" },
        });
        if (wr.ok) {
          const wj = await wr.json();
          if (wj?.extract && wj.type !== "disambiguation") {
            return {
              ok: true,
              tool: "query_knowledge",
              args,
              data: {
                source: "Wikipedia REST Summary",
                title: wj.title,
                url: wj.content_urls?.desktop?.page || null,
                answer: `**${wj.title}**: ${wj.extract}`,
              },
              durationMs: 0,
            };
          }
        }
      } catch {}
    }

    return {
      ok: false,
      tool: "query_knowledge",
      args,
      error: `No matching record in CommandAGI local KGs (${totalPlacesLoaded.toLocaleString()} GeoNames places, ${libraryEntries.length} libraries) or Wikipedia summary for "${raw}".`,
      durationMs: 0,
    };
  },
});

// ─── Export Helpers ──────────────────────────────────────────────────────────

function chatToMarkdown(chat) {
  const lines = [`# ${chat.title || "DICK Chat"}`, `Exported: ${new Date().toISOString()}`, ""];
  for (const m of chat.messages || []) {
    lines.push(m.role === "user" ? "## User" : `## ${m.variant || "DICK"}`);
    if (m.files?.length) {
      lines.push(`*Attachments: ${m.files.map((f) => `${f.name} (${(f.size / 1024).toFixed(1)} KB)`).join(", ")}*`);
    }
    if (m.toolCalls?.length) {
      for (const tc of m.toolCalls) {
        lines.push(`> Tool \`${tc.tool}(${JSON.stringify(tc.args || {})})\` → ${tc.ok ? "ok" : "error: " + tc.error}`);
      }
    }
    if (m.text) lines.push(m.text);
    lines.push("");
  }
  return lines.join("\n");
}

// ─── HTTP Server ─────────────────────────────────────────────────────────────

function readBody(req) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let total = 0;
    req.on("data", (c) => {
      total += c.length;
      if (total > 25 * 1024 * 1024) {
        reject(new Error("Payload too large"));
        req.destroy();
        return;
      }
      chunks.push(c);
    });
    req.on("end", () => {
      const text = Buffer.concat(chunks).toString("utf8");
      try {
        resolve(text ? JSON.parse(text) : {});
      } catch (err) {
        reject(err);
      }
    });
    req.on("error", reject);
  });
}

function sendJson(res, status, data) {
  const body = JSON.stringify(data, null, 2);
  res.writeHead(status, {
    "content-type": "application/json; charset=utf-8",
    "cache-control": "no-store",
    "access-control-allow-origin": "*",
    "access-control-allow-methods": "GET, POST, DELETE, OPTIONS",
    "access-control-allow-headers": "content-type",
  });
  res.end(body);
}

const server = http.createServer(async (req, res) => {
  try {
    const url = new URL(req.url || "/", `http://${HOST}:${PORT}`);
    const p = url.pathname;
    const m = req.method || "GET";

    if (m === "OPTIONS") {
      res.writeHead(204, {
        "access-control-allow-origin": "*",
        "access-control-allow-methods": "GET, POST, DELETE, OPTIONS",
        "access-control-allow-headers": "content-type",
      });
      res.end();
      return;
    }

    if ((p === "/" || p === "/index.html" || p === "/chat-with-dick.html") && m === "GET") {
      const html = fs.readFileSync(htmlPath, "utf8");
      res.writeHead(200, { "content-type": "text/html; charset=utf-8", "cache-control": "no-store" });
      res.end(html);
      return;
    }

    if (p === "/api/health" && m === "GET") {
      return sendJson(res, 200, {
        ok: true,
        chatCount: state.chats.length,
        activeComputers: state.computers.length,
        knowledgeGraphs: {
          geonamesPlaces: totalPlacesLoaded,
          commandAgiLibraries: libraryEntries.length,
        },
        tools: registry.list().map((t) => t.name),
      });
    }

    if (p === "/api/chats" && m === "GET") {
      return sendJson(res, 200, {
        chats: state.chats,
        activeChatId: state.activeChatId,
        computers: state.computers.map((c) => ({
          computerId: c.environmentId,
          name: c.name,
          template: c.template,
          place: c.place,
        })),
        updatedAt: state.updatedAt,
      });
    }

    if (p === "/api/chats" && m === "POST") {
      const body = await readBody(req);
      if (Array.isArray(body.chats)) {
        // Strip transient blob: URLs while preserving inline base64 screenshots & message content
        state.chats = body.chats;
      }
      if (body.activeChatId !== undefined) state.activeChatId = body.activeChatId;
      saveState();
      return sendJson(res, 200, { ok: true, updatedAt: state.updatedAt });
    }

    const expChatMatch = /^\/api\/chats\/([^/]+)\/export$/.exec(p);
    if (expChatMatch && m === "GET") {
      const cid = Number(expChatMatch[1]);
      const chat = state.chats.find((c) => String(c.id) === String(cid) || String(c.id) === expChatMatch[1]);
      if (!chat) return sendJson(res, 404, { error: "Chat not found" });
      const fmt = url.searchParams.get("format") || "json";
      if (fmt === "md") {
        const md = chatToMarkdown(chat);
        res.writeHead(200, {
          "content-type": "text/markdown; charset=utf-8",
          "content-disposition": `attachment; filename="dick-chat-${chat.id}.md"`,
        });
        res.end(md);
        return;
      }
      res.writeHead(200, {
        "content-type": "application/json; charset=utf-8",
        "content-disposition": `attachment; filename="dick-chat-${chat.id}.json"`,
      });
      res.end(JSON.stringify(chat, null, 2));
      return;
    }

    if (p === "/api/export" && m === "GET") {
      const fmt = url.searchParams.get("format") || "json";
      if (fmt === "md") {
        const md = state.chats.map(chatToMarkdown).join("\n---\n\n");
        res.writeHead(200, {
          "content-type": "text/markdown; charset=utf-8",
          "content-disposition": `attachment; filename="dick-all-chats.md"`,
        });
        res.end(md);
        return;
      }
      res.writeHead(200, {
        "content-type": "application/json; charset=utf-8",
        "content-disposition": `attachment; filename="dick-all-chats.json"`,
      });
      res.end(JSON.stringify({ exportedAt: new Date().toISOString(), chats: state.chats }, null, 2));
      return;
    }

    if (p === "/api/tools" && m === "GET") {
      return sendJson(res, 200, { tools: registry.list() });
    }

    if (p === "/api/tools/call" && m === "POST") {
      const body = await readBody(req);
      const result = await registry.call(String(body.tool || ""), body.args || {});
      return sendJson(res, result.ok ? 200 : 400, result);
    }

    sendJson(res, 404, { error: "Not found" });
  } catch (err) {
    sendJson(res, 500, { error: err instanceof Error ? err.message : String(err) });
  }
});

server.listen(PORT, HOST, () => {
  console.log(`DICK server listening at http://${HOST}:${PORT}`);
  console.log(`  Chats API:  http://${HOST}:${PORT}/api/chats`);
  console.log(`  Tools API:  http://${HOST}:${PORT}/api/tools`);
  console.log(`  State file: ${statePath}`);
});
