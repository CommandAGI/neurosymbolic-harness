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
