/**
 * Zero-Dependency TypeScript Runtime for GB10 State-Verified RL (RLVR / GRPO) Policies:
 *   1. `CodingRlPolicyRuntime`: Multi-turn compositional program-state policy
 *      (`nextjs | express | fastapi | flask` × arbitrary entity × `{crud_api, frontend_ui, search_filter, persistence_sqlite, auth_token, hello_world}`)
 *   2. `GuiRlPolicyRuntime`: Relational neurosymbolic multi-step Computer-Use pointer policy
 *      (operates directly over `ComputaCoSceneElement[]` / GUI trees).
 *
 * Loads compact JSON weights exported by `training/train_rlvr_gb10.py` (`dick_rl_policy_v1.json`)
 * and runs exact GELU/residual inference in < 0.3 ms with zero PyTorch / ONNX dependencies.
 */

import type { LearnedTokenEmbeddings } from "./learned-embeddings.js";

export type CodingFramework = "none" | "nextjs" | "express" | "fastapi" | "flask";
export type CodingCapability =
  | "crud_api"
  | "frontend_ui"
  | "search_filter"
  | "persistence_sqlite"
  | "auth_token"
  | "hello_world";

export interface CodingProjectState {
  framework: CodingFramework;
  entity: string;
  plural: string;
  fields: string[];
  capabilities: CodingCapability[];
}

export interface SerializedCodingPolicy {
  inDim: number;
  hidden: number;
  frameworks: string[];
  capabilities: CodingCapability[];
  fc1W: number[][];
  fc1B: number[];
  fc2W: number[][];
  fc2B: number[];
  fwW: number[][];
  fwB: number[];
  capW: number[][];
  capB: number[];
}

export interface SerializedGuiPolicy {
  featDim: number;
  hidden: number;
  roles: string[];
  actions: Array<"click" | "type" | "toggle">;
  fc1W: number[][];
  fc1B: number[];
  fc2W: number[][];
  fc2B: number[];
}

export interface SerializedRlPolicyBundle {
  version: number;
  trainedAt: string;
  device: string;
  embeddingMean: number[];
  codingPolicy: SerializedCodingPolicy;
  guiPolicy: SerializedGuiPolicy;
  consolidatedGuiMotifs?: Array<Record<string, unknown>>;
}

export interface CodingPolicyDecision {
  frameworkAction: string;
  resolvedFramework: Exclude<CodingFramework, "none">;
  frameworkConfidence: number;
  entity: string;
  plural: string;
  fields: string[];
  capabilities: CodingCapability[];
  capabilityProbs: Record<CodingCapability, number>;
  nextState: CodingProjectState;
  files: Record<string, string>;
  markdownAnswer: string;
}

export interface GuiPolicyElement {
  id: string;
  role: string;
  label: string;
  value?: string;
  checked?: boolean;
  active?: boolean;
}

export interface GuiPolicyStepDecision {
  elementIndex: number;
  element: GuiPolicyElement;
  action: "click" | "type" | "toggle";
  score: number;
  probability: number;
}

const TOKEN_RE = /[a-z0-9_+#.-]+/g;
const CAPABILITIES_ORDER: CodingCapability[] = [
  "crud_api",
  "frontend_ui",
  "search_filter",
  "persistence_sqlite",
  "auth_token",
  "hello_world",
];

const KNOWN_ENTITIES: Array<[string, string, string[]]> = [
  ["note", "notes", ["title", "content"]],
  ["todo", "todos", ["title", "done"]],
  ["task", "tasks", ["title", "status"]],
  ["item", "items", ["name", "description"]],
  ["post", "posts", ["title", "body"]],
  ["article", "articles", ["title", "body"]],
  ["comment", "comments", ["author", "body"]],
  ["contact", "contacts", ["name", "email"]],
  ["user", "users", ["name", "email"]],
  ["product", "products", ["name", "price"]],
  ["order", "orders", ["customer", "total"]],
  ["event", "events", ["title", "date"]],
  ["project", "projects", ["name", "summary"]],
  ["message", "messages", ["sender", "text"]],
  ["issue", "issues", ["title", "severity"]],
  ["ticket", "tickets", ["subject", "status"]],
  ["book", "books", ["title", "author"]],
  ["movie", "movies", ["title", "year"]],
  ["song", "songs", ["title", "artist"]],
  ["quote", "quotes", ["text", "author"]],
  ["link", "links", ["title", "url"]],
  ["snippet", "snippets", ["title", "code"]],
  ["log", "logs", ["level", "message"]],
  ["metric", "metrics", ["name", "value"]],
  ["recipe", "recipes", ["title", "ingredients"]],
  ["bookmark", "bookmarks", ["title", "url"]],
  ["expense", "expenses", ["label", "amount"]],
  ["habit", "habits", ["name", "streak"]],
  ["flashcard", "flashcards", ["front", "back"]],
  ["workout", "workouts", ["exercise", "reps"]],
  ["invoice", "invoices", ["client", "amount"]],
  ["plant", "plants", ["species", "waterSchedule"]],
  ["podcast", "podcasts", ["title", "host"]],
  ["journal", "journals", ["title", "entry"]],
  ["inventory", "inventories", ["sku", "quantity"]],
  ["medication", "medications", ["name", "dosage"]],
];

export function fnv1a32(s: string): number {
  let h = 0x811c9dc5;
  const bytes = new TextEncoder().encode(s);
  for (let i = 0; i < bytes.length; i++) {
    h ^= bytes[i];
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h;
}

/** Deterministic signed FNV-1a unigram + char-4gram projection (bit-identical to `train_rlvr_gb10.py`). */
export function hashSubwordVec(text: string, dim = 64): Float32Array {
  const vec = new Float32Array(dim);
  const toks = text.toLowerCase().match(TOKEN_RE) ?? [];
  for (const tok of toks) {
    const h = fnv1a32(`w:${tok}`);
    const sign = ((h >>> 8) & 1) === 0 ? 1.0 : -1.0;
    vec[h % dim] += sign * 1.5;
    if (tok.length >= 4) {
      for (let i = 0; i <= tok.length - 4; i++) {
        const g = tok.slice(i, i + 4);
        const hg = fnv1a32(`g:${g}`);
        const sg = ((hg >>> 8) & 1) === 0 ? 1.0 : -1.0;
        vec[hg % dim] += sg * 0.5;
      }
    }
  }
  let normSq = 0;
  for (let i = 0; i < dim; i++) normSq += vec[i] * vec[i];
  const norm = Math.sqrt(normSq);
  if (norm > 1e-6) {
    for (let i = 0; i < dim; i++) vec[i] /= norm;
  }
  return vec;
}

function gelu(x: number): number {
  return 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x * x * x)));
}

function linear(x: Float32Array | number[], W: number[][], b: number[]): Float32Array {
  const out = new Float32Array(W.length);
  for (let r = 0; r < W.length; r++) {
    const row = W[r];
    let acc = b[r] ?? 0;
    for (let c = 0; c < row.length; c++) acc += row[c] * x[c];
    out[r] = acc;
  }
  return out;
}

function sigmoid(x: number): number {
  return 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, x))));
}

function softmax(logits: Float32Array): Float32Array {
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) if (logits[i] > max) max = logits[i];
  const out = new Float32Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const e = Math.exp(logits[i] - max);
    out[i] = e;
    sum += e;
  }
  for (let i = 0; i < logits.length; i++) out[i] /= sum || 1;
  return out;
}

export function pluralizeNoun(word: string): string {
  const w = word.toLowerCase().trim();
  const hit = KNOWN_ENTITIES.find(([s]) => s === w);
  if (hit) return hit[1];
  if (w.endsWith("y") && w.length > 2 && !"aeiou".includes(w[w.length - 2])) return `${w.slice(0, -1)}ies`;
  if (/(s|x|z|ch|sh)$/.test(w)) return `${w}es`;
  return `${w}s`;
}

export function extractEntityFromPrompt(prompt: string, fallbackEntity = ""): { entity: string; plural: string; fields: string[] } {
  const lo = prompt.toLowerCase();
  for (const [singular, plural, fields] of KNOWN_ENTITIES) {
    const re = new RegExp(`\\b(${singular}|${plural})\\b`, "i");
    if (re.test(lo)) {
      return { entity: singular, plural, fields: [...fields] };
    }
  }
  const m =
    /\b(?:a|an|the|simpler?|basic|minimal|full)?\s*([a-z][a-z0-9_-]{2,18})(?:\s+taking|\s+tracker|\s+manager|\s+list|\s+app)?\s+(?:crud|rest|api|backend|frontend|app)\b/i.exec(
      lo,
    );
  if (m) {
    const cand = m[1].toLowerCase();
    const skip = new Set([
      "simple", "simpler", "basic", "minimal", "full", "nextjs", "next", "express", "fastapi", "flask",
      "node", "typescript", "javascript", "python", "web", "server", "http", "hello", "world", "make",
      "offer", "build", "write", "create", "add", "with", "and", "for", "new", "clean", "rest", "crud",
    ]);
    if (!skip.has(cand)) {
      const s = cand.endsWith("s") && cand.length > 3 ? cand.slice(0, -1) : cand;
      return { entity: s, plural: pluralizeNoun(s), fields: ["title", "content"] };
    }
  }
  if (fallbackEntity) {
    const hit = KNOWN_ENTITIES.find(([s]) => s === fallbackEntity);
    return hit
      ? { entity: hit[0], plural: hit[1], fields: [...hit[2]] }
      : { entity: fallbackEntity, plural: pluralizeNoun(fallbackEntity), fields: ["title", "content"] };
  }
  return { entity: "item", plural: "items", fields: ["title", "content"] };
}

export function emptyProjectState(): CodingProjectState {
  return { framework: "none", entity: "", plural: "", fields: ["title", "content"], capabilities: [] };
}

export function projectStateFeatureVec(state: CodingProjectState): number[] {
  const fws: CodingFramework[] = ["none", "nextjs", "express", "fastapi", "flask"];
  const fwOh = fws.map((f) => (state.framework === f ? 1.0 : 0.0));
  const capSet = new Set(state.capabilities);
  const capOh = CAPABILITIES_ORDER.map((c) => (capSet.has(c) ? 1.0 : 0.0));
  return [...fwOh, ...capOh, state.entity ? 1.0 : 0.0];
}

export function synthesizeCompositionalApp(
  framework: Exclude<CodingFramework, "none">,
  entity: string,
  plural: string,
  fields: string[],
  capabilities: CodingCapability[],
): { files: Record<string, string>; markdownAnswer: string } {
  const f1 = fields[0] || "title";
  const f2 = fields[1] || "content";
  const capSet = new Set(capabilities);
  const entCap = entity.charAt(0).toUpperCase() + entity.slice(1);
  const hasCrud = capSet.has("crud_api");
  const hasUi = capSet.has("frontend_ui");
  const hasSearch = capSet.has("search_filter");
  const hasSqlite = capSet.has("persistence_sqlite");
  const hasAuth = capSet.has("auth_token");

  const files: Record<string, string> = {};

  if (!hasCrud && !hasUi) {
    if (framework === "nextjs") {
      files["app/api/hello/route.ts"] = `import { NextResponse } from "next/server";\n\nexport async function GET() {\n  return NextResponse.json({ message: "Hello, World!" });\n}`;
      files["app/page.tsx"] = `export default function Home() {\n  return <main style={{ padding: 24 }}><h1>Hello, World!</h1></main>;\n}`;
    } else if (framework === "express") {
      files["server.ts"] = `import express from "express";\n\nconst app = express();\napp.get("/api/hello", (_req, res) => res.json({ message: "Hello, World!" }));\napp.listen(3000, () => console.log("Listening on http://localhost:3000"));`;
    } else if (framework === "fastapi") {
      files["main.py"] = `from fastapi import FastAPI\n\napp = FastAPI()\n\n@app.get("/api/hello")\ndef hello():\n    return {"message": "Hello, World!"}`;
    } else {
      files["app.py"] = `from flask import Flask, jsonify\n\napp = Flask(__name__)\n\n@app.get("/api/hello")\ndef hello():\n    return jsonify(message="Hello, World!")\n\nif __name__ == "__main__":\n    app.run(port=3000)`;
    }
  } else if (framework === "nextjs" || framework === "express") {
    files[`lib/${plural}-store.ts`] = hasSqlite
      ? `import { DatabaseSync } from "node:sqlite";

export interface ${entCap} {
  id: number;
  ${f1}: string;
  ${f2}: string;
  createdAt: string;
}

const db = new DatabaseSync(process.env.DB_PATH || "${plural}.db");
db.exec(\`CREATE TABLE IF NOT EXISTS ${plural} (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ${f1} TEXT NOT NULL,
  ${f2} TEXT NOT NULL,
  createdAt TEXT NOT NULL
)\`);

export function list${entCap}s(q = ""): ${entCap}[] {
  if (q) {
    const pat = \`%\${q.toLowerCase()}%\`;
    return db.prepare("SELECT * FROM ${plural} WHERE lower(${f1}) LIKE ? OR lower(${f2}) LIKE ? ORDER BY id DESC").all(pat, pat) as unknown as ${entCap}[];
  }
  return db.prepare("SELECT * FROM ${plural} ORDER BY id DESC").all() as unknown as ${entCap}[];
}

export function get${entCap}(id: number): ${entCap} | null {
  return (db.prepare("SELECT * FROM ${plural} WHERE id = ?").get(id) as unknown as ${entCap}) ?? null;
}

export function create${entCap}(data: { ${f1}: string; ${f2}?: string }): ${entCap} {
  const now = new Date().toISOString();
  const info = db.prepare("INSERT INTO ${plural} (${f1}, ${f2}, createdAt) VALUES (?, ?, ?)").run(data.${f1}, data.${f2} ?? "", now);
  return get${entCap}(Number(info.lastInsertRowid))!;
}

export function update${entCap}(id: number, data: Partial<{ ${f1}: string; ${f2}: string }>): ${entCap} | null {
  const prev = get${entCap}(id);
  if (!prev) return null;
  db.prepare("UPDATE ${plural} SET ${f1} = ?, ${f2} = ? WHERE id = ?").run(data.${f1} ?? prev.${f1}, data.${f2} ?? prev.${f2}, id);
  return get${entCap}(id);
}

export function delete${entCap}(id: number): boolean {
  return db.prepare("DELETE FROM ${plural} WHERE id = ?").run(id).changes > 0;
}`
      : `export interface ${entCap} {
  id: number;
  ${f1}: string;
  ${f2}: string;
  createdAt: string;
}

let nextId = 1;
const store: ${entCap}[] = [];

export function list${entCap}s(q = ""): ${entCap}[] {
  if (!q) return [...store];
  const needle = q.toLowerCase();
  return store.filter((x) => x.${f1}.toLowerCase().includes(needle) || x.${f2}.toLowerCase().includes(needle));
}

export function get${entCap}(id: number): ${entCap} | null {
  return store.find((x) => x.id === id) ?? null;
}

export function create${entCap}(data: { ${f1}: string; ${f2}?: string }): ${entCap} {
  const rec: ${entCap} = {
    id: nextId++,
    ${f1}: String(data.${f1} ?? ""),
    ${f2}: String(data.${f2} ?? ""),
    createdAt: new Date().toISOString(),
  };
  store.unshift(rec);
  return rec;
}

export function update${entCap}(id: number, data: Partial<{ ${f1}: string; ${f2}: string }>): ${entCap} | null {
  const rec = get${entCap}(id);
  if (!rec) return null;
  if (data.${f1} !== undefined) rec.${f1} = String(data.${f1});
  if (data.${f2} !== undefined) rec.${f2} = String(data.${f2});
  return rec;
}

export function delete${entCap}(id: number): boolean {
  const idx = store.findIndex((x) => x.id === id);
  if (idx < 0) return false;
  store.splice(idx, 1);
  return true;
}`;

    const authGuardNext = hasAuth
      ? `  if (req.headers.get("authorization") !== \`Bearer \${process.env.API_TOKEN || "dev-token"}\`) {\n    return NextResponse.json({ error: "Unauthorized" }, { status: 401 });\n  }\n`
      : "";

    if (framework === "nextjs") {
      if (hasCrud) {
        files[`app/api/${plural}/route.ts`] = `import { NextResponse } from "next/server";
import { list${entCap}s, create${entCap} } from "@/lib/${plural}-store";

export async function GET(req: Request) {
${authGuardNext}  const q = ${hasSearch ? `new URL(req.url).searchParams.get("q") || ""` : `""`};
  return NextResponse.json({ ${plural}: list${entCap}s(q) });
}

export async function POST(req: Request) {
${authGuardNext}  const body = await req.json();
  if (!body?.${f1}?.trim()) {
    return NextResponse.json({ error: "${f1} is required" }, { status: 400 });
  }
  const created = create${entCap}({ ${f1}: body.${f1}.trim(), ${f2}: body.${f2} ?? "" });
  return NextResponse.json(created, { status: 201 });
}`;
        files[`app/api/${plural}/[id]/route.ts`] = `import { NextResponse } from "next/server";
import { get${entCap}, update${entCap}, delete${entCap} } from "@/lib/${plural}-store";

export async function GET(_req: Request, { params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  const item = get${entCap}(Number(id));
  return item ? NextResponse.json(item) : NextResponse.json({ error: "Not found" }, { status: 404 });
}

export async function PUT(req: Request, { params }: { params: Promise<{ id: string }> }) {
${authGuardNext}  const { id } = await params;
  const updated = update${entCap}(Number(id), await req.json());
  return updated ? NextResponse.json(updated) : NextResponse.json({ error: "Not found" }, { status: 404 });
}

export async function DELETE(req: Request, { params }: { params: Promise<{ id: string }> }) {
${authGuardNext}  const { id } = await params;
  return delete${entCap}(Number(id))
    ? NextResponse.json({ deleted: true })
    : NextResponse.json({ error: "Not found" }, { status: 404 });
}`;
      }
      if (hasUi) {
        files["app/page.tsx"] = `"use client";
import { useEffect, useState } from "react";

type ${entCap} = { id: number; ${f1}: string; ${f2}: string; createdAt: string };

export default function ${entCap}sApp() {
  const [items, setItems] = useState<${entCap}[]>([]);
  const [${f1}, setF1] = useState("");
  const [${f2}, setF2] = useState("");
  const [editingId, setEditingId] = useState<number | null>(null);${hasSearch ? `\n  const [q, setQ] = useState("");` : ""}

  async function load(query = "") {
    const res = await fetch(\`/api/${plural}\${query ? \`?q=\${encodeURIComponent(query)}\` : ""}\`);
    const data = await res.json();
    setItems(data.${plural} ?? []);
  }

  useEffect(() => { load(); }, []);

  async function onSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!${f1}.trim()) return;
    if (editingId !== null) {
      await fetch(\`/api/${plural}/\${editingId}\`, {
        method: "PUT",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ ${f1}, ${f2} }),
      });
      setEditingId(null);
    } else {
      await fetch("/api/${plural}", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ ${f1}, ${f2} }),
      });
    }
    setF1("");
    setF2("");
    load(${hasSearch ? "q" : ""});
  }

  async function onDelete(id: number) {
    await fetch(\`/api/${plural}/\${id}\`, { method: "DELETE" });
    load(${hasSearch ? "q" : ""});
  }

  return (
    <main style={{ maxWidth: 680, margin: "40px auto", fontFamily: "system-ui", padding: "0 16px" }}>
      <h1>${entCap}s</h1>${
        hasSearch
          ? `\n      <input placeholder="Search ${plural}..." value={q} onChange={(e) => { setQ(e.target.value); load(e.target.value); }} style={{ width: "100%", padding: 8, marginBottom: 12 }} />`
          : ""
      }
      <form onSubmit={onSubmit} style={{ display: "grid", gap: 8, marginBottom: 24 }}>
        <input placeholder="${f1}" value={${f1}} onChange={(e) => setF1(e.target.value)} required style={{ padding: 8 }} />
        <textarea placeholder="${f2}" value={${f2}} onChange={(e) => setF2(e.target.value)} rows={3} style={{ padding: 8 }} />
        <button type="submit">{editingId !== null ? "Update ${entCap}" : "Add ${entCap}"}</button>
      </form>
      <ul style={{ listStyle: "none", padding: 0, display: "grid", gap: 10 }}>
        {items.map((item) => (
          <li key={item.id} style={{ border: "1px solid #333", borderRadius: 8, padding: 12 }}>
            <strong>{item.${f1}}</strong>
            <p style={{ margin: "6px 0" }}>{item.${f2}}</p>
            <button onClick={() => { setEditingId(item.id); setF1(item.${f1}); setF2(item.${f2}); }}>Edit</button>{" "}
            <button onClick={() => onDelete(item.id)}>Delete</button>
          </li>
        ))}
      </ul>
    </main>
  );
}`;
      }
    } else {
      const authMw = hasAuth
        ? `app.use("/api", (req, res, next) => req.headers.authorization === \`Bearer \${process.env.API_TOKEN || "dev-token"}\` ? next() : res.status(401).json({ error: "Unauthorized" }));\n`
        : "";
      files["server.ts"] = `import express from "express";
import { list${entCap}s, get${entCap}, create${entCap}, update${entCap}, delete${entCap} } from "./lib/${plural}-store";

const app = express();
app.use(express.json());
${hasUi ? `app.use(express.static("public"));\n` : ""}${authMw}
app.get("/api/${plural}", (req, res) => res.json({ ${plural}: list${entCap}s(String(req.query.q || "")) }));
app.get("/api/${plural}/:id", (req, res) => {
  const item = get${entCap}(Number(req.params.id));
  return item ? res.json(item) : res.status(404).json({ error: "Not found" });
});
app.post("/api/${plural}", (req, res) => res.status(201).json(create${entCap}(req.body)));
app.put("/api/${plural}/:id", (req, res) => {
  const updated = update${entCap}(Number(req.params.id), req.body);
  return updated ? res.json(updated) : res.status(404).json({ error: "Not found" });
});
app.delete("/api/${plural}/:id", (req, res) => res.json({ deleted: delete${entCap}(Number(req.params.id)) }));

app.listen(3000, () => console.log("Express ${entCap}s server running on http://localhost:3000"));`;
      if (hasUi) {
        files["public/index.html"] = `<!doctype html>
<html><body style="max-width:640px;margin:40px auto;font-family:system-ui">
<h1>${entCap}s</h1>
${hasSearch ? `<input id="q" placeholder="Search ${plural}..." oninput="load(this.value)" style="width:100%;padding:8px;margin-bottom:10px"/>` : ""}
<form id="f"><input id="a" placeholder="${f1}" required/><input id="b" placeholder="${f2}"/><button>Add ${entCap}</button></form>
<ul id="list"></ul>
<script>
async function load(q=""){const r=await fetch('/api/${plural}'+(q?'?q='+encodeURIComponent(q):''));const d=await r.json();list.innerHTML=d.${plural}.map(x=>\`<li><b>\${x.${f1}}</b> — \${x.${f2}} <button onclick="del(\${x.id})">Delete</button></li>\`).join('');}
async function del(id){await fetch('/api/${plural}/'+id,{method:'DELETE'});load();}
f.onsubmit=async e=>{e.preventDefault();await fetch('/api/${plural}',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({${f1}:a.value,${f2}:b.value})});a.value='';b.value='';load();};
load();
</script></body></html>`;
      }
    }
  } else {
    // Python: FastAPI or Flask
    files[`${plural}_store.py`] = hasSqlite
      ? `import sqlite3, datetime

class ${entCap}Store:
    def __init__(self, path="${plural}.db"):
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("CREATE TABLE IF NOT EXISTS ${plural} (id INTEGER PRIMARY KEY AUTOINCREMENT, ${f1} TEXT, ${f2} TEXT, created_at TEXT)")

    def list(self, q=""):
        if q:
            pat = f"%{q.lower()}%"
            rows = self.conn.execute("SELECT * FROM ${plural} WHERE lower(${f1}) LIKE ? OR lower(${f2}) LIKE ? ORDER BY id DESC", (pat, pat)).fetchall()
        else:
            rows = self.conn.execute("SELECT * FROM ${plural} ORDER BY id DESC").fetchall()
        return [dict(r) for r in rows]

    def create(self, data):
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        cur = self.conn.execute("INSERT INTO ${plural} (${f1}, ${f2}, created_at) VALUES (?, ?, ?)", (data.get("${f1}", ""), data.get("${f2}", ""), now))
        self.conn.commit()
        return dict(self.conn.execute("SELECT * FROM ${plural} WHERE id = ?", (cur.lastrowid,)).fetchone())

    def update(self, item_id, data):
        row = self.conn.execute("SELECT * FROM ${plural} WHERE id = ?", (item_id,)).fetchone()
        if not row:
            return None
        self.conn.execute("UPDATE ${plural} SET ${f1}=?, ${f2}=? WHERE id=?", (data.get("${f1}", row["${f1}"]), data.get("${f2}", row["${f2}"]), item_id))
        self.conn.commit()
        return dict(self.conn.execute("SELECT * FROM ${plural} WHERE id = ?", (item_id,)).fetchone())

    def delete(self, item_id):
        cur = self.conn.execute("DELETE FROM ${plural} WHERE id = ?", (item_id,))
        self.conn.commit()
        return cur.rowcount > 0`
      : `import datetime

class ${entCap}Store:
    def __init__(self):
        self._items = []
        self._next = 1

    def list(self, q=""):
        if not q:
            return list(self._items)
        ql = q.lower()
        return [x for x in self._items if ql in x["${f1}"].lower() or ql in x["${f2}"].lower()]

    def create(self, data):
        rec = {"id": self._next, "${f1}": str(data.get("${f1}", "")), "${f2}": str(data.get("${f2}", "")), "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat()}
        self._next += 1
        self._items.insert(0, rec)
        return rec

    def update(self, item_id, data):
        rec = next((x for x in self._items if x["id"] == item_id), None)
        if not rec:
            return None
        if "${f1}" in data: rec["${f1}"] = str(data["${f1}"])
        if "${f2}" in data: rec["${f2}"] = str(data["${f2}"])
        return rec

    def delete(self, item_id):
        before = len(self._items)
        self._items = [x for x in self._items if x["id"] != item_id]
        return len(self._items) < before`;

    if (framework === "fastapi") {
      files["main.py"] = `from fastapi import FastAPI, HTTPException${hasAuth ? ", Header" : ""}
from ${plural}_store import ${entCap}Store

app = FastAPI()
store = ${entCap}Store()

@app.get("/api/${plural}")
def list_items(q: str = ""):
    return {"${plural}": store.list(q)}

@app.post("/api/${plural}", status_code=201)
def create_item(payload: dict):
    return store.create(payload)

@app.put("/api/${plural}/{item_id}")
def update_item(item_id: int, payload: dict):
    updated = store.update(item_id, payload)
    if not updated:
        raise HTTPException(404, "Not found")
    return updated

@app.delete("/api/${plural}/{item_id}")
def delete_item(item_id: int):
    return {"deleted": store.delete(item_id)}`;
    } else {
      files["app.py"] = `from flask import Flask, jsonify, request
from ${plural}_store import ${entCap}Store

app = Flask(__name__)
store = ${entCap}Store()

@app.get("/api/${plural}")
def list_items():
    return jsonify(${plural}=store.list(request.args.get("q", "")))

@app.post("/api/${plural}")
def create_item():
    return jsonify(store.create(request.get_json() or {})), 201

@app.put("/api/${plural}/<int:item_id>")
def update_item(item_id):
    updated = store.update(item_id, request.get_json() or {})
    return (jsonify(updated), 200) if updated else (jsonify(error="Not found"), 404)

@app.delete("/api/${plural}/<int:item_id>")
def delete_item(item_id):
    return jsonify(deleted=store.delete(item_id))

if __name__ == "__main__":
    app.run(port=3000)`;
    }
    if (hasUi) {
      files["static/index.html"] = `<!doctype html>
<html><body style="max-width:640px;margin:40px auto;font-family:system-ui">
<h1>${entCap}s</h1>
<form id="f"><input id="a" placeholder="${f1}" required/><input id="b" placeholder="${f2}"/><button>Add ${entCap}</button></form>
<ul id="list"></ul>
<script>
async function load(){const r=await fetch('/api/${plural}');const d=await r.json();list.innerHTML=d.${plural}.map(x=>\`<li><b>\${x.${f1}}</b> — \${x.${f2}} <button onclick="del(\${x.id})">Delete</button></li>\`).join('');}
async function del(id){await fetch('/api/${plural}/'+id,{method:'DELETE'});load();}
f.onsubmit=async e=>{e.preventDefault();await fetch('/api/${plural}',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({${f1}:a.value,${f2}:b.value})});a.value='';b.value='';load();};
load();
</script></body></html>`;
    }
  }

  const fwTitle = framework === "nextjs" ? "Next.js App Router" : framework === "express" ? "Express (TypeScript)" : framework === "fastapi" ? "FastAPI (Python)" : "Flask (Python)";
  const featureSummary = [...capSet].join(", ");
  const blocks = Object.entries(files).map(([fname, code]) => {
    const lang = fname.endsWith(".py") ? "python" : fname.endsWith(".html") ? "html" : fname.endsWith(".tsx") ? "tsx" : "typescript";
    return `**\`${fname}\`**\n\`\`\`${lang}\n${code}\n\`\`\``;
  });

  const markdownAnswer =
    `Here is your **${fwTitle}** **${entCap}** project (${featureSummary}):\n\n` + blocks.join("\n\n");

  return { files, markdownAnswer };
}

export class CodingRlPolicyRuntime {
  private readonly policy: SerializedCodingPolicy;
  private readonly meanVec: Float32Array;

  constructor(bundle: SerializedRlPolicyBundle) {
    this.policy = bundle.codingPolicy;
    this.meanVec = Float32Array.from(bundle.embeddingMean);
  }

  /** Detect whether a prompt is a coding/app-building or multi-turn project-edit request. */
  isCodingOrEditIntent(prompt: string, priorState: CodingProjectState): boolean {
    const lo = prompt.toLowerCase();
    const hasBuildVerb = /\b(write|create|build|make|turn|upgrade|extend|update|add|switch|offer|implement|convert|protect)\b/i.test(lo);
    const hasAppNoun = /\b(nextjs|next\.js|express|fastapi|flask|crud|rest\s+api|api|backend|frontend|web\s+ui|server|sqlite|bearer|auth|search\s+filter|app)\b/i.test(lo);
    if (hasBuildVerb && hasAppNoun) return true;
    // Multi-turn follow-up when a project state is already active ("make it ...", "now add search to it")
    if (priorState.framework !== "none" && /\b(make it|turn it|update it|upgrade it|extend it|now add|add a|switch it|persist it|protect it)\b/i.test(lo)) {
      return true;
    }
    return false;
  }

  decide(prompt: string, priorState: CodingProjectState, embeddings?: LearnedTokenEmbeddings | null): CodingPolicyDecision | null {
    const sem = embeddings ? embeddings.embedTextCentered(prompt, this.meanVec) : new Float32Array(64);
    const subDim = Math.max(64, this.policy.inDim - 64 - 12);
    const sub = hashSubwordVec(prompt, subDim);
    const ctx = projectStateFeatureVec(priorState);

    const x = new Float32Array(this.policy.inDim);
    x.set(sem, 0);
    x.set(sub, 64);
    for (let i = 0; i < ctx.length; i++) x[64 + subDim + i] = ctx[i];

    const h1Raw = linear(x, this.policy.fc1W, this.policy.fc1B);
    const h1 = new Float32Array(h1Raw.length);
    for (let i = 0; i < h1Raw.length; i++) h1[i] = gelu(h1Raw[i]);

    const h2Raw = linear(h1, this.policy.fc2W, this.policy.fc2B);
    const h2 = new Float32Array(h2Raw.length);
    for (let i = 0; i < h2Raw.length; i++) h2[i] = gelu(h2Raw[i] + h1[i]);

    const fwLogits = linear(h2, this.policy.fwW, this.policy.fwB);
    const capLogits = linear(h2, this.policy.capW, this.policy.capB);
    const fwProbs = softmax(fwLogits);

    let bestFwIdx = 0;
    for (let i = 1; i < fwProbs.length; i++) {
      if (fwProbs[i] > fwProbs[bestFwIdx]) bestFwIdx = i;
    }
    const fwAction = this.policy.frameworks[bestFwIdx] || "nextjs";

    let resolvedFw: CodingFramework = fwAction === "inherit" ? priorState.framework : (fwAction as CodingFramework);
    if (resolvedFw === "none") {
      // Fallback to highest non-inherit framework logit if policy predicted inherit without prior state
      let bestNonInherit = 1;
      for (let i = 2; i < fwProbs.length; i++) {
        if (fwProbs[i] > fwProbs[bestNonInherit]) bestNonInherit = i;
      }
      resolvedFw = (this.policy.frameworks[bestNonInherit] || "nextjs") as Exclude<CodingFramework, "none">;
    }

    const capabilities: CodingCapability[] = [];
    const capabilityProbs = {} as Record<CodingCapability, number>;
    for (let i = 0; i < this.policy.capabilities.length; i++) {
      const cap = this.policy.capabilities[i];
      const p = sigmoid(capLogits[i]);
      capabilityProbs[cap] = Number(p.toFixed(4));
      if (p >= 0.5) capabilities.push(cap);
    }
    // Additive state-delta semantics: when inheriting an active project and saying "add/persist/protect ...",
    // preserve existing non-hello_world capabilities from `priorState` unless the user asked to remove them!
    if (
      fwAction === "inherit" &&
      priorState.framework !== "none" &&
      /\b(add|also|plus|persist|protect|include)\b/i.test(prompt) &&
      !/\b(remove|drop|without|strip)\b/i.test(prompt)
    ) {
      for (const prevCap of priorState.capabilities) {
        if (prevCap !== "hello_world" && !capabilities.includes(prevCap)) {
          capabilities.push(prevCap);
        }
      }
    }
    if (capabilities.length === 0) capabilities.push("hello_world");

    const { entity, plural, fields } = extractEntityFromPrompt(prompt, priorState.entity);
    const nextState: CodingProjectState = {
      framework: resolvedFw,
      entity: capabilities.includes("crud_api") || capabilities.includes("frontend_ui") ? entity : priorState.entity,
      plural: capabilities.includes("crud_api") || capabilities.includes("frontend_ui") ? plural : priorState.plural,
      fields,
      capabilities: [...capabilities],
    };

    const { files, markdownAnswer } = synthesizeCompositionalApp(resolvedFw, entity, plural, fields, capabilities);
    return {
      frameworkAction: fwAction,
      resolvedFramework: resolvedFw,
      frameworkConfidence: Number(fwProbs[bestFwIdx].toFixed(4)),
      entity,
      plural,
      fields,
      capabilities,
      capabilityProbs,
      nextState,
      files,
      markdownAnswer,
    };
  }
}

export class GuiRlPolicyRuntime {
  private readonly policy: SerializedGuiPolicy;
  private readonly meanVec: Float32Array;

  constructor(bundle: SerializedRlPolicyBundle) {
    this.policy = bundle.guiPolicy;
    this.meanVec = Float32Array.from(bundle.embeddingMean);
  }

  selectAction(
    instruction: string,
    elements: GuiPolicyElement[],
    stepCount = 0,
    maxSteps = 6,
    embeddings?: LearnedTokenEmbeddings | null,
  ): GuiPolicyStepDecision | null {
    if (!elements.length) return null;
    const goalSem = embeddings ? embeddings.embedTextCentered(instruction, this.meanVec) : new Float32Array(64);
    const goalToks = new Set(instruction.toLowerCase().match(/[a-z0-9]+/g) ?? []);

    let inputsRel = 0;
    let inputsFilled = 0;
    let chkRel = 0;
    let chkChecked = 0;
    const overlaps: number[] = [];
    const sems: number[] = [];

    for (const el of elements) {
      const elToks = el.label.toLowerCase().match(/[a-z0-9]+/g) ?? [];
      const hitCount = elToks.filter((t) => goalToks.has(t)).length;
      const ov = hitCount / Math.max(1, elToks.length);
      overlaps.push(ov);

      const elSem = embeddings ? embeddings.embedTextCentered(el.label, this.meanVec) : new Float32Array(64);
      let dot = 0;
      for (let d = 0; d < goalSem.length; d++) dot += goalSem[d] * elSem[d];
      sems.push(dot);

      if ((el.role === "input" || el.role === "textarea") && ov > 0.25) {
        inputsRel++;
        if (el.value) inputsFilled++;
      }
      if (el.role === "checkbox" && ov > 0.25) {
        chkRel++;
        if (el.checked) chkChecked++;
      }
    }

    const allInputsDone = inputsRel === 0 || inputsFilled >= inputsRel ? 1.0 : 0.0;
    const allChksDone = chkRel === 0 || chkChecked >= chkRel ? 1.0 : 0.0;
    const precondsReady = allInputsDone > 0.5 && allChksDone > 0.5 ? 1.0 : 0.0;
    const stepFrac = stepCount / Math.max(1, maxSteps);

    const flatLogits = new Float32Array(elements.length * 3);
    for (let i = 0; i < elements.length; i++) {
      const el = elements[i];
      const f = new Float32Array(20);
      const rIdx = this.policy.roles.indexOf(el.role);
      if (rIdx >= 0 && rIdx < 8) f[rIdx] = 1.0;
      f[8] = el.value ? 1.0 : 0.0;
      f[9] = el.checked ? 1.0 : 0.0;
      f[10] = el.active ? 1.0 : 0.0;
      f[11] = allInputsDone;
      f[12] = allChksDone;
      f[13] = stepFrac;
      f[14] = sems[i];
      f[15] = overlaps[i];
      f[16] = (el.role === "input" || el.role === "textarea") && !el.value && overlaps[i] > 0.25 ? 1.0 : 0.0;
      f[17] = el.role === "checkbox" && !el.checked && overlaps[i] > 0.25 ? 1.0 : 0.0;
      f[18] = (el.role === "tab" || el.role === "icon") && !el.active && overlaps[i] > 0.25 ? 1.0 : 0.0;
      f[19] = precondsReady * overlaps[i];

      const h = linear(f, this.policy.fc1W, this.policy.fc1B);
      for (let j = 0; j < h.length; j++) h[j] = gelu(h[j]);
      const out = linear(h, this.policy.fc2W, this.policy.fc2B);
      flatLogits[i * 3] = out[0];
      flatLogits[i * 3 + 1] = out[1];
      flatLogits[i * 3 + 2] = out[2];
    }

    const probs = softmax(flatLogits);
    let bestFlat = 0;
    for (let i = 1; i < flatLogits.length; i++) {
      if (flatLogits[i] > flatLogits[bestFlat]) bestFlat = i;
    }
    const elementIndex = Math.floor(bestFlat / 3);
    const action = this.policy.actions[bestFlat % 3] || "click";
    return {
      elementIndex,
      element: elements[elementIndex],
      action,
      score: Number(flatLogits[bestFlat].toFixed(4)),
      probability: Number(probs[bestFlat].toFixed(4)),
    };
  }
}
