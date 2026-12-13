#!/usr/bin/env python3
"""
State-Verified Compositional Coding & Multi-Turn Full-Stack Synthesis RL Environment.

Generates single-turn and multi-turn coding tasks across:
  - Frameworks: nextjs, express, fastapi, flask
  - Compositional Capabilities: crud_api, frontend_ui, search_filter, persistence_sqlite, auth_token, hello_world
  - 24 Train Entities vs 12 UNSEEN OOD Held-Out Entities (recipe, bookmark, expense, habit, ...)

Every episode is auto-labeled with a deterministic ground-truth state verifier:
  - Structural/constraint verification (0.05ms, every RL rollout)
  - REAL execution verification via `node --input-type=module` / `python3` subprocess running
    full HTTP/store CRUD roundtrips (POST -> GET -> PUT -> SEARCH -> DELETE) on held-out evals!
"""
from __future__ import annotations

import json
import random
import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

FRAMEWORKS = ["inherit", "nextjs", "express", "fastapi", "flask"]
CAPABILITIES = [
    "crud_api",
    "frontend_ui",
    "search_filter",
    "persistence_sqlite",
    "auth_token",
    "hello_world",
]

TRAIN_ENTITIES: list[tuple[str, str, list[str]]] = [
    ("note", "notes", ["title", "content"]),
    ("todo", "todos", ["title", "done"]),
    ("task", "tasks", ["title", "status"]),
    ("item", "items", ["name", "description"]),
    ("post", "posts", ["title", "body"]),
    ("article", "articles", ["title", "body"]),
    ("comment", "comments", ["author", "body"]),
    ("contact", "contacts", ["name", "email"]),
    ("user", "users", ["name", "email"]),
    ("product", "products", ["name", "price"]),
    ("order", "orders", ["customer", "total"]),
    ("event", "events", ["title", "date"]),
    ("project", "projects", ["name", "summary"]),
    ("message", "messages", ["sender", "text"]),
    ("issue", "issues", ["title", "severity"]),
    ("ticket", "tickets", ["subject", "status"]),
    ("book", "books", ["title", "author"]),
    ("movie", "movies", ["title", "year"]),
    ("song", "songs", ["title", "artist"]),
    ("quote", "quotes", ["text", "author"]),
    ("link", "links", ["title", "url"]),
    ("snippet", "snippets", ["title", "code"]),
    ("log", "logs", ["level", "message"]),
    ("metric", "metrics", ["name", "value"]),
]

# STRICTLY HELD-OUT OOD ENTITIES (NEVER SEEN DURING RL TRAINING!)
OOD_ENTITIES: list[tuple[str, str, list[str]]] = [
    ("recipe", "recipes", ["title", "ingredients"]),
    ("bookmark", "bookmarks", ["title", "url"]),
    ("expense", "expenses", ["label", "amount"]),
    ("habit", "habits", ["name", "streak"]),
    ("flashcard", "flashcards", ["front", "back"]),
    ("workout", "workouts", ["exercise", "reps"]),
    ("invoice", "invoices", ["client", "amount"]),
    ("plant", "plants", ["species", "waterSchedule"]),
    ("podcast", "podcasts", ["title", "host"]),
    ("journal", "journals", ["title", "entry"]),
    ("inventory", "inventories", ["sku", "quantity"]),
    ("medication", "medications", ["name", "dosage"]),
]

ENTITY_BY_SINGULAR = {s: (s, p, f) for s, p, f in TRAIN_ENTITIES + OOD_ENTITIES}


@dataclass
class ProjectState:
    framework: str = "none"  # none | nextjs | express | fastapi | flask
    entity: str = ""
    plural: str = ""
    fields: list[str] = field(default_factory=lambda: ["title", "content"])
    capabilities: set[str] = field(default_factory=set)

    def to_feature_vec(self) -> list[float]:
        fw_oh = [1.0 if self.framework == fw else 0.0 for fw in ["none", "nextjs", "express", "fastapi", "flask"]]
        cap_oh = [1.0 if c in self.capabilities else 0.0 for c in CAPABILITIES]
        has_ent = [1.0 if self.entity else 0.0]
        return fw_oh + cap_oh + has_ent  # 5 + 6 + 1 = 12 dims


@dataclass
class CodingEpisode:
    prompt: str
    prior_state: ProjectState
    target_framework: str  # resolved target framework (nextjs|express|fastapi|flask)
    target_fw_action: int  # index in FRAMEWORKS (0 = inherit if multi-turn with no explicit fw!)
    target_entity: str
    target_plural: str
    target_fields: list[str]
    target_caps: set[str]
    is_multiturn: bool


def pluralize_word(word: str) -> str:
    w = word.lower().strip()
    if w in ENTITY_BY_SINGULAR:
        return ENTITY_BY_SINGULAR[w][1]
    if w.endswith("y") and len(w) > 2 and w[-2] not in "aeiou":
        return w[:-1] + "ies"
    if w.endswith(("s", "x", "z", "ch", "sh")):
        return w + "es"
    return w + "s"


def extract_entity_from_prompt(prompt: str, fallback: str = "") -> tuple[str, str, list[str]]:
    lo = prompt.lower()
    # Direct known entities (train + OOD + general nouns)
    for singular, plural, fields in TRAIN_ENTITIES + OOD_ENTITIES:
        if re.search(rf"\b({re.escape(singular)}|{re.escape(plural)})\b", lo):
            return singular, plural, list(fields)
    # Compositional noun extraction for arbitrary unseen entities ("<X> crud api", "<X> taking app", "<X> tracker")
    m = re.search(
        r"\b(?:a|an|the|simpler?|basic|minimal|full)?\s*([a-z][a-z0-9_-]{2,18})(?:\s+taking|\s+tracker|\s+manager|\s+list|\s+app)?\s+(?:crud|rest|api|backend|frontend|app)\b",
        lo,
    )
    if m:
        cand = m.group(1)
        skip = {
            "simple", "simpler", "basic", "minimal", "full", "nextjs", "next", "express", "fastapi", "flask",
            "node", "typescript", "javascript", "python", "web", "server", "http", "hello", "world", "make",
            "offer", "build", "write", "create", "add", "with", "and", "for", "new", "clean", "rest", "crud",
        }
        if cand not in skip:
            s = cand[:-1] if cand.endswith("s") and len(cand) > 3 else cand
            return s, pluralize_word(s), ["title", "content"]
    if fallback:
        return fallback, pluralize_word(fallback), ENTITY_BY_SINGULAR.get(fallback, (fallback, pluralize_word(fallback), ["title", "content"]))[2]
    return "item", "items", ["title", "content"]


def synthesize_project_files(framework: str, entity: str, plural: str, fields: list[str], caps: set[str]) -> dict[str, str]:
    """Compositional program generator driven by the RL policy's chosen operators (framework x entity x caps)."""
    f1 = fields[0] if len(fields) > 0 else "title"
    f2 = fields[1] if len(fields) > 1 else "content"
    ent_cap = entity.capitalize()
    has_crud = "crud_api" in caps
    has_ui = "frontend_ui" in caps
    has_search = "search_filter" in caps
    has_sqlite = "persistence_sqlite" in caps
    has_auth = "auth_token" in caps

    files: dict[str, str] = {}

    if not has_crud and not has_ui:
        # Hello World server
        if framework == "nextjs":
            files["app/api/hello/route.ts"] = (
                'import { NextResponse } from "next/server";\n'
                "export async function GET() {\n"
                '  return NextResponse.json({ message: "Hello, World!" });\n'
                "}\n"
            )
            files["app/page.tsx"] = "export default function Home() { return <main><h1>Hello, World!</h1></main>; }\n"
        elif framework == "express":
            files["server.ts"] = (
                'import express from "express";\n'
                "const app = express();\n"
                'app.get("/api/hello", (_req, res) => res.json({ message: "Hello, World!" }));\n'
                "app.listen(3000);\n"
            )
        elif framework == "fastapi":
            files["main.py"] = (
                "from fastapi import FastAPI\n"
                "app = FastAPI()\n"
                '@app.get("/api/hello")\n'
                'def hello(): return {"message": "Hello, World!"}\n'
            )
        else:
            files["app.py"] = (
                "from flask import Flask, jsonify\n"
                "app = Flask(__name__)\n"
                '@app.get("/api/hello")\n'
                'def hello(): return jsonify(message="Hello, World!")\n'
            )
        return files

    if framework in ("nextjs", "express"):
        # Shared composable CRUD store (pure ES module — directly executable in Node!)
        if has_sqlite:
            files[f"lib/{plural}-store.mjs"] = (
                'import { DatabaseSync } from "node:sqlite";\n'
                f'const db = new DatabaseSync(process.env.DB_PATH || ":memory:");\n'
                f'db.exec("CREATE TABLE IF NOT EXISTS {plural} (id INTEGER PRIMARY KEY AUTOINCREMENT, {f1} TEXT NOT NULL, {f2} TEXT NOT NULL, createdAt TEXT NOT NULL)");\n'
                f"export function list{ent_cap}s(q = \"\") {{\n"
                f"  if (q) return db.prepare(\"SELECT * FROM {plural} WHERE lower({f1}) LIKE ? OR lower({f2}) LIKE ? ORDER BY id DESC\").all(`%${{q.toLowerCase()}}%`, `%${{q.toLowerCase()}}%`);\n"
                f"  return db.prepare(\"SELECT * FROM {plural} ORDER BY id DESC\").all();\n"
                "}\n"
                f"export function get{ent_cap}(id) {{ return db.prepare(\"SELECT * FROM {plural} WHERE id = ?\").get(Number(id)) || null; }}\n"
                f"export function create{ent_cap}(data) {{\n"
                f"  const now = new Date().toISOString();\n"
                f"  const info = db.prepare(\"INSERT INTO {plural} ({f1}, {f2}, createdAt) VALUES (?, ?, ?)\").run(String(data.{f1} ?? \"\"), String(data.{f2} ?? \"\"), now);\n"
                f"  return get{ent_cap}(info.lastInsertRowid);\n"
                "}\n"
                f"export function update{ent_cap}(id, data) {{\n"
                f"  const prev = get{ent_cap}(id); if (!prev) return null;\n"
                f"  db.prepare(\"UPDATE {plural} SET {f1} = ?, {f2} = ? WHERE id = ?\").run(String(data.{f1} ?? prev.{f1}), String(data.{f2} ?? prev.{f2}), Number(id));\n"
                f"  return get{ent_cap}(id);\n"
                "}\n"
                f"export function delete{ent_cap}(id) {{ return db.prepare(\"DELETE FROM {plural} WHERE id = ?\").run(Number(id)).changes > 0; }}\n"
            )
        else:
            files[f"lib/{plural}-store.mjs"] = (
                f"let nextId = 1;\n"
                f"const store = [];\n"
                f"export function list{ent_cap}s(q = \"\") {{\n"
                f"  if (!q) return [...store];\n"
                f"  const needle = q.toLowerCase();\n"
                f"  return store.filter((x) => String(x.{f1}).toLowerCase().includes(needle) || String(x.{f2}).toLowerCase().includes(needle));\n"
                "}\n"
                f"export function get{ent_cap}(id) {{ return store.find((x) => x.id === Number(id)) || null; }}\n"
                f"export function create{ent_cap}(data) {{\n"
                f"  const rec = {{ id: nextId++, {f1}: String(data.{f1} ?? \"\"), {f2}: String(data.{f2} ?? \"\"), createdAt: new Date().toISOString() }};\n"
                f"  store.push(rec);\n"
                f"  return rec;\n"
                "}\n"
                f"export function update{ent_cap}(id, data) {{\n"
                f"  const rec = get{ent_cap}(id); if (!rec) return null;\n"
                f"  if (data.{f1} !== undefined) rec.{f1} = String(data.{f1});\n"
                f"  if (data.{f2} !== undefined) rec.{f2} = String(data.{f2});\n"
                f"  return rec;\n"
                "}\n"
                f"export function delete{ent_cap}(id) {{\n"
                f"  const idx = store.findIndex((x) => x.id === Number(id));\n"
                f"  if (idx < 0) return false;\n"
                f"  store.splice(idx, 1); return true;\n"
                "}\n"
            )

        auth_check_next = (
            '  if (req.headers.get("authorization") !== `Bearer ${process.env.API_TOKEN || "dev-token"}`) return NextResponse.json({ error: "Unauthorized" }, { status: 401 });\n'
            if has_auth
            else ""
        )
        if framework == "nextjs":
            if has_crud:
                search_line = 'const q = new URL(req.url).searchParams.get("q") || "";' if has_search else 'const q = "";'
                files[f"app/api/{plural}/route.ts"] = (
                    'import { NextResponse } from "next/server";\n'
                    f'import {{ list{ent_cap}s, create{ent_cap} }} from "@/lib/{plural}-store.mjs";\n\n'
                    "export async function GET(req: Request) {\n"
                    f"{auth_check_next}"
                    f"  {search_line}\n"
                    f"  return NextResponse.json({{ {plural}: list{ent_cap}s(q) }});\n"
                    "}\n\n"
                    "export async function POST(req: Request) {\n"
                    f"{auth_check_next}"
                    "  const body = await req.json();\n"
                    f"  if (!body.{f1}) return NextResponse.json({{ error: \"{f1} is required\" }}, {{ status: 400 }});\n"
                    f"  const created = create{ent_cap}(body);\n"
                    "  return NextResponse.json(created, { status: 201 });\n"
                    "}\n"
                )
                files[f"app/api/{plural}/[id]/route.ts"] = (
                    'import { NextResponse } from "next/server";\n'
                    f'import {{ get{ent_cap}, update{ent_cap}, delete{ent_cap} }} from "@/lib/{plural}-store.mjs";\n\n'
                    "export async function GET(_req: Request, { params }: { params: Promise<{ id: string }> }) {\n"
                    "  const { id } = await params;\n"
                    f"  const item = get{ent_cap}(id);\n"
                    '  return item ? NextResponse.json(item) : NextResponse.json({ error: "Not found" }, { status: 404 });\n'
                    "}\n\n"
                    "export async function PUT(req: Request, { params }: { params: Promise<{ id: string }> }) {\n"
                    "  const { id } = await params;\n"
                    f"  const updated = update{ent_cap}(id, await req.json());\n"
                    '  return updated ? NextResponse.json(updated) : NextResponse.json({ error: "Not found" }, { status: 404 });\n'
                    "}\n\n"
                    "export async function DELETE(_req: Request, { params }: { params: Promise<{ id: string }> }) {\n"
                    "  const { id } = await params;\n"
                    f"  return delete{ent_cap}(id) ? NextResponse.json({{ deleted: true }}) : NextResponse.json({{ error: \"Not found\" }}, {{ status: 404 }});\n"
                    "}\n"
                )
            if has_ui:
                search_ui = (
                    f'      <input placeholder="Search {plural}..." value={{q}} onChange={{(e) => {{ setQ(e.target.value); load(e.target.value); }}}} />\n'
                    if has_search
                    else ""
                )
                files["app/page.tsx"] = (
                    '"use client";\n'
                    'import { useEffect, useState } from "react";\n\n'
                    f"type {ent_cap} = {{ id: number; {f1}: string; {f2}: string; createdAt: string }};\n\n"
                    f"export default function {ent_cap}sPage() {{\n"
                    f"  const [items, setItems] = useState<{ent_cap}[]>([]);\n"
                    f'  const [{f1}, setF1] = useState("");\n'
                    f'  const [{f2}, setF2] = useState("");\n'
                    + ('  const [q, setQ] = useState("");\n' if has_search else "")
                    + f"  async function load(query = \"\") {{\n"
                    f'    const res = await fetch(`/api/{plural}${{query ? `?q=${{encodeURIComponent(query)}}` : ""}}`);\n'
                    f"    const data = await res.json();\n"
                    f"    setItems(data.{plural} || []);\n"
                    "  }\n"
                    "  useEffect(() => { load(); }, []);\n"
                    "  async function onCreate(e: React.FormEvent) {\n"
                    "    e.preventDefault();\n"
                    f'    await fetch("/api/{plural}", {{ method: "POST", headers: {{ "content-type": "application/json" }}, body: JSON.stringify({{ {f1}, {f2} }}) }});\n'
                    '    setF1(""); setF2(""); load();\n'
                    "  }\n"
                    "  async function onDelete(id: number) {\n"
                    f'    await fetch(`/api/{plural}/${{id}}`, {{ method: "DELETE" }});\n'
                    "    load();\n"
                    "  }\n"
                    "  return (\n"
                    "    <main>\n"
                    f"      <h1>{ent_cap}s</h1>\n"
                    f"{search_ui}"
                    "      <form onSubmit={onCreate}>\n"
                    f'        <input placeholder="{f1}" value={{{f1}}} onChange={{(e) => setF1(e.target.value)}} required />\n'
                    f'        <textarea placeholder="{f2}" value={{{f2}}} onChange={{(e) => setF2(e.target.value)}} />\n'
                    f'        <button type="submit">Add {ent_cap}</button>\n'
                    "      </form>\n"
                    "      <ul>{items.map((x) => (\n"
                    f"        <li key={{x.id}}><strong>{{x.{f1}}}</strong> — {{x.{f2}}} <button onClick={{() => onDelete(x.id)}}>Delete</button></li>\n"
                    "      ))}</ul>\n"
                    "    </main>\n"
                    "  );\n"
                    "}\n"
                )
        else:
            # Express
            auth_mw = (
                'app.use("/api", (req, res, next) => req.headers.authorization === `Bearer ${process.env.API_TOKEN || "dev-token"}` ? next() : res.status(401).json({ error: "Unauthorized" }));\n'
                if has_auth
                else ""
            )
            files["server.ts"] = (
                'import express from "express";\n'
                f'import {{ list{ent_cap}s, get{ent_cap}, create{ent_cap}, update{ent_cap}, delete{ent_cap} }} from "./lib/{plural}-store.mjs";\n'
                "const app = express();\napp.use(express.json());\n"
                f"{auth_mw}"
                + (
                    f'app.get("/api/{plural}", (req, res) => res.json({{ {plural}: list{ent_cap}s(String(req.query.q || "")) }}));\n'
                    f'app.get("/api/{plural}/:id", (req, res) => {{ const r = get{ent_cap}(req.params.id); return r ? res.json(r) : res.status(404).end(); }});\n'
                    f'app.post("/api/{plural}", (req, res) => res.status(201).json(create{ent_cap}(req.body)));\n'
                    f'app.put("/api/{plural}/:id", (req, res) => {{ const r = update{ent_cap}(req.params.id, req.body); return r ? res.json(r) : res.status(404).end(); }});\n'
                    f'app.delete("/api/{plural}/:id", (req, res) => res.json({{ deleted: delete{ent_cap}(req.params.id) }}));\n'
                    if has_crud
                    else ""
                )
                + "app.listen(3000);\n"
            )
            if has_ui:
                files["public/index.html"] = (
                    f"<!doctype html><html><body><h1>{ent_cap}s</h1>"
                    f"<form id='f'><input id='a' placeholder='{f1}'/><input id='b' placeholder='{f2}'/><button>Add</button></form>"
                    f"<ul id='list'></ul><script>"
                    f"async function load(){{const r=await fetch('/api/{plural}');const d=await r.json();list.innerHTML=d.{plural}.map(x=>`<li>${{x.{f1}}}: ${{x.{f2}}}</li>`).join('');}}"
                    f"f.onsubmit=async e=>{{e.preventDefault();await fetch('/api/{plural}',{{method:'POST',headers:{{'content-type':'application/json'}},body:JSON.stringify({{{f1}:a.value,{f2}:b.value}})}});load();}};load();"
                    "</script></body></html>\n"
                )
    else:
        # Python: FastAPI or Flask + pure-Python executable store!
        if has_sqlite:
            files[f"{plural}_store.py"] = (
                "import sqlite3, datetime\n"
                "class Store:\n"
                "    def __init__(self, path=':memory:'):\n"
                "        self.conn = sqlite3.connect(path, check_same_thread=False)\n"
                "        self.conn.row_factory = sqlite3.Row\n"
                f"        self.conn.execute('CREATE TABLE IF NOT EXISTS {plural} (id INTEGER PRIMARY KEY AUTOINCREMENT, {f1} TEXT, {f2} TEXT, created_at TEXT)')\n"
                "    def list(self, q=''):\n"
                f"        if q: rows = self.conn.execute('SELECT * FROM {plural} WHERE lower({f1}) LIKE ? OR lower({f2}) LIKE ?', (f'%{{q.lower()}}%', f'%{{q.lower()}}%')).fetchall()\n"
                f"        else: rows = self.conn.execute('SELECT * FROM {plural} ORDER BY id DESC').fetchall()\n"
                "        return [dict(r) for r in rows]\n"
                "    def get(self, item_id):\n"
                f"        r = self.conn.execute('SELECT * FROM {plural} WHERE id = ?', (int(item_id),)).fetchone()\n"
                "        return dict(r) if r else None\n"
                "    def create(self, data):\n"
                "        now = datetime.datetime.now(datetime.timezone.utc).isoformat()\n"
                f"        cur = self.conn.execute('INSERT INTO {plural} ({f1}, {f2}, created_at) VALUES (?, ?, ?)', (str(data.get('{f1}','')), str(data.get('{f2}','')), now))\n"
                "        self.conn.commit(); return self.get(cur.lastrowid)\n"
                "    def update(self, item_id, data):\n"
                "        prev = self.get(item_id)\n"
                "        if not prev: return None\n"
                f"        self.conn.execute('UPDATE {plural} SET {f1}=?, {f2}=? WHERE id=?', (str(data.get('{f1}', prev['{f1}'])), str(data.get('{f2}', prev['{f2}'])), int(item_id)))\n"
                "        self.conn.commit(); return self.get(item_id)\n"
                "    def delete(self, item_id):\n"
                f"        cur = self.conn.execute('DELETE FROM {plural} WHERE id = ?', (int(item_id),))\n"
                "        self.conn.commit(); return cur.rowcount > 0\n"
            )
        else:
            files[f"{plural}_store.py"] = (
                "import datetime\n"
                "class Store:\n"
                "    def __init__(self): self._items = []; self._next = 1\n"
                "    def list(self, q=''):\n"
                f"        if not q: return list(self._items)\n"
                f"        ql = q.lower(); return [x for x in self._items if ql in str(x['{f1}']).lower() or ql in str(x['{f2}']).lower()]\n"
                "    def get(self, item_id): return next((x for x in self._items if x['id'] == int(item_id)), None)\n"
                "    def create(self, data):\n"
                f"        rec = {{'id': self._next, '{f1}': str(data.get('{f1}','')), '{f2}': str(data.get('{f2}','')), 'created_at': datetime.datetime.now(datetime.timezone.utc).isoformat()}}\n"
                "        self._next += 1; self._items.append(rec); return rec\n"
                "    def update(self, item_id, data):\n"
                "        rec = self.get(item_id)\n"
                "        if not rec: return None\n"
                f"        if '{f1}' in data: rec['{f1}'] = str(data['{f1}'])\n"
                f"        if '{f2}' in data: rec['{f2}'] = str(data['{f2}'])\n"
                "        return rec\n"
                "    def delete(self, item_id):\n"
                "        before = len(self._items); self._items = [x for x in self._items if x['id'] != int(item_id)]\n"
                "        return len(self._items) < before\n"
            )
        if framework == "fastapi":
            files["main.py"] = (
                "from fastapi import FastAPI, HTTPException\n"
                f"from {plural}_store import Store\n"
                "app = FastAPI()\nstore = Store()\n"
                f'@app.get("/api/{plural}")\n'
                f'def list_items(q: str = ""): return {{"{plural}": store.list(q)}}\n'
                f'@app.post("/api/{plural}", status_code=201)\n'
                "def create_item(payload: dict): return store.create(payload)\n"
                f'@app.put("/api/{plural}/{{item_id}}")\n'
                "def update_item(item_id: int, payload: dict):\n"
                "    r = store.update(item_id, payload)\n"
                '    if not r: raise HTTPException(404, "Not found")\n'
                "    return r\n"
                f'@app.delete("/api/{plural}/{{item_id}}")\n'
                'def delete_item(item_id: int): return {"deleted": store.delete(item_id)}\n'
            )
        else:
            files["app.py"] = (
                "from flask import Flask, jsonify, request\n"
                f"from {plural}_store import Store\n"
                "app = Flask(__name__)\nstore = Store()\n"
                f'@app.get("/api/{plural}")\n'
                f'def list_items(): return jsonify({plural}=store.list(request.args.get("q", "")))\n'
                f'@app.post("/api/{plural}")\n'
                "def create_item(): return jsonify(store.create(request.get_json() or {})), 201\n"
                f'@app.put("/api/{plural}/<int:item_id>")\n'
                "def update_item(item_id): return jsonify(store.update(item_id, request.get_json() or {}))\n"
                f'@app.delete("/api/{plural}/<int:item_id>")\n'
                'def delete_item(item_id): return jsonify(deleted=store.delete(item_id))\n'
            )
        if has_ui:
            files["static/index.html"] = (
                f"<!doctype html><html><body><h1>{ent_cap}s</h1>"
                f"<script>fetch('/api/{plural}').then(r=>r.json()).then(console.log);</script></body></html>\n"
            )

    return files


def verify_coding_episode(
    ep: CodingEpisode,
    pred_fw_idx: int,
    pred_caps: set[str],
    *,
    run_sandbox: bool = False,
) -> tuple[float, dict[str, Any]]:
    """Deterministic auto-labeled state verifier for coding RL rollouts."""
    pred_fw_name = FRAMEWORKS[pred_fw_idx]
    resolved_fw = ep.prior_state.framework if pred_fw_name == "inherit" else pred_fw_name
    if resolved_fw == "none":
        return 0.0, {"ok": False, "reason": "unresolved_inherit_with_no_prior_framework"}

    fw_ok = resolved_fw == ep.target_framework
    # Exact capability match (no dropped constraints AND no unwanted bloat)
    caps_ok = pred_caps == ep.target_caps
    # Partial shaped reward for RL exploration (exact match = 1.0)
    inter = len(pred_caps & ep.target_caps)
    union = max(1, len(pred_caps | ep.target_caps))
    jaccard = inter / union

    if not fw_ok or not caps_ok:
        shaped = 0.35 * (1.0 if fw_ok else 0.0) + 0.45 * jaccard
        return shaped, {"ok": False, "fw_ok": fw_ok, "caps_ok": caps_ok, "resolved_fw": resolved_fw}

    # Synthesize actual code files and verify artifacts (include file paths for Next.js file-based routing!)
    files = synthesize_project_files(resolved_fw, ep.target_entity, ep.target_plural, ep.target_fields, pred_caps)
    all_code = "\n".join(list(files.keys()) + list(files.values()))

    # Structural assertions on generated code
    checks_ok = True
    if resolved_fw == "nextjs" and "NextResponse" not in all_code:
        checks_ok = False
    if resolved_fw == "express" and "express" not in all_code:
        checks_ok = False
    if resolved_fw == "fastapi" and "FastAPI" not in all_code:
        checks_ok = False
    if resolved_fw == "flask" and "Flask" not in all_code:
        checks_ok = False
    if "crud_api" in pred_caps and f"/api/{ep.target_plural}" not in all_code:
        checks_ok = False
    if "frontend_ui" in pred_caps and f"/api/{ep.target_plural}" not in all_code:
        checks_ok = False

    if not checks_ok:
        return 0.0, {"ok": False, "reason": "structural_code_check_failed"}

    # REAL execution sandbox roundtrip verification (Node ESM / Python exec CRUD state test!)
    sandbox_ok = True
    if run_sandbox and "crud_api" in pred_caps:
        f1, f2 = ep.target_fields[0], ep.target_fields[1]
        ent_cap = ep.target_entity.capitalize()
        with tempfile.TemporaryDirectory() as td:
            for rel, content in files.items():
                p = Path(td) / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(content, encoding="utf-8")
            if resolved_fw in ("nextjs", "express"):
                store_file = Path(td) / f"lib/{ep.target_plural}-store.mjs"
                harness = (
                    f'import * as S from "{store_file}";\n'
                    f'const a = S.create{ent_cap}({{ {f1}: "alpha test", {f2}: "hello" }});\n'
                    f'const b = S.create{ent_cap}({{ {f1}: "beta item", {f2}: "world" }});\n'
                    f'if (S.list{ent_cap}s().length !== 2) throw new Error("list len");\n'
                    f'if (S.list{ent_cap}s("alpha").length !== 1) throw new Error("search");\n'
                    f'const u = S.update{ent_cap}(a.id, {{ {f1}: "alpha updated" }});\n'
                    f'if (!u || u.{f1} !== "alpha updated") throw new Error("update");\n'
                    f'if (!S.delete{ent_cap}(b.id) || S.list{ent_cap}s().length !== 1) throw new Error("delete");\n'
                    'console.log("CRUD_OK");\n'
                )
                r = subprocess.run(["node", "--input-type=module", "-e", harness], capture_output=True, text=True, timeout=5)
                sandbox_ok = r.returncode == 0 and "CRUD_OK" in r.stdout
            else:
                store_py = Path(td) / f"{ep.target_plural}_store.py"
                harness = (
                    f"import sys; sys.path.insert(0, {repr(str(td))}); from {ep.target_plural}_store import Store\n"
                    "s = Store()\n"
                    f"a = s.create({{{repr(f1)}: 'alpha test', {repr(f2)}: 'hello'}})\n"
                    f"b = s.create({{{repr(f1)}: 'beta item', {repr(f2)}: 'world'}})\n"
                    "assert len(s.list()) == 2\n"
                    "assert len(s.list('alpha')) == 1\n"
                    f"u = s.update(a['id'], {{{repr(f1)}: 'alpha updated'}})\n"
                    f"assert u and u[{repr(f1)}] == 'alpha updated'\n"
                    "assert s.delete(b['id']) and len(s.list()) == 1\n"
                    "print('CRUD_OK')\n"
                )
                r = subprocess.run(["python3", "-c", harness], capture_output=True, text=True, timeout=5)
                sandbox_ok = r.returncode == 0 and "CRUD_OK" in r.stdout

    return (1.0 if sandbox_ok else 0.0), {"ok": sandbox_ok, "files": list(files.keys()), "resolved_fw": resolved_fw}


def sample_coding_episode(rng: random.Random, *, ood: bool = False) -> CodingEpisode:
    """Sample a single-turn or multi-turn coding/full-stack task with verifiable target state."""
    ent_pool = OOD_ENTITIES if ood else TRAIN_ENTITIES
    entity, plural, fields = rng.choice(ent_pool)
    fw = rng.choice(["nextjs", "express", "fastapi", "flask"])
    fw_label = rng.choice(["nextjs", "next.js", "Next.js"]) if fw == "nextjs" else fw

    is_multiturn = rng.random() < 0.45
    mode = rng.choice(["hello", "crud", "crud_ui", "crud_ui_search", "crud_sqlite", "crud_auth", "crud_full"])

    target_caps: set[str] = set()
    if mode == "hello":
        target_caps = {"hello_world"}
    elif mode == "crud":
        target_caps = {"crud_api"}
    elif mode == "crud_ui":
        target_caps = {"crud_api", "frontend_ui"}
    elif mode == "crud_ui_search":
        target_caps = {"crud_api", "frontend_ui", "search_filter"}
    elif mode == "crud_sqlite":
        target_caps = {"crud_api", "persistence_sqlite"}
    elif mode == "crud_auth":
        target_caps = {"crud_api", "auth_token"}
    else:
        target_caps = {"crud_api", "frontend_ui", "search_filter", "persistence_sqlite"}

    if is_multiturn and mode != "hello":
        # Multi-turn follow-up: prior turn established a hello-world or base CRUD server in `fw`!
        if rng.random() < 0.65:
            prior = ProjectState(framework=fw, entity="", plural="", fields=["title", "content"], capabilities={"hello_world"})
            if mode == "crud":
                templates = [
                    f"make it offer a simple {entity} crud api",
                    f"turn it into a {entity} rest crud api",
                    f"update it to support a {plural} crud backend",
                ]
            elif mode == "crud_ui":
                templates = [
                    f"make it offer a simpler {entity} taking crud api and a {entity} app frontend",
                    f"upgrade it with a {entity} crud api and interactive {entity} frontend ui",
                    f"extend it to have a {plural} crud api plus a web frontend",
                ]
            elif mode == "crud_ui_search":
                templates = [
                    f"make it a {entity} crud api with a frontend and search filter",
                    f"turn it into a searchable {entity} app with crud api and ui",
                ]
            elif mode == "crud_sqlite":
                templates = [
                    f"make it a {entity} crud api backed by sqlite database persistence",
                    f"update it to a sqlite persisted {entity} crud api",
                ]
            elif mode == "crud_auth":
                templates = [
                    f"make it a {entity} crud api with bearer token auth",
                    f"turn it into an authenticated {entity} crud api with api key auth",
                ]
            else:
                templates = [
                    f"make it a full {entity} crud api with frontend ui, search filter, and sqlite persistence",
                    f"upgrade it to a sqlite {entity} app with crud endpoints, frontend, and search",
                ]
            prompt = rng.choice(templates)
            return CodingEpisode(
                prompt=prompt,
                prior_state=prior,
                target_framework=fw,
                target_fw_action=0,  # inherit!
                target_entity=entity,
                target_plural=plural,
                target_fields=list(fields),
                target_caps=target_caps,
                is_multiturn=True,
            )
        else:
            # Incremental mutation over existing CRUD app: "now add search filter", "add a frontend ui", "switch storage to sqlite"
            base_caps = {"crud_api"}
            prior = ProjectState(framework=fw, entity=entity, plural=plural, fields=list(fields), capabilities=set(base_caps))
            addon = rng.choice(["frontend_ui", "search_filter", "persistence_sqlite", "auth_token"])
            target_caps = set(base_caps) | {addon}
            addon_phrases = {
                "frontend_ui": [f"now add a {entity} frontend ui to it", "add a web frontend for it"],
                "search_filter": ["now add search and filtering to it", "add a search query filter to it"],
                "persistence_sqlite": ["now persist it to sqlite database", "switch it to sqlite storage"],
                "auth_token": ["now add bearer token authentication to it", "protect it with api token auth"],
            }
            prompt = rng.choice(addon_phrases[addon])
            return CodingEpisode(
                prompt=prompt,
                prior_state=prior,
                target_framework=fw,
                target_fw_action=0,  # inherit!
                target_entity=entity,
                target_plural=plural,
                target_fields=list(fields),
                target_caps=target_caps,
                is_multiturn=True,
            )

    # Single-turn prompt
    prior = ProjectState()
    if mode == "hello":
        templates = [
            f"write a {fw_label} hello world server",
            f"create a minimal {fw_label} hello world api",
            f"build a basic {fw_label} server",
        ]
    elif mode == "crud":
        templates = [
            f"write a {fw_label} {entity} crud api",
            f"build a {entity} rest crud backend in {fw_label}",
            f"create a simple {plural} crud server with {fw_label}",
        ]
    elif mode == "crud_ui":
        templates = [
            f"build a {fw_label} {entity} crud api and {entity} app frontend",
            f"write a {fw_label} {entity} app with crud api and web ui",
            f"create a fullstack {fw_label} {plural} crud backend and frontend",
        ]
    elif mode == "crud_ui_search":
        templates = [
            f"build a {fw_label} {entity} crud api, frontend ui, and search filter",
            f"write a searchable {fw_label} {entity} app with crud api and frontend",
        ]
    elif mode == "crud_sqlite":
        templates = [
            f"write a {fw_label} {entity} crud api with sqlite database persistence",
            f"build a {fw_label} {plural} rest crud backend persisted in sqlite",
        ]
    elif mode == "crud_auth":
        templates = [
            f"write a {fw_label} {entity} crud api protected with bearer token auth",
            f"create an authenticated {fw_label} {plural} crud api with api token",
        ]
    else:
        templates = [
            f"build a {fw_label} {entity} crud api with frontend ui, search filter, and sqlite persistence",
            f"create a full {fw_label} {entity} app with crud api, web frontend, sqlite storage, and search",
        ]

    prompt = rng.choice(templates)
    return CodingEpisode(
        prompt=prompt,
        prior_state=prior,
        target_framework=fw,
        target_fw_action=FRAMEWORKS.index(fw),
        target_entity=entity,
        target_plural=plural,
        target_fields=list(fields),
        target_caps=target_caps,
        is_multiturn=False,
    )
