/**
 * Per-Chat Vanilla-File Workspace Engine (`ChatWorkspaceManager`).
 *
 * Every chat has a real working directory on disk (`<root>/chat-<id>/`).
 * Both the human user and DICK read, create, edit, run, and delete the exact same vanilla files:
 *   - `*.3d.tsx`          : Real CommandAGI 3D JSX scenes (blank when created; live-parsed into 3D primitives)
 *   - `*.vse.json`        : Multi-track Video Sequence Editor timelines (blank when created; video/overlay/audio clips)
 *   - `*.world.json`      : Physics / robot / multi-agent 3D worlds (blank when created)
 *   - `checklist*.md`     : Real Markdown `- [ ]` / `- [x]` checklists
 *   - `*.md`, `*.txt`     : Real Markdown notes & prose
 *   - `*.py`, `*.js`, `*.ts`, `*.html`, `*.csv`, `*.json`, images, and any uploaded files
 *
 * No canned templates. No shadow database. Vanilla files ARE the single source of truth.
 */
import { execFile } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { promisify } from "node:util";
const execFileAsync = promisify(execFile);
// ─── Vanilla-File Parsers & Mutators ─────────────────────────────────────────
export function inferFileSurfaceKind(relPath, sampleContent) {
    const lo = relPath.toLowerCase();
    if (lo.endsWith(".3d.tsx") || lo.endsWith(".3d.jsx") || lo.endsWith(".3d.json"))
        return "3d";
    if (lo.endsWith(".vse.json"))
        return "vse";
    if (lo.endsWith(".world.json") || lo.endsWith(".sim.json"))
        return "world";
    if (lo.endsWith(".slides.json"))
        return "slides";
    if (lo.endsWith(".eda.json"))
        return "eda";
    if (/checklist/i.test(lo) && lo.endsWith(".md"))
        return "checklist";
    if (lo.endsWith(".md") && sampleContent && /^\s*-\s+\[[ xX]\]/m.test(sampleContent))
        return "checklist";
    if (lo.endsWith(".md") || lo.endsWith(".txt"))
        return "note";
    if (lo.endsWith(".html") || lo.endsWith(".htm"))
        return "html";
    if (lo.endsWith(".csv") || lo.endsWith(".tsv"))
        return "table";
    if (/\.(png|jpe?g|webp|gif|svg)$/.test(lo))
        return "image";
    return "code";
}
function parseTuple3(raw, fallback) {
    if (!raw)
        return fallback;
    const nums = raw.match(/-?\d+(?:\.\d+)?/g);
    if (!nums || nums.length < 3)
        return fallback;
    return [Number(nums[0]), Number(nums[1]), Number(nums[2])];
}
/**
 * Parse a real CommandAGI `.3d.tsx` file (supporting lowercase `<box>`, `<cylinder>`, `<sphere>`,
 * `<gear>`, `<torus>`, `<cone>`, `<robot>`, `<externalPart>` AND PascalCase equivalents) into
 * renderable 3D primitives directly from source text.
 */
export function parse3dTsx(source) {
    const asmMatch = /<assembly\b[^>]*\bname=["']([^"']+)["']/i.exec(source);
    const assemblyName = asmMatch ? asmMatch[1] : "Scene";
    const parts = [];
    const tagRx = /<(box|cylinder|sphere|gear|torus|cone|robot|externalPart)\b([^>]*?)\/?>/gi;
    let m;
    let idx = 0;
    while ((m = tagRx.exec(source)) !== null) {
        idx++;
        const rawTag = m[1].toLowerCase();
        const attrs = m[2] || "";
        const strAttr = (k) => {
            const rx = new RegExp(`\\b${k}\\s*=\\s*["']([^"']+)["']`, "i");
            return rx.exec(attrs)?.[1];
        };
        const arrAttr = (k) => {
            const rx = new RegExp(`\\b${k}\\s*=\\s*\\{\\s*\\[([^\\]]+)\\]\\s*\\}`, "i");
            return rx.exec(attrs)?.[1];
        };
        const placementPos = /\bposition\s*:\s*\[([^\]]+)\]/i.exec(attrs)?.[1];
        const shape = rawTag === "externalpart"
            ? "box"
            : rawTag;
        const id = strAttr("id") || `part_${idx}`;
        const name = strAttr("name") || id;
        const pos = parseTuple3(arrAttr("position") || arrAttr("pos") || placementPos, [0, 0, 0]);
        const size = parseTuple3(arrAttr("size"), shape === "sphere" ? [18, 18, 18] : [24, 24, 24]);
        const rot = parseTuple3(arrAttr("rotation") || arrAttr("rot"), [0, 0, 0]);
        const color = strAttr("color") || "#e2e8f0";
        parts.push({ id, name, shape, pos, size, rot, color });
    }
    return { assemblyName, parts };
}
export function format3dPartJsx(p) {
    const hasRot = Array.isArray(p.rot) && p.rot.some((v) => Math.abs(v) > 1e-9);
    const rotAttr = hasRot ? ` rotation={[${p.rot.join(", ")}]}` : "";
    return `    <${p.shape} id=${JSON.stringify(p.id)} name=${JSON.stringify(p.name)} position={[${p.pos.join(", ")}]} size={[${p.size.join(", ")}]}${rotAttr} color=${JSON.stringify(p.color)} />`;
}
export function insert3dTsxElements(source, parts) {
    const lines = parts.map(format3dPartJsx).join("\n");
    if (/<\/assembly>/i.test(source)) {
        return source.replace(/(\s*)<\/assembly>/i, `\n${lines}\n  </assembly>`);
    }
    return `export default () => (\n  <assembly name="Scene">\n${lines}\n  </assembly>\n);\n`;
}
export function clear3dTsxElements(source) {
    const asmMatch = /<assembly\b[^>]*\bname=["']([^"']+)["']/i.exec(source);
    const name = asmMatch ? asmMatch[1] : "Scene";
    return `// CommandAGI 3D Scene\nexport default () => (\n  <assembly name=${JSON.stringify(name)}>\n  </assembly>\n);\n`;
}
export function removeLast3dTsxElement(source) {
    const matches = [...source.matchAll(/^[ \t]*<(?:box|cylinder|sphere|gear|torus|cone|robot|externalPart)\b[^>]*\/?>[ \t]*\r?\n?/gim)];
    if (!matches.length)
        return source;
    const last = matches[matches.length - 1];
    const idx = last.index ?? 0;
    return source.slice(0, idx) + source.slice(idx + last[0].length);
}
export function parseChecklist(md) {
    const items = [];
    const lines = md.split(/\r?\n/);
    for (let i = 0; i < lines.length; i++) {
        const m = /^\s*-\s+\[([ xX])\]\s*(.*)$/.exec(lines[i]);
        if (m) {
            items.push({ lineIndex: i, checked: m[1].toLowerCase() === "x", text: m[2].trim() });
        }
    }
    return items;
}
export function toggleChecklistLine(md, lineIndex, forceState) {
    const lines = md.split(/\r?\n/);
    if (lineIndex < 0 || lineIndex >= lines.length)
        return md;
    const line = lines[lineIndex];
    const m = /^(\s*-\s+\[)([ xX])(\]\s*.*)$/.exec(line);
    if (!m)
        return md;
    const next = forceState !== undefined ? forceState : m[2].toLowerCase() !== "x";
    lines[lineIndex] = `${m[1]}${next ? "x" : " "}${m[3]}`;
    return lines.join("\n");
}
export function appendChecklistItems(md, texts) {
    const base = md.trimEnd();
    const additions = texts.map((t) => `- [ ] ${t.trim()}`).filter((x) => x.length > 6);
    if (!additions.length)
        return md;
    return `${base ? `${base}\n` : "# Checklist\n\n"}${additions.join("\n")}\n`;
}
export function parseVseDocument(raw) {
    try {
        const j = JSON.parse(raw);
        return {
            fps: Number(j.fps) || 30,
            resolution: Array.isArray(j.resolution) && j.resolution.length === 2 ? [Number(j.resolution[0]), Number(j.resolution[1])] : [1280, 720],
            durationSec: Number(j.durationSec) || 10,
            tracks: Array.isArray(j.tracks) ? j.tracks : ["video", "overlay", "audio"],
            clips: Array.isArray(j.clips) ? j.clips : [],
        };
    }
    catch {
        return { fps: 30, resolution: [1280, 720], durationSec: 10, tracks: ["video", "overlay", "audio"], clips: [] };
    }
}
export function parseWorldDocument(raw) {
    try {
        const j = JSON.parse(raw);
        return {
            name: String(j.name || "World"),
            gravity: Array.isArray(j.gravity) && j.gravity.length === 3 ? [Number(j.gravity[0]), Number(j.gravity[1]), Number(j.gravity[2])] : [0, -9.81, 0],
            simTimeSec: Number(j.simTimeSec) || 0,
            entities: Array.isArray(j.entities) ? j.entities : [],
        };
    }
    catch {
        return { name: "World", gravity: [0, -9.81, 0], simTimeSec: 0, entities: [] };
    }
}
// ─── ChatWorkspaceManager ────────────────────────────────────────────────────
export class ChatWorkspaceManager {
    rootDir;
    listeners = new Set();
    constructor(rootDir) {
        this.rootDir = path.resolve(rootDir);
        fs.mkdirSync(this.rootDir, { recursive: true });
    }
    onChange(fn) {
        this.listeners.add(fn);
        return () => this.listeners.delete(fn);
    }
    emit(ev) {
        for (const fn of this.listeners) {
            try {
                fn(ev);
            }
            catch { }
        }
    }
    sanitizeChatId(chatId) {
        return String(chatId || "default").replace(/[^a-zA-Z0-9_-]/g, "_").slice(0, 64) || "default";
    }
    getWorkspaceDir(chatId) {
        const dir = path.join(this.rootDir, `chat-${this.sanitizeChatId(chatId)}`);
        fs.mkdirSync(dir, { recursive: true });
        return dir;
    }
    resolveSafePath(chatId, relPath) {
        const base = this.getWorkspaceDir(chatId);
        const cleaned = String(relPath || "").replace(/^\/+/, "").trim();
        if (!cleaned || cleaned.includes("\0"))
            throw new Error("Invalid workspace file path.");
        const absPath = path.resolve(base, cleaned);
        if (absPath !== base && !absPath.startsWith(base + path.sep)) {
            throw new Error(`Path escapes workspace boundary: ${relPath}`);
        }
        const normRel = path.relative(base, absPath).split(path.sep).join("/");
        return { absPath, relPath: normRel };
    }
    listFiles(chatId) {
        const base = this.getWorkspaceDir(chatId);
        const out = [];
        const walk = (dir) => {
            let entries;
            try {
                entries = fs.readdirSync(dir, { withFileTypes: true });
            }
            catch {
                return;
            }
            for (const ent of entries) {
                const isUserDotfile = ent.isFile() && /^\.(?:env(?:\.[a-zA-Z0-9_-]+)?|gitignore|dockerignore|editorconfig|npmrc)$/i.test(ent.name);
                if ((!isUserDotfile && ent.name.startsWith(".")) || ent.name === "node_modules" || ent.name === "__pycache__")
                    continue;
                const full = path.join(dir, ent.name);
                if (ent.isDirectory()) {
                    walk(full);
                }
                else if (ent.isFile()) {
                    const st = fs.statSync(full);
                    const rel = path.relative(base, full).split(path.sep).join("/");
                    let sample;
                    if (rel.toLowerCase().endsWith(".md") && st.size < 65536) {
                        try {
                            sample = fs.readFileSync(full, "utf8").slice(0, 1200);
                        }
                        catch { }
                    }
                    out.push({
                        path: rel,
                        name: ent.name,
                        surfaceKind: inferFileSurfaceKind(rel, sample),
                        size: st.size,
                        mtimeMs: st.mtimeMs,
                    });
                }
            }
        };
        walk(base);
        out.sort((a, b) => b.mtimeMs - a.mtimeMs);
        return out;
    }
    readFile(chatId, relPath) {
        const { absPath, relPath: normRel } = this.resolveSafePath(chatId, relPath);
        if (!fs.existsSync(absPath) || !fs.statSync(absPath).isFile())
            return null;
        const st = fs.statSync(absPath);
        const isBinary = /\.(png|jpe?g|webp|gif|pdf|wasm|bin)$/i.test(normRel);
        const content = isBinary
            ? fs.readFileSync(absPath).toString("base64")
            : fs.readFileSync(absPath, "utf8");
        const surfaceKind = inferFileSurfaceKind(normRel, isBinary ? undefined : content.slice(0, 1200));
        return {
            meta: { path: normRel, name: path.basename(normRel), surfaceKind, size: st.size, mtimeMs: st.mtimeMs },
            content,
            isBinary,
        };
    }
    writeFile(chatId, relPath, content, actor = "DICK", summary) {
        const { absPath, relPath: normRel } = this.resolveSafePath(chatId, relPath);
        const existed = fs.existsSync(absPath);
        fs.mkdirSync(path.dirname(absPath), { recursive: true });
        if (Buffer.isBuffer(content)) {
            fs.writeFileSync(absPath, content);
        }
        else {
            fs.writeFileSync(absPath, content, "utf8");
        }
        const st = fs.statSync(absPath);
        const sample = typeof content === "string" ? content.slice(0, 1200) : undefined;
        const surfaceKind = inferFileSurfaceKind(normRel, sample);
        const meta = { path: normRel, name: path.basename(normRel), surfaceKind, size: st.size, mtimeMs: st.mtimeMs };
        this.emit({
            chatId: String(chatId),
            event: existed ? "edit" : "write",
            path: normRel,
            surfaceKind,
            actor,
            summary: summary || `${existed ? "Updated" : "Created"} ${normRel}`,
            at: new Date().toISOString(),
        });
        return meta;
    }
    deleteFile(chatId, relPath, actor = "user") {
        const { absPath, relPath: normRel } = this.resolveSafePath(chatId, relPath);
        if (!fs.existsSync(absPath))
            return false;
        fs.rmSync(absPath, { recursive: true, force: true });
        this.emit({
            chatId: String(chatId),
            event: "delete",
            path: normRel,
            actor,
            summary: `Deleted ${normRel}`,
            at: new Date().toISOString(),
        });
        return true;
    }
    /**
     * Create a CLEAN EMPTY blank document in the chat's working directory.
     * Zero prefilled templates — ready for the user or DICK to build inside.
     */
    createBlank(chatId, kind, requestedName, actor = "user") {
        const existing = new Set(this.listFiles(chatId).map((f) => f.path.toLowerCase()));
        const pickUnique = (base, ext) => {
            if (requestedName && requestedName.trim()) {
                const clean = requestedName.trim().replace(/^\/+/, "");
                return clean.includes(".") ? clean : `${clean}${ext}`;
            }
            if (!existing.has(`${base}${ext}`.toLowerCase()))
                return `${base}${ext}`;
            for (let i = 2; i < 100; i++) {
                const cand = `${base}-${i}${ext}`;
                if (!existing.has(cand.toLowerCase()))
                    return cand;
            }
            return `${base}-${Date.now().toString(36)}${ext}`;
        };
        if (kind === "3d") {
            const file = pickUnique("scene", ".3d.tsx");
            const content = `// CommandAGI 3D Scene (empty)\nexport default () => (\n  <assembly name=${JSON.stringify(path.basename(file, ".3d.tsx"))}>\n  </assembly>\n);\n`;
            return this.writeFile(chatId, file, content, actor, `Created empty 3D scene ${file}`);
        }
        if (kind === "vse") {
            const file = pickUnique("timeline", ".vse.json");
            const emptyVse = { fps: 30, resolution: [1280, 720], durationSec: 10, tracks: ["video", "overlay", "audio"], clips: [] };
            return this.writeFile(chatId, file, JSON.stringify(emptyVse, null, 2) + "\n", actor, `Created empty VSE timeline ${file}`);
        }
        if (kind === "world") {
            const file = pickUnique("world", ".world.json");
            const emptyWorld = { name: path.basename(file, ".world.json"), gravity: [0, -9.81, 0], simTimeSec: 0, entities: [] };
            return this.writeFile(chatId, file, JSON.stringify(emptyWorld, null, 2) + "\n", actor, `Created empty 3D world ${file}`);
        }
        if (kind === "checklist") {
            const file = pickUnique("checklist", ".md");
            return this.writeFile(chatId, file, "# Checklist\n\n", actor, `Created empty checklist ${file}`);
        }
        if (kind === "note") {
            const file = pickUnique("notes", ".md");
            return this.writeFile(chatId, file, "# Notes\n\n", actor, `Created empty note ${file}`);
        }
        if (kind === "html") {
            const file = pickUnique("index", ".html");
            const emptyHtml = `<!doctype html>\n<html lang="en">\n<head>\n  <meta charset="utf-8" />\n  <title>Workspace</title>\n</head>\n<body>\n</body>\n</html>\n`;
            return this.writeFile(chatId, file, emptyHtml, actor, `Created empty HTML page ${file}`);
        }
        const file = pickUnique("main", ".py");
        return this.writeFile(chatId, file, "# Empty workspace script\n", actor, `Created empty script ${file}`);
    }
    /**
     * Execute a command or script inside the chat's real working directory with a strict timeout,
     * tracking any files created or modified by the execution.
     */
    async runCommand(chatId, command, timeoutMs = 8000) {
        const cwd = this.getWorkspaceDir(chatId);
        const before = new Map(this.listFiles(chatId).map((f) => [f.path, f.mtimeMs]));
        const t0 = performance.now();
        // Refuse destructive escapes outside workspace
        if (/(?:^|\s)(?:rm\s+-rf\s+\/|sudo\b|mkfs\b|dd\s+if=|shutdown\b|reboot\b)/i.test(command)) {
            return {
                ok: false,
                command,
                exitCode: 126,
                stdout: "",
                stderr: "Blocked unsafe system command outside workspace scope.",
                durationMs: 0,
                createdOrModified: [],
            };
        }
        try {
            const { stdout, stderr } = await execFileAsync("/bin/sh", ["-lc", command], {
                cwd,
                timeout: timeoutMs,
                maxBuffer: 512 * 1024,
                env: { ...process.env, WORKSPACE_DIR: cwd },
            });
            const after = this.listFiles(chatId);
            const changed = after
                .filter((f) => !before.has(f.path) || before.get(f.path) < f.mtimeMs)
                .map((f) => f.path);
            for (const p of changed) {
                this.emit({
                    chatId: String(chatId),
                    event: "run",
                    path: p,
                    surfaceKind: after.find((x) => x.path === p)?.surfaceKind,
                    actor: "shell",
                    summary: `Updated by \`${command}\``,
                    at: new Date().toISOString(),
                });
            }
            return {
                ok: true,
                command,
                exitCode: 0,
                stdout: stdout.slice(0, 8000),
                stderr: stderr.slice(0, 4000),
                durationMs: Math.round(performance.now() - t0),
                createdOrModified: changed,
            };
        }
        catch (err) {
            const e = err;
            return {
                ok: false,
                command,
                exitCode: typeof e.code === "number" ? e.code : 1,
                stdout: String(e.stdout || "").slice(0, 4000),
                stderr: String(e.stderr || e.message || err).slice(0, 4000),
                durationMs: Math.round(performance.now() - t0),
                createdOrModified: [],
            };
        }
    }
}
//# sourceMappingURL=workspace.js.map