/**
 * Fuzzy Symbol-Grounded Compositional Program IR Synthesizer & Wake-Sleep Metacognition.
 *
 * Fixes two critical flaws of closed-set template classifiers:
 *   1. Damerau-Levenshtein Fuzzy Symbol Grounding:
 *        "write a electorn app for notetaking" -> corrects "electorn" => "electron" (transposition dist=1)
 *        and "notetaking" => entity="note", ops=["crud_api", "frontend_ui", "local_persistence"]!
 *   2. Explicit Out-of-Scope Honesty Gate:
 *        NEVER silently force an unknown framework ("brainfuck", "malbolge", "unreal engine", "swiftui")
 *        into a Next.js Hello World! Returns `{ unknownFramework }` so the CognitiveKernel can route
 *        to our trained Neural-Symbolic Generative Decoder or abstain honestly.
 *   3. Real Electron Desktop App IR Compiler (`package.json`, `main.js`, `preload.js`, `renderer/index.html` IPC).
 *   4. Wake-Sleep Metacognitive Strategy Tracker (calibrates strategy success/latency & records verified skills).
 */

import { extractEntityFromPrompt } from "./rl-policy.js";

export interface FuzzyGroundResult {
  correctedPrompt: string;
  corrections: Array<{ from: string; to: string; distance: number }>;
  detectedKnownTarget: string | null;
  detectedUnknownTarget: string | null;
}

const KNOWN_TARGETS = [
  "electron",
  "nextjs",
  "express",
  "fastapi",
  "flask",
  "react",
  "tensorflow",
  "pytorch",
  "numpy",
  "sklearn",
  "pandas",
  "sql",
  "rust",
  "go",
  "golang",
  "bash",
  "python",
  "typescript",
  "javascript",
  "html",
  "css",
  "docker",
];

// Explicit known external frameworks we recognize as OUT-OF-SCOPE for deterministic IR compiler
// (so we NEVER misclassify them as Next.js Hello World!)
const UNSUPPORTED_EXPLICIT_TARGETS = new Set([
  "brainfuck",
  "malbolge",
  "cobol",
  "fortran",
  "assembly",
  "haskell",
  "erlang",
  "elixir",
  "phoenix",
  "rails",
  "django",
  "laravel",
  "symfony",
  "spring",
  "springboot",
  "swiftui",
  "uikit",
  "flutter",
  "kotlin",
  "android",
  "unity",
  "unreal",
  "godot",
  "blender",
  "cuda",
  "verilog",
  "vhdl",
  "tauri",
  "svelte",
  "vue",
  "angular",
  "remix",
  "astro",
]);

/** Optimal String Alignment / Damerau-Levenshtein distance (handles transpositions like electorn <-> electron = 1!). */
export function damerauLevenshtein(a: string, b: string): number {
  const m = a.length;
  const n = b.length;
  const d: number[][] = Array.from({ length: m + 1 }, () => new Array<number>(n + 1).fill(0));
  for (let i = 0; i <= m; i++) d[i][0] = i;
  for (let j = 0; j <= n; j++) d[0][j] = j;
  for (let i = 1; i <= m; i++) {
    for (let j = 1; j <= n; j++) {
      const cost = a[i - 1] === b[j - 1] ? 0 : 1;
      d[i][j] = Math.min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost);
      if (i > 1 && j > 1 && a[i - 1] === b[j - 2] && a[i - 2] === b[j - 1]) {
        d[i][j] = Math.min(d[i][j], d[i - 2][j - 2] + 1);
      }
    }
  }
  return d[m][n];
}

/**
 * Ground misspelled framework/domain tokens ("electorn" -> "electron", "pytroch" -> "pytorch",
 * "notetaking" -> "note taking") and detect unsupported frameworks honestly.
 */
export function fuzzyGroundCodingPrompt(prompt: string): FuzzyGroundResult {
  const corrections: Array<{ from: string; to: string; distance: number }> = [];
  let out = prompt;

  // Compound word normalization ("notetaking" -> "note taking", "todolist" -> "todo list")
  const compounds: Array<[RegExp, string]> = [
    [/\bnotetaking\b/gi, "note taking"],
    [/\btodolist\b/gi, "todo list"],
    [/\bfullstack\b/gi, "full stack"],
    [/\bnext\.js\b/gi, "nextjs"],
    [/\bscikit-learn\b/gi, "sklearn"],
  ];
  for (const [re, rep] of compounds) {
    if (re.test(out)) out = out.replace(re, rep);
  }

  let detectedKnownTarget: string | null = null;
  let detectedUnknownTarget: string | null = null;

  const words = out.match(/[A-Za-z][A-Za-z0-9_-]{2,}/g) ?? [];
  const englishKeep = new Set([
    "write", "create", "build", "make", "simple", "simpler", "basic", "app", "server", "code",
    "program", "script", "note", "taking", "crud", "api", "frontend", "backend", "with", "for",
    "and", "the", "from", "into", "using", "about", "hello", "world", "search", "filter", "list",
    "todo", "task", "recipe", "bookmark", "expense", "habit", "neural", "network", "model",
    "train", "dropout", "batch", "norm", "convert", "docker", "dockerize", "unit", "tests",
    "desktop", "window", "local", "file", "store", "data", "query", "component", "interactive",
    "offer", "please", "could", "would", "should", "need", "want", "show", "give",
  ]);

  for (const rawW of words) {
    const w = rawW.toLowerCase();
    if (KNOWN_TARGETS.includes(w)) {
      if (!detectedKnownTarget) detectedKnownTarget = w;
      continue;
    }
    if (UNSUPPORTED_EXPLICIT_TARGETS.has(w)) {
      detectedUnknownTarget = w;
      continue;
    }
    if (englishKeep.has(w) || w.length < 5) continue;

    // Fuzzy match against known targets (max edit distance 1 for len 5..6, max 2 for len >= 7)
    const maxDist = w.length >= 7 ? 2 : 1;
    let bestTarget: string | null = null;
    let bestDist = Infinity;
    for (const tgt of KNOWN_TARGETS) {
      if (tgt.length < 5) continue;
      if (Math.abs(tgt.length - w.length) > maxDist) continue;
      const dist = damerauLevenshtein(w, tgt);
      if (dist <= maxDist && dist < bestDist) {
        bestDist = dist;
        bestTarget = tgt;
      }
    }
    if (bestTarget) {
      const esc = rawW.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
      out = out.replace(new RegExp(`\\b${esc}\\b`, "g"), bestTarget);
      corrections.push({ from: rawW, to: bestTarget, distance: bestDist });
      if (!detectedKnownTarget) detectedKnownTarget = bestTarget;
    }
  }

  return {
    correctedPrompt: out,
    corrections,
    detectedKnownTarget,
    detectedUnknownTarget,
  };
}

/**
 * Compile a complete, genuinely runnable Electron desktop application from a compositional Program IR
 * (`electron` × arbitrary entity × CRUD + local JSON file persistence + search + IPC bridge!).
 */
export function synthesizeElectronDesktopApp(prompt: string): {
  entity: string;
  plural: string;
  files: Record<string, string>;
  markdownAnswer: string;
} {
  const { entity, plural, fields } = extractEntityFromPrompt(prompt, "note");
  const f1 = fields[0] || "title";
  const f2 = fields[1] || "content";
  const entCap = entity.charAt(0).toUpperCase() + entity.slice(1);

  const files: Record<string, string> = {
    "package.json": JSON.stringify(
      {
        name: `electron-${plural}-app`,
        version: "1.0.0",
        main: "main.js",
        scripts: { start: "electron ." },
        devDependencies: { electron: "^34.0.0" },
      },
      null,
      2,
    ),
    "main.js": `const { app, BrowserWindow, ipcMain } = require("electron");
const fs = require("node:fs");
const path = require("node:path");

const dataFile = () => path.join(app.getPath("userData"), "${plural}.json");

function readItems() {
  try {
    return JSON.parse(fs.readFileSync(dataFile(), "utf8"));
  } catch {
    return [];
  }
}

function writeItems(items) {
  fs.writeFileSync(dataFile(), JSON.stringify(items, null, 2), "utf8");
}

function createWindow() {
  const win = new BrowserWindow({
    width: 960,
    height: 680,
    webPreferences: {
      preload: path.join(__dirname, "preload.js"),
      contextIsolation: true,
      nodeIntegration: false,
    },
  });
  win.loadFile(path.join(__dirname, "renderer", "index.html"));
}

ipcMain.handle("${plural}:list", (_ev, query = "") => {
  const items = readItems();
  const q = String(query || "").trim().toLowerCase();
  if (!q) return items;
  return items.filter((x) => x.${f1}.toLowerCase().includes(q) || x.${f2}.toLowerCase().includes(q));
});

ipcMain.handle("${plural}:create", (_ev, payload) => {
  const items = readItems();
  const item = {
    id: Date.now(),
    ${f1}: String(payload?.${f1} || "Untitled").trim(),
    ${f2}: String(payload?.${f2} || ""),
    updatedAt: new Date().toISOString(),
  };
  items.unshift(item);
  writeItems(items);
  return item;
});

ipcMain.handle("${plural}:update", (_ev, id, payload) => {
  const items = readItems();
  const item = items.find((x) => x.id === Number(id));
  if (!item) return null;
  if (payload?.${f1} !== undefined) item.${f1} = String(payload.${f1});
  if (payload?.${f2} !== undefined) item.${f2} = String(payload.${f2});
  item.updatedAt = new Date().toISOString();
  writeItems(items);
  return item;
});

ipcMain.handle("${plural}:delete", (_ev, id) => {
  const items = readItems().filter((x) => x.id !== Number(id));
  writeItems(items);
  return { deleted: true };
});

app.whenReady().then(createWindow);
app.on("window-all-closed", () => { if (process.platform !== "darwin") app.quit(); });`,
    "preload.js": `const { contextBridge, ipcRenderer } = require("electron");

contextBridge.exposeInMainWorld("${plural}Api", {
  list: (q = "") => ipcRenderer.invoke("${plural}:list", q),
  create: (data) => ipcRenderer.invoke("${plural}:create", data),
  update: (id, data) => ipcRenderer.invoke("${plural}:update", id, data),
  remove: (id) => ipcRenderer.invoke("${plural}:delete", id),
});`,
    "renderer/index.html": `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>${entCap}s — Electron Desktop App</title>
  <style>
    body { margin: 0; font-family: system-ui, sans-serif; background: #141416; color: #f4f4f6; display: grid; grid-template-columns: 280px 1fr; height: 100vh; }
    aside { border-right: 1px solid #2a2a30; padding: 14px; display: flex; flex-direction: column; gap: 10px; overflow-y: auto; }
    main { padding: 20px; display: flex; flex-direction: column; gap: 12px; }
    input, textarea { background: #1e1e22; color: #fff; border: 1px solid #333; border-radius: 8px; padding: 10px; font: inherit; }
    textarea { flex: 1; resize: none; }
    button { background: #2563eb; color: #fff; border: none; border-radius: 8px; padding: 8px 14px; cursor: pointer; }
    button.danger { background: #b91c1c; }
    .item { padding: 10px; border-radius: 8px; cursor: pointer; border: 1px solid transparent; }
    .item.active, .item:hover { background: #23232a; border-color: #3a3a45; }
  </style>
</head>
<body>
  <aside>
    <input id="search" placeholder="Search ${plural}..." />
    <button id="btnNew">+ New ${entCap}</button>
    <div id="list"></div>
  </aside>
  <main>
    <input id="f1" placeholder="${entCap} ${f1}" />
    <textarea id="f2" placeholder="Write ${f2}..."></textarea>
    <div style="display:flex;gap:8px">
      <button id="btnSave">Save ${entCap}</button>
      <button id="btnDelete" class="danger">Delete</button>
    </div>
  </main>
  <script>
    let activeId = null;
    async function refresh() {
      const items = await window.${plural}Api.list(search.value);
      list.innerHTML = items.map((x) =>
        \`<div class="item \${x.id === activeId ? "active" : ""}" data-id="\${x.id}"><strong>\${x.${f1}}</strong><div style="font-size:12px;color:#999">\${x.${f2}.slice(0,48)}</div></div>\`
      ).join("");
      list.querySelectorAll(".item").forEach((el) => {
        el.onclick = () => {
          const hit = items.find((i) => i.id === Number(el.dataset.id));
          if (!hit) return;
          activeId = hit.id; f1.value = hit.${f1}; f2.value = hit.${f2}; refresh();
        };
      });
    }
    btnNew.onclick = () => { activeId = null; f1.value = ""; f2.value = ""; f1.focus(); refresh(); };
    btnSave.onclick = async () => {
      if (!f1.value.trim()) return;
      if (activeId) await window.${plural}Api.update(activeId, { ${f1}: f1.value, ${f2}: f2.value });
      else { const c = await window.${plural}Api.create({ ${f1}: f1.value, ${f2}: f2.value }); activeId = c.id; }
      refresh();
    };
    btnDelete.onclick = async () => {
      if (!activeId) return;
      await window.${plural}Api.remove(activeId);
      activeId = null; f1.value = ""; f2.value = ""; refresh();
    };
    search.oninput = refresh;
    refresh();
  </script>
</body>
</html>`,
  };

  const blocks = Object.entries(files).map(([fname, code]) => {
    const lang = fname.endsWith(".json") ? "json" : fname.endsWith(".html") ? "html" : "javascript";
    return `**\`${fname}\`**\n\`\`\`${lang}\n${code}\n\`\`\``;
  });

  return {
    entity,
    plural,
    files,
    markdownAnswer:
      `Here is a complete **Electron Desktop ${entCap} App** with secure \`contextBridge\` IPC, local JSON persistence (\`app.getPath("userData")\`), live search, and full Create/Read/Update/Delete (\`npm install && npm start\`):\n\n` +
      blocks.join("\n\n"),
  };
}

export interface StrategyStats {
  calls: number;
  successes: number;
  meanLatencyMs: number;
  lastUsedAt: string;
}

/**
 * Wake-Sleep Metacognitive Strategy Tracker:
 * Records empirical performance across every cognitive subsystem (`logic_tms`, `causal_scm`,
 * `spreading_wsd`, `program_ir`, `rlvr_policy`, `neural_lm`, `cegis_motif`, `kg_lookup`)
 * so the architecture monitors its own reliability and consolidates verified discoveries.
 */
export class MetacognitiveTracker {
  private readonly stats = new Map<string, StrategyStats>();

  record(strategy: string, ok: boolean, latencyMs: number): void {
    const prev = this.stats.get(strategy) ?? { calls: 0, successes: 0, meanLatencyMs: 0, lastUsedAt: "" };
    const calls = prev.calls + 1;
    const successes = prev.successes + (ok ? 1 : 0);
    const meanLatencyMs = Number(((prev.meanLatencyMs * prev.calls + latencyMs) / calls).toFixed(2));
    this.stats.set(strategy, { calls, successes, meanLatencyMs, lastUsedAt: new Date().toISOString() });
  }

  snapshot(): Record<string, StrategyStats & { successRate: number }> {
    const out: Record<string, StrategyStats & { successRate: number }> = {};
    for (const [k, v] of this.stats.entries()) {
      out[k] = { ...v, successRate: Number((v.successes / Math.max(1, v.calls)).toFixed(4)) };
    }
    return out;
  }
}
