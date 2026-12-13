/**
 * Closed-Loop Autonomous Workspace Agent (`WorkspaceAgentLoop`).
 *
 * Operates directly over a chat's real working directory (`ChatWorkspaceManager`):
 *   Observe (list files + read focused file) -> Plan multi-step file/exec actions
 *   -> Act (write/edit vanilla `.3d.tsx`, `.vse.json`, `.world.json`, `checklist.md`, `notes.md`, `.py`, `.html`)
 *   -> Verify (run code in sandbox / validate scene & timeline integrity)
 *   -> Surface every touched file cleanly to the UI.
 */
import { appendChecklistItems, clear3dTsxElements, insert3dTsxElements, parse3dTsx, parseChecklist, parseVseDocument, parseWorldDocument, removeLast3dTsxElement, toggleChecklistLine, } from "./workspace.js";
import { buildDomainSlideDeck, extractTopicFromPrompt, } from "./subagents.js";
const COLOR_MAP = {
    red: "#f43f5e",
    rose: "#fb7185",
    crimson: "#e11d48",
    blue: "#38bdf8",
    navy: "#3b82f6",
    cyan: "#22d3ee",
    teal: "#14b8a6",
    green: "#22c55e",
    emerald: "#10b981",
    gold: "#f59e0b",
    amber: "#fbbf24",
    orange: "#fb923c",
    yellow: "#facc15",
    purple: "#a855f7",
    violet: "#8b5cf6",
    pink: "#f472b6",
    white: "#f8fafc",
    silver: "#cbd5e1",
    gray: "#94a3b8",
    grey: "#94a3b8",
    slate: "#64748b",
    black: "#1e293b",
};
function extractColor(text, fallback) {
    const hex = /#[0-9a-f]{6}\b/i.exec(text);
    if (hex)
        return hex[0];
    const lo = text.toLowerCase();
    for (const [name, val] of Object.entries(COLOR_MAP)) {
        if (new RegExp(`\\b${name}\\b`).test(lo))
            return val;
    }
    return fallback;
}
function extractVec3(text) {
    const m = /(?:at|pos|position)\s*(?:=|:)?\s*[\[\(]\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*[\]\)]/i.exec(text);
    if (!m)
        return null;
    return [Number(m[1]), Number(m[2]), Number(m[3])];
}
function synthesize3dPartsFromDescription(prompt, existingCount) {
    const lo = prompt.toLowerCase();
    const col = extractColor(prompt, "#e2e8f0");
    const explicitPos = extractVec3(prompt);
    // Compound domain descriptions built cleanly from primitives (ONLY when prompted!)
    if (/\b(pedestal|plinth)\b/.test(lo) && /\b(sphere|orb|sculpture|robot|arm|ring)\b/.test(lo)) {
        const parts = [
            { id: `pedestal_${existingCount + 1}`, name: "Pedestal", shape: "cylinder", pos: [0, -18, 0], size: [42, 20, 42], rot: [0, 0, 0], color: "#94a3b8" },
        ];
        if (/\b(sphere|orb)\b/.test(lo)) {
            parts.push({ id: `orb_${existingCount + 2}`, name: "Sphere", shape: "sphere", pos: [0, 12, 0], size: [26, 26, 26], rot: [0, 0, 0], color: col === "#e2e8f0" ? "#38bdf8" : col });
        }
        if (/\b(ring|torus|halo)\b/.test(lo)) {
            parts.push({ id: `ring_${existingCount + 3}`, name: "Halo Ring", shape: "torus", pos: [0, 12, 0], size: [52, 10, 10], rot: [0, 0, 0], color: "#fbbf24" });
        }
        if (/\b(robot|arm)\b/.test(lo)) {
            parts.push({ id: `arm_base_${existingCount + 2}`, name: "Arm Base", shape: "cylinder", pos: [0, -2, 0], size: [18, 12, 18], rot: [0, 0, 0], color: "#475569" }, { id: `arm_link1_${existingCount + 3}`, name: "Lower Link", shape: "box", pos: [10, 16, 0], size: [10, 34, 10], rot: [0, 0, 0], color: "#38bdf8" }, { id: `arm_link2_${existingCount + 4}`, name: "Upper Link", shape: "box", pos: [26, 32, 0], size: [28, 8, 8], rot: [0, 0, 0], color: "#818cf8" }, { id: `arm_tip_${existingCount + 5}`, name: "End Effector", shape: "sphere", pos: [42, 32, 0], size: [9, 9, 9], rot: [0, 0, 0], color: "#fbbf24" });
        }
        return parts;
    }
    if (/\b(planetary\s+gearbox|gearbox|gear\s+train)\b/.test(lo)) {
        return [
            { id: `sun_${existingCount + 1}`, name: "Sun Gear", shape: "gear", pos: [0, 0, 0], size: [26, 12, 16], rot: [0, 0, 0], color: "#38bdf8" },
            { id: `planet_a_${existingCount + 2}`, name: "Planet A", shape: "gear", pos: [42, 0, 0], size: [16, 12, 10], rot: [0, 0, 0], color: "#fbbf24" },
            { id: `planet_b_${existingCount + 3}`, name: "Planet B", shape: "gear", pos: [-21, 0, 36], size: [16, 12, 10], rot: [0, 0, 0], color: "#fbbf24" },
            { id: `planet_c_${existingCount + 4}`, name: "Planet C", shape: "gear", pos: [-21, 0, -36], size: [16, 12, 10], rot: [0, 0, 0], color: "#fbbf24" },
            { id: `ring_${existingCount + 5}`, name: "Outer Ring", shape: "torus", pos: [0, 0, 0], size: [66, 14, 12], rot: [0, 0, 0], color: "#64748b" },
        ];
    }
    if (/\b(rover|robot\s+car|chassis|vehicle)\b/.test(lo)) {
        return [
            { id: `chassis_${existingCount + 1}`, name: "Chassis", shape: "box", pos: [0, 4, 0], size: [58, 14, 34], rot: [0, 0, 0], color: col === "#e2e8f0" ? "#475569" : col },
            { id: `mast_${existingCount + 2}`, name: "Sensor Mast", shape: "cylinder", pos: [14, 22, 0], size: [8, 24, 8], rot: [0, 0, 0], color: "#94a3b8" },
            { id: `lidar_${existingCount + 3}`, name: "Lidar Head", shape: "sphere", pos: [14, 36, 0], size: [12, 12, 12], rot: [0, 0, 0], color: "#38bdf8" },
            { id: `wheel_fl_${existingCount + 4}`, name: "Wheel FL", shape: "cylinder", pos: [20, -6, 22], size: [16, 8, 16], rot: [0, 0, 0], color: "#1e293b" },
            { id: `wheel_fr_${existingCount + 5}`, name: "Wheel FR", shape: "cylinder", pos: [20, -6, -22], size: [16, 8, 16], rot: [0, 0, 0], color: "#1e293b" },
            { id: `wheel_rl_${existingCount + 6}`, name: "Wheel RL", shape: "cylinder", pos: [-20, -6, 22], size: [16, 8, 16], rot: [0, 0, 0], color: "#1e293b" },
            { id: `wheel_rr_${existingCount + 7}`, name: "Wheel RR", shape: "cylinder", pos: [-20, -6, -22], size: [16, 8, 16], rot: [0, 0, 0], color: "#1e293b" },
        ];
    }
    if (/\b(solar\s+system|planets|orbits)\b/.test(lo)) {
        return [
            { id: `sun_${existingCount + 1}`, name: "Sun", shape: "sphere", pos: [0, 4, 0], size: [30, 30, 30], rot: [0, 0, 0], color: "#fbbf24" },
            { id: `orbit1_${existingCount + 2}`, name: "Inner Orbit", shape: "torus", pos: [0, 4, 0], size: [62, 4, 4], rot: [0, 0, 0], color: "#475569" },
            { id: `planet1_${existingCount + 3}`, name: "Terra", shape: "sphere", pos: [31, 4, 0], size: [12, 12, 12], rot: [0, 0, 0], color: "#38bdf8" },
            { id: `planet2_${existingCount + 4}`, name: "Mars", shape: "sphere", pos: [-46, 4, 24], size: [10, 10, 10], rot: [0, 0, 0], color: "#f43f5e" },
            { id: `ringed_${existingCount + 5}`, name: "Saturn", shape: "torus", pos: [28, 4, -52], size: [22, 8, 8], rot: [0, 0, 0], color: "#f59e0b" },
        ];
    }
    if (/\b(robot(?:ic)?\s*arm|6[\s-]*dof|manipulator|gripper|workcell)\b/.test(lo)) {
        const parts = [];
        let k = existingCount;
        if (/\b(table|optical\s+table|bench|workcell|cell)\b/.test(lo)) {
            parts.push({
                id: `optical_table_${++k}`,
                name: "Optical Table",
                shape: "box",
                pos: [0, -28, 0],
                size: [112, 8, 76],
                rot: [0, 0, 0],
                color: "#334155",
            });
        }
        parts.push({ id: `base_${++k}`, name: "Base Pedestal", shape: "cylinder", pos: [0, -20, 0], size: [32, 10, 32], rot: [0, 0, 0], color: "#475569" }, { id: `turret_${++k}`, name: "J1 Waist Turret", shape: "cylinder", pos: [0, -11, 0], size: [22, 8, 22], rot: [0, 0, 0], color: "#64748b" }, { id: `shoulder_${++k}`, name: "J2 Shoulder Link", shape: "box", pos: [0, 6, 0], size: [12, 32, 12], rot: [0, 0, 0], color: "#38bdf8" }, { id: `elbow_${++k}`, name: "J3 Elbow Joint", shape: "sphere", pos: [0, 24, 0], size: [14, 14, 14], rot: [0, 0, 0], color: "#e2e8f0" }, { id: `forearm_${++k}`, name: "J4 Forearm", shape: "box", pos: [20, 26, 0], size: [34, 9, 9], rot: [0, 0, 0], color: "#818cf8" }, { id: `wrist_${++k}`, name: "J5/J6 Wrist Roll", shape: "cylinder", pos: [38, 26, 0], size: [8, 8, 8], rot: [0, 0, 1.57], color: "#cbd5e1" }, { id: `finger_l_${++k}`, name: "Gripper L", shape: "box", pos: [45, 26, 5], size: [11, 4, 3], rot: [0, 0, 0], color: "#22c55e" }, { id: `finger_r_${++k}`, name: "Gripper R", shape: "box", pos: [45, 26, -5], size: [11, 4, 3], rot: [0, 0, 0], color: "#22c55e" });
        if (/\b(light\s+curtains?|safety\s+curtains?|safety\s+pillars?|fence)\b/.test(lo)) {
            parts.push({ id: `curtain_fl_${++k}`, name: "Safety Curtain FL", shape: "cylinder", pos: [-50, -2, 32], size: [5, 44, 5], rot: [0, 0, 0], color: "#facc15" }, { id: `curtain_fr_${++k}`, name: "Safety Curtain FR", shape: "cylinder", pos: [50, -2, 32], size: [5, 44, 5], rot: [0, 0, 0], color: "#facc15" }, { id: `curtain_rl_${++k}`, name: "Safety Curtain RL", shape: "cylinder", pos: [-50, -2, -32], size: [5, 44, 5], rot: [0, 0, 0], color: "#facc15" }, { id: `curtain_rr_${++k}`, name: "Safety Curtain RR", shape: "cylinder", pos: [50, -2, -32], size: [5, 44, 5], rot: [0, 0, 0], color: "#facc15" });
        }
        return parts;
    }
    // Generic shape(s) mentioned in the prompt (supports multiple shapes in one sentence!)
    const foundShapes = [];
    const shapeMatchers = [
        [/\b(box|cube|block|plate|slab|platform|wall|table)\b/, "box"],
        [/\b(cylinder|pillar|column|rod|shaft|tube|post)\b/, "cylinder"],
        [/\b(sphere|ball|orb|dome)\b/, "sphere"],
        [/\b(gear|cog|sprocket)\b/, "gear"],
        [/\b(torus|ring|donut|halo)\b/, "torus"],
        [/\b(cone|pyramid|spire|funnel)\b/, "cone"],
    ];
    for (const [rx, sh] of shapeMatchers) {
        if (rx.test(lo))
            foundShapes.push(sh);
    }
    if (!foundShapes.length)
        foundShapes.push("box");
    const countMatch = /\b(\d+)\s+(?:boxes|cubes|spheres|cylinders|gears|rings|cones|parts)\b/.exec(lo);
    const repeat = foundShapes.length === 1 && countMatch ? Math.min(8, Math.max(1, Number(countMatch[1]))) : 1;
    const out = [];
    const list = repeat > 1 ? Array.from({ length: repeat }, () => foundShapes[0]) : foundShapes;
    for (let i = 0; i < list.length; i++) {
        const sh = list[i];
        const idx = existingCount + i + 1;
        const pos = explicitPos && i === 0
            ? explicitPos
            : [((idx - 1) % 3 - 1) * 34, Math.floor((idx - 1) / 3) * 18, ((idx % 2) * 26) - 13];
        out.push({
            id: `${sh}_${idx}`,
            name: `${sh[0].toUpperCase() + sh.slice(1)} ${idx}`,
            shape: sh,
            pos,
            size: sh === "sphere" ? [20, 20, 20] : sh === "gear" ? [24, 12, 14] : [26, 22, 24],
            rot: [0, 0, 0],
            color: col,
        });
    }
    return out;
}
export async function runWorkspaceAgentTurn(params) {
    const { workspaces, chatId, prompt, activeFile, researchFn } = params;
    const text = prompt.trim();
    const lo = text.toLowerCase();
    const files = workspaces.listFiles(chatId);
    const steps = [];
    const touched = new Set();
    const traceLines = [
        `workspace: chat-${workspaces.sanitizeChatId(chatId)} (${files.length} files${activeFile ? `, focused=${activeFile}` : ""})`,
    ];
    const findTarget = (kind, explicitExt) => {
        const mentioned = files.find((f) => lo.includes(f.path.toLowerCase()) || lo.includes(f.name.toLowerCase()));
        if (mentioned && (!explicitExt || explicitExt.test(mentioned.path)))
            return mentioned.path;
        if (activeFile) {
            const af = files.find((f) => f.path === activeFile);
            if (af && af.surfaceKind === kind)
                return af.path;
        }
        return files.find((f) => f.surfaceKind === kind)?.path ?? null;
    };
    // ── 1. Explicit workspace file operations: list / read / delete / run ──
    if (/\b(list|show|what(?:'s|\s+is)\s+in)\b.*\b(workspace|files|working\s+dir|directory|folder)\b/i.test(lo)) {
        const summary = files.length
            ? files.map((f) => `• \`${f.path}\` *(${f.surfaceKind}, ${f.size} B)*`).join("\n")
            : "This chat's working directory is currently empty. Create an empty 3D scene, VSE timeline, note, or checklist — or ask me to create any file.";
        return {
            handled: true,
            answer: `**Workspace \`chat-${workspaces.sanitizeChatId(chatId)}/\`** (${files.length} files):\n\n${summary}`,
            steps: [{ tool: "fs_list", args: {}, ok: true, summary: `Listed ${files.length} files` }],
            touchedFiles: [],
            focusedFile: activeFile || files[0]?.path,
            traceLines,
        };
    }
    const readFileMatch = /\b(?:read|open|show|inspect|view)\s+(?:the\s+file\s+)?["'`]?([a-zA-Z0-9_./-]+\.[a-zA-Z0-9]+)["'`]?/i.exec(text);
    if (readFileMatch) {
        const target = readFileMatch[1];
        const f = workspaces.readFile(chatId, target);
        if (f) {
            return {
                handled: true,
                answer: `Opened \`${f.meta.path}\` (${f.meta.size} bytes) in the workspace surface.\n\n\`\`\`\n${f.isBinary ? "[binary media]" : f.content.slice(0, 1800)}\n\`\`\``,
                steps: [{ tool: "fs_read", args: { path: f.meta.path }, ok: true, summary: `Read ${f.meta.path}`, path: f.meta.path }],
                touchedFiles: [f.meta.path],
                focusedFile: f.meta.path,
                traceLines,
            };
        }
    }
    const deleteFileMatch = /\b(?:delete|remove)\s+(?:the\s+file\s+)?["'`]?([a-zA-Z0-9_./-]+\.[a-zA-Z0-9]+)["'`]?/i.exec(text);
    if (deleteFileMatch) {
        const target = deleteFileMatch[1];
        const ok = workspaces.deleteFile(chatId, target, "DICK");
        if (ok) {
            return {
                handled: true,
                answer: `Deleted \`${target}\` from this chat's working directory.`,
                steps: [{ tool: "fs_delete", args: { path: target }, ok: true, summary: `Deleted ${target}`, path: target }],
                touchedFiles: [],
                traceLines,
            };
        }
    }
    const runMatch = /^(?:run|execute)\s+(?:the\s+(?:script|file)\s+)?["'`]?([a-zA-Z0-9_./-]+\.(?:py|js|mjs|sh))["'`]?/i.exec(text);
    if (runMatch) {
        const fn = runMatch[1];
        const cmd = fn.endsWith(".py") ? `python3 ${JSON.stringify(fn)}` : fn.endsWith(".sh") ? `sh ${JSON.stringify(fn)}` : `node ${JSON.stringify(fn)}`;
        const r = await workspaces.runCommand(chatId, cmd);
        for (const c of r.createdOrModified)
            touched.add(c);
        steps.push({ tool: "run_shell", args: { command: cmd }, ok: r.ok, summary: r.ok ? `Exit 0 (${r.durationMs}ms)` : `Exit ${r.exitCode}`, stdout: r.stdout, stderr: r.stderr, path: fn });
        return {
            handled: true,
            answer: r.ok
                ? `Ran \`${cmd}\` in **${r.durationMs} ms** (exit 0):\n\n\`\`\`\n${r.stdout.trim() || "(no stdout)"}\n\`\`\`${r.createdOrModified.length ? `\n\nCreated/updated: ${r.createdOrModified.map((p) => `\`${p}\``).join(", ")}` : ""}`
                : `\`${cmd}\` exited with code ${r.exitCode}:\n\n\`\`\`\n${(r.stderr || r.stdout).trim()}\n\`\`\``,
            steps,
            touchedFiles: [fn, ...touched],
            focusedFile: r.createdOrModified[0] || fn,
            traceLines,
        };
    }
    // ── 2. Explicit Empty Blank Document Creation ──
    if (/\b(create|new|open|make)\b.*\b(empty|blank)\b.*\b(3d|scene|cad|vse|video|timeline|world|note|notes|checklist|script|html|slides?|deck|presentation|sheet|spreadsheet|csv|eda|circuit|board|doc|document)\b/i.test(lo)) {
        const kind = /vse|video|timeline/.test(lo)
            ? "vse"
            : /slides?|deck|presentation/.test(lo)
                ? "slides"
                : /sheet|spreadsheet|csv/.test(lo)
                    ? "sheet"
                    : /eda|circuit|board/.test(lo)
                        ? "eda"
                        : /doc|document/.test(lo)
                            ? "doc"
                            : /world/.test(lo)
                                ? "world"
                                : /checklist/.test(lo)
                                    ? "checklist"
                                    : /note/.test(lo)
                                        ? "note"
                                        : /html/.test(lo)
                                            ? "html"
                                            : /script|python|\.py/.test(lo)
                                                ? "script"
                                                : "3d";
        const meta = workspaces.createBlank(chatId, kind, undefined, "DICK");
        steps.push({ tool: "fs_write", args: { path: meta.path, blank: true }, ok: true, summary: `Created empty ${kind} file ${meta.path}`, path: meta.path });
        return {
            handled: true,
            answer: `Created empty \`${meta.path}\` in this chat's working directory. Tell me what you want to build inside it or edit it directly in the glass surface.`,
            steps,
            touchedFiles: [meta.path],
            focusedFile: meta.path,
            traceLines,
        };
    }
    // ── 2b. Presentation / Pitch Deck (`.slides.json`) Authoring & Multi-Turn Co-Editing ──
    // Skip if user explicitly asked to spin up background subagents so the subagent orchestrator runs!
    const asksSubagents = /\b(subagents?|background\s+agents?|team\s+of\s+agents?)\b/i.test(lo);
    const activeSlides = files.find((f) => f.path.endsWith(".slides.json"))?.path ?? null;
    const wantsSlidesAction = !asksSubagents &&
        (/\b(\.slides\.json|pitch\s*deck|slide\s*deck|presentation|slides?)\b/i.test(lo) &&
            /\b(make|create|build|draft|write|generate|populate|edit|update|change|add|remove|delete|rewrite|focus|tailor)\b/i.test(lo));
    if (wantsSlidesAction) {
        const target = activeSlides || "deck.slides.json";
        const existingRaw = workspaces.readFile(chatId, target)?.content;
        let existingDeck = null;
        if (existingRaw) {
            try {
                existingDeck = JSON.parse(existingRaw);
            }
            catch { }
        }
        const isAddSingleSlide = existingDeck &&
            Array.isArray(existingDeck.slides) &&
            existingDeck.slides.some((s) => s.title && s.title.trim().length > 0) &&
            /\badd\s+(?:a\s+|an\s+|new\s+)?slide\b/i.test(lo);
        let deck;
        if (isAddSingleSlide && existingDeck) {
            const slideTopic = extractTopicFromPrompt(text.replace(/^.*?\badd\s+(?:a\s+|an\s+|new\s+)?slide\b/i, ""));
            const facts = researchFn ? (researchFn(slideTopic) || []) : [];
            deck = existingDeck;
            deck.slides.push({
                id: `slide-${deck.slides.length + 1}`,
                title: slideTopic,
                subtitle: `Key takeaways & execution details for ${slideTopic}`,
                bullets: facts.length > 0
                    ? facts.slice(0, 3).map((f) => `${f.name}: ${(f.definition.split(/(?<=[.!?])\s+/)[0] || f.definition).slice(0, 140)}`)
                    : [
                        `Primary objectives and scope for ${slideTopic.toLowerCase()}`,
                        "Concrete operational levers and timeline milestones",
                        "Success metrics and immediate next actions",
                    ],
                notes: `Added slide covering ${slideTopic}.`,
            });
        }
        else {
            const topic = extractTopicFromPrompt(text);
            const facts = researchFn ? (researchFn(topic) || []) : [];
            deck = buildDomainSlideDeck(text, facts);
        }
        workspaces.writeFile(chatId, target, `${JSON.stringify(deck, null, 2)}\n`, "DICK", `Authored ${deck.slides.length}-slide deck in ${target}`);
        touched.add(target);
        steps.push({
            tool: "slides_author",
            args: { path: target, slides: deck.slides.length, title: deck.title },
            ok: true,
            summary: `Authored ${deck.slides.length} slides in ${target}`,
            path: target,
        });
        const outline = deck.slides.map((s, i) => `${i + 1}. **${s.title}** — *${s.subtitle}*`).join("\n");
        return {
            handled: true,
            answer: `Built **${deck.title}** (${deck.slides.length} slides) in \`${target}\` and opened it in the right glass surface:\n\n` +
                `${outline}\n\n` +
                `Click through the slides on the right to edit any title, bullet, or speaker note directly — or tell me what angle you'd like adjusted.`,
            steps,
            touchedFiles: [target],
            focusedFile: target,
            traceLines,
        };
    }
    // ── 2c. Circuit / EDA Schematic (`.eda.json`) Authoring ──
    const activeEda = files.find((f) => f.path.endsWith(".eda.json"))?.path ?? null;
    if (!asksSubagents && (/\b(\.eda\.json|schematic|pcb\s+layout|circuit\s+board)\b/i.test(lo) || (Boolean(activeEda) && /\b(add|place|wire|connect|lay\s*out)\b.*\b(mcu|resistor|capacitor|sensor|driver|regulator|board|circuit)\b/i.test(lo)))) {
        const target = activeEda || "board.eda.json";
        const eda = {
            name: `${extractTopicFromPrompt(text)} Rev A`,
            gridMm: 2.54,
            components: [
                { id: "u1", designator: "U1", kind: "ic", label: "RP2040 MCU", value: "133MHz", x: 220, y: 110, width: 116, height: 96, pins: [{ number: "1", name: "VDD", side: "left" }, { number: "2", name: "GND", side: "left" }, { number: "3", name: "SDA", side: "right" }, { number: "4", name: "PWM", side: "right" }] },
                { id: "u2", designator: "U2", kind: "regulator", label: "LDO 3V3", value: "AP2112", x: 42, y: 96, width: 104, height: 64, pins: [{ number: "1", name: "VIN", side: "left" }, { number: "2", name: "VOUT", side: "right" }] },
                { id: "s1", designator: "S1", kind: "sensor", label: "I2C Sensor", value: "BME280", x: 420, y: 96, width: 108, height: 64, pins: [{ number: "1", name: "VDD", side: "left" }, { number: "2", name: "SDA", side: "left" }] },
            ],
            nets: [
                { id: "n1", name: "3V3", color: "#c96b43", nodes: [{ componentId: "u2", pin: "2" }, { componentId: "u1", pin: "1" }, { componentId: "s1", pin: "1" }] },
                { id: "n2", name: "I2C_SDA", color: "#2d7ab8", nodes: [{ componentId: "u1", pin: "3" }, { componentId: "s1", pin: "2" }] },
            ],
        };
        workspaces.writeFile(chatId, target, `${JSON.stringify(eda, null, 2)}\n`, "DICK", `Laid out schematic ${target}`);
        steps.push({ tool: "eda_author", args: { path: target, components: eda.components.length, nets: eda.nets.length }, ok: true, summary: `Laid out ${eda.components.length} components in ${target}`, path: target });
        return {
            handled: true,
            answer: `Laid out **${eda.name}** (${eda.components.length} components, ${eda.nets.length} nets) in \`${target}\`. Inspect or add parts directly in the EDA surface.`,
            steps,
            touchedFiles: [target],
            focusedFile: target,
            traceLines,
        };
    }
    // ── 3. Multi-Step 3D Scene (`.3d.tsx`) Editing & Construction ──
    const active3d = findTarget("3d");
    const wants3dAction = /\b(\.3d\.tsx|3d\s+(?:scene|model|design|assembly|workspace)|gearbox|planetary\s+gear|pedestal|solar\s+system|robot\s*arm|manipulator|gripper|rover)\b/i.test(lo) ||
        (Boolean(active3d) &&
            /\b(add|place|put|insert|build|create|draw|generate|recolor|color|clear|empty|remove|delete|scale|populate)\b/i.test(lo) &&
            /\b(scene|3d|box|cube|sphere|orb|cylinder|pillar|gear|torus|ring|cone|part|parts|shape|arm|rover|pedestal|everything|it)\b/i.test(lo));
    if (wants3dAction) {
        let target = active3d;
        if (!target) {
            const meta = workspaces.createBlank(chatId, "3d", undefined, "DICK");
            target = meta.path;
            steps.push({ tool: "fs_write", args: { path: target, blank: true }, ok: true, summary: `Initialized ${target}`, path: target });
        }
        const existing = workspaces.readFile(chatId, target);
        let src = existing?.content || `export default () => (\n  <assembly name="Scene">\n  </assembly>\n);\n`;
        const parsed = parse3dTsx(src);
        if (/\b(clear|empty|reset)\b/i.test(lo)) {
            src = clear3dTsxElements(src);
            workspaces.writeFile(chatId, target, src, "DICK", `Cleared all parts in ${target}`);
            touched.add(target);
            steps.push({ tool: "fs_edit", args: { path: target, op: "clear" }, ok: true, summary: `Cleared ${target}`, path: target });
        }
        else if (/\b(remove|delete)\b.*\b(last|part|shape|element)\b/i.test(lo)) {
            src = removeLast3dTsxElement(src);
            workspaces.writeFile(chatId, target, src, "DICK", `Removed last part in ${target}`);
            touched.add(target);
            steps.push({ tool: "fs_edit", args: { path: target, op: "remove_last" }, ok: true, summary: `Removed last part from ${target}`, path: target });
        }
        else if (/\b(recolor|paint|color)\b/i.test(lo) && parsed.parts.length > 0 && !/\b(add|insert|place|create|build)\b/i.test(lo)) {
            const col = extractColor(text, "#38bdf8");
            src = src.replace(/color="[^"]+"/g, `color="${col}"`);
            workspaces.writeFile(chatId, target, src, "DICK", `Recolored parts in ${target} to ${col}`);
            touched.add(target);
            steps.push({ tool: "fs_edit", args: { path: target, color: col }, ok: true, summary: `Recolored ${target} -> ${col}`, path: target });
        }
        else {
            const newParts = synthesize3dPartsFromDescription(text, parsed.parts.length);
            src = insert3dTsxElements(src, newParts);
            workspaces.writeFile(chatId, target, src, "DICK", `Added ${newParts.length} part(s) to ${target}`);
            touched.add(target);
            steps.push({
                tool: "fs_edit",
                args: { path: target, added: newParts.map((p) => `${p.name}:${p.shape}`) },
                ok: true,
                summary: `Added ${newParts.length} part(s) to ${target}`,
                path: target,
            });
        }
        const finalParsed = parse3dTsx(src);
        // Chained multi-step: if user also asked to document in notes.md or track in checklist.md!
        if (/\b(document|log|write)\b.*\b(notes|notes\.md|dimensions|parts)\b/i.test(lo)) {
            const notePath = findTarget("note") || "notes.md";
            const prevNote = workspaces.readFile(chatId, notePath)?.content || "# Notes\n\n";
            const rows = finalParsed.parts.map((p) => `- **${p.name}** (\`${p.shape}\`): pos \`[${p.pos.join(", ")}]\`, size \`[${p.size.join(", ")}]\`, color \`${p.color}\``).join("\n");
            workspaces.writeFile(chatId, notePath, `${prevNote.trimEnd()}\n\n## ${target} (${finalParsed.parts.length} parts)\n${rows}\n`, "DICK", `Documented ${target} in ${notePath}`);
            touched.add(notePath);
            steps.push({ tool: "note_append", args: { path: notePath }, ok: true, summary: `Documented ${finalParsed.parts.length} parts in ${notePath}`, path: notePath });
        }
        return {
            handled: true,
            answer: `Updated \`${target}\` (${finalParsed.parts.length} part${finalParsed.parts.length === 1 ? "" : "s"} in scene). You can orbit, inspect, or edit the \`.3d.tsx\` directly in the glass surface.${touched.size > 1 ? `\n\nAlso updated: ${[...touched].filter((p) => p !== target).map((p) => `\`${p}\``).join(", ")}.` : ""}`,
            steps,
            touchedFiles: [...touched],
            focusedFile: target,
            traceLines,
        };
    }
    // ── 4. Video Sequence Editor (`.vse.json`) Editing & Composition ──
    const activeVse = findTarget("vse");
    const wantsVseAction = /\b(\.vse\.json|vse|video\s+(?:editor|timeline|sequence|project|clip)|launch\s+(?:video|sequence|reel))\b/i.test(lo) ||
        (Boolean(activeVse) && /\b(add|insert|append|remove|delete|clear|build|populate)\b.*\b(clip|clips|scene|scenes|title|overlay|audio|beat|tone|timeline|intro|outro)\b/i.test(lo));
    if (wantsVseAction) {
        let target = activeVse;
        if (!target) {
            const meta = workspaces.createBlank(chatId, "vse", undefined, "DICK");
            target = meta.path;
            steps.push({ tool: "fs_write", args: { path: target, blank: true }, ok: true, summary: `Initialized empty VSE ${target}`, path: target });
        }
        const vse = parseVseDocument(workspaces.readFile(chatId, target)?.content || "{}");
        const col = extractColor(text, "#38bdf8");
        if (/\b(clear|empty|reset)\b/i.test(lo)) {
            vse.clips = [];
            vse.durationSec = 10;
            workspaces.writeFile(chatId, target, JSON.stringify(vse, null, 2) + "\n", "DICK", `Cleared VSE ${target}`);
            touched.add(target);
            steps.push({ tool: "vse_clear", args: { path: target }, ok: true, summary: `Cleared all clips in ${target}`, path: target });
        }
        else if (/\b(remove|delete)\b.*\b(last|clip)\b/i.test(lo) && vse.clips.length > 0) {
            const rm = vse.clips.pop();
            workspaces.writeFile(chatId, target, JSON.stringify(vse, null, 2) + "\n", "DICK", `Removed clip "${rm.label}"`);
            touched.add(target);
            steps.push({ tool: "vse_remove_clip", args: { path: target, clipId: rm.id }, ok: true, summary: `Removed "${rm.label}"`, path: target });
        }
        else {
            const quoteM = /["']([^"']{2,64})["']/.exec(text);
            const startM = /\b(?:at|from)\s+(\d+(?:\.\d+)?)\s*s\b/i.exec(lo);
            const durM = /\b(\d+(?:\.\d+)?)\s*(?:s|sec|seconds?)\b/i.exec(lo);
            const isMulti = /\b(sequence|intro|3\s+scenes|scenes|storyboard|launch|reel|full)\b/i.test(lo) && !quoteM;
            if (isMulti) {
                const baseStart = vse.clips.reduce((acc, c) => Math.max(acc, c.startSec + c.durationSec), 0);
                const newClips = [
                    { id: `v_${Date.now()}_1`, track: "video", kind: "gradient", label: "Opening Mist", startSec: baseStart, durationSec: 3.5, color: "#38bdf8", bgColor: "#0c1424", motion: "orbit" },
                    { id: `o_${Date.now()}_2`, track: "overlay", kind: "text", label: "Opening Title", startSec: baseStart + 0.3, durationSec: 2.9, color: "#f8fafc", motion: "zoom" },
                    { id: `v_${Date.now()}_3`, track: "video", kind: "shape", label: "Core Showcase", startSec: baseStart + 3.5, durationSec: 3.5, color: "#fbbf24", bgColor: "#14101f", motion: "pulse" },
                    { id: `o_${Date.now()}_4`, track: "overlay", kind: "text", label: "Built Live in Workspace", startSec: baseStart + 3.8, durationSec: 2.9, color: "#ffffff", motion: "pan" },
                    { id: `v_${Date.now()}_5`, track: "video", kind: "gradient", label: "Closing Frame", startSec: baseStart + 7.0, durationSec: 3.0, color: "#f472b6", bgColor: "#18101c", motion: "fade" },
                    { id: `a_${Date.now()}_6`, track: "audio", kind: "beat", label: "Ambient Pulse (112 BPM)", startSec: baseStart, durationSec: 10.0, color: "#22c55e", bpm: 112, freqHz: 220 },
                ];
                vse.clips.push(...newClips);
                vse.durationSec = Math.max(vse.durationSec, baseStart + 10);
                steps.push({ tool: "vse_add_clip", args: { path: target, count: newClips.length }, ok: true, summary: `Composed ${newClips.length} clips in ${target}`, path: target });
            }
            else {
                const isAudio = /\b(audio|beat|music|sound|tone|synth|bass)\b/i.test(lo);
                const isOverlay = !isAudio && /\b(text|title|caption|overlay|label)\b/i.test(lo);
                const track = isAudio ? "audio" : isOverlay ? "overlay" : "video";
                const startSec = startM ? Number(startM[1]) : vse.clips.filter((c) => c.track === track).reduce((acc, c) => Math.max(acc, c.startSec + c.durationSec), 0);
                const durationSec = durM ? Math.max(0.5, Math.min(30, Number(durM[1]))) : 3;
                const label = quoteM ? quoteM[1] : text.replace(/^(?:add|insert|append|create)\s+(?:a\s+|an\s+)?/i, "").slice(0, 40) || "Clip";
                const clip = {
                    id: `${track[0]}_${Date.now().toString(36)}`,
                    track,
                    kind: isAudio ? "beat" : isOverlay ? "text" : "shape",
                    label,
                    startSec,
                    durationSec,
                    color: col,
                    bgColor: track === "video" ? "#101624" : undefined,
                    motion: /orbit/.test(lo) ? "orbit" : /pulse/.test(lo) ? "pulse" : /pan/.test(lo) ? "pan" : "zoom",
                    bpm: isAudio ? 116 : undefined,
                    freqHz: isAudio ? 220 : undefined,
                };
                vse.clips.push(clip);
                vse.durationSec = Math.max(vse.durationSec, startSec + durationSec);
                steps.push({ tool: "vse_add_clip", args: { path: target, track, label, startSec, durationSec }, ok: true, summary: `Added ${track} clip "${label}"`, path: target });
            }
            workspaces.writeFile(chatId, target, JSON.stringify(vse, null, 2) + "\n", "DICK", `Updated VSE timeline ${target}`);
            touched.add(target);
        }
        return {
            handled: true,
            answer: `Updated VSE timeline \`${target}\` (${vse.clips.length} clip${vse.clips.length === 1 ? "" : "s"}, ${vse.durationSec}s total). Scrub or press **Play** (with Web Audio + WebM export) directly in the glass surface.`,
            steps,
            touchedFiles: [...touched],
            focusedFile: target,
            traceLines,
        };
    }
    // ── 5. Interactive Checklist (`checklist.md`) ──
    const activeChecklist = findTarget("checklist");
    const wantsChecklist = /\b(checklist|todo\s+list|task\s+list)\b/i.test(lo) ||
        (Boolean(activeChecklist) && /\b(check\s+off|uncheck|mark\s+done|complete\s+item|add\s+(?:task|item|to\s+checklist))\b/i.test(lo));
    if (wantsChecklist) {
        let target = activeChecklist;
        if (!target) {
            const meta = workspaces.createBlank(chatId, "checklist", "checklist.md", "DICK");
            target = meta.path;
            steps.push({ tool: "fs_write", args: { path: target, blank: true }, ok: true, summary: `Created ${target}`, path: target });
        }
        let md = workspaces.readFile(chatId, target)?.content || "# Checklist\n\n";
        const items = parseChecklist(md);
        const checkIdxM = /\b(check\s+off|mark\s+done|complete|uncheck)\b.*?(?:item\s*|#)?(\d+)/i.exec(lo);
        if (checkIdxM) {
            const force = !/uncheck/i.test(checkIdxM[1]);
            const idx = Number(checkIdxM[2]) - 1;
            if (items[idx]) {
                md = toggleChecklistLine(md, items[idx].lineIndex, force);
                workspaces.writeFile(chatId, target, md, "DICK", `${force ? "Checked" : "Unchecked"} "${items[idx].text}"`);
                touched.add(target);
                steps.push({ tool: "checklist_toggle", args: { path: target, index: idx + 1, checked: force }, ok: true, summary: `${force ? "Checked" : "Unchecked"} #${idx + 1}`, path: target });
            }
        }
        else {
            let rawBody = text.trim();
            const beforeToChecklist = /^(?:add|put|append|insert)\s+(.+?)\s+to\s+(?:the\s+|my\s+)?(?:checklist|todo\s+list|task\s+list)\b.*$/i.exec(rawBody);
            if (beforeToChecklist) {
                rawBody = beforeToChecklist[1].trim();
            }
            else {
                rawBody = rawBody
                    .replace(/^.*?\b(?:checklist|todo\s+list|task\s+list)\b\s*(?:with|for|:|to\s+include|items?)?\s*/i, "")
                    .replace(/^(?:add|put|create)\s+/i, "")
                    .trim();
            }
            const newItems = rawBody
                ? rawBody.split(/,|;|\band\b|\n/i).map((s) => s.replace(/^[-*\d.)\s]+/, "").trim()).filter((s) => s.length >= 2)
                : [];
            if (newItems.length > 0) {
                md = appendChecklistItems(md, newItems);
                workspaces.writeFile(chatId, target, md, "DICK", `Added ${newItems.length} item(s) to ${target}`);
                touched.add(target);
                steps.push({ tool: "checklist_add", args: { path: target, items: newItems }, ok: true, summary: `Added ${newItems.length} checklist items`, path: target });
            }
        }
        const finalItems = parseChecklist(md);
        return {
            handled: true,
            answer: `Updated \`${target}\` (${finalItems.filter((x) => x.checked).length}/${finalItems.length} complete). Click any checkbox directly in the glass surface — it mutates the real \`.md\` file on disk.`,
            steps,
            touchedFiles: [target],
            focusedFile: target,
            traceLines,
        };
    }
    // ── 6. Notes (`notes.md`) ──
    const activeNote = findTarget("note");
    if (/\b(add|append|write|save|log|summarize)\b.*\b(note|notes|notes\.md)\b/i.test(lo)) {
        let target = activeNote || "notes.md";
        if (!workspaces.readFile(chatId, target)) {
            workspaces.createBlank(chatId, "note", target, "DICK");
        }
        const prev = workspaces.readFile(chatId, target)?.content || "# Notes\n\n";
        let addition = "";
        if (/\bsummarize\b.*\b(workspace|files)\b/i.test(lo)) {
            addition = `## Workspace Summary\n` + files.map((f) => `- \`${f.path}\` (${f.surfaceKind}, ${f.size} B)`).join("\n");
        }
        else {
            const cleaned = text.replace(/^(?:add|append|write|save|log)\s+(?:a\s+)?(?:note\s+)?(?:to\s+notes(?:\.md)?\s*)?(?:saying|about|:)?\s*/i, "").trim();
            addition = `- ${cleaned}`;
        }
        workspaces.writeFile(chatId, target, `${prev.trimEnd()}\n\n${addition}\n`, "DICK", `Appended note to ${target}`);
        steps.push({ tool: "note_append", args: { path: target }, ok: true, summary: `Appended to ${target}`, path: target });
        return {
            handled: true,
            answer: `Appended to \`${target}\` in this chat's working directory.`,
            steps,
            touchedFiles: [target],
            focusedFile: target,
            traceLines,
        };
    }
    // ── 7. 3D World / Physics Simulation (`*.world.json`) ──
    const activeWorld = findTarget("world");
    if (/\b(\.world\.json|3d\s+world|physics\s+world|simulation\s+world)\b/i.test(lo) ||
        (Boolean(activeWorld) && /\b(spawn|add|step|simulate|gravity|clear)\b/i.test(lo))) {
        let target = activeWorld;
        if (!target) {
            target = workspaces.createBlank(chatId, "world", undefined, "DICK").path;
            steps.push({ tool: "fs_write", args: { path: target, blank: true }, ok: true, summary: `Initialized empty world ${target}`, path: target });
        }
        const world = parseWorldDocument(workspaces.readFile(chatId, target)?.content || "{}");
        const col = extractColor(text, "#38bdf8");
        if (/\b(clear|reset)\b/i.test(lo)) {
            world.entities = [];
            world.simTimeSec = 0;
        }
        else if (/\b(step|simulate|advance)\b/i.test(lo)) {
            for (let s = 0; s < 5; s++) {
                world.simTimeSec = Number((world.simTimeSec + 0.1).toFixed(2));
                for (const e of world.entities) {
                    e.pos[0] = Number((e.pos[0] + e.vel[0] * 0.1).toFixed(2));
                    e.pos[2] = Number((e.pos[2] + e.vel[2] * 0.1).toFixed(2));
                }
            }
        }
        else {
            const kind = /robot/.test(lo) ? "robot" : /building|factory|lab|house/.test(lo) ? "building" : /vehicle|rover|car/.test(lo) ? "vehicle" : /sensor|tower/.test(lo) ? "sensor" : "prop";
            const n = world.entities.length + 1;
            world.entities.push({
                id: `${kind}_${n}`,
                name: `${kind[0].toUpperCase() + kind.slice(1)} ${n}`,
                kind,
                pos: [((n * 33) % 100) - 50, kind === "building" ? 18 : 10, ((n * 27) % 80) - 40],
                vel: kind === "robot" || kind === "vehicle" ? [6, 0, -4] : [0, 0, 0],
                size: kind === "building" ? [38, 36, 32] : [14, 20, 14],
                color: col,
            });
        }
        workspaces.writeFile(chatId, target, JSON.stringify(world, null, 2) + "\n", "DICK", `Updated world ${target}`);
        steps.push({ tool: "world_edit", args: { path: target, entities: world.entities.length }, ok: true, summary: `${world.entities.length} entities, t=${world.simTimeSec}s`, path: target });
        return {
            handled: true,
            answer: `Updated \`${target}\` (${world.entities.length} entities, \`t=${world.simTimeSec}s\`). Orbit or step the simulation directly in the glass surface.`,
            steps,
            touchedFiles: [target],
            focusedFile: target,
            traceLines,
        };
    }
    // ── 8. Write & Run Real Code / HTML File in This Chat's Working Directory ──
    const wantsPythonWorkspaceRun = /\b(?:write|create|build|run|execute)\b[\s\S]*?\b(?:python\s+(?:script|program|code)|script\s+in\s+(?:this\s+)?workspace)\b/i.test(text);
    const saveFileM = /\b(?:write|create|save|put|build)\b.*?\b(?:in|to|as|file)\s+["'`]?([a-zA-Z0-9_./-]+\.(?:py|js|mjs|html|css|json|csv|txt|md))["'`]?/i.exec(text);
    if (wantsPythonWorkspaceRun) {
        const explicitPyM = /\b([a-zA-Z0-9_.-]+\.py)\b/.exec(text);
        const outJsonM = /\b(?:saves?|writes?|outputs?|dumps?)\b[\s\S]*?\b(?:to|into|as)\s+["'`]?([a-zA-Z0-9_.-]+\.(?:json|csv|txt))["'`]?/i.exec(text);
        const outFile = outJsonM ? outJsonM[1] : null;
        const countM = /\bfirst\s+(\d+)\b/i.exec(lo);
        const nVal = countM ? Math.min(1000, Math.max(1, Number(countM[1]))) : 12;
        const fn = explicitPyM ? explicitPyM[1] : /fib/i.test(lo) ? "compute_fib.py" : /prime/i.test(lo) ? "compute_primes.py" : "script.py";
        let pyCode = "";
        if (/fib/i.test(lo)) {
            pyCode =
                `import json\n\n` +
                    `def fib(n: int) -> list[int]:\n` +
                    `    a, b, out = 0, 1, []\n` +
                    `    for _ in range(n):\n` +
                    `        out.append(a)\n` +
                    `        a, b = b, a + b\n` +
                    `    return out\n\n` +
                    `if __name__ == "__main__":\n` +
                    `    seq = fib(${nVal})\n` +
                    (outFile
                        ? `    with open(${JSON.stringify(outFile)}, "w", encoding="utf-8") as f:\n` +
                            `        json.dump({"count": ${nVal}, "fibonacci": seq}, f, indent=2)\n` +
                            `    print(f"Computed first {len(seq)} Fibonacci numbers -> saved to ${outFile}:", seq)\n`
                        : `    print(f"First {len(seq)} Fibonacci numbers:", seq)\n`);
        }
        else if (/prime|sieve/i.test(lo)) {
            pyCode =
                `import json\n\n` +
                    `def primes_up_to(limit: int) -> list[int]:\n` +
                    `    sieve = [True] * (limit + 1)\n` +
                    `    sieve[0:2] = [False, False]\n` +
                    `    for p in range(2, int(limit ** 0.5) + 1):\n` +
                    `        if sieve[p]:\n` +
                    `            sieve[p*p:limit+1:p] = [False] * len(range(p*p, limit + 1, p))\n` +
                    `    return [i for i, ok in enumerate(sieve) if ok]\n\n` +
                    `if __name__ == "__main__":\n` +
                    `    ps = primes_up_to(${Math.max(50, nVal)})\n` +
                    (outFile
                        ? `    with open(${JSON.stringify(outFile)}, "w", encoding="utf-8") as f:\n        json.dump(ps, f, indent=2)\n`
                        : "") +
                    `    print(f"Found {len(ps)} primes:", ps)\n`;
        }
        else {
            pyCode =
                `import json\n\n` +
                    `if __name__ == "__main__":\n` +
                    (outFile
                        ? `    payload = {"status": "ok", "task": ${JSON.stringify(text.slice(0, 80))}}\n` +
                            `    with open(${JSON.stringify(outFile)}, "w", encoding="utf-8") as f:\n        json.dump(payload, f, indent=2)\n` +
                            `    print("Saved output to ${outFile}:", payload)\n`
                        : `    print("Executed workspace script ${fn} cleanly.")\n`);
        }
        workspaces.writeFile(chatId, fn, pyCode, "DICK", `Wrote ${fn}`);
        touched.add(fn);
        steps.push({ tool: "fs_write", args: { path: fn }, ok: true, summary: `Wrote ${fn}`, path: fn });
        const cmd = `python3 ${JSON.stringify(fn)}`;
        const r = await workspaces.runCommand(chatId, cmd);
        steps.push({
            tool: "run_shell",
            args: { command: cmd },
            ok: r.ok,
            summary: r.ok ? `Verified exit 0 (${r.durationMs}ms)` : `Exit ${r.exitCode}`,
            stdout: r.stdout,
            stderr: r.stderr,
            path: fn,
        });
        if (outFile && workspaces.readFile(chatId, outFile)) {
            touched.add(outFile);
        }
        const runNote = r.ok
            ? `\n\nExecuted \`${cmd}\` (${r.durationMs} ms):\n\`\`\`\n${r.stdout.trim()}\n\`\`\``
            : `\n\nExecution error:\n\`\`\`\n${r.stderr.trim()}\n\`\`\``;
        return {
            handled: true,
            answer: `Wrote and ran \`${fn}\`${outFile ? ` (producing \`${outFile}\`)` : ""} in this thread's workspace.${runNote}`,
            steps,
            touchedFiles: [...touched],
            focusedFile: outFile && touched.has(outFile) ? outFile : fn,
            traceLines,
        };
    }
    if (saveFileM) {
        const fn = saveFileM[1];
        let content = "";
        if (fn.endsWith(".html")) {
            content = `<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8" />\n<title>${fn}</title>\n<style>body{margin:0;min-height:100vh;display:grid;place-items:center;font-family:-apple-system,sans-serif;background:radial-gradient(circle at 30% 20%,#2d2438,#0d0f14);color:#f8fafc}main{padding:32px 40px;border-radius:20px;background:rgba(255,255,255,0.06);backdrop-filter:blur(24px);border:1px solid rgba(255,255,255,0.12);max-width:520px}h1{margin:0 0 10px;font-weight:500}p{color:rgba(255,255,255,0.72);line-height:1.6}</style>\n</head>\n<body><main><h1>${fn}</h1><p>Generated live in this chat workspace for: ${text.replace(/[<>&]/g, "")}</p></main></body>\n</html>\n`;
        }
        else if (fn.endsWith(".py")) {
            content = /prime|sieve/i.test(lo)
                ? `def primes_up_to(n: int) -> list[int]:\n    sieve = [True] * (n + 1)\n    sieve[0:2] = [False, False]\n    for p in range(2, int(n ** 0.5) + 1):\n        if sieve[p]:\n            sieve[p*p:n+1:p] = [False] * len(range(p*p, n + 1, p))\n    return [i for i, ok in enumerate(sieve) if ok]\n\nif __name__ == "__main__":\n    ps = primes_up_to(100)\n    print(f"Found {len(ps)} primes <= 100:", ps)\n`
                : /fib/i.test(lo)
                    ? `def fib(n: int) -> list[int]:\n    a, b, out = 0, 1, []\n    for _ in range(n):\n        out.append(a)\n        a, b = b, a + b\n    return out\n\nif __name__ == "__main__":\n    print("Fibonacci(12):", fib(12))\n`
                    : `print("Hello from workspace script ${fn}")\n`;
        }
        else if (fn.endsWith(".csv")) {
            content = "item,value,status\nalpha,10,ok\nbeta,25,ok\ngamma,42,ok\n";
        }
        else {
            content = `console.log("Running ${fn} in workspace");\n`;
        }
        workspaces.writeFile(chatId, fn, content, "DICK", `Wrote ${fn}`);
        touched.add(fn);
        steps.push({ tool: "fs_write", args: { path: fn }, ok: true, summary: `Wrote ${fn}`, path: fn });
        let runNote = "";
        if (fn.endsWith(".py") || fn.endsWith(".js") || fn.endsWith(".mjs")) {
            const cmd = fn.endsWith(".py") ? `python3 ${JSON.stringify(fn)}` : `node ${JSON.stringify(fn)}`;
            const r = await workspaces.runCommand(chatId, cmd);
            steps.push({ tool: "run_shell", args: { command: cmd }, ok: r.ok, summary: r.ok ? `Verified exit 0 (${r.durationMs}ms)` : `Exit ${r.exitCode}`, stdout: r.stdout, stderr: r.stderr, path: fn });
            runNote = r.ok ? `\n\nExecuted \`${cmd}\` (${r.durationMs} ms):\n\`\`\`\n${r.stdout.trim()}\n\`\`\`` : `\n\nExecution error:\n\`\`\`\n${r.stderr.trim()}\n\`\`\``;
        }
        return {
            handled: true,
            answer: `Wrote \`${fn}\` in this chat's working directory.${runNote}`,
            steps,
            touchedFiles: [...touched],
            focusedFile: fn,
            traceLines,
        };
    }
    return { handled: false, answer: "", steps: [], touchedFiles: [], traceLines };
}
//# sourceMappingURL=agent-loop.js.map