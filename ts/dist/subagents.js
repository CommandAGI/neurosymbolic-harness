/**
 * Background Subagent Orchestrator & Blank Artifact Factory (`ts/src/subagents.ts`).
 *
 * Node-compatible TypeScript module built directly on `ChatWorkspaceManager`:
 *   1. `getBlankContentForArtifact(kind, name)` — produces genuinely EMPTY vanilla files for all
 *      11 CommandAGI artifact kinds (`3d`, `vse`, `sheet`, `doc`, `slides`, `eda`, `world`,
 *      `note`, `checklist`, `script`, `html`). Zero prefilled templates.
 *   2. `BackgroundSubagentOrchestrator` — decomposes high-level user missions (e.g.
 *      "start a robotics hardware business", "launch a SaaS startup", "plan a product launch",
 *      "build a hardware prototype") into 4 specialized async background subagents that write
 *      real, tailored vanilla files into `chat-<id>/` while emitting live `SubagentEvent` updates
 *      for SSE streaming.
 */
import crypto from "node:crypto";
import path from "node:path";
export const ARTIFACT_KINDS = [
    "3d",
    "vse",
    "sheet",
    "doc",
    "slides",
    "eda",
    "world",
    "note",
    "checklist",
    "script",
    "html",
];
function sanitizeBaseName(raw, fallback) {
    const cleaned = String(raw || "")
        .trim()
        .replace(/^\/+/, "")
        .replace(/[^a-zA-Z0-9._-]/g, "-");
    return cleaned || fallback;
}
function stripExt(name, ext) {
    return name.toLowerCase().endsWith(ext.toLowerCase())
        ? name.slice(0, -ext.length)
        : name.replace(/\.[^.]+$/, "");
}
/**
 * Return genuinely EMPTY vanilla file content for all 11 CommandAGI artifact kinds.
 * Never injects prefilled templates or dummy domain content.
 */
export function getBlankContentForArtifact(kind, name) {
    const k = (ARTIFACT_KINDS.includes(kind) ? kind : "note");
    const buildFilename = (defaultBase, ext) => {
        if (name && name.trim()) {
            const cleaned = sanitizeBaseName(name, defaultBase);
            const filename = cleaned.toLowerCase().endsWith(ext.toLowerCase())
                ? cleaned
                : cleaned.includes(".")
                    ? cleaned
                    : `${cleaned}${ext}`;
            return { filename, stem: stripExt(path.basename(filename), ext) || defaultBase };
        }
        return { filename: `${defaultBase}${ext}`, stem: defaultBase };
    };
    switch (k) {
        case "3d": {
            const { filename, stem } = buildFilename("scene", ".3d.tsx");
            return {
                kind: k,
                defaultBase: "scene",
                ext: ".3d.tsx",
                filename,
                content: `// CommandAGI 3D Scene\nexport default () => (\n  <assembly name=${JSON.stringify(stem)}>\n  </assembly>\n);\n`,
                summary: `Created empty 3D scene ${filename}`,
            };
        }
        case "vse": {
            const { filename } = buildFilename("timeline", ".vse.json");
            const emptyVse = {
                fps: 30,
                resolution: [1280, 720],
                durationSec: 10,
                tracks: ["video", "overlay", "audio"],
                clips: [],
            };
            return {
                kind: k,
                defaultBase: "timeline",
                ext: ".vse.json",
                filename,
                content: `${JSON.stringify(emptyVse, null, 2)}\n`,
                summary: `Created empty VSE timeline ${filename}`,
            };
        }
        case "sheet": {
            const { filename } = buildFilename("sheet", ".csv");
            return {
                kind: k,
                defaultBase: "sheet",
                ext: ".csv",
                filename,
                content: "A,B,C,D\n,,,\n,,,\n,,,\n,,,\n",
                summary: `Created empty spreadsheet ${filename}`,
            };
        }
        case "doc": {
            const { filename } = buildFilename("document", ".md");
            return {
                kind: k,
                defaultBase: "document",
                ext: ".md",
                filename,
                content: "# Untitled Document\n\n",
                summary: `Created empty document ${filename}`,
            };
        }
        case "slides": {
            const { filename, stem } = buildFilename("deck", ".slides.json");
            const emptyDeck = {
                title: stem === "deck" ? "Untitled Presentation" : stem,
                theme: "light",
                slides: [
                    {
                        id: "slide-1",
                        title: "",
                        subtitle: "",
                        bullets: [],
                        notes: "",
                    },
                ],
            };
            return {
                kind: k,
                defaultBase: "deck",
                ext: ".slides.json",
                filename,
                content: `${JSON.stringify(emptyDeck, null, 2)}\n`,
                summary: `Created empty presentation ${filename}`,
            };
        }
        case "eda": {
            const { filename, stem } = buildFilename("board", ".eda.json");
            const emptyEda = {
                name: stem,
                gridMm: 2.54,
                components: [],
                nets: [],
            };
            return {
                kind: k,
                defaultBase: "board",
                ext: ".eda.json",
                filename,
                content: `${JSON.stringify(emptyEda, null, 2)}\n`,
                summary: `Created empty EDA schematic ${filename}`,
            };
        }
        case "world": {
            const { filename, stem } = buildFilename("world", ".world.json");
            const emptyWorld = {
                name: stem,
                gravity: [0, -9.81, 0],
                simTimeSec: 0,
                entities: [],
            };
            return {
                kind: k,
                defaultBase: "world",
                ext: ".world.json",
                filename,
                content: `${JSON.stringify(emptyWorld, null, 2)}\n`,
                summary: `Created empty 3D world ${filename}`,
            };
        }
        case "checklist": {
            const { filename } = buildFilename("checklist", ".md");
            return {
                kind: k,
                defaultBase: "checklist",
                ext: ".md",
                filename,
                content: "# Checklist\n\n",
                summary: `Created empty checklist ${filename}`,
            };
        }
        case "script": {
            const { filename } = buildFilename("main", ".py");
            return {
                kind: k,
                defaultBase: "main",
                ext: ".py",
                filename,
                content: "# Workspace script\n",
                summary: `Created empty script ${filename}`,
            };
        }
        case "html": {
            const { filename, stem } = buildFilename("index", ".html");
            const emptyHtml = `<!doctype html>\n<html lang="en">\n<head>\n  <meta charset="utf-8" />\n  <meta name="viewport" content="width=device-width, initial-scale=1" />\n  <title>${stem === "index" ? "Untitled App" : stem}</title>\n</head>\n<body>\n</body>\n</html>\n`;
            return {
                kind: k,
                defaultBase: "index",
                ext: ".html",
                filename,
                content: emptyHtml,
                summary: `Created empty web app ${filename}`,
            };
        }
        case "note":
        default: {
            const { filename } = buildFilename("notes", ".md");
            return {
                kind: "note",
                defaultBase: "notes",
                ext: ".md",
                filename,
                content: "# Notes\n\n",
                summary: `Created empty note ${filename}`,
            };
        }
    }
}
/**
 * Create a uniquely named clean empty artifact inside a chat's working directory.
 */
export function createBlankArtifact(workspaces, chatId, kind, requestedName, actor = "user") {
    const existing = new Set(workspaces.listFiles(chatId).map((f) => f.path.toLowerCase()));
    const spec = getBlankContentForArtifact(kind, requestedName);
    let chosenName = spec.filename;
    if (!requestedName || !requestedName.trim()) {
        if (existing.has(chosenName.toLowerCase())) {
            let found = "";
            for (let i = 2; i < 100; i++) {
                const cand = `${spec.defaultBase}-${i}${spec.ext}`;
                if (!existing.has(cand.toLowerCase())) {
                    found = cand;
                    break;
                }
            }
            chosenName = found || `${spec.defaultBase}-${Date.now().toString(36)}${spec.ext}`;
        }
    }
    const finalSpec = chosenName === spec.filename ? spec : getBlankContentForArtifact(kind, chosenName);
    return workspaces.writeFile(chatId, chosenName, finalSpec.content, actor, finalSpec.summary);
}
function titleCase(str) {
    return str
        .split(/\s+/)
        .filter(Boolean)
        .map((w) => (w.length <= 3 && /^(ai|b2b|b2c|eda|cad|iot|pcb|ros|sdk|api|gtm|saas|ev)$/i.test(w) ? w.toUpperCase() : w[0].toUpperCase() + w.slice(1).toLowerCase()))
        .join(" ");
}
function classifyMission(mission) {
    const clean = String(mission || "").trim();
    const lo = clean.toLowerCase();
    let domain = "general-venture";
    if (/\b(robot|robotics|hardware|drone|actuator|gripper|pcb|sensor|embedded|mechanical|manufacturing|wearable|device|electronics|prototype)\b/.test(lo)) {
        domain = "robotics-hardware";
    }
    else if (/\b(saas|software|startup|platform|app|api|cloud|developer|devtools|ai\s+(?:agent|copilot|startup|tool)|fintech|marketplace)\b/.test(lo)) {
        domain = "saas-software";
    }
    else if (/\b(launch|campaign|go[\s-]*to[\s-]*market|gtm|release|brand|store|product\s+launch|consumer)\b/.test(lo)) {
        domain = "product-launch";
    }
    const namedM = /\b(?:called|named)\s+["']?([A-Za-z0-9][A-Za-z0-9\s-]{1,28})["']?/i.exec(clean);
    let ventureName = namedM ? namedM[1].trim() : "";
    if (!ventureName) {
        const stripped = clean
            .replace(/^(?:please\s+)?(?:help\s+me\s+)?(?:start|launch|build|create|plan|design|spin\s+up|run)\s+(?:a|an|my|our|the)?\s*/i, "")
            .replace(/\b(business|company|startup|venture|prototype|project|plan)\b/gi, "")
            .replace(/[^a-zA-Z0-9\s-]/g, " ")
            .replace(/\s+/g, " ")
            .trim();
        const words = stripped.split(" ").filter(Boolean).slice(0, 3);
        if (words.length > 0) {
            ventureName = `${titleCase(words.join(" "))} Labs`;
        }
        else if (domain === "robotics-hardware") {
            ventureName = "Kinetix Robotics";
        }
        else if (domain === "saas-software") {
            ventureName = "Strata Cloud";
        }
        else if (domain === "product-launch") {
            ventureName = "Helios Launch Co";
        }
        else {
            ventureName = "Frontier Venture";
        }
    }
    if (domain === "robotics-hardware") {
        return {
            mission: clean,
            domain,
            ventureName,
            productLabel: "Modular Autonomous Actuator & Manipulator Platform",
            tagline: "Precision tabletop-to-factory robotics with verifiable closed-loop control",
            targetCustomer: "Mid-market light manufacturing, lab automation, and logistics integrators",
            pricePoint: 4800,
            unitCost: 1650,
        };
    }
    if (domain === "saas-software") {
        return {
            mission: clean,
            domain,
            ventureName,
            productLabel: "Autonomous Workflow & Telemetry Platform",
            tagline: "Ship reliable automation workflows with real-time verification and auditability",
            targetCustomer: "Operations, engineering, and product teams at 20–500 person companies",
            pricePoint: 299,
            unitCost: 34,
        };
    }
    if (domain === "product-launch") {
        return {
            mission: clean,
            domain,
            ventureName,
            productLabel: "Flagship v1.0 Product Release",
            tagline: "Coordinated category launch across waitlist, creators, press, and direct storefront",
            targetCustomer: "Early adopters, prosumer buyers, and B2B pilot partners",
            pricePoint: 490,
            unitCost: 145,
        };
    }
    return {
        mission: clean,
        domain,
        ventureName,
        productLabel: "Core Flagship Offering",
        tagline: "Lean, customer-validated execution from zero to initial recurring revenue",
        targetCustomer: "High-intent early design partners with immediate operational pain",
        pricePoint: 1200,
        unitCost: 320,
    };
}
function generateBusinessPlan(ctx) {
    const grossMarginPct = Math.round(((ctx.pricePoint - ctx.unitCost) / ctx.pricePoint) * 100);
    const sectionOps = ctx.domain === "robotics-hardware"
        ? `- **BOM & DFM:** Lock 3-axis CNC aluminum base, brushless actuator modules, and dual-channel FOC controller PCB (\`controller.eda.json\`).
- **Pilot Units:** Assemble 5 EVT units in-house, run 48-hour continuous thermal & repeatability burn-in, then ship 3 paid design-partner pilots.
- **Compliance & Safety:** IEC/ISO collaborative torque limiting, hardware E-stop loop, and FCC/CE pre-compliance scan before DVT.`
        : ctx.domain === "saas-software"
            ? `- **Core Architecture:** Multi-tenant API + real-time event stream + role-based audit logs with sub-200ms p95 latency.
- **Design Partners:** Onboard 5 founding teams on 60-day design-partner agreements converting to annual contracts at $3.5k–$12k ACV.
- **Security & Trust:** SOC 2 Type I readiness checklist, SSO/SAML, and automated nightly backup verification.`
            : `- **Launch Engine:** 30-day waitlist build, 15 seeded creator demos, live interactive product tour, and Day-1 Product Hunt + direct email drop.
- **Fulfillment & Support:** Pre-staged onboarding playbook, SLA < 2h first response during launch week, and automated telemetry funnel.
- **Retention Loop:** Weekly cohort review of activation, referral velocity, and NPS feedback.`;
    return `# ${ctx.ventureName} — Business Plan

> **Mission:** ${ctx.mission}
> **Offering:** ${ctx.productLabel}
> **Tagline:** ${ctx.tagline}

## 1. Executive Summary
${ctx.ventureName} delivers **${ctx.productLabel}** for ${ctx.targetCustomer}. By combining rapid iteration with verifiable unit economics (**$${ctx.pricePoint.toLocaleString()}** ASP, **$${ctx.unitCost.toLocaleString()}** direct unit cost, **${grossMarginPct}%** gross margin), the venture reaches initial pilot revenue in Quarter 1 and scales cleanly through Quarter 4.

## 2. Target Customer & Value Proposition
- **Ideal Customer Profile (ICP):** ${ctx.targetCustomer}
- **Core Pain Solved:** Replaces slow, brittle manual workflows and high integration overhead with a turnkey, modular system deployable in days rather than quarters.
- **Differentiator:** Open, inspectable architecture paired with clear ROI payback under 4 months.

## 3. Go-To-Market & Execution Plan
${sectionOps}

## 4. 90-Day Milestones
1. **Days 1–30 (Validate & Prototype):** Complete core prototype (\`prototype.3d.tsx\`), publish landing page (\`landing.html\`), and book 20 ICP discovery interviews.
2. **Days 31–60 (Design Partners):** Deliver first 5 pilot deployments, instrument telemetry, and refine pricing tiers in \`financial-model.csv\`.
3. **Days 61–90 (Repeatable Launch):** Convert pilots to paid commitments, finalize investor pitch (\`pitch-deck.slides.json\`), and close initial seed/pre-seed or revenue-funded scale ramp.
`;
}
function generateFinancialModelCsv(ctx) {
    const unitPlan = ctx.domain === "robotics-hardware"
        ? [2, 4, 7, 11, 16, 22]
        : ctx.domain === "saas-software"
            ? [15, 28, 46, 72, 108, 155]
            : [12, 24, 42, 68, 95, 130];
    const fixedOpex = ctx.domain === "robotics-hardware"
        ? [18000, 19500, 22000, 24500, 27000, 30000]
        : [11000, 12500, 14000, 16500, 18500, 21000];
    const rows = ["Month,Units,Revenue,COGS,OpEx,NetCashflow"];
    for (let i = 0; i < 6; i++) {
        const r = i + 2; // 1-indexed spreadsheet row
        const units = unitPlan[i];
        const rev = units * ctx.pricePoint;
        const cogs = units * ctx.unitCost;
        const opex = fixedOpex[i];
        rows.push(`M${i + 1},${units},${rev},${cogs},${opex},=C${r}-D${r}-E${r}`);
    }
    rows.push(`Total,=SUM(B2:B7),=SUM(C2:C7),=SUM(D2:D7),=SUM(E2:E7),=SUM(F2:F7)`);
    rows.push(`Monthly Avg,=AVG(B2:B7),=AVG(C2:C7),=AVG(D2:D7),=AVG(E2:E7),=AVG(F2:F7)`);
    return `${rows.join("\n")}\n`;
}
function generateLaunchChecklist(ctx) {
    const items = ctx.domain === "robotics-hardware"
        ? [
            `Finalize mechanical CAD assembly tolerances in prototype.3d.tsx`,
            `Review MCU, FOC motor driver, and E-stop schematics in controller.eda.json`,
            `Order CNC aluminum chassis & brushless motor samples from 2 backup vendors`,
            `Validate 12-month unit economics & tooling capex in financial-model.csv`,
            `Publish waitlist & technical datasheet on landing.html`,
            `Schedule 15 discovery calls with automation & lab-ops leads`,
            `Assemble EVT-1 prototype and run 48h thermal + repeatability soak test`,
            `Rehearse seed pitch narrative in pitch-deck.slides.json`,
        ]
        : [
            `Confirm ICP positioning and 90-day milestones in business-plan.md`,
            `Verify pricing tiers, CAC payback, and burn rate in financial-model.csv`,
            `Publish interactive landing page & waitlist capture from landing.html`,
            `Recruit 5 design partners for guided beta onboarding`,
            `Instrument core activation & retention analytics funnel`,
            `Prepare launch demo reel and founder walkthrough`,
            `Finalize investor / partner presentation in pitch-deck.slides.json`,
            `Run pre-launch QA checklist and open public access`,
        ];
    return `# ${ctx.ventureName} — Launch Checklist\n\n${items.map((x) => `- [ ] ${x}`).join("\n")}\n`;
}
function generatePrototype3dTsx(ctx) {
    if (ctx.domain === "robotics-hardware") {
        return `// CommandAGI 3D Scene — ${ctx.ventureName} EVT-1 Prototype
export default () => (
  <assembly name=${JSON.stringify(`${ctx.ventureName} Prototype`)}>
    <cylinder id="base_plate" name="Base Plate" position={[0, -24, 0]} size={[48, 12, 48]} color="#64748b" />
    <gear id="drive_gear" name="Harmonic Drive" position={[0, -10, 0]} size={[30, 10, 14]} color="#d97757" />
    <cylinder id="turret" name="Yaw Turret" position={[0, 2, 0]} size={[24, 16, 24]} color="#475569" />
    <box id="lower_arm" name="Lower Link" position={[12, 22, 0]} size={[11, 34, 11]} color="#3b82f6" />
    <sphere id="elbow_joint" name="Elbow Servo" position={[18, 40, 0]} size={[14, 14, 14]} color="#d97757" />
    <box id="forearm" name="Upper Link" position={[34, 46, 0]} size={[30, 9, 9]} color="#6366f1" />
    <torus id="wrist_ring" name="Wrist Gimbal" position={[50, 46, 0]} size={[14, 6, 6]} color="#0ea5e9" />
    <cone id="end_effector" name="Tool Head" position={[58, 46, 0]} size={[10, 14, 10]} color="#10b981" />
  </assembly>
);
`;
    }
    return `// CommandAGI 3D Scene — ${ctx.ventureName} Spatial Concept
export default () => (
  <assembly name=${JSON.stringify(`${ctx.ventureName} Concept`)}>
    <cylinder id="platform" name="Core Platform" position={[0, -20, 0]} size={[56, 8, 56]} color="#94a3b8" />
    <box id="compute_core" name="Compute Node" position={[0, 0, 0]} size={[28, 28, 28]} color="#3b82f6" />
    <torus id="sync_ring" name="Event Bus Ring" position={[0, 2, 0]} size={[48, 8, 8]} color="#d97757" />
    <sphere id="edge_a" name="Client Edge A" position={[38, 14, 18]} size={[12, 12, 12]} color="#10b981" />
    <sphere id="edge_b" name="Client Edge B" position={[-38, 14, -18]} size={[12, 12, 12]} color="#8b5cf6" />
  </assembly>
);
`;
}
function generateControllerEda(ctx) {
    const eda = {
        name: `${ctx.ventureName} Controller Rev A`,
        gridMm: 2.54,
        components: [
            {
                id: "u1",
                designator: "U1",
                kind: "ic",
                label: "STM32H7 MCU",
                value: "480MHz",
                x: 240,
                y: 120,
                width: 124,
                height: 112,
                pins: [
                    { number: "1", name: "VDD", side: "left" },
                    { number: "2", name: "GND", side: "left" },
                    { number: "3", name: "SPI_SCK", side: "left" },
                    { number: "4", name: "I2C_SDA", side: "left" },
                    { number: "5", name: "PWM_A", side: "right" },
                    { number: "6", name: "PWM_B", side: "right" },
                    { number: "7", name: "CAN_TX", side: "right" },
                    { number: "8", name: "ESTOP_IN", side: "right" },
                ],
            },
            {
                id: "u2",
                designator: "U2",
                kind: "regulator",
                label: "Buck 24V->3V3",
                value: "LM2596",
                x: 44,
                y: 66,
                width: 108,
                height: 66,
                pins: [
                    { number: "1", name: "VIN", side: "left" },
                    { number: "2", name: "VOUT", side: "right" },
                    { number: "3", name: "GND", side: "right" },
                ],
            },
            {
                id: "u3",
                designator: "U3",
                kind: "sensor",
                label: "6-Axis IMU",
                value: "ICM-42688",
                x: 44,
                y: 196,
                width: 108,
                height: 68,
                pins: [
                    { number: "1", name: "VDD", side: "right" },
                    { number: "2", name: "SCK", side: "right" },
                    { number: "3", name: "SDA", side: "right" },
                ],
            },
            {
                id: "u4",
                designator: "U4",
                kind: "driver",
                label: "FOC Gate Driver",
                value: "DRV8323",
                x: 444,
                y: 106,
                width: 116,
                height: 92,
                pins: [
                    { number: "1", name: "INHA", side: "left" },
                    { number: "2", name: "INHB", side: "left" },
                    { number: "3", name: "FAULT", side: "left" },
                    { number: "4", name: "PHASE_U", side: "right" },
                    { number: "5", name: "PHASE_V", side: "right" },
                ],
            },
            {
                id: "j1",
                designator: "J1",
                kind: "connector",
                label: "CAN + E-Stop",
                value: "JST-GH 4P",
                x: 444,
                y: 230,
                width: 116,
                height: 54,
                pins: [
                    { number: "1", name: "CANH", side: "left" },
                    { number: "2", name: "ESTOP", side: "left" },
                ],
            },
        ],
        nets: [
            { id: "n1", name: "VCC_3V3", color: "#d97757", nodes: [{ componentId: "u2", pin: "2" }, { componentId: "u1", pin: "1" }, { componentId: "u3", pin: "1" }] },
            { id: "n2", name: "GND", color: "#64748b", nodes: [{ componentId: "u2", pin: "3" }, { componentId: "u1", pin: "2" }] },
            { id: "n3", name: "IMU_BUS", color: "#2d7ab8", nodes: [{ componentId: "u3", pin: "2" }, { componentId: "u1", pin: "3" }] },
            { id: "n4", name: "PWM_A", color: "#1b8a5a", nodes: [{ componentId: "u1", pin: "5" }, { componentId: "u4", pin: "1" }] },
            { id: "n5", name: "PWM_B", color: "#7c5cbf", nodes: [{ componentId: "u1", pin: "6" }, { componentId: "u4", pin: "2" }] },
            { id: "n6", name: "CAN_ESTOP", color: "#c83e4d", nodes: [{ componentId: "u1", pin: "8" }, { componentId: "j1", pin: "2" }] },
        ],
    };
    return `${JSON.stringify(eda, null, 2)}\n`;
}
function generateLaunchReelVse(ctx) {
    const vse = {
        fps: 30,
        resolution: [1280, 720],
        durationSec: 12,
        tracks: ["video", "overlay", "audio"],
        clips: [
            { id: "v1", track: "video", kind: "gradient", label: "Intro Atmosphere", startSec: 0, durationSec: 4, color: "#d97757", bgColor: "#141219", motion: "zoom" },
            { id: "v2", track: "video", kind: "shape", label: "Product Reveal", startSec: 4, durationSec: 4.5, color: "#5b9bd5", bgColor: "#10141c", motion: "pulse" },
            { id: "v3", track: "video", kind: "gradient", label: "CTA Outro", startSec: 8.5, durationSec: 3.5, color: "#68b594", bgColor: "#111615", motion: "zoom" },
            { id: "o1", track: "overlay", kind: "text", label: ctx.ventureName, startSec: 0.4, durationSec: 3.2, color: "#f8f4ef" },
            { id: "o2", track: "overlay", kind: "text", label: ctx.productLabel.slice(0, 38), startSec: 4.3, durationSec: 3.8, color: "#f8f4ef" },
            { id: "o3", track: "overlay", kind: "text", label: "Request Early Access", startSec: 8.8, durationSec: 3.0, color: "#f8f4ef" },
            { id: "a1", track: "audio", kind: "beat", label: "Launch Pulse 114 BPM", startSec: 0, durationSec: 12, color: "#c96b43", bpm: 114 },
        ],
    };
    return `${JSON.stringify(vse, null, 2)}\n`;
}
function generatePitchDeck(ctx) {
    const grossMarginPct = Math.round(((ctx.pricePoint - ctx.unitCost) / ctx.pricePoint) * 100);
    const deck = {
        title: `${ctx.ventureName} — Pitch Deck`,
        theme: "light",
        slides: [
            {
                id: "slide-1",
                title: ctx.ventureName,
                subtitle: ctx.tagline,
                bullets: [
                    ctx.productLabel,
                    `Target Market: ${ctx.targetCustomer}`,
                    "Seed / Launch Overview",
                ],
                notes: "Open with the core customer pain and why now.",
            },
            {
                id: "slide-2",
                title: "The Problem",
                subtitle: "Legacy workflows are slow, brittle, and expensive to integrate",
                bullets: [
                    "Long deployment cycles stall operational ROI for months",
                    "Disconnected tooling creates manual handoffs and silent errors",
                    "Teams lack verifiable closed-loop visibility across execution",
                ],
                notes: "Anchor with a concrete customer story.",
            },
            {
                id: "slide-3",
                title: "Our Solution",
                subtitle: ctx.productLabel,
                bullets: [
                    "Modular, drop-in architecture built for rapid commissioning",
                    "Built-in verification and live telemetry out of the box",
                    "Scales from single-team pilot to multi-site deployment seamlessly",
                ],
                notes: "Walk through live prototype.3d.tsx and landing.html.",
            },
            {
                id: "slide-4",
                title: "Unit Economics & Pricing",
                subtitle: `${grossMarginPct}% target gross margin from Day 1`,
                bullets: [
                    `Average Selling Price: $${ctx.pricePoint.toLocaleString()} per unit / account`,
                    `Direct COGS: $${ctx.unitCost.toLocaleString()} with volume cost-down roadmap`,
                    "Full 6-month forecast & cashflow live in financial-model.csv",
                ],
                notes: "Highlight payback period under 4 months.",
            },
            {
                id: "slide-5",
                title: "90-Day Roadmap & Ask",
                subtitle: "From EVT / Beta to repeatable customer revenue",
                bullets: [
                    "Month 1: Prototype validation + 20 ICP discovery interviews",
                    "Month 2: 5 paid design-partner pilot deployments",
                    "Month 3: General launch and scale-up hires",
                ],
                notes: "Close with clear next step for partners and investors.",
            },
        ],
    };
    return `${JSON.stringify(deck, null, 2)}\n`;
}
function generateLandingHtml(ctx) {
    const grossMarginPct = Math.round(((ctx.pricePoint - ctx.unitCost) / ctx.pricePoint) * 100);
    const esc = (s) => s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c] || c));
    return `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>${esc(ctx.ventureName)}</title>
  <style>
    :root { --bg: #f7f5f2; --ink: #18171c; --soft: rgba(24,23,28,0.64); --accent: #c96b43; --line: rgba(24,23,28,0.09); }
    * { box-sizing: border-box; }
    body {
      margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Inter", sans-serif;
      color: var(--ink); background: radial-gradient(70% 60% at 15% 10%, rgba(255,204,174,0.45), transparent 65%),
      radial-gradient(60% 60% at 88% 20%, rgba(176,214,244,0.38), transparent 65%), var(--bg);
      min-height: 100vh; padding: 32px 24px 64px;
    }
    .wrap { max-width: 780px; margin: 0 auto; }
    nav { display: flex; justify-content: space-between; align-items: center; padding-bottom: 44px; }
    .brand { font-weight: 600; letter-spacing: -0.02em; font-size: 16px; }
    .pill { padding: 6px 14px; border-radius: 999px; border: 1px solid var(--line); background: rgba(255,255,255,0.65); font-size: 12px; color: var(--soft); }
    h1 { font-size: clamp(32px, 5vw, 48px); line-height: 1.1; letter-spacing: -0.03em; font-weight: 500; margin: 0 0 16px; }
    p.lead { font-size: 17px; line-height: 1.6; color: var(--soft); max-width: 600px; margin: 0 0 28px; }
    .cta { display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 44px; }
    input[type="email"] {
      flex: 1; min-width: 220px; padding: 12px 16px; border-radius: 999px;
      border: 1px solid var(--line); background: rgba(255,255,255,0.78); font-size: 14px; outline: none;
    }
    button {
      padding: 12px 22px; border-radius: 999px; border: none; background: var(--ink); color: #fff;
      font-size: 14px; font-weight: 500; cursor: pointer;
    }
    button:hover { opacity: 0.9; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 14px; }
    .card {
      padding: 20px; border-radius: 18px; border: 1px solid var(--line);
      background: rgba(255,255,255,0.62); backdrop-filter: blur(24px);
    }
    .card h3 { margin: 0 0 6px; font-size: 15px; font-weight: 600; }
    .card p { margin: 0; font-size: 13.5px; line-height: 1.55; color: var(--soft); }
    #status { margin-top: 10px; font-size: 13px; color: #1b8a5a; min-height: 20px; }
  </style>
</head>
<body>
  <div class="wrap">
    <nav>
      <div class="brand">${esc(ctx.ventureName)}</div>
      <div class="pill">Early Access Open</div>
    </nav>
    <h1>${esc(ctx.productLabel)}</h1>
    <p class="lead">${esc(ctx.tagline)}. Purpose-built for ${esc(ctx.targetCustomer.toLowerCase())}.</p>
    <form class="cta" id="waitlist">
      <input type="email" id="email" required placeholder="founder@company.com" />
      <button type="submit">Join Early Access</button>
    </form>
    <div id="status"></div>
    <div class="grid">
      <div class="card">
        <h3>Turnkey Deployment</h3>
        <p>Commission in days with modular hardware & software interfaces and verifiable diagnostics.</p>
      </div>
      <div class="card">
        <h3>Transparent Pricing</h3>
        <p>Starting at $${ctx.pricePoint.toLocaleString()} with ${grossMarginPct}% sustainable unit margin and clear ROI.</p>
      </div>
      <div class="card">
        <h3>Built for Pilots</h3>
        <p>Direct engineering support for our first cohort of design partners.</p>
      </div>
    </div>
  </div>
  <script>
    document.getElementById("waitlist").addEventListener("submit", function (e) {
      e.preventDefault();
      var em = document.getElementById("email").value.trim();
      document.getElementById("status").textContent = "Added " + em + " to the " + ${JSON.stringify(ctx.ventureName)} + " early-access list.";
      document.getElementById("email").value = "";
    });
  </script>
</body>
</html>
`;
}
export class BackgroundSubagentOrchestrator {
    workspaces;
    stepDelayMs;
    runsByChat = new Map();
    listeners = new Set();
    constructor(workspaces, options = {}) {
        this.workspaces = workspaces;
        this.stepDelayMs = typeof options.stepDelayMs === "number" && options.stepDelayMs >= 0 ? options.stepDelayMs : 850;
    }
    /**
     * Detect high-level multi-workstream mission prompts that benefit from parallel background subagents.
     */
    static isMissionPrompt(prompt) {
        const s = String(prompt || "").trim();
        if (s.length < 10)
            return false;
        return /\b(start|launch|build|create|plan|kick\s*off|spin\s*up)\s+(?:a|an|my|our|the)?\s*(?:[\w-]+\s+){0,3}(business|company|startup|venture|product\s+launch|hardware\s+prototype|robotics\s+business|saas|go[\s-]*to[\s-]*market)\b/i.test(s) || /\b(spawn|launch|run)\s+(?:a\s+)?(?:team\s+of\s+)?(?:background\s+)?subagents?\b/i.test(s);
    }
    onEvent(fn) {
        this.listeners.add(fn);
        return () => this.listeners.delete(fn);
    }
    listRuns(chatId) {
        const key = String(chatId || "default");
        return (this.runsByChat.get(key) || []).map((r) => ({
            ...r,
            steps: r.steps.slice(),
            artifacts: r.artifacts.slice(),
        }));
    }
    getRun(chatId, agentId) {
        const key = String(chatId || "default");
        const hit = (this.runsByChat.get(key) || []).find((r) => r.agentId === agentId);
        return hit ? { ...hit, steps: hit.steps.slice(), artifacts: hit.artifacts.slice() } : undefined;
    }
    activeCount(chatId) {
        const key = String(chatId || "default");
        return (this.runsByChat.get(key) || []).filter((r) => r.status === "queued" || r.status === "running").length;
    }
    clearChat(chatId) {
        this.runsByChat.delete(String(chatId || "default"));
    }
    emit(run, localCb) {
        const ev = {
            event: "subagent",
            chatId: run.chatId,
            missionId: run.missionId,
            agentId: run.agentId,
            role: run.role,
            specialty: run.specialty,
            status: run.status,
            step: run.step,
            progress: run.progress,
            artifacts: run.artifacts.slice(),
            steps: run.steps.slice(),
            at: run.updatedAt,
        };
        if (localCb) {
            try {
                localCb(ev);
            }
            catch { }
        }
        for (const fn of this.listeners) {
            try {
                fn(ev);
            }
            catch { }
        }
    }
    sleep(ms) {
        if (ms <= 0)
            return Promise.resolve();
        return new Promise((resolve) => setTimeout(resolve, ms));
    }
    /**
     * Spawn 4 specialized asynchronous background subagents for a high-level user mission.
     * Returns immediately with the queued/running subagent records while writing real vanilla
     * workspace artifacts incrementally into `chat-<id>/` and streaming live `SubagentEvent` updates.
     */
    spawnMissionTeam(chatId, mission, onEvent) {
        const chatKey = String(chatId || "default");
        const missionId = `mission-${crypto.randomBytes(3).toString("hex")}`;
        const ctx = classifyMission(mission);
        const now = new Date().toISOString();
        const plans = [
            {
                role: "Strategy & Market Researcher",
                specialty: "Business plan & pitch narrative",
                startDelayMs: Math.round(this.stepDelayMs * 0.15),
                tasks: [
                    { stepLabel: `Sizing ICP & positioning for ${ctx.ventureName}` },
                    {
                        stepLabel: "Drafting executive business plan",
                        write: () => ({
                            path: "business-plan.md",
                            content: generateBusinessPlan(ctx),
                            summary: `Drafted ${ctx.ventureName} business plan`,
                        }),
                    },
                    {
                        stepLabel: "Compiling 5-slide investor & launch deck",
                        write: () => ({
                            path: "pitch-deck.slides.json",
                            content: generatePitchDeck(ctx),
                            summary: `Created ${ctx.ventureName} pitch deck`,
                        }),
                    },
                ],
            },
            {
                role: "Financial Modeler",
                specialty: "Unit economics & launch ops",
                startDelayMs: Math.round(this.stepDelayMs * 0.35),
                tasks: [
                    { stepLabel: `Modeling ASP ($${ctx.pricePoint}) vs COGS ($${ctx.unitCost})` },
                    {
                        stepLabel: "Writing 6-month forecast with live SUM/AVG formulas",
                        write: () => ({
                            path: "financial-model.csv",
                            content: generateFinancialModelCsv(ctx),
                            summary: `Built live financial model for ${ctx.ventureName}`,
                        }),
                    },
                    {
                        stepLabel: "Creating actionable launch checklist",
                        write: () => ({
                            path: "launch-checklist.md",
                            content: generateLaunchChecklist(ctx),
                            summary: `Created launch checklist for ${ctx.ventureName}`,
                        }),
                    },
                ],
            },
            {
                role: ctx.domain === "robotics-hardware" ? "Product & CAD Architect" : "Product & Media Architect",
                specialty: ctx.domain === "robotics-hardware" ? "3D CAD & controller EDA" : "3D concept & launch reel",
                startDelayMs: Math.round(this.stepDelayMs * 0.55),
                tasks: [
                    { stepLabel: `Architecting ${ctx.productLabel}` },
                    {
                        stepLabel: "Synthesizing parametric 3D assembly",
                        write: () => ({
                            path: "prototype.3d.tsx",
                            content: generatePrototype3dTsx(ctx),
                            summary: `Built 3D prototype assembly for ${ctx.ventureName}`,
                        }),
                    },
                    ctx.domain === "robotics-hardware"
                        ? {
                            stepLabel: "Laying out MCU & FOC motor driver schematic",
                            write: () => ({
                                path: "controller.eda.json",
                                content: generateControllerEda(ctx),
                                summary: `Created controller EDA schematic for ${ctx.ventureName}`,
                            }),
                        }
                        : {
                            stepLabel: "Composing multi-track launch video timeline",
                            write: () => ({
                                path: "launch-reel.vse.json",
                                content: generateLaunchReelVse(ctx),
                                summary: `Created launch reel VSE timeline for ${ctx.ventureName}`,
                            }),
                        },
                ],
            },
            {
                role: "Web & Launch Builder",
                specialty: "Interactive landing page",
                startDelayMs: Math.round(this.stepDelayMs * 0.75),
                tasks: [
                    { stepLabel: `Designing landing page & waitlist for ${ctx.ventureName}` },
                    {
                        stepLabel: "Publishing live HTML preview",
                        write: () => ({
                            path: "landing.html",
                            content: generateLandingHtml(ctx),
                            summary: `Built landing page for ${ctx.ventureName}`,
                        }),
                    },
                ],
            },
        ];
        const runs = plans.map((plan, idx) => ({
            agentId: `ag-${missionId.slice(-6)}-${idx + 1}`,
            missionId,
            chatId: chatKey,
            mission: ctx.mission,
            role: plan.role,
            specialty: plan.specialty,
            status: "queued",
            step: "Queued for execution",
            progress: 5,
            steps: [{ label: "Queued for execution", at: now }],
            artifacts: [],
            startedAt: now,
            updatedAt: now,
        }));
        const existing = this.runsByChat.get(chatKey) || [];
        this.runsByChat.set(chatKey, [...runs, ...existing].slice(0, 32));
        // Emit initial queued events right away
        for (const run of runs) {
            this.emit(run, onEvent);
        }
        const executeOne = async (run, plan) => {
            try {
                await this.sleep(plan.startDelayMs);
                run.status = "running";
                const total = plan.tasks.length;
                for (let i = 0; i < total; i++) {
                    const task = plan.tasks[i];
                    run.step = task.stepLabel;
                    run.progress = Math.round(((i + 0.45) / total) * 90);
                    run.updatedAt = new Date().toISOString();
                    run.steps.push({ label: task.stepLabel, at: run.updatedAt });
                    this.emit(run, onEvent);
                    await this.sleep(this.stepDelayMs);
                    if (task.write) {
                        const spec = task.write();
                        const meta = this.workspaces.writeFile(chatKey, spec.path, spec.content, "DICK", spec.summary);
                        if (!run.artifacts.includes(meta.path)) {
                            run.artifacts.push(meta.path);
                        }
                        run.updatedAt = new Date().toISOString();
                        run.progress = Math.round(((i + 1) / total) * 92);
                        run.steps.push({ label: `Wrote ${meta.path}`, at: run.updatedAt, artifact: meta.path });
                        this.emit(run, onEvent);
                    }
                }
                run.status = "done";
                run.progress = 100;
                run.step = run.artifacts.length
                    ? `Completed · ${run.artifacts.join(", ")}`
                    : "Completed";
                run.updatedAt = new Date().toISOString();
                run.completedAt = run.updatedAt;
                this.emit(run, onEvent);
            }
            catch (err) {
                run.status = "error";
                run.error = err instanceof Error ? err.message : String(err);
                run.step = `Failed: ${run.error}`;
                run.updatedAt = new Date().toISOString();
                this.emit(run, onEvent);
            }
            return run;
        };
        const done = Promise.all(runs.map((r, i) => executeOne(r, plans[i])));
        return {
            missionId,
            mission: ctx.mission,
            domain: ctx.domain,
            agents: runs.map((r) => ({ ...r, steps: r.steps.slice(), artifacts: r.artifacts.slice() })),
            done,
        };
    }
}
//# sourceMappingURL=subagents.js.map