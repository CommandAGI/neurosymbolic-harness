/**
 * Stateful Multi-Turn Collaborative Design, Architecture & Vector Blueprint Engine
 * (`ts/src/conversational-design.ts`).
 *
 * Pure browser- & Node-compatible TypeScript module (zero `node:fs` imports) providing:
 *   1. `inferDesignDialogueFrame`: Reconstructs active engineering/creative project state
 *      (`projectSubject`, `activeSubsystem`, `effectiveSubject`, `domainKind`) across
 *      multi-turn conversations and workspace artifacts, resolving elliptical follow-ups
 *      (e.g., `"lets design a robot"` -> `"plan the architecture"` -> `"hand"` -> `"robotic hand"`).
 *   2. `synthesizeVectorBlueprintSvg`: Generates crisp, self-contained 2D vector engineering
 *      blueprints (`.svg`) with drafting grids, title blocks, kinematic/system geometry, and
 *      dimension/interface callouts for arbitrary hardware and software systems.
 *   3. `runDesignDialogueTurn`: Executes collaborative design kickoffs, architecture specs
 *      (`<slug>-architecture.md`), subsystem deep-dives, and live 2D blueprint sketching.
 */
const NON_SUBJECT_WORDS = new Set([
    "it",
    "this",
    "that",
    "something",
    "anything",
    "stuff",
    "tuff",
    "things",
    "one",
    "file",
    "3d file",
    "a 3d file",
    "the architecture",
    "architecture",
    "a plan",
    "plan",
    "diagram",
    "sketch",
    "blueprint",
    "code",
    "script",
]);
const ELLIPTICAL_BLOCKLIST_RX = /^(?:hi|hello|hey|yo|sup|thanks?|thank\s+you|ok|okay|cool|nice|yes|no|yep|nope|sure|wait|stop|undo|redo|what|why|how|when|where|who|which|can|could|would|should|is|are|do|does|did|prove|disprove|calculate|solve|evaluate|remember|list|show|open|read|delete|remove|run|execute|spawn|terminate|spin\s*up|plan|design|architect|build|make|create|draw|sketch|diagram|illustrate|write|draft|code|implement|add|attach|mount|outline|break\s+down|lay\s+out)\b/i;
const KNOWN_SUBSYSTEM_NOUNS_RX = /\b(hand|gripper|claw|finger|fingers|thumb|wrist|arm|manipulator|shoulder|elbow|torso|pelvis|legs?|foot|feet|head|neck|eyes?|gimbal|chassis|base|wheels?|tracks?|drivetrain|suspension|actuators?|motors?|servos?|tendons?|gearbox|transmission|end[\s-]*effector|sensors?|tactile|lidar|radar|imu|cameras?|vision(?:\s+stack)?|perception(?:\s+stack)?|slam|planner|control(?:\s+loop|\s+stack)?|controller|firmware|pcb|power(?:\s+board|\s+supply|\s+bus)?|battery|bms|bus|comms?|can[\s-]*fd|rs[\s-]*485|etherCAT|flight\s+controller|rotors?|propellers?|escs?|airframe|fuselage|wings?|payload|afe|electrodes?|enclosure|optics|storage(?:\s+engine)?|query(?:\s+planner|\s+engine)?|consensus|raft|replication|wal|index|cache|api(?:\s+gateway)?|frontend|backend|auth|scheduler|parser|typechecker|codegen|jit|runtime|boiler|grouphead|pump|pid|oscillator|filter|envelope|sequencer)\b/i;
export function slugifySubject(subject) {
    const full = subject
        .toLowerCase()
        .replace(/[^a-z0-9]+/g, "-")
        .replace(/^-+|-+$/g, "");
    if (!full)
        return "system";
    if (full.length <= 48)
        return full;
    const sliced = full.slice(0, 48);
    const lastDash = sliced.lastIndexOf("-");
    return (lastDash >= 12 ? sliced.slice(0, lastDash) : sliced).replace(/-+$/g, "") || "system";
}
export function titleCaseSubject(subject) {
    const ACRONYMS = new Set(["3d", "2d", "agv", "ai", "amr", "api", "bci", "bms", "cad", "can", "cnc", "cpu", "csv", "db", "dof", "dsp", "eda", "eeg", "esc", "fpga", "gnss", "gps", "gpu", "gui", "http", "hvac", "i2c", "icu", "ik", "imu", "iot", "ip", "ir", "iso", "iv", "jit", "kv", "lidar", "llm", "lqr", "mcu", "mpc", "os", "pcb", "pid", "plc", "pwm", "qr", "rf", "rgb", "rl", "ros", "rpc", "rtos", "sdk", "sil", "slam", "soc", "spi", "sql", "svg", "tcp", "tms", "tof", "uav", "ui", "usb", "uv", "vio", "vla", "vm", "vse", "wal"]);
    return subject
        .trim()
        .split(/\s+/)
        .map((w) => {
        const clean = w.toLowerCase();
        if (ACRONYMS.has(clean))
            return clean.toUpperCase();
        return clean.charAt(0).toUpperCase() + clean.slice(1);
    })
        .join(" ");
}
export function classifyDesignDomain(subject) {
    const lo = subject.toLowerCase();
    if (/\b(robot|robotic|humanoid|biped|quadruped|manipulator|gripper|dexterous|hand|arm|wrist|finger|exoskeleton|prosthetic|actuator|servo|tendon|mechatronic|cobot|workcell|rover)\b/.test(lo)) {
        return "robotics_mechatronics";
    }
    if (/\b(drone|quadcopter|multirotor|uav|aircraft|plane|glider|vtol|rocket|lander|satellite|cubesat|auv|submarine)\b/.test(lo)) {
        return "aerospace_vehicle";
    }
    if (/\b(bci|eeg|headset|wearable|synthesizer|synth|pcb|circuit|board|oscilloscope|sensor|camera|keyboard|console|amp|amplifier|radio|transceiver|mcu|fpga)\b/.test(lo)) {
        return "electronics_wearable";
    }
    if (/\b(database|kv\s+store|storage\s+engine|compiler|interpreter|language|operating\s+system|kernel|browser|search\s+engine|game\s+engine|distributed|microservice|api|backend|frontend|app|platform|protocol|scheduler|orchestrator|ide|editor)\b/.test(lo)) {
        return "software_system";
    }
    if (/\b(espresso|coffee|gearbox|transmission|engine|turbine|pump|valve|watch|clock|bicycle|bike|frame|cnc|3d\s+printer|lathe|mill|chair|desk|enclosure|chassis|mechanism)\b/.test(lo)) {
        return "mechanical_product";
    }
    return "general_engineering";
}
function cleanExtractedSubject(raw) {
    const cleaned = raw
        .trim()
        .replace(/^(?:a|an|the|our|my|some|new|custom|simple|complete|full)\s+/i, "")
        .replace(/\s+(?:together|with\s+you|right\s+now|from\s+scratch|in\s+this\s+(?:chat|workspace)|for\s+me|please|first)\b.*$/i, "")
        .replace(/[?.!,;:]+$/g, "")
        .trim();
    if (!cleaned || cleaned.length < 2 || cleaned.length > 64)
        return null;
    if (NON_SUBJECT_WORDS.has(cleaned.toLowerCase()))
        return null;
    if (/^(?:3d|2d|svg|html|python|code|file|script)$/i.test(cleaned))
        return null;
    return cleaned;
}
/**
 * Extract an explicit project subject from a collaborative kickoff utterance such as:
 *   - "lets design a robot"
 *   - "let's build an autonomous quadcopter"
 *   - "i want to design a modular synthesizer"
 *   - "help me architect a distributed kv store"
 */
export function extractExplicitDesignKickoffSubject(text) {
    const t = text.trim();
    // Exclude explicit single-artifact file requests handled directly by WorkspaceAgentLoop / Coding IR
    if (/\b(\.slides\.json|\.3d\.tsx|\.vse\.json|\.eda\.json|\.world\.json|\.py\b|\.html\b|pitch\s*deck|slide\s*deck|checklist|spreadsheet|background\s+agents?|subagents?|rest\s+api|crud\s+api|fastapi|express\s+app|electron\s+app|react\s+app)\b/i.test(t)) {
        return null;
    }
    // Strip trailing second-sentence or em-dash helper asks ("and feeling overwhelmed — where should i start?", "help me think through...", "what are the core subsystems?")
    const firstClause = t
        .replace(/(?:\s+and\s+(?:feeling|i'?m|im|we'?re|kind\s+of|pretty|super)\s+[^.!?;—–-]+)?(?:\s*[.?!;]+|\s+[—–-]+\s*|\s+and\s+)\s*(?:help\s+me\b|can\s+you\b|could\s+you\b|what\s+(?:are|should)\b|where\s+(?:should|do)\b|how\s+(?:should|do)\b|let'?s\s+(?:think|start|break)\b).*$/i, "")
        .replace(/\s+and\s+feeling\s+[a-z\s]+$/i, "")
        .trim();
    const patterns = [
        /^(?:(?:hey|hi|hello|yo|ok|okay|so|wait|actually|scratch\s+that|never\s*mind)[!,.\s—–-]*)*(?:let'?s|lets|we\s+should|can\s+we|could\s+we|shall\s+we)\s+(?:switch\s+to\s+(?:designing|building|making)?|pivot\s+to\s+(?:designing|building|making)?|design|build|make|create|architect|engineer|prototype|invent|develop)\s+(.+)$/i,
        /^(?:(?:hey|hi|hello|yo|ok|okay|so|actually|scratch\s+that|instead)[!,.\s—–-]*)*(?:i\s+want\s+to|i'?d\s+like\s+to|i\s+am\s+trying\s+to|i\s+am|i'?m|im|we'?re|we\s+are|help\s+me|switch\s+to)\s+(?:design(?:ing)?|build(?:ing)?|architect(?:ing)?|engineer(?:ing)?|prototyp(?:e|ing)|invent(?:ing)?)\s+(.+)$/i,
    ];
    for (const rx of patterns) {
        const m = rx.exec(firstClause);
        if (m && m[1]) {
            // Do not treat "make a 3d file..." or "draw it" as a project kickoff subject
            if (/\b(?:3d\s+(?:file|model|scene|cad)|sketch|diagram|blueprint)\b/i.test(m[1]))
                return null;
            const subj = cleanExtractedSubject(m[1]);
            if (subj)
                return subj;
        }
    }
    return null;
}
export function extractExplicitArchitectureSubject(text) {
    const t = text.trim();
    const lo = t.toLowerCase();
    if (/\b(microservices?\s+vs\s+monoliths?|monoliths?\s+vs\s+microservices?|your\s+architecture|dick'?s\s+architecture)\b/i.test(lo)) {
        return { matched: false, explicitSubject: null };
    }
    const mExplicit = /\b(?:plan|design|lay\s*out|break\s*down|map\s*out|outline|draft|write|define|spec(?:\s+out)?|architect)\s+(?:out\s+)?(?:the\s+|a\s+|an\s+|its\s+)?(?:system\s+|hardware\s+|software\s+|technical\s+)?architecture(?:\s+(?:for|of)\s+(.+))?$/i.exec(t) ||
        /^(?:system\s+|technical\s+)?architecture\s+(?:plan|breakdown|spec|overview)(?:\s+(?:for|of)\s+(.+))?$/i.exec(t) ||
        /^(?:architect\s+it|plan\s+it\s+out|break\s+it\s+down)[.!?]*$/i.exec(t);
    if (!mExplicit)
        return { matched: false, explicitSubject: null };
    const rawSubj = mExplicit[1] ? cleanExtractedSubject(mExplicit[1]) : null;
    return { matched: true, explicitSubject: rawSubj };
}
export function extractSketchRequest(text) {
    const t = text.trim();
    const lo = t.toLowerCase();
    // Skip if user explicitly asked for a 3D file/scene, code implementation, streaming data-structure "sketch", or probability sampling "draw"
    if (/\b(3d\s+(?:file|scene|model|assembly|cad)|\.3d\.tsx)\b/i.test(lo) ||
        /\b(?:write|implement|code|refactor|debug)\b[\s\S]*\b(?:in\s+(?:python|typescript|javascript|rust|c\+\+|go)|class|function|def)\b/i.test(lo) ||
        /\b(?:count[-\s]*min|countsketch|count\s+sketch|hyperloglog|minhash|ams|t[-\s]*digest|theta|kll|frequent[-\s]*directions)\s+sketch\b/i.test(lo) ||
        /\bsketch\s+(?:class|algorithm|data\s+structure|estimator)\b/i.test(lo) ||
        /\bdraw(?:n|s|ing)?\s+(?:random|uniform|iid|samples?|balls?|cards?|wafers?|without\s+replacement|with\s+replacement)\b/i.test(lo) ||
        /^\s*(?:prove|disprove|refute|falsify|verify)\b/i.test(lo) ||
        /\bno[-\s]*draw\b|\b(?:game|hex|chess|tic[-\s]*tac[-\s]*toe)[\s\S]*\bdraw\b/i.test(lo)) {
        return { matched: false, explicitSubject: null };
    }
    const explicitFilenameM = /\b([a-zA-Z0-9_.-]+\.svg)\b/i.exec(t);
    const isSketch = Boolean(explicitFilenameM) ||
        /(?<!-)\b(?:can\s+you|could\s+you|please|ok\s+but\s+can\s+you|now)?\s*(?:draw|sketch|illustrate|diagram|blueprint)\b(?!-)/i.test(lo) ||
        /\b(?:like\s+sketch\s+it|make\s+a\s+(?:2d\s+)?(?:sketch|drawing|blueprint|diagram|schematic\s+diagram|svg))\b/i.test(lo);
    if (!isSketch)
        return { matched: false, explicitSubject: null };
    const showingM = /\b(?:showing|with\s+blocks?|connecting|mapping)\s+([a-zA-Z0-9_`'",\s/→=>-]+?)(?:[?.!]|$)/i.exec(t);
    const explicitBlocks = showingM
        ? showingM[1]
            .split(/\s*(?:-->|->|<->|==>|<=>|=>|→|,\s*and\s+|,\s+|\s+and\s+)\s*/i)
            .map((s) => s
            .trim()
            .replace(/^[`"']+|[`"']+$/g, "")
            .replace(/^(?:the|a|an)\s+/i, "")
            .trim())
            .filter((s) => s.length >= 2 && s.length <= 42)
        : [];
    const cleanedForSubj = t
        .replace(/`?[a-zA-Z0-9_.-]+\.svg`?/gi, "")
        .replace(/\b(?:showing|with\s+blocks?|connecting|mapping)\s+[a-zA-Z0-9_`'",\s/→=>-]+?(?=[?.!]|$)/i, "")
        .replace(/\s{2,}/g, " ")
        .trim();
    const subjM = /\b(?:draw|sketch|diagram|illustrate|blueprint|create|make)\s+(?:me\s+)?(?:a\s+|an\s+|the\s+)?(?:2d\s+)?(?:(?:system\s+)?block\s+diagram(?:\s+(?:of|for))?\s+|sketch\s+of\s+|diagram\s+of\s+|blueprint\s+of\s+|picture\s+of\s+)?(.+?)(?:\s+like\s+sketch\s+it|\s+for\s+me|[?.!]|$)/i.exec(cleanedForSubj);
    const fallbackFromFile = explicitFilenameM
        ? explicitFilenameM[1].replace(/\.svg$/i, "").replace(/[-_]+/g, " ")
        : null;
    const candidate = (subjM?.[1] ? cleanExtractedSubject(subjM[1]) : null) || fallbackFromFile;
    return {
        matched: true,
        explicitSubject: candidate,
        explicitFilename: explicitFilenameM ? explicitFilenameM[1] : null,
        explicitBlocks,
    };
}
export function composeProjectAndSubsystem(project, subsystem) {
    const p = project.trim();
    const s = subsystem.trim();
    const pLo = p.toLowerCase();
    const sLo = s.toLowerCase();
    if (sLo.includes(pLo))
        return s;
    if (pLo.includes(sLo))
        return p;
    if (pLo === "robot" || pLo === "a robot") {
        if (/^(?:hand|arm|wrist|gripper|finger|leg|foot|head|torso|eye|neck)s?$/i.test(sLo)) {
            return `robotic ${sLo}`;
        }
        return `robot ${sLo}`;
    }
    return `${p} ${s}`;
}
function extractEllipticalSubsystemCandidate(text, lastAssistantAskedOpenChoice) {
    const t = text.trim().replace(/[?.!]+$/g, "").trim();
    if (!t)
        return null;
    // Exclude math/code/paths/URLs
    if (/[=+*/<>[\]{}();\\]/.test(t) || /\.[a-z0-9]{2,5}$/i.test(t))
        return null;
    const words = t.split(/\s+/).filter(Boolean);
    if (words.length < 1 || words.length > 5)
        return null;
    if (ELLIPTICAL_BLOCKLIST_RX.test(t))
        return null;
    // Strip polite leading framing like "the hand", "maybe the hand", "start with the hand", "focus on the gripper"
    const stripped = t
        .replace(/^(?:maybe|probably|let'?s\s+(?:do|start\s+with|focus\s+on|tackle)|start\s+with|focus\s+on|the|a|an)\s+/i, "")
        .replace(/^(?:the|a|an)\s+/i, "")
        .trim();
    if (!stripped || stripped.length < 2)
        return null;
    if (ELLIPTICAL_BLOCKLIST_RX.test(stripped))
        return null;
    if (KNOWN_SUBSYSTEM_NOUNS_RX.test(stripped)) {
        return stripped;
    }
    // If the assistant JUST asked "which piece/subsystem do you want to tackle first?", accept a clean 1-3 word noun phrase
    if (lastAssistantAskedOpenChoice && stripped.split(/\s+/).length <= 3 && /^[a-z][a-z0-9\s-]*$/i.test(stripped)) {
        if (!NON_SUBJECT_WORDS.has(stripped.toLowerCase())) {
            return stripped;
        }
    }
    return null;
}
/**
 * Reconstruct the active multi-turn collaborative design frame from conversation history + workspace files.
 */
export function inferDesignDialogueFrame(prompt, history = [], workspaceFilePaths = []) {
    let projectSubject = null;
    let activeSubsystem = null;
    let prevAssistantAskedChoice = false;
    for (const turn of history) {
        const txt = String(turn.text || "").trim();
        if (!txt)
            continue;
        if (turn.role === "user") {
            const kick = extractExplicitDesignKickoffSubject(txt);
            if (kick) {
                projectSubject = kick;
                activeSubsystem = null;
                continue;
            }
            const arch = extractExplicitArchitectureSubject(txt);
            if (arch.matched && arch.explicitSubject) {
                projectSubject = projectSubject || arch.explicitSubject;
                continue;
            }
            if (projectSubject) {
                const sub = extractEllipticalSubsystemCandidate(txt, prevAssistantAskedChoice);
                if (sub) {
                    activeSubsystem = sub;
                }
            }
        }
        else if (turn.role === "assistant") {
            prevAssistantAskedChoice =
                /\b(?:what\s+(?:concrete\s+)?(?:piece|subsystem|part|module|layer|component)|which\s+(?:subsystem|part|piece|layer|module|option)|want\s+to\s+(?:tackle|zoom\s+into|start\s+with)\s+first|form\s+factor|pick\s+a\s+subsystem)\b/i.test(txt) || /[?]\s*$/.test(txt);
        }
    }
    // Fallback to workspace artifact names if history was truncated
    if (!projectSubject && workspaceFilePaths.length > 0) {
        for (const fp of workspaceFilePaths) {
            const m = /^([a-z0-9-]+)-(?:architecture\.md|blueprint\.svg)$/i.exec(fp) || /^([a-z0-9-]+)\.3d\.tsx$/i.exec(fp);
            if (m && m[1] && !/^(?:scene|notes|checklist|main|index|deck|board|world|timeline)$/i.test(m[1])) {
                projectSubject = m[1].replace(/-/g, " ");
                break;
            }
        }
    }
    // Check if current prompt introduces a brand-new project or elliptical subsystem
    const currentKickoff = extractExplicitDesignKickoffSubject(prompt);
    if (currentKickoff) {
        const dom = classifyDesignDomain(currentKickoff);
        return {
            projectSubject: currentKickoff,
            activeSubsystem: null,
            effectiveSubject: currentKickoff,
            domainKind: dom,
            lastAssistantAskedOpenChoice: prevAssistantAskedChoice,
            isEllipticalSubsystemTurn: false,
            ellipticalSubsystem: null,
        };
    }
    const isExplicitArchOrSketch = extractExplicitArchitectureSubject(prompt).matched || extractSketchRequest(prompt).matched;
    const elliptical = projectSubject && !isExplicitArchOrSketch
        ? extractEllipticalSubsystemCandidate(prompt, prevAssistantAskedChoice)
        : null;
    if (projectSubject && elliptical) {
        const composed = composeProjectAndSubsystem(projectSubject, elliptical);
        return {
            projectSubject,
            activeSubsystem: elliptical,
            effectiveSubject: composed,
            domainKind: classifyDesignDomain(composed),
            lastAssistantAskedOpenChoice: prevAssistantAskedChoice,
            isEllipticalSubsystemTurn: true,
            ellipticalSubsystem: elliptical,
        };
    }
    const effective = projectSubject && activeSubsystem
        ? composeProjectAndSubsystem(projectSubject, activeSubsystem)
        : projectSubject;
    return {
        projectSubject,
        activeSubsystem,
        effectiveSubject: effective,
        domainKind: classifyDesignDomain(effective || prompt),
        lastAssistantAskedOpenChoice: prevAssistantAskedChoice,
        isEllipticalSubsystemTurn: false,
        ellipticalSubsystem: null,
    };
}
function buildArchitectureSpec(subject, domain, facts = []) {
    const lo = subject.toLowerCase();
    const title = titleCaseSubject(subject);
    const slug = slugifySubject(subject);
    // Specialized high-precision profile: Dexterous Robotic Hand / Gripper
    if (/\b(hand|gripper|finger|dexterous|claw)\b/.test(lo)) {
        return {
            title: `${title} Architecture`,
            slug,
            overview: "16-DOF anthropomorphic / dexterous manipulation end-effector combining 4x 3-DOF fingers (MCP flexion/abduction + coupled PIP/DIP) and a 4-DOF opposable thumb (CMC + MCP + IP) around a machined aluminum/PEEK palm chassis.",
            tiers: [
                {
                    layer: "1. Kinematic Structure",
                    components: "Machined 7075-T6 palm chassis, 4x multi-phalanx fingers, 4-DOF opposable thumb, ISO-9409-1-50 wrist flange",
                    specs: "16 active DOF (20 joints w/ PIP-DIP tendon coupling), 1.05x human hand scale, <620 g distal mass",
                    interfaceBus: "M6 radial dowel + 4-wire power/comms pass-through",
                },
                {
                    layer: "2. Actuation & Transmission",
                    components: "Brushless hollow-shaft micro-servos + UHMWPE Spectra tendon routing (or 4-bar linkage phalanges) w/ PTFE sheaths",
                    specs: "18 N continuous fingertip pinch, 45 N power grasp, <90 ms full close, backdrivable overload slip",
                    interfaceBus: "Dual-spool capstan + inline spring-deflection tensioner",
                },
                {
                    layer: "3. Tactile & Proprioceptive Sensing",
                    components: "14-bit contactless magnetic joint encoders (AS5048), 3-axis fingertip force/tactile pads, motor phase-current sensing",
                    specs: "0.05 deg joint resolution, 0.05–30 N normal/shear force sensitivity @ 500 Hz",
                    interfaceBus: "SPI local finger flex-FPC -> palm aggregator MCU",
                },
                {
                    layer: "4. Embedded Control & Bus",
                    components: "STM32H7 / RP2350 palm controller running 1 kHz torque/impedance loop + safety thermal derating",
                    specs: "1 kHz inner current/impedance loop, 250 Hz host command stream, 24 V nominal (18–28 V) @ 2.5 A peak",
                    interfaceBus: "CAN-FD (5 Mbps) / RS-485 daisy-chain to robot arm wrist",
                },
            ],
            topologyDiagram: [
                "[Host Planner / Teleop (250 Hz)]",
                "        │  24V Bus + CAN-FD (5 Mbps)",
                "        ▼",
                "┌──────────────────────────────────────────────────┐",
                "│  Wrist Flange & Palm Aggregator MCU (1 kHz FOC)  │",
                "└──┬───────────┬───────────┬───────────┬───────────┘",
                "   │           │           │           │",
                "   ▼           ▼           ▼           ▼",
                "[Thumb 4-DOF] [Index 3-DOF] [Middle/Ring] [Pinky 3-DOF]",
                "   │           │           │           │",
                "   └─────► 14-bit Joint Encoders + 3-Axis Tactile Fingertip Pads",
            ].join("\n"),
            tradeoffs: [
                {
                    axis: "Forearm Tendon Drive vs. Intrinsic Palm/Finger Actuators",
                    recommendation: "Put actuators **in the palm + proximal phalanges** (hybrid linkage/short-tendon) if you need drop-in wrist modularity across arms; move actuators **into the forearm** only if distal wrist payload (<400 g) and human-scale finger slenderness dominate.",
                },
                {
                    axis: "DIP-PIP Coupling vs. Fully Independent Distal Actuation",
                    recommendation: "Couple **DIP = 0.68 × PIP** via passive cross-tendon or 4-bar linkage to cut 4 motors, wiring harness bulk, and failure points while preserving precision pinch and conformal wrap grasp.",
                },
                {
                    axis: "Impedance Control vs. Rigid Position Servoing",
                    recommendation: "Run **joint-space torque/stiffness control** (`tau = J^T F_des + K_p dq + K_d dq_dot`) using motor phase current + tendon tension so fragile objects never crush on contact.",
                },
            ],
            suggestedSubsystems: ["thumb CMC opposition joint", "tendon routing & capstan", "fingertip tactile sensor PCB", "palm controller firmware"],
        };
    }
    if (domain === "robotics_mechatronics") {
        return {
            title: `${title} System Architecture`,
            slug,
            overview: `Modular mechatronic architecture for **${title}**, separating high-rate deterministic real-time joint/actuator control (1 kHz) from mid-rate spatial perception/planning (30–100 Hz) over an isolated power + CAN-FD/EtherCAT backbone.`,
            tiers: [
                {
                    layer: "1. Mechanical & Kinematic Frame",
                    components: "6061/7075 aluminum structural skeleton, crossed-roller joint bearings, quick-swap end-effector / limb mounts",
                    specs: "Stiff load path, modular sub-assemblies, internal cable pass-through to eliminate snag hazards",
                    interfaceBus: "Precision dowel flanges + hollow-shaft slip routing",
                },
                {
                    layer: "2. Actuation & Power Electronics",
                    components: "Quasi-direct-drive (QDD) planetary BLDC actuators + integrated FOC drivers + regenerative braking clamp",
                    specs: "High torque transparency, backdrivable collision safety, 1 kHz closed-loop torque bandwidth",
                    interfaceBus: "48 V / 24 V HV traction bus + daisy-chained CAN-FD / EtherCAT",
                },
                {
                    layer: "3. Perception & State Estimation",
                    components: "Synchronized stereo RGB-D / global-shutter cameras, 6-axis MEMS IMU, dual-encoder joint proprioception, tactile/FT sensing",
                    specs: "<5 ms hardware trigger sync, 200 Hz fused EKF/factor-graph state estimate",
                    interfaceBus: "MIPI CSI-2 / USB3 Vision + hardware PPS sync line",
                },
                {
                    layer: "4. Compute, Safety & Planning",
                    components: "Hard-RT safety MCU (STO e-stop watchdog) + onboard edge compute running kinematics, MPC/whole-body control & skill policies",
                    specs: "<2 ms hard e-stop cutoff, 100 Hz receding-horizon trajectory planner",
                    interfaceBus: "Hardware Safe-Torque-Off (STO) loop + DDS / shared-memory IPC",
                },
            ],
            topologyDiagram: [
                "[Task & Motion Planner (30-100 Hz)] ◄──► [Stereo RGB-D + 6-Axis IMU State Estimator]",
                "               │",
                "               ▼  Joint Impedance / Torque Targets (250-1000 Hz)",
                "┌────────────────────────────────────────────────────────────┐",
                "│  Real-Time Spine MCU + Hardware Safe-Torque-Off Watchdog   │",
                "└──┬──────────────────┬──────────────────┬───────────────────┘",
                "   ▼                  ▼                  ▼",
                "[Locomotion / Base] [Arm / Torso Links] [Dexterous Hand / Gripper]",
            ].join("\n"),
            tradeoffs: [
                {
                    axis: "Quasi-Direct-Drive (Low Ratio 6:1–10:1) vs. Harmonic Drive (50:1–100:1)",
                    recommendation: "Use **QDD planetary actuators** for dynamic contact-rich joints (backdrivable impact absorption + clean current-based torque sensing), and reserve **harmonic drives** for high-payload static shoulder/waist holding axes.",
                },
                {
                    axis: "Daisy-Chained Bus vs. Star Wiring Harness",
                    recommendation: "Route **one daisy-chained power + CAN-FD/EtherCAT trunk** per limb; star wiring harnesses account for >60% of field failures in articulated robots.",
                },
            ],
            suggestedSubsystems: ["hand / gripper", "arm & actuator joints", "perception & SLAM stack", "power & safety spine PCB"],
        };
    }
    if (domain === "aerospace_vehicle") {
        return {
            title: `${title} System Architecture`,
            slug,
            overview: `Flight-critical modular architecture for **${title}**, isolating deterministic inner-loop attitude/rate stabilization from onboard autonomy, payload sensing, and redundant power distribution.`,
            tiers: [
                {
                    layer: "1. Airframe & Propulsion",
                    components: "Carbon-fiber structural frame, brushless outrunner motors, matched FOC ESCs, vibration-isolated avionics sled",
                    specs: "2.2:1–3.5:1 thrust-to-weight ratio, resonant frame modes >120 Hz above prop BPF",
                    interfaceBus: "DSHOT600 / DroneCAN bidirectional telemetry ESC bus",
                },
                {
                    layer: "2. Flight Control & Navigation",
                    components: "Dual-redundant vibration-damped IMUs, barometer, magnetometer, RTK-GNSS + optical flow / VIO",
                    specs: "1 kHz gyro/rate PID + notch filter loop, 100 Hz EKF3 state estimator",
                    interfaceBus: "SPI dedicated sensor buses + UART/DroneCAN peripherals",
                },
                {
                    layer: "3. Mission Compute & Payload",
                    components: "Companion edge SoC running obstacle avoidance, trajectory optimization, and gimbaled optical/lidar payload",
                    specs: "30 Hz 3D occupancy + minimum-snap trajectory replanning",
                    interfaceBus: "MAVLink2 / Ethernet over USB-C to flight controller",
                },
                {
                    layer: "4. Power & Fail-Safe Envelope",
                    components: "High-discharge LiPo/Li-Ion pack, hall-effect smart BMS, dual buck regulators (5V avionics / 12V payload), RC/LTE link",
                    specs: "Hardware brownout isolation between propulsion transients and flight MCU",
                    interfaceBus: "SMBus battery telemetry + independent 5V dual-diode OR rail",
                },
            ],
            topologyDiagram: [
                "[Payload & VIO Companion SoC] ──MAVLink2──► [Dual-IMU Flight Controller (1 kHz)]",
                "                                                    │  DSHOT600 + RPM Telemetry",
                "                                         ┌──────────┼──────────┬──────────┐",
                "                                         ▼          ▼          ▼          ▼",
                "                                      [ESC 1]    [ESC 2]    [ESC 3]    [ESC 4]",
            ].join("\n"),
            tradeoffs: [
                {
                    axis: "Propeller Disc Loading vs. Agility & Footprint",
                    recommendation: "Lower disc loading (larger, slower props) maximizes hover efficiency Wh/g; compact shrouded rotors trade ~18% endurance for indoor collision safety.",
                },
                {
                    axis: "Split Flight MCU + Companion SoC vs. Single Linux SoC",
                    recommendation: "Keep a **bare-metal/RTOS MCU** for the 1 kHz attitude loop and geofence failsafe so a vision crash on the companion SoC never drops the vehicle.",
                },
            ],
            suggestedSubsystems: ["airframe & propulsion", "flight controller & IMU", "vision / autonomy stack", "battery & power distribution"],
        };
    }
    if (domain === "software_system") {
        return {
            title: `${title} Software Architecture`,
            slug,
            overview: `Layered, contract-verified software architecture for **${title}**, separating deterministic core domain state and durability from transport/API ingress, indexing, and observability.`,
            tiers: [
                {
                    layer: "1. Ingress & Contract Gateway",
                    components: "Typed HTTP/gRPC/WebSocket API edge, schema validator, authn/authz token verifier, token-bucket rate limiter",
                    specs: "<1.5 ms p99 gateway overhead, strict idempotency keys on mutating RPCs",
                    interfaceBus: "JSON-Schema / Protobuf typed envelopes",
                },
                {
                    layer: "2. Core Execution & Domain Engine",
                    components: "Deterministic state-transition engine, concurrency control / MVCC coordinator, invariant & policy verifier",
                    specs: "Pure replayable command log, zero hidden cross-module mutable singletons",
                    interfaceBus: "Typed internal command & event bus",
                },
                {
                    layer: "3. Storage, Indexing & Durability",
                    components: "Append-only write-ahead log (WAL) / transactional store, read-optimized projection indexes, bounded LRU/tiered cache",
                    specs: "Crash-safe fsync durability boundary, snapshot + incremental compaction",
                    interfaceBus: "Page/block storage trait + streaming change-data feed",
                },
                {
                    layer: "4. Observability & Verification Harness",
                    components: "Deterministic simulation/property test runner, structured OpenTelemetry traces, tail-latency & invariant alarms",
                    specs: "100% deterministic fault-injection replay under seeded clock/network",
                    interfaceBus: "Structured trace spans + Prometheus metric counters",
                },
            ],
            topologyDiagram: [
                "[Clients / SDKs] ──► [Typed API & Auth Gateway]",
                "                             │",
                "                             ▼",
                "                 [Core Domain & MVCC Engine] ──► [Invariant Verifier]",
                "                      │               │",
                "                      ▼               ▼",
                "              [Durable WAL/Store]  [Read Indexes & Cache]",
            ].join("\n"),
            tradeoffs: [
                {
                    axis: "Modular Monolith First vs. Premature Distributed Split",
                    recommendation: "Enforce hard module interfaces inside **one deployable binary/process** first; split over the network only along proven throughput or fault-isolation boundaries.",
                },
                {
                    axis: "Synchronous Strong Consistency vs. Async Projections",
                    recommendation: "Keep core write invariants **synchronously linearizable** on the WAL path and build secondary search/analytics views asynchronously from the commit log.",
                },
            ],
            suggestedSubsystems: ["storage engine & WAL", "API contract & auth layer", "query / execution engine", "deterministic test harness"],
        };
    }
    // Electronics / Mechanical / General Engineering Architecture (enriched with KG facts if present)
    const kgNote = facts.length > 0
        ? ` Grounded reference context: ${facts[0].definition.split(/(?<=[.!?])\s+/)[0]}`
        : "";
    return {
        title: `${title} System Architecture`,
        slug,
        overview: `Modular 4-layer engineering architecture for **${title}**, separating structural/physical packaging, core functional transduction, sensing & closed-loop control, and power/host interfaces.${kgNote}`,
        tiers: [
            {
                layer: "1. Structural & Packaging Envelope",
                components: "Primary load-bearing chassis/enclosure, thermal dissipation path, user/environment mechanical interfaces",
                specs: "Serviceable modular sub-assemblies, IP/thermal safety margins, DFM-ready tolerances",
                interfaceBus: "Datum mounting rails + sealed connector bulkhead",
            },
            {
                layer: "2. Core Functional Mechanism / Engine",
                components: "Primary actuation, signal-processing, or energy-conversion stages tailored to peak operating load",
                specs: "Sized for 1.5x continuous duty margin with explicit overload protection",
                interfaceBus: "Direct mechanical / analog front-end coupling",
            },
            {
                layer: "3. Sensing & Closed-Loop Control",
                components: "State sensors (position/temperature/pressure/current), anti-aliasing front-end, deterministic control MCU",
                specs: " calibrated closed-loop regulation + hardware fault interlocks",
                interfaceBus: "SPI / I2C sensor bus + PWM / DAC drive stages",
            },
            {
                layer: "4. Power, Telemetry & Host UX",
                components: "Protected DC power stage, EMI filtering, local status UI, and host API / telemetry stream",
                specs: "Clean analog/digital rail isolation, structured diagnostic telemetry",
                interfaceBus: "USB-C PD / DC input + UART / WebSocket telemetry",
            },
        ],
        topologyDiagram: [
            "[Power & Protection Stage] ──► [Deterministic Control & Sensing Core]",
            "                                      │                     ▲",
            "                                      ▼                     │ Feedback",
            "                          [Core Mechanism / Stage] ─────────┘",
            "                                      │",
            "                                      ▼",
            "                        [Structural Chassis & User/Host Interface]",
        ].join("\n"),
        tradeoffs: [
            {
                axis: "Off-the-Shelf COTS Sub-Modules vs. Full Custom Rev-A",
                recommendation: "Build **Rev-A around proven COTS actuators/ICs** on a custom carrier/chassis to validate physics and user workflow in days before custom tooling.",
            },
            {
                axis: "Hardware Interlocks vs. Software-Only Protection",
                recommendation: "Enforce thermal, over-current, and limit-switch cutoffs **in hardware** independent of firmware execution.",
            },
        ],
        suggestedSubsystems: ["core mechanism", "control & sensor board", "enclosure & thermal layout", "firmware / simulation model"],
    };
}
function renderArchitectureMarkdownFile(spec) {
    const tableRows = spec.tiers
        .map((t) => `| **${t.layer}** | ${t.components} | ${t.specs} | ${t.interfaceBus} |`)
        .join("\n");
    const tradeoffsMd = spec.tradeoffs
        .map((tr, idx) => `${idx + 1}. **${tr.axis}:** ${tr.recommendation}`)
        .join("\n");
    return (`# ${spec.title}\n\n` +
        `${spec.overview}\n\n` +
        `## 1. Subsystem Decomposition & Interface Budgets\n\n` +
        `| Layer | Core Components | Target Specs | Interface / Bus |\n` +
        `|---|---|---|---|\n` +
        `${tableRows}\n\n` +
        `## 2. System Block Topology\n\n` +
        `\`\`\`\n${spec.topologyDiagram}\n\`\`\`\n\n` +
        `## 3. Key Architectural Trade-Offs\n\n` +
        `${tradeoffsMd}\n\n` +
        `## 4. Next Co-Design Steps\n\n` +
        `- Deep-dive a subsystem: ${spec.suggestedSubsystems.map((s) => `**${s}**`).join(", ")}\n` +
        `- Generate a 2D engineering blueprint (\`${spec.slug}-blueprint.svg\`)\n` +
        `- Build an interactive 3D CAD assembly (\`${spec.slug}.3d.tsx\`)\n` +
        `- Write & run a Python kinematics/dynamics verification script (\`${spec.slug.replace(/-/g, "_")}_sim.py\`)\n`);
}
// ─── 2D Vector Engineering Blueprint Generator (`.svg`) ──────────────────────
function escXml(s) {
    return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c] || c));
}
export function synthesizeVectorBlueprintSvg(subject, domain, opts) {
    const lo = subject.toLowerCase();
    const dom = domain || classifyDesignDomain(subject);
    const slug = slugifySubject(subject);
    const filename = opts?.explicitFilename || `${slug}-blueprint.svg`;
    const title = `${titleCaseSubject(subject)} — Engineering Blueprint`;
    const headerAndGrid = (subLabel) => `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 840 540" width="840" height="540" font-family="ui-monospace, SFMono-Regular, Menlo, monospace">
  <defs>
    <pattern id="minorGrid" width="20" height="20" patternUnits="userSpaceOnUse">
      <path d="M 20 0 L 0 0 0 20" fill="none" stroke="#1e3a5f" stroke-width="0.6" opacity="0.55"/>
    </pattern>
    <pattern id="majorGrid" width="100" height="100" patternUnits="userSpaceOnUse">
      <rect width="100" height="100" fill="url(#minorGrid)"/>
      <path d="M 100 0 L 0 0 0 100" fill="none" stroke="#285282" stroke-width="1.1" opacity="0.75"/>
    </pattern>
    <marker id="arrowCyan" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#38bdf8"/>
    </marker>
    <marker id="arrowAmber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#fbbf24"/>
    </marker>
  </defs>
  <rect width="840" height="540" rx="14" fill="#0b1626"/>
  <rect x="16" y="16" width="808" height="508" fill="url(#majorGrid)" stroke="#38bdf8" stroke-width="1.4" opacity="0.92"/>
  <rect x="24" y="24" width="792" height="44" fill="#0f2138" stroke="#38bdf8" stroke-width="1" opacity="0.95"/>
  <text x="38" y="45" fill="#e2e8f0" font-size="14" font-weight="700">${escXml(title.toUpperCase())}</text>
  <text x="38" y="61" fill="#7dd3fc" font-size="10.5">${escXml(subLabel)}</text>
  <text x="802" y="45" fill="#94a3b8" font-size="10.5" text-anchor="end">DICK STRUCTURAL CAD · REV A</text>
  <text x="802" y="61" fill="#38bdf8" font-size="10" text-anchor="end">UNITS: MM · SCALE 1:1</text>`;
    // 1. Articulated Robotic Hand / Dexterous End-Effector Vector Blueprint
    if (/\b(hand|gripper|finger|dexterous|claw)\b/.test(lo)) {
        const fingers = [
            { name: "INDEX", x: 255, topY: 112, len1: 58, len2: 46, len3: 34, w: 28 },
            { name: "MIDDLE", x: 315, topY: 94, len1: 64, len2: 50, len3: 36, w: 30 },
            { name: "RING", x: 375, topY: 108, len1: 60, len2: 47, len3: 34, w: 28 },
            { name: "PINKY", x: 432, topY: 138, len1: 48, len2: 38, len3: 28, w: 25 },
        ];
        let fingerSvg = "";
        for (const f of fingers) {
            const y3 = f.topY;
            const y2 = y3 + f.len3 + 6;
            const y1 = y2 + f.len2 + 6;
            const mcpY = y1 + f.len1 + 4;
            const cx = f.x;
            const hw = f.w / 2;
            fingerSvg += `
    <!-- ${f.name} FINGER -->
    <rect x="${cx - hw + 2}" y="${y3}" width="${f.w - 4}" height="${f.len3}" rx="10" fill="#132c4a" stroke="#38bdf8" stroke-width="1.7"/>
    <ellipse cx="${cx}" cy="${y3 + 12}" rx="${hw - 5}" ry="7" fill="#22c55e" fill-opacity="0.28" stroke="#4ade80" stroke-width="1.2"/>
    <rect x="${cx - hw + 1}" y="${y2}" width="${f.w - 2}" height="${f.len2}" rx="7" fill="#132c4a" stroke="#38bdf8" stroke-width="1.7"/>
    <rect x="${cx - hw}" y="${y1}" width="${f.w}" height="${f.len1}" rx="7" fill="#163457" stroke="#7dd3fc" stroke-width="1.8"/>
    <!-- Tendon routing dashed centerline -->
    <line x1="${cx}" y1="${y3 + 14}" x2="${cx}" y2="365" stroke="#fbbf24" stroke-width="1.2" stroke-dasharray="4,3"/>
    <!-- DIP, PIP, MCP Joint Pivots -->
    <circle cx="${cx}" cy="${y2 - 3}" r="4.5" fill="#0b1626" stroke="#38bdf8" stroke-width="1.6"/>
    <circle cx="${cx}" cy="${y1 - 3}" r="5" fill="#0b1626" stroke="#38bdf8" stroke-width="1.7"/>
    <circle cx="${cx}" cy="${mcpY}" r="6.5" fill="#0b1626" stroke="#fbbf24" stroke-width="2"/>
    <text x="${cx}" y="${y3 - 8}" fill="#93c5fd" font-size="9.5" text-anchor="middle" font-weight="600">${f.name}</text>`;
        }
        const svg = `${headerAndGrid("16-DOF ANTHROPOMORPHIC MANIPULATOR · DORSAL KINEMATIC & TENDON SCHEMATIC")}
  <g>
    <!-- Palm Machined Chassis -->
    <path d="M 226 292 L 462 302 L 452 418 L 242 418 Z" fill="#152e4d" stroke="#38bdf8" stroke-width="2.2"/>
    <rect x="266" y="330" width="154" height="62" rx="8" fill="#0d1f36" stroke="#818cf8" stroke-width="1.5"/>
    <text x="343" y="353" fill="#c7d2fe" font-size="10.5" text-anchor="middle" font-weight="700">PALM FOC MCU + BUS HUB</text>
    <text x="343" y="369" fill="#94a3b8" font-size="9.5" text-anchor="middle">STM32H7 · 1 kHz Impedance</text>
    <text x="343" y="383" fill="#38bdf8" font-size="9" text-anchor="middle">CAN-FD 5 Mbps · 16x AS5048 SPI</text>

    ${fingerSvg}

    <!-- 4-DOF Opposable Thumb -->
    <g transform="translate(198, 344) rotate(-36)">
      <rect x="-16" y="-58" width="32" height="56" rx="8" fill="#163457" stroke="#7dd3fc" stroke-width="1.8"/>
      <rect x="-14" y="-110" width="28" height="46" rx="8" fill="#132c4a" stroke="#38bdf8" stroke-width="1.7"/>
      <rect x="-12" y="-150" width="24" height="34" rx="10" fill="#132c4a" stroke="#38bdf8" stroke-width="1.7"/>
      <ellipse cx="0" cy="-138" rx="7" ry="6" fill="#22c55e" fill-opacity="0.3" stroke="#4ade80" stroke-width="1.2"/>
      <line x1="0" y1="-136" x2="22" y2="20" stroke="#fbbf24" stroke-width="1.2" stroke-dasharray="4,3"/>
      <circle cx="0" cy="-61" r="5" fill="#0b1626" stroke="#38bdf8" stroke-width="1.7"/>
      <circle cx="0" cy="-113" r="4.5" fill="#0b1626" stroke="#38bdf8" stroke-width="1.6"/>
      <text x="-8" y="-160" fill="#93c5fd" font-size="9.5" text-anchor="middle" font-weight="600">THUMB (4-DOF)</text>
    </g>
    <!-- Thumb CMC Saddle Joint -->
    <circle cx="222" cy="368" r="8.5" fill="#0b1626" stroke="#fbbf24" stroke-width="2.2"/>
    <text x="160" y="405" fill="#fbbf24" font-size="9.5" text-anchor="end">CMC 2-Axis Saddle</text>
    <line x1="164" y1="401" x2="213" y2="373" stroke="#fbbf24" stroke-width="1.1" marker-end="url(#arrowAmber)"/>

    <!-- ISO Wrist Flange & Bus Bulkhead -->
    <rect x="272" y="418" width="148" height="34" rx="5" fill="#1e293b" stroke="#94a3b8" stroke-width="1.8"/>
    <rect x="254" y="452" width="184" height="22" rx="4" fill="#334155" stroke="#cbd5e1" stroke-width="1.8"/>
    <text x="346" y="439" fill="#e2e8f0" font-size="10" text-anchor="middle">2-DOF WRIST COUPLER</text>
    <text x="346" y="467" fill="#f8fafc" font-size="9.5" text-anchor="middle">ISO-9409-1-50 FLANGE · 24V + CAN-FD</text>

    <!-- Engineering Dimension Lines -->
    <line x1="92" y1="94" x2="92" y2="474" stroke="#38bdf8" stroke-width="1.1" marker-start="url(#arrowCyan)" marker-end="url(#arrowCyan)"/>
    <text x="84" y="288" fill="#7dd3fc" font-size="10" text-anchor="end" transform="rotate(-90 84,288)">OVERALL HEIGHT 205 MM</text>

    <!-- Right-Side Engineering Callout Panel -->
    <rect x="520" y="92" width="282" height="384" rx="10" fill="#0d1d31" stroke="#285282" stroke-width="1.4"/>
    <text x="538" y="118" fill="#e2e8f0" font-size="12" font-weight="700">SUBSYSTEM CALLOUTS &amp; SPECS</text>
    <line x1="538" y1="128" x2="784" y2="128" stroke="#1e3a5f" stroke-width="1"/>

    <circle cx="546" cy="152" r="5" fill="#22c55e" fill-opacity="0.4" stroke="#4ade80" stroke-width="1.4"/>
    <text x="560" y="156" fill="#bbf7d0" font-size="10.5" font-weight="600">3-Axis Tactile Fingertip Pads</text>
    <text x="560" y="172" fill="#94a3b8" font-size="9.5">0.05–30 N normal/shear @ 500 Hz</text>

    <circle cx="546" cy="202" r="5" fill="#0b1626" stroke="#fbbf24" stroke-width="2"/>
    <text x="560" y="206" fill="#fde68a" font-size="10.5" font-weight="600">MCP + CMC Active Joints (16 DOF)</text>
    <text x="560" y="222" fill="#94a3b8" font-size="9.5">14-bit AS5048 magnetic encoders</text>

    <line x1="539" y1="252" x2="553" y2="252" stroke="#fbbf24" stroke-width="1.6" stroke-dasharray="4,2"/>
    <text x="560" y="256" fill="#fde68a" font-size="10.5" font-weight="600">Spectra UHMWPE Tendon Routing</text>
    <text x="560" y="272" fill="#94a3b8" font-size="9.5">Coupled DIP = 0.68 × PIP · 18 N pinch</text>

    <rect x="540" y="297" width="12" height="12" rx="2" fill="#0d1f36" stroke="#818cf8" stroke-width="1.4"/>
    <text x="560" y="307" fill="#c7d2fe" font-size="10.5" font-weight="600">Palm Impedance Controller</text>
    <text x="560" y="323" fill="#94a3b8" font-size="9.5">tau = J^T F_des + K_p dq + K_d dq_dot</text>

    <rect x="538" y="352" width="246" height="106" rx="7" fill="#091423" stroke="#1e3a5f" stroke-width="1"/>
    <text x="550" y="372" fill="#7dd3fc" font-size="10" font-weight="700">DESIGN ENVELOPE</text>
    <text x="550" y="390" fill="#cbd5e1" font-size="9.5">• Distal Mass:   580 g (Al 7075 + PEEK)</text>
    <text x="550" y="406" fill="#cbd5e1" font-size="9.5">• Pinch / Wrap:  18 N / 45 N</text>
    <text x="550" y="422" fill="#cbd5e1" font-size="9.5">• Full Closure:  85 ms (0° → 90°)</text>
    <text x="550" y="438" fill="#cbd5e1" font-size="9.5">• Bus / Power:   24 V DC · CAN-FD 5M</text>

    <!-- Leader lines from drawing to callouts -->
    <line x1="442" y1="150" x2="534" y2="152" stroke="#4ade80" stroke-width="0.9" stroke-dasharray="3,3"/>
    <line x1="440" y1="292" x2="534" y2="202" stroke="#fbbf24" stroke-width="0.9" stroke-dasharray="3,3"/>
  </g>
</svg>
`;
        return {
            filename,
            svg,
            title,
            callouts: [
                "**4 Multi-Phalanx Fingers + 4-DOF Opposable Thumb** (`INDEX`, `MIDDLE`, `RING`, `PINKY` + `CMC 2-Axis Saddle`)",
                "**Spectra Tendon Routing & Joint Pivots** (coupled `DIP = 0.68 × PIP`, `14-bit AS5048` encoders at MCP/PIP)",
                "**3-Axis Fingertip Tactile Pads** (`0.05–30 N` normal/shear @ `500 Hz`)",
                "**Palm FOC Aggregator + ISO-9409-1-50 Wrist Flange** (`24V` + `5 Mbps CAN-FD`)",
            ],
        };
    }
    // 2. Articulated Robot / Manipulator / Humanoid Blueprint
    if (dom === "robotics_mechatronics") {
        const svg = `${headerAndGrid("ARTICULATED ROBOTIC KINEMATICS, ACTUATION & REAL-TIME SPINE SCHEMATIC")}
  <g>
    <!-- Ground Datum & Base Pedestal -->
    <line x1="80" y1="456" x2="470" y2="456" stroke="#64748b" stroke-width="2"/>
    <rect x="195" y="416" width="140" height="40" rx="6" fill="#1e293b" stroke="#94a3b8" stroke-width="2"/>
    <text x="265" y="440" fill="#e2e8f0" font-size="10.5" text-anchor="middle" font-weight="600">BASE / PELVIS CHASSIS</text>

    <!-- J1 Waist Turret -->
    <rect x="228" y="382" width="74" height="34" rx="5" fill="#163457" stroke="#38bdf8" stroke-width="1.8"/>
    <circle cx="265" cy="382" r="9" fill="#0b1626" stroke="#fbbf24" stroke-width="2.2"/>
    <text x="210" y="386" fill="#fde68a" font-size="9.5" text-anchor="end">J1/J2 QDD Shoulder</text>

    <!-- Proximal Link / Torso-Upper Arm -->
    <path d="M 253 376 L 222 252 L 248 245 L 279 370 Z" fill="#152e4d" stroke="#38bdf8" stroke-width="2"/>
    <circle cx="235" cy="248" r="9" fill="#0b1626" stroke="#fbbf24" stroke-width="2.2"/>
    <text x="214" y="248" fill="#fde68a" font-size="9.5" text-anchor="end">J3 Elbow (QDD 9:1)</text>

    <!-- Forearm Link -->
    <path d="M 236 239 L 368 178 L 378 200 L 246 260 Z" fill="#152e4d" stroke="#7dd3fc" stroke-width="2"/>
    <circle cx="375" cy="189" r="7.5" fill="#0b1626" stroke="#fbbf24" stroke-width="2"/>
    <text x="375" y="169" fill="#fde68a" font-size="9.5" text-anchor="middle">J4-J6 Spherical Wrist</text>

    <!-- Dexterous End Effector + Vision Head -->
    <path d="M 383 184 L 428 166 L 432 174 L 396 189 L 432 204 L 428 212 L 383 194 Z" fill="#134e4a" stroke="#4ade80" stroke-width="1.8"/>
    <text x="442" y="192" fill="#86efac" font-size="10" font-weight="600">Dexterous Hand / Gripper</text>

    <!-- Sensor Mast / Stereo Head -->
    <rect x="246" y="128" width="66" height="32" rx="8" fill="#1e1b4b" stroke="#818cf8" stroke-width="1.8"/>
    <circle cx="264" cy="144" r="5" fill="#38bdf8"/>
    <circle cx="294" cy="144" r="5" fill="#38bdf8"/>
    <line x1="265" y1="160" x2="250" y2="280" stroke="#818cf8" stroke-width="1.4" stroke-dasharray="4,3"/>
    <text x="279" y="118" fill="#c7d2fe" font-size="9.5" text-anchor="middle">STEREO RGB-D + 6-AXIS IMU</text>

    <!-- Internal CAN-FD + 48V Trunk -->
    <path d="M 265 416 L 235 248 L 375 189" fill="none" stroke="#fbbf24" stroke-width="1.4" stroke-dasharray="5,3"/>

    <!-- Right Subsystem Block Diagram -->
    <rect x="512" y="96" width="290" height="376" rx="10" fill="#0d1d31" stroke="#285282" stroke-width="1.4"/>
    <text x="530" y="122" fill="#e2e8f0" font-size="12" font-weight="700">CONTROL &amp; POWER ARCHITECTURE</text>
    <rect x="532" y="140" width="250" height="54" rx="7" fill="#132c4a" stroke="#38bdf8" stroke-width="1.4"/>
    <text x="657" y="162" fill="#e2e8f0" font-size="10.5" text-anchor="middle" font-weight="600">Perception &amp; Whole-Body Planner</text>
    <text x="657" y="180" fill="#93c5fd" font-size="9.5" text-anchor="middle">100 Hz MPC / IK · Stereo VIO + Tactile</text>

    <line x1="657" y1="194" x2="657" y2="220" stroke="#38bdf8" stroke-width="1.5" marker-end="url(#arrowCyan)"/>

    <rect x="532" y="222" width="250" height="54" rx="7" fill="#162a45" stroke="#fbbf24" stroke-width="1.4"/>
    <text x="657" y="244" fill="#fde68a" font-size="10.5" text-anchor="middle" font-weight="600">Hard-RT Spine MCU + STO Watchdog</text>
    <text x="657" y="262" fill="#cbd5e1" font-size="9.5" text-anchor="middle">1 kHz Joint Torque Loop · &lt;2 ms E-Stop</text>

    <line x1="657" y1="276" x2="657" y2="302" stroke="#fbbf24" stroke-width="1.5" marker-end="url(#arrowAmber)"/>

    <rect x="532" y="304" width="250" height="54" rx="7" fill="#112a2e" stroke="#4ade80" stroke-width="1.4"/>
    <text x="657" y="326" fill="#bbf7d0" font-size="10.5" text-anchor="middle" font-weight="600">Daisy-Chained QDD BLDC Actuators</text>
    <text x="657" y="344" fill="#cbd5e1" font-size="9.5" text-anchor="middle">48V Bus + CAN-FD 5 Mbps · Dual Encoders</text>

    <rect x="532" y="376" width="250" height="78" rx="7" fill="#091423" stroke="#1e3a5f" stroke-width="1"/>
    <text x="546" y="396" fill="#7dd3fc" font-size="9.5" font-weight="700">KEY INTERFACES</text>
    <text x="546" y="414" fill="#cbd5e1" font-size="9.5">• Control Rate: 1 kHz FOC / 100 Hz MPC</text>
    <text x="546" y="430" fill="#cbd5e1" font-size="9.5">• Bus Trunk:    Single daisy-chain / limb</text>
    <text x="546" y="446" fill="#cbd5e1" font-size="9.5">• Safety:       Hardware Safe-Torque-Off</text>
  </g>
</svg>
`;
        return {
            filename,
            svg,
            title,
            callouts: [
                "**Multi-Joint Kinematic Chain** (`Base/Pelvis`, `QDD Shoulder/Elbow`, `Spherical Wrist`, `Dexterous End-Effector`)",
                "**Synchronized Stereo RGB-D + 6-Axis IMU** feeding `100 Hz` MPC / IK",
                "**Hard-RT Spine MCU + Safe-Torque-Off (`<2 ms`)** driving `1 kHz` FOC over daisy-chained `48V + CAN-FD`",
            ],
        };
    }
    // 3. Quadcopter / Drone / Aerospace Blueprint
    if (dom === "aerospace_vehicle") {
        const rotors = [
            { lbl: "M1 (CCW)", cx: 165, cy: 175 },
            { lbl: "M2 (CW)", cx: 395, cy: 175 },
            { lbl: "M3 (CW)", cx: 165, cy: 385 },
            { lbl: "M4 (CCW)", cx: 395, cy: 385 },
        ];
        const rotorSvg = rotors
            .map((r) => `
    <line x1="280" y1="280" x2="${r.cx}" y2="${r.cy}" stroke="#64748b" stroke-width="10" stroke-linecap="round"/>
    <line x1="280" y1="280" x2="${r.cx}" y2="${r.cy}" stroke="#fbbf24" stroke-width="1.3" stroke-dasharray="4,3"/>
    <circle cx="${r.cx}" cy="${r.cy}" r="56" fill="#38bdf8" fill-opacity="0.10" stroke="#38bdf8" stroke-width="1.6" stroke-dasharray="6,4"/>
    <circle cx="${r.cx}" cy="${r.cy}" r="13" fill="#163457" stroke="#7dd3fc" stroke-width="2"/>
    <text x="${r.cx}" y="${r.cy - 64}" fill="#93c5fd" font-size="9.5" text-anchor="middle" font-weight="600">${r.lbl}</text>`)
            .join("");
        const svg = `${headerAndGrid("CARBON X-FRAME PROPULSION, DUAL-IMU FLIGHT STACK & VIO AUTONOMY SCHEMATIC")}
  <g>
    ${rotorSvg}
    <rect x="232" y="226" width="96" height="108" rx="14" fill="#152e4d" stroke="#38bdf8" stroke-width="2.2"/>
    <rect x="246" y="244" width="68" height="72" rx="8" fill="#0d1f36" stroke="#fbbf24" stroke-width="1.6"/>
    <text x="280" y="274" fill="#fde68a" font-size="10" text-anchor="middle" font-weight="700">DUAL-IMU FC</text>
    <text x="280" y="290" fill="#cbd5e1" font-size="9" text-anchor="middle">1 kHz Attitude</text>
    <text x="280" y="304" fill="#38bdf8" font-size="8.5" text-anchor="middle">+ VIO SoC</text>
    <!-- Forward FOV Cone -->
    <path d="M 262 226 L 230 112 L 330 112 L 298 226 Z" fill="#4ade80" fill-opacity="0.12" stroke="#4ade80" stroke-width="1.2" stroke-dasharray="4,3"/>
    <text x="280" y="104" fill="#86efac" font-size="9.5" text-anchor="middle">STEREO VIO FOV (110°)</text>

    <rect x="520" y="106" width="280" height="352" rx="10" fill="#0d1d31" stroke="#285282" stroke-width="1.4"/>
    <text x="538" y="132" fill="#e2e8f0" font-size="12" font-weight="700">AVIONICS &amp; POWER BUDGET</text>
    <text x="538" y="162" fill="#7dd3fc" font-size="10.5">• Frame: Carbon X-Frame (320 mm diag)</text>
    <text x="538" y="186" fill="#7dd3fc" font-size="10.5">• Propulsion: 4x Brushless + DSHOT600</text>
    <text x="538" y="210" fill="#fde68a" font-size="10.5">• Inner Loop: 1 kHz Dual-IMU Rate PID</text>
    <text x="538" y="234" fill="#86efac" font-size="10.5">• Autonomy: 30 Hz Stereo VIO + Planner</text>
    <text x="538" y="258" fill="#cbd5e1" font-size="10.5">• Power: 6S Li-Ion + Smart Hall BMS</text>
  </g>
</svg>
`;
        return {
            filename,
            svg,
            title,
            callouts: [
                "**Carbon X-Frame Top-Down Geometry** (`M1–M4` counter-rotating rotor discs + `DSHOT600` ESC traces)",
                "**Vibration-Isolated Central Stack** (`1 kHz` Dual-IMU Flight Controller + Companion VIO SoC)",
                "**Forward Stereo VIO Field-of-View Cone** (`110°` obstacle & odometry frustum)",
            ],
        };
    }
    // 3b. Custom Named Block Diagram when user specifies explicit subsystem blocks (`showing Battery, Motor Controller, ...`)
    if (opts?.explicitBlocks && opts.explicitBlocks.length >= 2) {
        const blocks = opts.explicitBlocks.slice(0, 6);
        const cols = blocks.length <= 3 ? blocks.length : Math.ceil(blocks.length / 2);
        const nodeBoxes = blocks
            .map((b, idx) => {
            const col = idx % cols;
            const row = Math.floor(idx / cols);
            const x = 72 + col * Math.floor(680 / cols);
            const y = 140 + row * 175;
            const w = Math.min(210, Math.floor(640 / cols) - 24);
            const stroke = ["#38bdf8", "#fbbf24", "#4ade80", "#818cf8", "#f472b6", "#2dd4bf"][idx % 6];
            const nextCol = (idx + 1) % cols;
            const nextRow = Math.floor((idx + 1) / cols);
            const nx = 72 + nextCol * Math.floor(680 / cols);
            const ny = 140 + nextRow * 175;
            const link = idx < blocks.length - 1
                ? `<line x1="${x + w}" y1="${y + 42}" x2="${nx}" y2="${ny + 42}" stroke="#38bdf8" stroke-width="1.8" marker-end="url(#arrowCyan)"/>`
                : "";
            const dispLabel = /[A-Z]/.test(b) ? b.trim() : titleCaseSubject(b);
            return `
    <rect x="${x}" y="${y}" width="${w}" height="84" rx="10" fill="#12263f" stroke="${stroke}" stroke-width="2"/>
    <text x="${x + w / 2}" y="${y + 38}" fill="#f8fafc" font-size="12" font-weight="700" text-anchor="middle">${escXml(dispLabel)}</text>
    <text x="${x + w / 2}" y="${y + 58}" fill="${stroke}" font-size="9.5" text-anchor="middle">STAGE #${idx + 1} · PIPELINE NODE</text>
    ${link}`;
        })
            .join("");
        const svg = `${headerAndGrid("SYSTEM BLOCK DIAGRAM & SUBSYSTEM INTERCONNECT TOPOLOGY")}
  <g>${nodeBoxes}
  </g>
</svg>
`;
        return {
            filename,
            svg,
            title,
            callouts: blocks.map((b, i) => `**Node ${i + 1}: ${titleCaseSubject(b)}** — interconnected on primary power & telemetry bus`),
        };
    }
    // 4. General 4-Layer Hardware / Software System Blueprint Schematic (works for ANY subject!)
    const spec = buildArchitectureSpec(subject, dom);
    const tierBoxes = spec.tiers
        .map((t, i) => {
        const y = 96 + i * 98;
        const stroke = i === 0 ? "#38bdf8" : i === 1 ? "#818cf8" : i === 2 ? "#fbbf24" : "#4ade80";
        return `
    <rect x="54" y="${y}" width="470" height="76" rx="9" fill="#12263f" stroke="${stroke}" stroke-width="1.8"/>
    <text x="72" y="${y + 24}" fill="#f8fafc" font-size="11.5" font-weight="700">${escXml(t.layer)}</text>
    <text x="72" y="${y + 44}" fill="#cbd5e1" font-size="9.8">${escXml(t.components.slice(0, 68))}</text>
    <text x="72" y="${y + 62}" fill="${stroke}" font-size="9.2">Spec: ${escXml(t.specs.slice(0, 66))}</text>
    ${i < spec.tiers.length - 1
            ? `<line x1="289" y1="${y + 76}" x2="289" y2="${y + 96}" stroke="#38bdf8" stroke-width="1.6" marker-end="url(#arrowCyan)"/>`
            : ""}`;
    })
        .join("");
    const svg = `${headerAndGrid("4-LAYER SYSTEM TOPOLOGY, INTERFACE BUSES & VERIFICATION ENVELOPE")}
  <g>
    ${tierBoxes}
    <rect x="552" y="96" width="248" height="370" rx="10" fill="#0d1d31" stroke="#285282" stroke-width="1.4"/>
    <text x="568" y="122" fill="#e2e8f0" font-size="11.5" font-weight="700">INTERFACE &amp; BUS MATRIX</text>
    ${spec.tiers
        .map((t, i) => `
    <text x="568" y="${154 + i * 74}" fill="#7dd3fc" font-size="10" font-weight="600">L${i + 1} Bus:</text>
    <text x="568" y="${172 + i * 74}" fill="#cbd5e1" font-size="9.4">${escXml(t.interfaceBus.slice(0, 34))}</text>`)
        .join("")}
  </g>
</svg>
`;
    return {
        filename,
        svg,
        title,
        callouts: spec.tiers.map((t) => `**${t.layer}** — ${t.components} (*${t.interfaceBus}*)`),
    };
}
// ─── Main Entry Point: Multi-Turn Collaborative Design Turn Executor ─────────
export function runDesignDialogueTurn(params) {
    const { prompt, history = [], workspaceFilePaths = [], researchFn } = params;
    const text = prompt.trim();
    if (!text)
        return null;
    const frame = inferDesignDialogueFrame(text, history, workspaceFilePaths);
    // 1. 2D Vector Engineering Blueprint Sketch Request ("ok but can you draw it? like sketch it?", "sketch a robotic hand")
    const sketchReq = extractSketchRequest(text);
    if (sketchReq.matched) {
        const targetSubject = sketchReq.explicitSubject || frame.effectiveSubject;
        if (!targetSubject) {
            return {
                handled: true,
                route: "design:sketch_needs_subject",
                frame,
                answer: "I can draw a labeled 2D vector engineering blueprint (`.svg`) right in this workspace — tell me what you want sketched (for example: *\"sketch a 16-DOF robotic hand\"*, *\"draw a quadcopter frame\"*, or *\"diagram a storage engine\"*).",
            };
        }
        const dom = classifyDesignDomain(targetSubject);
        const bp = synthesizeVectorBlueprintSvg(targetSubject, dom, {
            explicitFilename: sketchReq.explicitFilename,
            explicitBlocks: sketchReq.explicitBlocks,
        });
        return {
            handled: true,
            route: "design:vector_blueprint_svg",
            frame: { ...frame, effectiveSubject: targetSubject, domainKind: dom },
            workspaceMutations: [
                {
                    path: bp.filename,
                    content: bp.svg,
                    summary: `Sketched 2D vector blueprint ${bp.filename} for ${targetSubject}`,
                },
            ],
            focusedFile: bp.filename,
            answer: `Sketched **${bp.title}** into \`${bp.filename}\` and opened it in the right glass surface:\n\n` +
                bp.callouts.map((c) => `• ${c}`).join("\n") +
                `\n\nWant to turn this into an interactive **3D assembly** (\`.3d.tsx\`), tweak dimensions/DOF, or write a **Python kinematics/control script** for it?`,
        };
    }
    // 2. Architecture Planning & Specification ("plan the architecture", "break down the architecture", "architect a ...")
    const archReq = extractExplicitArchitectureSubject(text);
    if (archReq.matched) {
        const targetSubject = archReq.explicitSubject || frame.effectiveSubject;
        if (!targetSubject) {
            return {
                handled: true,
                route: "design:architecture_needs_subject",
                frame,
                answer: "Tell me what system we're architecting (for example: a **dexterous robot**, **autonomous drone**, **BCI wearable**, or **distributed storage engine**) and I'll lay out its subsystem tiers, bus budgets, and trade-offs into an architecture spec in this workspace.",
            };
        }
        const dom = classifyDesignDomain(targetSubject);
        const facts = researchFn ? researchFn(targetSubject) : [];
        const spec = buildArchitectureSpec(targetSubject, dom, facts);
        const mdFile = `${spec.slug}-architecture.md`;
        const mdContent = renderArchitectureMarkdownFile(spec);
        const tierSummary = spec.tiers
            .map((t) => `• **${t.layer}:** ${t.components} *(${t.specs})*`)
            .join("\n");
        return {
            handled: true,
            route: "design:architecture_spec",
            frame: { ...frame, projectSubject: frame.projectSubject || targetSubject, effectiveSubject: targetSubject, domainKind: dom },
            workspaceMutations: [
                {
                    path: mdFile,
                    content: mdContent,
                    summary: `Authored ${spec.title} in ${mdFile}`,
                },
            ],
            focusedFile: mdFile,
            answer: `Wrote **${spec.title}** to \`${mdFile}\` in this workspace:\n\n` +
                `${tierSummary}\n\n` +
                `**Key trade-off:** ${spec.tradeoffs[0].recommendation}\n\n` +
                `Which subsystem do you want to zoom into first (${spec.suggestedSubsystems.slice(0, 3).map((s) => `**${s}**`).join(", ")}) — or want me to **sketch a 2D blueprint** / **build a 3D \`.3d.tsx\` model**?`,
        };
    }
    // 3. Elliptical Subsystem Deep-Dive ("hand", "the gripper", "flight controller", "storage engine" when a project is active!)
    if (frame.isEllipticalSubsystemTurn && frame.effectiveSubject && frame.projectSubject) {
        const facts = researchFn ? researchFn(frame.effectiveSubject) : [];
        const spec = buildArchitectureSpec(frame.effectiveSubject, frame.domainKind, facts);
        const mdFile = `${spec.slug}-architecture.md`;
        const mdContent = renderArchitectureMarkdownFile(spec);
        const tierSummary = spec.tiers
            .map((t) => `• **${t.layer}:** ${t.components} — *${t.specs}*`)
            .join("\n");
        return {
            handled: true,
            route: "design:subsystem_focus",
            frame,
            workspaceMutations: [
                {
                    path: mdFile,
                    content: mdContent,
                    summary: `Authored subsystem spec ${mdFile} (${spec.title})`,
                },
            ],
            focusedFile: mdFile,
            answer: `Locking focus onto **${titleCaseSubject(frame.effectiveSubject)}** (saved full spec in \`${mdFile}\`):\n\n` +
                `${spec.overview}\n\n` +
                `${tierSummary}\n\n` +
                `**Primary design choice:** ${spec.tradeoffs[0].recommendation}\n\n` +
                `Want me to **sketch a 2D blueprint** of it, **create a 3D \`.3d.tsx\` assembly** we can edit together, or **write & run the Python kinematics/torque solver**?`,
        };
    }
    // 4. Collaborative Design Kickoff ("lets design a robot", "let's build a quadcopter", "help me design an espresso machine")
    const kickoffSubject = extractExplicitDesignKickoffSubject(text);
    if (kickoffSubject) {
        const dom = classifyDesignDomain(kickoffSubject);
        const facts = researchFn ? researchFn(kickoffSubject) : [];
        const spec = buildArchitectureSpec(kickoffSubject, dom, facts);
        const slug = spec.slug;
        return {
            handled: true,
            route: "design:project_kickoff",
            frame: {
                projectSubject: kickoffSubject,
                activeSubsystem: null,
                effectiveSubject: kickoffSubject,
                domainKind: dom,
                lastAssistantAskedOpenChoice: true,
                isEllipticalSubsystemTurn: false,
                ellipticalSubsystem: null,
            },
            answer: `Let's build **${titleCaseSubject(kickoffSubject)}**. To keep the engineering coherent from day one, I break it across **4 coupled layers**:\n\n` +
                spec.tiers.map((t) => `• **${t.layer}:** ${t.components}`).join("\n") +
                `\n\nRight inside this chat's workspace we can co-author the **architecture spec** (\`${slug}-architecture.md\`), a **2D vector blueprint** (\`${slug}-blueprint.svg\`), an **interactive 3D CAD assembly** (\`${slug}.3d.tsx\`), and **runnable Python simulation/control scripts**.\n\n` +
                `Which subsystem do you want to tackle first (${spec.suggestedSubsystems.map((s) => `**${s}**`).join(", ")}) — or say **"plan the architecture"** to lay out the full spec first?`,
        };
    }
    return null;
}
//# sourceMappingURL=conversational-design.js.map