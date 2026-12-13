/**
 * DICK Interaction Studio — Unified Collaborative Omni-Document Workspace Engine.
 *
 * Treats EVERY creative, engineering, simulation, and OS environment as a first-class
 * collaborative document (`StudioDocument`) that can be created, embedded directly inside chat,
 * added to the workspace, interactively edited by the user OR by DICK tool calls, stepped/played
 * live, versioned, and deleted:
 *   - `3d-cad`       : Parametric `.3d.tsx` 3D CAD assemblies (box/cylinder/sphere/gear/torus/cone)
 *   - `robot-sim`    : Multi-DOF kinematic robot simulation with joint control, targets & physics stepping
 *   - `music`        : Multi-track 16-step Web Audio synthesizer & drum DAW (BPM, scale, tracks)
 *   - `video`        : Multi-track keyframe motion video timeline editor (clips, text overlays, playhead)
 *   - `3d-world`     : Multi-agent navigable 3D world (buildings, robots, vehicles, companies, waypoints)
 *   - `os-workspace` : Deterministic `<1µs` Slack + GitHub + Cursor professional OS workspace
 */

import { UnifiedWorkspaceWorld, type UnifiedWorkspaceState } from "./env-contracts.js";

export type StudioDocKind = "3d-cad" | "robot-sim" | "music" | "video" | "3d-world" | "os-workspace";

export interface CadPrimitive {
  id: string;
  name: string;
  shape: "box" | "cylinder" | "sphere" | "gear" | "torus" | "cone";
  pos: [number, number, number];
  size: [number, number, number]; // [w, h, d] or [radius, height, teeth]
  rot?: [number, number, number];
  color: string;
}

export interface CadDocData {
  units: "mm" | "cm" | "m";
  parts: CadPrimitive[];
  sourceTsx: string;
}

export interface RobotSimData {
  robotModel: string;
  jointsDeg: [number, number, number]; // [baseYaw, shoulderPitch, elbowPitch]
  linkLengths: [number, number];
  gripperClosed: boolean;
  targetPos: [number, number];
  objectPos: [number, number];
  grasped: boolean;
  simTimeSec: number;
  running: boolean;
}

export interface MusicTrack {
  id: string;
  name: string;
  instrument: "lead" | "bass" | "kick" | "hihat" | "pad";
  noteHz: number[]; // per-step pitch in Hz (length 16)
  steps: boolean[]; // active triggers (length 16)
  color: string;
}

export interface MusicDocData {
  bpm: number;
  scale: string;
  tracks: MusicTrack[];
}

export interface VideoClip {
  id: string;
  track: "visual" | "text" | "fx";
  label: string;
  startSec: number;
  durationSec: number;
  bgColor: string;
  fgColor: string;
  motion: "zoom" | "pan" | "pulse" | "orbit";
}

export interface VideoDocData {
  durationSec: number;
  fps: number;
  resolution: [number, number];
  clips: VideoClip[];
}

export interface WorldEntity3D {
  id: string;
  name: string;
  kind: "building" | "robot" | "company" | "sensor" | "tree" | "vehicle";
  pos: [number, number, number];
  vel?: [number, number, number];
  size: [number, number, number];
  color: string;
}

export interface World3DData {
  worldName: string;
  gridSize: number;
  simTimeSec: number;
  entities: WorldEntity3D[];
}

export interface StudioRevision {
  version: number;
  at: string;
  actor: "user" | "DICK";
  summary: string;
}

export interface StudioDocument {
  id: string;
  kind: StudioDocKind;
  title: string;
  createdAt: string;
  updatedAt: string;
  version: number;
  collaborators: string[];
  data: CadDocData | RobotSimData | MusicDocData | VideoDocData | World3DData | UnifiedWorkspaceState;
  history: StudioRevision[];
}

export function renderCadToTsx(title: string, parts: CadPrimitive[], units = "mm"): string {
  const lines = [
    `// ${title} — Parametric CommandAGI 3D Design (${units})`,
    `import { Assembly, Box, Cylinder, Sphere, Gear, Torus, Cone } from "@commandagi/cad";`,
    ``,
    `export default function Design() {`,
    `  return (`,
    `    <Assembly name=${JSON.stringify(title)} units=${JSON.stringify(units)}>`,
  ];
  for (const p of parts) {
    const tag = p.shape[0].toUpperCase() + p.shape.slice(1);
    lines.push(
      `      <${tag} id=${JSON.stringify(p.id)} name=${JSON.stringify(p.name)} pos={[${p.pos.join(", ")}]} size={[${p.size.join(", ")}]} color=${JSON.stringify(p.color)} />`,
    );
  }
  lines.push(`    </Assembly>`, `  );`, `}`);
  return lines.join("\n");
}

function defaultCadData(title: string, spec = ""): CadDocData {
  const lo = `${title} ${spec}`.toLowerCase();
  const parts: CadPrimitive[] = [];
  if (/gear|planetary|drive/.test(lo)) {
    parts.push(
      { id: "p_sun", name: "Sun Gear", shape: "gear", pos: [0, 0, 0], size: [26, 12, 16], color: "#3b82f6" },
      { id: "p_pl1", name: "Planet Gear A", shape: "gear", pos: [42, 0, 0], size: [16, 12, 10], color: "#22d3ee" },
      { id: "p_pl2", name: "Planet Gear B", shape: "gear", pos: [-21, 0, 36], size: [16, 12, 10], color: "#22d3ee" },
      { id: "p_pl3", name: "Planet Gear C", shape: "gear", pos: [-21, 0, -36], size: [16, 12, 10], color: "#22d3ee" },
      { id: "p_ring", name: "Outer Ring Housing", shape: "torus", pos: [0, 0, 0], size: [64, 14, 12], color: "#64748b" },
    );
  } else if (/gripper|hand|robot/.test(lo)) {
    parts.push(
      { id: "p_palm", name: "Wrist Mount Base", shape: "cylinder", pos: [0, -28, 0], size: [24, 14, 16], color: "#475569" },
      { id: "p_body", name: "Actuator Housing", shape: "box", pos: [0, -8, 0], size: [48, 24, 30], color: "#3b82f6" },
      { id: "p_f1", name: "Left Finger", shape: "box", pos: [-22, 22, 0], size: [10, 38, 14], color: "#38bdf8" },
      { id: "p_f2", name: "Right Finger", shape: "box", pos: [22, 22, 0], size: [10, 38, 14], color: "#38bdf8" },
      { id: "p_pad", name: "Tactile Sensor Tip", shape: "sphere", pos: [0, 34, 0], size: [7, 7, 7], color: "#f59e0b" },
    );
  } else {
    parts.push(
      { id: "p_base", name: "Base Plate", shape: "box", pos: [0, -20, 0], size: [76, 12, 56], color: "#475569" },
      { id: "p_col", name: "Central Column", shape: "cylinder", pos: [0, 10, 0], size: [16, 48, 16], color: "#3b82f6" },
      { id: "p_cap", name: "Sensor Dome", shape: "sphere", pos: [0, 38, 0], size: [14, 14, 14], color: "#22d3ee" },
      { id: "p_br1", name: "Mounting Flange", shape: "box", pos: [34, -6, 0], size: [16, 16, 24], color: "#f59e0b" },
    );
  }
  return { units: "mm", parts, sourceTsx: renderCadToTsx(title, parts, "mm") };
}

function defaultRobotSimData(model = "DeskAssistant-002"): RobotSimData {
  return {
    robotModel: model,
    jointsDeg: [0, -35, 65],
    linkLengths: [95, 80],
    gripperClosed: false,
    targetPos: [115, -45],
    objectPos: [115, -45],
    grasped: false,
    simTimeSec: 0,
    running: true,
  };
}

function defaultMusicData(prompt = ""): MusicDocData {
  const bpmM = /\b(\d{2,3})\s*bpm\b/i.exec(prompt);
  const bpm = bpmM ? Math.min(200, Math.max(60, Number(bpmM[1]))) : /chill|lofi|ambient/i.test(prompt) ? 88 : /techno|dnb|fast/i.test(prompt) ? 136 : 122;
  const cMinorLead = [261.6, 311.1, 349.2, 392.0, 466.2, 523.3, 466.2, 392.0, 349.2, 311.1, 392.0, 466.2, 523.3, 587.3, 523.3, 392.0];
  const bassNotes = [65.4, 65.4, 65.4, 65.4, 77.8, 77.8, 77.8, 77.8, 87.3, 87.3, 87.3, 87.3, 98.0, 98.0, 77.8, 98.0];
  return {
    bpm,
    scale: "C minor pentatonic",
    tracks: [
      {
        id: "t_lead",
        name: "Lead Synth",
        instrument: "lead",
        noteHz: cMinorLead,
        steps: [true, false, true, false, false, true, false, true, true, false, false, true, true, false, true, false],
        color: "#38bdf8",
      },
      {
        id: "t_bass",
        name: "Sub Bass",
        instrument: "bass",
        noteHz: bassNotes,
        steps: [true, false, false, true, true, false, false, false, true, false, false, true, true, false, true, false],
        color: "#a78bfa",
      },
      {
        id: "t_kick",
        name: "Kick",
        instrument: "kick",
        noteHz: Array(16).fill(55),
        steps: [true, false, false, false, true, false, false, false, true, false, false, false, true, false, true, false],
        color: "#f43f5e",
      },
      {
        id: "t_hat",
        name: "Hi-Hat",
        instrument: "hihat",
        noteHz: Array(16).fill(6000),
        steps: [false, false, true, false, false, false, true, false, false, false, true, false, false, true, true, true],
        color: "#f59e0b",
      },
    ],
  };
}

function defaultVideoData(title = "DICK Launch Reel"): VideoDocData {
  return {
    durationSec: 12,
    fps: 30,
    resolution: [1280, 720],
    clips: [
      { id: "c1", track: "visual", label: "OmniGraph Intro Grid", startSec: 0, durationSec: 4, bgColor: "#0f172a", fgColor: "#38bdf8", motion: "orbit" },
      { id: "c2", track: "visual", label: "11 Parallel Verifiers", startSec: 4, durationSec: 4, bgColor: "#111827", fgColor: "#22c55e", motion: "pulse" },
      { id: "c3", track: "visual", label: "Soft–Hard Proof Search", startSec: 8, durationSec: 4, bgColor: "#1e1b4b", fgColor: "#a78bfa", motion: "zoom" },
      { id: "t1", track: "text", label: title, startSec: 0.4, durationSec: 3.4, bgColor: "transparent", fgColor: "#ffffff", motion: "zoom" },
      { id: "t2", track: "text", label: "Zero External LLMs · 100% Local C Int8", startSec: 4.3, durationSec: 3.4, bgColor: "transparent", fgColor: "#e2e8f0", motion: "pan" },
      { id: "t3", track: "text", label: "DICK-frontier · CommandAGI", startSec: 8.3, durationSec: 3.5, bgColor: "transparent", fgColor: "#f8fafc", motion: "pulse" },
    ],
  };
}

function defaultWorld3DData(name = "CommandAGI Robotics Campus"): World3DData {
  return {
    worldName: name,
    gridSize: 200,
    simTimeSec: 0,
    entities: [
      { id: "w_hq", name: "CommandAGI Lab HQ", kind: "building", pos: [-55, 22, -45], size: [46, 44, 38], color: "#334155" },
      { id: "w_fab", name: "Micro-Factory Bay", kind: "building", pos: [55, 16, -40], size: [52, 32, 36], color: "#1e3a5f" },
      { id: "w_r1", name: "Centaur-001", kind: "robot", pos: [-10, 10, 20], vel: [8, 0, -4], size: [12, 20, 12], color: "#38bdf8" },
      { id: "w_r2", name: "DeskAssistant-002", kind: "robot", pos: [28, 9, 24], vel: [-6, 0, 5], size: [10, 18, 10], color: "#22c55e" },
      { id: "w_v1", name: "Autonomous Rover", kind: "vehicle", pos: [0, 6, 52], vel: [12, 0, 0], size: [18, 10, 12], color: "#f59e0b" },
      { id: "w_s1", name: "Lidar Tower", kind: "sensor", pos: [0, 18, -5], size: [6, 36, 6], color: "#a78bfa" },
    ],
  };
}

/**
 * Collaborative Studio Document Store — supports create, inspect, natural-language & structured
 * patch edits, simulation stepping, undo/history, and deletion across all 6 document kinds.
 */
export class StudioDocumentStore {
  private readonly docs = new Map<string, StudioDocument>();

  constructor(initial?: StudioDocument[]) {
    if (Array.isArray(initial)) {
      for (const d of initial) {
        if (d?.id) this.docs.set(d.id, d);
      }
    }
  }

  exportAll(): StudioDocument[] {
    return [...this.docs.values()].sort((a, b) => b.updatedAt.localeCompare(a.updatedAt));
  }

  list(): StudioDocument[] {
    return this.exportAll();
  }

  get(id: string): StudioDocument | null {
    return this.docs.get(id) ?? null;
  }

  latest(kind?: StudioDocKind): StudioDocument | null {
    const all = this.exportAll();
    if (!kind) return all[0] ?? null;
    return all.find((d) => d.kind === kind) ?? null;
  }

  create(params: {
    kind: StudioDocKind;
    title?: string;
    spec?: string;
    actor?: "user" | "DICK";
  }): StudioDocument {
    const now = new Date().toISOString();
    const id = `doc-${params.kind.replace(/[^a-z0-9]/g, "")}-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 5)}`;
    const actor = params.actor ?? "DICK";
    let title = (params.title || "").trim();
    let data: StudioDocument["data"];

    if (params.kind === "3d-cad") {
      title = title || "design.3d.tsx";
      data = defaultCadData(title, params.spec || "");
    } else if (params.kind === "robot-sim") {
      title = title || "Robot Kinematics Simulation";
      data = defaultRobotSimData(params.spec || "DeskAssistant-002");
    } else if (params.kind === "music") {
      title = title || "Synthwave Studio Beat";
      data = defaultMusicData(params.spec || title);
    } else if (params.kind === "video") {
      title = title || "DICK Launch Video";
      data = defaultVideoData(title);
    } else if (params.kind === "3d-world") {
      title = title || "CommandAGI 3D World";
      data = defaultWorld3DData(title);
    } else {
      title = title || "Unified OS Workspace (Slack + GitHub + Cursor)";
      const world = new UnifiedWorkspaceWorld();
      data = { ...world.getState(), fidelity: world.getFidelityMetadata() } as UnifiedWorkspaceState & {
        fidelity: ReturnType<UnifiedWorkspaceWorld["getFidelityMetadata"]>;
      };
    }

    const doc: StudioDocument = {
      id,
      kind: params.kind,
      title,
      createdAt: now,
      updatedAt: now,
      version: 1,
      collaborators: ["user", "DICK"],
      data,
      history: [{ version: 1, at: now, actor, summary: `Created ${params.kind} document "${title}"` }],
    };
    this.docs.set(id, doc);
    return doc;
  }

  /** Apply a direct structured patch (from user UI interaction OR DICK tool call). */
  patch(id: string, update: { title?: string; data?: StudioDocument["data"]; summary?: string; actor?: "user" | "DICK" }): StudioDocument | null {
    const doc = this.docs.get(id);
    if (!doc) return null;
    const now = new Date().toISOString();
    if (typeof update.title === "string" && update.title.trim()) doc.title = update.title.trim();
    if (update.data !== undefined) {
      doc.data = update.data;
      if (doc.kind === "3d-cad") {
        const cad = doc.data as CadDocData;
        cad.sourceTsx = renderCadToTsx(doc.title, cad.parts, cad.units);
      }
    }
    doc.version += 1;
    doc.updatedAt = now;
    doc.history.push({
      version: doc.version,
      at: now,
      actor: update.actor ?? "user",
      summary: update.summary || `Updated ${doc.title} (v${doc.version})`,
    });
    if (doc.history.length > 30) doc.history = doc.history.slice(-30);
    return doc;
  }

  /** Natural-language collaborative edit applied by DICK directly to an open Studio document! */
  applyNaturalEdit(id: string, instruction: string): { ok: boolean; doc?: StudioDocument; summary: string } {
    const doc = this.docs.get(id);
    if (!doc) return { ok: false, summary: `Document ${id} not found.` };
    const lo = instruction.toLowerCase();

    if (doc.kind === "3d-cad") {
      const cad = structuredClone(doc.data as CadDocData);
      const colorMap: Record<string, string> = {
        red: "#ef4444", blue: "#3b82f6", cyan: "#22d3ee", green: "#22c55e",
        orange: "#f97316", yellow: "#eab308", purple: "#a855f7", pink: "#ec4899", white: "#f8fafc",
      };
      const foundColor = Object.keys(colorMap).find((c) => new RegExp(`\\b${c}\\b`).test(lo));
      if (/\b(add|insert|attach|put)\b/.test(lo)) {
        const shape: CadPrimitive["shape"] = /gear/.test(lo) ? "gear" : /sphere|ball|dome/.test(lo) ? "sphere" : /cylinder|rod|shaft|pillar/.test(lo) ? "cylinder" : /torus|ring/.test(lo) ? "torus" : /cone/.test(lo) ? "cone" : "box";
        const newPart: CadPrimitive = {
          id: `p_${cad.parts.length + 1}`,
          name: `${shape[0].toUpperCase() + shape.slice(1)} ${cad.parts.length + 1}`,
          shape,
          pos: [((cad.parts.length % 3) - 1) * 32, 16, 18],
          size: [20, 20, 20],
          color: foundColor ? colorMap[foundColor] : "#22c55e",
        };
        cad.parts.push(newPart);
        const updated = this.patch(id, { data: cad, actor: "DICK", summary: `Added ${newPart.name} (${shape})` })!;
        return { ok: true, doc: updated, summary: `Added **${newPart.name}** (\`${shape}\`) to **${updated.title}** (now ${cad.parts.length} parts).` };
      }
      if (/\b(remove|delete)\b/.test(lo) && cad.parts.length > 1) {
        const removed = cad.parts.pop()!;
        const updated = this.patch(id, { data: cad, actor: "DICK", summary: `Removed ${removed.name}` })!;
        return { ok: true, doc: updated, summary: `Removed **${removed.name}** from **${updated.title}**.` };
      }
      if (foundColor) {
        for (const p of cad.parts) p.color = colorMap[foundColor];
        const updated = this.patch(id, { data: cad, actor: "DICK", summary: `Recolored parts to ${foundColor}` })!;
        return { ok: true, doc: updated, summary: `Recolored parts in **${updated.title}** to **${foundColor}**.` };
      }
      const scaleM = /\bscale\b.*?(\d+(?:\.\d+)?)\s*x?\b/i.exec(lo);
      if (scaleM) {
        const k = Math.max(0.25, Math.min(4, Number(scaleM[1])));
        for (const p of cad.parts) p.size = [Number((p.size[0] * k).toFixed(1)), Number((p.size[1] * k).toFixed(1)), Number((p.size[2] * k).toFixed(1))];
        const updated = this.patch(id, { data: cad, actor: "DICK", summary: `Scaled geometry by ${k}x` })!;
        return { ok: true, doc: updated, summary: `Scaled **${updated.title}** geometry by **${k}×**.` };
      }
    }

    if (doc.kind === "music") {
      const mus = structuredClone(doc.data as MusicDocData);
      const bpmM = /\b(\d{2,3})\s*(?:bpm)?\b/.exec(lo);
      if (/\b(bpm|tempo|faster|slower)\b/.test(lo)) {
        mus.bpm = bpmM ? Math.min(200, Math.max(60, Number(bpmM[1]))) : /faster/.test(lo) ? Math.min(200, mus.bpm + 16) : Math.max(60, mus.bpm - 16);
        const updated = this.patch(id, { data: mus, actor: "DICK", summary: `Set tempo to ${mus.bpm} BPM` })!;
        return { ok: true, doc: updated, summary: `Updated **${updated.title}** tempo to **${mus.bpm} BPM**.` };
      }
      if (/\b(dense|busier|add\s+beat|add\s+notes|arpeggio)\b/.test(lo)) {
        for (const tr of mus.tracks) tr.steps = tr.steps.map((s, i) => s || i % 2 === 0);
        const updated = this.patch(id, { data: mus, actor: "DICK", summary: "Enriched 16-step groove pattern" })!;
        return { ok: true, doc: updated, summary: `Enriched the 16-step pattern in **${updated.title}**.` };
      }
    }

    if (doc.kind === "video") {
      const vid = structuredClone(doc.data as VideoDocData);
      const quoteM = /["']([^"']{2,60})["']/.exec(instruction);
      const label = quoteM ? quoteM[1] : instruction.replace(/^(?:add|insert)\s+(?:a\s+)?(?:title\s+|text\s+)?clip\s*(?:saying\s+)?/i, "").trim() || "New Scene";
      const startSec = vid.durationSec;
      vid.clips.push(
        { id: `v_${vid.clips.length + 1}`, track: "visual", label, startSec, durationSec: 3, bgColor: "#0f172a", fgColor: "#f59e0b", motion: "zoom" },
        { id: `t_${vid.clips.length + 2}`, track: "text", label, startSec: startSec + 0.2, durationSec: 2.6, bgColor: "transparent", fgColor: "#ffffff", motion: "pulse" },
      );
      vid.durationSec += 3;
      const updated = this.patch(id, { data: vid, actor: "DICK", summary: `Added clip "${label}"` })!;
      return { ok: true, doc: updated, summary: `Added 3s clip **"${label}"** to **${updated.title}** (total ${vid.durationSec}s).` };
    }

    if (doc.kind === "robot-sim") {
      const sim = structuredClone(doc.data as RobotSimData);
      if (/\b(grasp|grab|pick|close\s+gripper)\b/.test(lo)) {
        sim.gripperClosed = true;
        sim.grasped = true;
        sim.jointsDeg = [0, -20, 42];
        const updated = this.patch(id, { data: sim, actor: "DICK", summary: "Moved arm to target and closed gripper" })!;
        return { ok: true, doc: updated, summary: `Moved **${sim.robotModel}** arm to target and closed gripper.` };
      }
      sim.jointsDeg = [sim.jointsDeg[0], (sim.jointsDeg[1] - 15) % 90, (sim.jointsDeg[2] + 15) % 120];
      sim.simTimeSec = Number((sim.simTimeSec + 0.5).toFixed(2));
      const updated = this.patch(id, { data: sim, actor: "DICK", summary: "Stepped robot simulation" })!;
      return { ok: true, doc: updated, summary: `Stepped **${sim.robotModel}** simulation to \`t=${sim.simTimeSec}s\`.` };
    }

    if (doc.kind === "3d-world") {
      const w = structuredClone(doc.data as World3DData);
      const kind: WorldEntity3D["kind"] = /robot/.test(lo) ? "robot" : /company|office|building/.test(lo) ? "building" : /rover|car|vehicle/.test(lo) ? "vehicle" : "sensor";
      const ent: WorldEntity3D = {
        id: `e_${w.entities.length + 1}`,
        name: `${kind[0].toUpperCase() + kind.slice(1)} ${w.entities.length + 1}`,
        kind,
        pos: [((w.entities.length * 29) % 120) - 60, 12, ((w.entities.length * 37) % 100) - 50],
        vel: kind === "robot" || kind === "vehicle" ? [6, 0, -5] : undefined,
        size: kind === "building" ? [36, 32, 30] : [12, 18, 12],
        color: kind === "robot" ? "#38bdf8" : kind === "building" ? "#6366f1" : "#22c55e",
      };
      w.entities.push(ent);
      const updated = this.patch(id, { data: w, actor: "DICK", summary: `Spawned ${ent.name} into 3D world` })!;
      return { ok: true, doc: updated, summary: `Spawned **${ent.name}** into **${updated.title}** (${w.entities.length} entities).` };
    }

    return { ok: false, summary: `No edit rule matched "${instruction}" for ${doc.kind}.` };
  }

  delete(id: string): boolean {
    return this.docs.delete(id);
  }
}
