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
import { type UnifiedWorkspaceState } from "./env-contracts.js";
export type StudioDocKind = "3d-cad" | "robot-sim" | "music" | "video" | "3d-world" | "os-workspace";
export interface CadPrimitive {
    id: string;
    name: string;
    shape: "box" | "cylinder" | "sphere" | "gear" | "torus" | "cone";
    pos: [number, number, number];
    size: [number, number, number];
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
    jointsDeg: [number, number, number];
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
    noteHz: number[];
    steps: boolean[];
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
export declare function renderCadToTsx(title: string, parts: CadPrimitive[], units?: string): string;
/**
 * Collaborative Studio Document Store — supports create, inspect, natural-language & structured
 * patch edits, simulation stepping, undo/history, and deletion across all 6 document kinds.
 */
export declare class StudioDocumentStore {
    private readonly docs;
    constructor(initial?: StudioDocument[]);
    exportAll(): StudioDocument[];
    list(): StudioDocument[];
    get(id: string): StudioDocument | null;
    latest(kind?: StudioDocKind): StudioDocument | null;
    create(params: {
        kind: StudioDocKind;
        title?: string;
        spec?: string;
        actor?: "user" | "DICK";
    }): StudioDocument;
    /** Apply a direct structured patch (from user UI interaction OR DICK tool call). */
    patch(id: string, update: {
        title?: string;
        data?: StudioDocument["data"];
        summary?: string;
        actor?: "user" | "DICK";
    }): StudioDocument | null;
    /** Natural-language collaborative edit applied by DICK directly to an open Studio document! */
    applyNaturalEdit(id: string, instruction: string): {
        ok: boolean;
        doc?: StudioDocument;
        summary: string;
    };
    delete(id: string): boolean;
}
//# sourceMappingURL=studio.d.ts.map