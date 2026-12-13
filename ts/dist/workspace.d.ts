export type BlankFileKind = "3d" | "vse" | "world" | "note" | "checklist" | "script" | "html";
export type FileSurfaceKind = "3d" | "vse" | "world" | "slides" | "eda" | "checklist" | "note" | "html" | "table" | "image" | "code";
export interface WorkspaceFileMeta {
    path: string;
    name: string;
    surfaceKind: FileSurfaceKind;
    size: number;
    mtimeMs: number;
}
export interface WorkspaceChangeEvent {
    chatId: string;
    event: "write" | "edit" | "delete" | "run";
    path: string;
    surfaceKind?: FileSurfaceKind;
    actor: "user" | "DICK" | "shell";
    summary: string;
    at: string;
}
export interface Parsed3DPart {
    id: string;
    name: string;
    shape: "box" | "cylinder" | "sphere" | "gear" | "torus" | "cone" | "robot";
    pos: [number, number, number];
    size: [number, number, number];
    rot: [number, number, number];
    color: string;
}
export interface VseClip {
    id: string;
    track: "video" | "overlay" | "audio";
    kind: "shape" | "text" | "gradient" | "tone" | "beat";
    label: string;
    startSec: number;
    durationSec: number;
    color: string;
    bgColor?: string;
    motion?: "none" | "zoom" | "pan" | "pulse" | "orbit" | "fade";
    freqHz?: number;
    bpm?: number;
}
export interface VseDocument {
    fps: number;
    resolution: [number, number];
    durationSec: number;
    tracks: Array<"video" | "overlay" | "audio">;
    clips: VseClip[];
}
export interface WorldEntity {
    id: string;
    name: string;
    kind: "building" | "robot" | "vehicle" | "sensor" | "prop";
    pos: [number, number, number];
    vel: [number, number, number];
    size: [number, number, number];
    color: string;
    jointsDeg?: [number, number, number];
    grasped?: boolean;
}
export interface WorldDocument {
    name: string;
    gravity: [number, number, number];
    simTimeSec: number;
    entities: WorldEntity[];
}
export interface ChecklistItem {
    lineIndex: number;
    checked: boolean;
    text: string;
}
export interface ShellRunResult {
    ok: boolean;
    command: string;
    exitCode: number;
    stdout: string;
    stderr: string;
    durationMs: number;
    createdOrModified: string[];
}
export declare function inferFileSurfaceKind(relPath: string, sampleContent?: string): FileSurfaceKind;
/**
 * Parse a real CommandAGI `.3d.tsx` file (supporting lowercase `<box>`, `<cylinder>`, `<sphere>`,
 * `<gear>`, `<torus>`, `<cone>`, `<robot>`, `<externalPart>` AND PascalCase equivalents) into
 * renderable 3D primitives directly from source text.
 */
export declare function parse3dTsx(source: string): {
    assemblyName: string;
    parts: Parsed3DPart[];
};
export declare function format3dPartJsx(p: Parsed3DPart): string;
export declare function insert3dTsxElements(source: string, parts: Parsed3DPart[]): string;
export declare function clear3dTsxElements(source: string): string;
export declare function removeLast3dTsxElement(source: string): string;
export declare function parseChecklist(md: string): ChecklistItem[];
export declare function toggleChecklistLine(md: string, lineIndex: number, forceState?: boolean): string;
export declare function appendChecklistItems(md: string, texts: string[]): string;
export declare function parseVseDocument(raw: string): VseDocument;
export declare function parseWorldDocument(raw: string): WorldDocument;
export declare class ChatWorkspaceManager {
    readonly rootDir: string;
    private readonly listeners;
    constructor(rootDir: string);
    onChange(fn: (ev: WorkspaceChangeEvent) => void): () => void;
    private emit;
    sanitizeChatId(chatId: string | number): string;
    getWorkspaceDir(chatId: string | number): string;
    resolveSafePath(chatId: string | number, relPath: string): {
        absPath: string;
        relPath: string;
    };
    listFiles(chatId: string | number): WorkspaceFileMeta[];
    readFile(chatId: string | number, relPath: string): {
        meta: WorkspaceFileMeta;
        content: string;
        isBinary: boolean;
    } | null;
    writeFile(chatId: string | number, relPath: string, content: string | Buffer, actor?: "user" | "DICK" | "shell", summary?: string): WorkspaceFileMeta;
    deleteFile(chatId: string | number, relPath: string, actor?: "user" | "DICK"): boolean;
    /**
     * Create a CLEAN EMPTY blank document in the chat's working directory.
     * Zero prefilled templates — ready for the user or DICK to build inside.
     */
    createBlank(chatId: string | number, kind: BlankFileKind, requestedName?: string, actor?: "user" | "DICK"): WorkspaceFileMeta;
    /**
     * Execute a command or script inside the chat's real working directory with a strict timeout,
     * tracking any files created or modified by the execution.
     */
    runCommand(chatId: string | number, command: string, timeoutMs?: number): Promise<ShellRunResult>;
}
//# sourceMappingURL=workspace.d.ts.map