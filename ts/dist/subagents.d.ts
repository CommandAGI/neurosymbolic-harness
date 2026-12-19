import { ChatWorkspaceManager, type WorkspaceFileMeta } from "./workspace.js";
export type ArtifactKind = "3d" | "vse" | "sheet" | "doc" | "slides" | "eda" | "world" | "note" | "checklist" | "script" | "html";
export declare const ARTIFACT_KINDS: readonly ArtifactKind[];
export interface BlankArtifactContent {
    kind: ArtifactKind;
    defaultBase: string;
    ext: string;
    filename: string;
    content: string;
    summary: string;
}
export interface SlideItem {
    id: string;
    title: string;
    subtitle: string;
    bullets: string[];
    notes: string;
}
export interface SlideDeckDocument {
    title: string;
    theme: "light" | "dark";
    slides: SlideItem[];
}
export interface EdaPin {
    number: string;
    name: string;
    side: "left" | "right" | "top" | "bottom";
}
export interface EdaComponent {
    id: string;
    designator: string;
    kind: "ic" | "resistor" | "capacitor" | "connector" | "regulator" | "sensor" | "driver";
    label: string;
    value?: string;
    x: number;
    y: number;
    width: number;
    height: number;
    pins: EdaPin[];
}
export interface EdaNet {
    id: string;
    name: string;
    color?: string;
    nodes: Array<{
        componentId: string;
        pin: string;
    }>;
}
export interface EdaDocument {
    name: string;
    gridMm: number;
    components: EdaComponent[];
    nets: EdaNet[];
}
/**
 * Return genuinely EMPTY vanilla file content for all 11 CommandAGI artifact kinds.
 * Never injects prefilled templates or dummy domain content.
 */
export declare function getBlankContentForArtifact(kind: ArtifactKind | string, name?: string): BlankArtifactContent;
/**
 * Create a uniquely named clean empty artifact inside a chat's working directory.
 */
export declare function createBlankArtifact(workspaces: ChatWorkspaceManager, chatId: string | number, kind: ArtifactKind | string, requestedName?: string, actor?: "user" | "DICK"): WorkspaceFileMeta;
export type SubagentStatus = "queued" | "running" | "done" | "error";
export type MissionDomain = "robotics-hardware" | "saas-software" | "sports-entertainment" | "product-launch" | "research-topic" | "general-venture";
export interface ResearchedFact {
    name: string;
    definition: string;
    relations?: string[];
}
export interface BackgroundSubagentStep {
    label: string;
    at: string;
    artifact?: string;
}
export interface BackgroundSubagentRun {
    agentId: string;
    missionId: string;
    chatId: string;
    mission: string;
    role: string;
    specialty: string;
    status: SubagentStatus;
    step: string;
    progress: number;
    steps: BackgroundSubagentStep[];
    artifacts: string[];
    startedAt: string;
    updatedAt: string;
    completedAt?: string;
    error?: string;
}
export interface SubagentEvent {
    event: "subagent";
    chatId: string;
    missionId: string;
    agentId: string;
    role: string;
    specialty: string;
    status: SubagentStatus;
    step: string;
    progress: number;
    artifacts: string[];
    steps: BackgroundSubagentStep[];
    at: string;
}
export interface SpawnMissionTeamResult {
    missionId: string;
    mission: string;
    domain: MissionDomain;
    agents: BackgroundSubagentRun[];
    done: Promise<BackgroundSubagentRun[]>;
}
/**
 * Cleanly extract the real domain subject from prompts like:
 *   - "spin up subagents to research about baseball and then make it" -> "Baseball"
 *   - "make a pitch deck for a baseball team" -> "Baseball Team"
 *   - "create `board_review.slides.json` as a 4-slide deck on hospital AMR safety certification" -> "Hospital AMR Safety Certification"
 */
export declare function extractTopicFromPrompt(raw: string): string;
export declare function buildDomainSlideDeck(rawTopic: string, facts?: ResearchedFact[], focusOverride?: string, slideCountOverride?: number): SlideDeckDocument;
export declare class BackgroundSubagentOrchestrator {
    private readonly workspaces;
    private readonly stepDelayMs;
    private readonly researchFn?;
    private readonly runsByChat;
    private readonly listeners;
    constructor(workspaces: ChatWorkspaceManager, options?: {
        stepDelayMs?: number;
        researchFn?: (topic: string) => ResearchedFact[];
    });
    /**
     * Detect high-level multi-workstream mission prompts that benefit from parallel background subagents.
     */
    static isMissionPrompt(prompt: string): boolean;
    onEvent(fn: (ev: SubagentEvent) => void): () => void;
    listRuns(chatId: string | number): BackgroundSubagentRun[];
    getRun(chatId: string | number, agentId: string): BackgroundSubagentRun | undefined;
    activeCount(chatId: string | number): number;
    clearChat(chatId: string | number): void;
    private emit;
    private sleep;
    /**
     * Spawn 4 specialized asynchronous background subagents for a high-level user mission.
     * Returns immediately with the queued/running subagent records while writing real vanilla
     * workspace artifacts incrementally into `chat-<id>/` and streaming live `SubagentEvent` updates.
     */
    spawnMissionTeam(chatId: string | number, mission: string, onEvent?: (ev: SubagentEvent) => void): SpawnMissionTeamResult;
}
//# sourceMappingURL=subagents.d.ts.map