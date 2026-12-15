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
export type DesignDomainKind = "robotics_mechatronics" | "aerospace_vehicle" | "electronics_wearable" | "software_system" | "mechanical_product" | "general_engineering";
export interface DesignHistoryTurn {
    role: "user" | "assistant" | string;
    text: string;
    touchedFiles?: string[];
}
export interface DesignWorkspaceMutation {
    path: string;
    content: string;
    summary: string;
}
export interface DesignDialogueFrame {
    projectSubject: string | null;
    activeSubsystem: string | null;
    effectiveSubject: string | null;
    domainKind: DesignDomainKind;
    lastAssistantAskedOpenChoice: boolean;
    isEllipticalSubsystemTurn: boolean;
    ellipticalSubsystem: string | null;
}
export interface DesignDialogueResult {
    handled: boolean;
    route: string;
    answer: string;
    frame: DesignDialogueFrame;
    workspaceMutations?: DesignWorkspaceMutation[];
    focusedFile?: string;
}
export declare function slugifySubject(subject: string): string;
export declare function titleCaseSubject(subject: string): string;
export declare function classifyDesignDomain(subject: string): DesignDomainKind;
/**
 * Extract an explicit project subject from a collaborative kickoff utterance such as:
 *   - "lets design a robot"
 *   - "let's build an autonomous quadcopter"
 *   - "i want to design a modular synthesizer"
 *   - "help me architect a distributed kv store"
 */
export declare function extractExplicitDesignKickoffSubject(text: string): string | null;
export declare function extractExplicitArchitectureSubject(text: string): {
    matched: boolean;
    explicitSubject: string | null;
};
export declare function extractSketchRequest(text: string): {
    matched: boolean;
    explicitSubject: string | null;
    explicitFilename?: string | null;
    explicitBlocks?: string[];
};
export declare function composeProjectAndSubsystem(project: string, subsystem: string): string;
/**
 * Reconstruct the active multi-turn collaborative design frame from conversation history + workspace files.
 */
export declare function inferDesignDialogueFrame(prompt: string, history?: DesignHistoryTurn[], workspaceFilePaths?: string[]): DesignDialogueFrame;
export declare function synthesizeVectorBlueprintSvg(subject: string, domain?: DesignDomainKind, opts?: {
    explicitFilename?: string | null;
    explicitBlocks?: string[];
}): {
    filename: string;
    svg: string;
    title: string;
    callouts: string[];
};
export declare function runDesignDialogueTurn(params: {
    prompt: string;
    history?: DesignHistoryTurn[];
    workspaceFilePaths?: string[];
    researchFn?: (topic: string) => Array<{
        name: string;
        definition: string;
    }>;
}): DesignDialogueResult | null;
//# sourceMappingURL=conversational-design.d.ts.map