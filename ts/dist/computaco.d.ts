/**
 * First-Class ComputaCo & Closed-Loop GUI OS Client for `@commandagi/neurosymbolic-harness`.
 *
 * Allows DICK / NeurosymbolicHarness to spin up real ComputaCo virtual machines &
 * environments on demand (Lightning Durable Objects or Heavy Containers), decompose
 * compound OS instructions into verified multi-step trajectories (`observe -> ground ->
 * act -> re-observe -> verify_postcondition`), step pointer/keyboard/browser actions,
 * render live PNG screenshots, and fail closed honestly when a requested app or control
 * does not exist on the target desktop.
 *
 * API Reference: `https://computaco.ai/v1` (CORS `*`, `Authorization: Bearer <key>`).
 */
import type { UxNodeInput } from "./encoders.js";
import type { NeurosymbolicDecision, NeurosymbolicHarness } from "./harness.js";
export interface ComputaCoClientOptions {
    /** Base API URL (default `"https://computaco.ai"`). */
    baseUrl?: string;
    /** Account API key (`cw_...`). Optional when calling public routes or signing in. */
    apiKey?: string;
    /** Optional custom fetch implementation (defaults to globalThis.fetch). */
    fetchImpl?: typeof fetch;
}
export interface ComputaCoVmSession {
    environmentId: string;
    name: string;
    template: string;
    place: string;
    bootMs?: number;
    agentId: string;
    actorToken: string;
    width: number;
    height: number;
    isBrowserSession?: boolean;
}
export interface ComputaCoSceneElement {
    interaction?: string;
    role?: string;
    label?: string;
    name?: string;
    text?: string;
    value?: string;
    center?: [number, number];
    bounds?: {
        x: number;
        y: number;
        width?: number;
        height?: number;
        w?: number;
        h?: number;
    };
    box?: [number, number, number, number];
    enabled?: boolean;
    focused?: boolean;
}
export type GuiSubgoal = {
    kind: "open_app";
    app: string;
    canonicalApp: string;
    rawClause: string;
} | {
    kind: "shell_command";
    command: string;
    expectedFile?: {
        path: string;
        content?: string;
    };
    expectedDeletedFile?: string;
    expectedDirectory?: string;
    expectedReadFile?: string;
    expectedListDir?: string;
    rawClause: string;
} | {
    kind: "type_text";
    text: string;
    targetLabel?: string;
    trailingKey?: string;
    rawClause: string;
} | {
    kind: "press_key";
    key: string;
    rawClause: string;
} | {
    kind: "navigate_url";
    url: string;
    rawClause: string;
} | {
    kind: "click_target";
    target: string;
    rawClause: string;
};
export interface ClosedLoopGuiStepTrace {
    stepIndex: number;
    subgoal: GuiSubgoal;
    matchedControl?: string | null;
    actions: Array<Record<string, unknown>>;
    outcomes: Array<Record<string, unknown>>;
    postconditionMet: boolean;
    note: string;
}
export interface ComputaCoVmActionResult {
    decision: NeurosymbolicDecision;
    executedActions: Array<Record<string, unknown>>;
    outcomes: Array<Record<string, unknown>>;
    screenshotPng: Uint8Array | null;
    sceneElementCount: number;
    sceneElements?: UxNodeInput[];
    steps?: ClosedLoopGuiStepTrace[];
    verified?: boolean;
    verificationSummary?: string;
    abstainedReason?: string;
}
export declare function canonicalizeAppName(rawApp: string): string;
/**
 * Decompose natural-language single-step or multi-step GUI OS instructions into typed,
 * verifiable subgoals (`open_app`, `shell_command`, `type_text`, `press_key`, `navigate_url`, `click_target`).
 */
export declare function decomposeGuiInstruction(instruction: string): GuiSubgoal[];
export declare function liftSceneElementsToUxNodes(elements: ComputaCoSceneElement[]): UxNodeInput[];
export declare class ComputaCoClient {
    readonly baseUrl: string;
    apiKey: string | null;
    private readonly _fetch;
    constructor(opts?: ComputaCoClientOptions);
    private requestJson;
    /** Check API health (public, no auth required). */
    health(): Promise<{
        ok?: boolean;
        engine?: {
            build?: string;
            version?: string;
        };
    }>;
    /** List available ComputaCo VM templates (`GET /v1/templates`). */
    listTemplates(): Promise<Array<{
        id: string;
        name?: string;
        description?: string;
    }>>;
    /** List running environments for this account (`GET /v1/environments`). */
    listEnvironments(): Promise<Array<{
        id: string;
        name: string;
        place?: {
            id?: string;
            kind?: string;
        };
    }>>;
    /**
     * Spin up a live ComputaCo VM/environment on demand and attach an agent with an actor token.
     */
    spinUpVm(opts?: {
        template?: string;
        name?: string;
        seed?: number;
        place?: string;
        width?: number;
        height?: number;
    }): Promise<ComputaCoVmSession>;
    /** Observe the live VM's UX scene (`GET /scene?elements=1`, or `/browser/sessions/{id}` + `/links`). */
    observeScene(vm: ComputaCoVmSession): Promise<{
        elements: ComputaCoSceneElement[];
        raw: any;
    }>;
    /** Render the live VM screen as PNG bytes (`GET /render` or `/browser/sessions/{id}/screenshot`). */
    renderScreen(vm: ComputaCoVmSession): Promise<Uint8Array>;
    /** Execute concrete pointer/keyboard/browser actions on the live VM (`POST /step` or `/browser/sessions/{id}/actions`). */
    stepActions(vm: ComputaCoVmSession, actions: Array<Record<string, unknown>>): Promise<{
        outcomes: Array<Record<string, unknown>>;
    }>;
    /** Tear down a running ComputaCo VM (`DELETE /v1/environments/{id}` or `/browser/sessions/{id}`). */
    destroyVm(vm: ComputaCoVmSession | string): Promise<void>;
    /**
     * Closed-loop multi-step neurosymbolic VM execution:
     *   1. Decompose instruction into verifiable atomic GUI subgoals (`decomposeGuiInstruction`).
     *   2. Before EACH subgoal, observe the live VM scene (`observeScene -> liftSceneElementsToUxNodes`).
     *   3. Ground target controls without top-bar clock/notification misclicks (`y >= 36` guard) and
     *      fail closed honestly if a requested app/control does not exist on the desktop!
     *   4. Dispatch `pointer.v1`, `keyboard.v1` (`type` + `key`), or `browser.v1` actions step-by-step,
     *      verifying each step's postcondition before advancing.
     *   5. Render the final PNG screenshot and return full step-by-step execution provenance.
     */
    actWithHarness(vm: ComputaCoVmSession, harness: NeurosymbolicHarness, instruction: string): Promise<ComputaCoVmActionResult>;
}
//# sourceMappingURL=computaco.d.ts.map