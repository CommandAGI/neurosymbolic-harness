/**
 * First-Class ComputaCo VM & Environment Client for `@commandagi/neurosymbolic-harness`.
 *
 * Allows DICK / NeurosymbolicHarness to spin up real ComputaCo virtual machines &
 * environments on demand (Lightning Durable Objects or Heavy Containers), observe
 * live UX scenes, run neurosymbolic decisions directly over the live VM's UX graph,
 * step pointer/keyboard actions, render live PNG screenshots, and tear down VMs.
 *
 * API Reference: `https://computaco.ai/v1` (CORS `*`, `Authorization: Bearer <key>`).
 */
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
export interface ComputaCoVmActionResult {
    decision: NeurosymbolicDecision;
    executedActions: Array<Record<string, unknown>>;
    outcomes: Array<Record<string, unknown>>;
    screenshotPng: Uint8Array | null;
    sceneElementCount: number;
}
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
    /** Observe the live VM's UX scene (`GET /scene?elements=1`). */
    observeScene(vm: ComputaCoVmSession): Promise<{
        elements: ComputaCoSceneElement[];
        raw: any;
    }>;
    /** Render the live VM screen as PNG bytes (`GET /render`). */
    renderScreen(vm: ComputaCoVmSession): Promise<Uint8Array>;
    /** Execute concrete pointer/keyboard actions on the live VM (`POST /step`). */
    stepActions(vm: ComputaCoVmSession, actions: Array<Record<string, unknown>>): Promise<{
        outcomes: Array<Record<string, unknown>>;
    }>;
    /** Tear down a running ComputaCo VM (`DELETE /v1/environments/{id}`). */
    destroyVm(vm: ComputaCoVmSession | string): Promise<void>;
    /**
     * Closed-loop neurosymbolic VM execution:
     *   1. Observe live ComputaCo VM scene -> lift into `UxNodeInput[]`
     *   2. Run `harness.decide({ sentence, ux })`
     *   3. Translate neurosymbolic output (`click`, `type`, `key`) into ComputaCo `pointer.v1` / `keyboard.v1` actions
     *   4. Step the live VM and render its updated PNG frame!
     */
    actWithHarness(vm: ComputaCoVmSession, harness: NeurosymbolicHarness, instruction: string): Promise<ComputaCoVmActionResult>;
}
//# sourceMappingURL=computaco.d.ts.map