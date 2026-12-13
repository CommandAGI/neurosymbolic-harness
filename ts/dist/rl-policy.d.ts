/**
 * Zero-Dependency TypeScript Runtime for GB10 State-Verified RL (RLVR / GRPO) Policies:
 *   1. `CodingRlPolicyRuntime`: Multi-turn compositional program-state policy
 *      (`nextjs | express | fastapi | flask` × arbitrary entity × `{crud_api, frontend_ui, search_filter, persistence_sqlite, auth_token, hello_world}`)
 *   2. `GuiRlPolicyRuntime`: Relational neurosymbolic multi-step Computer-Use pointer policy
 *      (operates directly over `ComputaCoSceneElement[]` / GUI trees).
 *
 * Loads compact JSON weights exported by `training/train_rlvr_gb10.py` (`dick_rl_policy_v1.json`)
 * and runs exact GELU/residual inference in < 0.3 ms with zero PyTorch / ONNX dependencies.
 */
import type { LearnedTokenEmbeddings } from "./learned-embeddings.js";
export type CodingFramework = "none" | "nextjs" | "express" | "fastapi" | "flask";
export type CodingCapability = "crud_api" | "frontend_ui" | "search_filter" | "persistence_sqlite" | "auth_token" | "hello_world";
export interface CodingProjectState {
    framework: CodingFramework;
    entity: string;
    plural: string;
    fields: string[];
    capabilities: CodingCapability[];
}
export interface SerializedCodingPolicy {
    inDim: number;
    hidden: number;
    frameworks: string[];
    capabilities: CodingCapability[];
    fc1W: number[][];
    fc1B: number[];
    fc2W: number[][];
    fc2B: number[];
    fwW: number[][];
    fwB: number[];
    capW: number[][];
    capB: number[];
}
export interface SerializedGuiPolicy {
    featDim: number;
    hidden: number;
    roles: string[];
    actions: Array<"click" | "type" | "toggle">;
    fc1W: number[][];
    fc1B: number[];
    fc2W: number[][];
    fc2B: number[];
}
export interface SerializedRlPolicyBundle {
    version: number;
    trainedAt: string;
    device: string;
    embeddingMean: number[];
    codingPolicy: SerializedCodingPolicy;
    guiPolicy: SerializedGuiPolicy;
    consolidatedGuiMotifs?: Array<Record<string, unknown>>;
}
export interface CodingPolicyDecision {
    frameworkAction: string;
    resolvedFramework: Exclude<CodingFramework, "none">;
    frameworkConfidence: number;
    entity: string;
    plural: string;
    fields: string[];
    capabilities: CodingCapability[];
    capabilityProbs: Record<CodingCapability, number>;
    nextState: CodingProjectState;
    files: Record<string, string>;
    markdownAnswer: string;
}
export interface GuiPolicyElement {
    id: string;
    role: string;
    label: string;
    value?: string;
    checked?: boolean;
    active?: boolean;
}
export interface GuiPolicyStepDecision {
    elementIndex: number;
    element: GuiPolicyElement;
    action: "click" | "type" | "toggle";
    score: number;
    probability: number;
}
export declare function fnv1a32(s: string): number;
/** Deterministic signed FNV-1a unigram + char-4gram projection (bit-identical to `train_rlvr_gb10.py`). */
export declare function hashSubwordVec(text: string, dim?: number): Float32Array;
export declare function pluralizeNoun(word: string): string;
export declare function extractEntityFromPrompt(prompt: string, fallbackEntity?: string): {
    entity: string;
    plural: string;
    fields: string[];
};
export declare function emptyProjectState(): CodingProjectState;
export declare function projectStateFeatureVec(state: CodingProjectState): number[];
export declare function synthesizeCompositionalApp(framework: Exclude<CodingFramework, "none">, entity: string, plural: string, fields: string[], capabilities: CodingCapability[]): {
    files: Record<string, string>;
    markdownAnswer: string;
};
export declare class CodingRlPolicyRuntime {
    private readonly policy;
    private readonly meanVec;
    constructor(bundle: SerializedRlPolicyBundle);
    /** Detect whether a prompt is a coding/app-building or multi-turn project-edit request. */
    isCodingOrEditIntent(prompt: string, priorState: CodingProjectState): boolean;
    decide(prompt: string, priorState: CodingProjectState, embeddings?: LearnedTokenEmbeddings | null): CodingPolicyDecision | null;
}
export declare class GuiRlPolicyRuntime {
    private readonly policy;
    private readonly meanVec;
    constructor(bundle: SerializedRlPolicyBundle);
    selectAction(instruction: string, elements: GuiPolicyElement[], stepCount?: number, maxSteps?: number, embeddings?: LearnedTokenEmbeddings | null): GuiPolicyStepDecision | null;
}
//# sourceMappingURL=rl-policy.d.ts.map