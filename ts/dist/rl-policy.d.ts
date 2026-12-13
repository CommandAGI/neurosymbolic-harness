/**
 * Zero-Dependency TypeScript Runtime for GB10 State-Verified RLVR v2 Policies:
 *   1. `CodingRlPolicyRuntime` (v2): Multi-domain, multi-turn compositional program-state policy
 *      - Web/Backend: `nextjs | express | fastapi | flask` × arbitrary entity × `{hello_world, crud_api, frontend_ui, search_filter, persistence_sqlite, auth_token}`
 *      - ML/Deep Learning: `tensorflow | pytorch | numpy | sklearn` × `{ml_mlp, ml_cnn, ml_rnn, ml_transformer, ml_autoencoder, ml_regularization, ml_train_eval}`
 *      - Data Eng: `pandas` × `{data_pipeline}`
 *      Supports full multi-turn continuation ("make it a note CRUD API and frontend",
 *      "add dropout and batch norm to it", "now convert it to pytorch", "make it a CNN instead").
 *   2. `GuiRlPolicyRuntime` (v2): 22-dim relational neurosymbolic multi-step Computer-Use pointer policy
 *      (12 workflow families, modal dialogs, multi-tab panels, file manager, terminal, IDE, checkout)
 *      directly executable over `ComputaCoSceneElement[]` / GUI trees.
 */
import type { LearnedTokenEmbeddings } from "./learned-embeddings.js";
export type CodingFramework = "none" | "nextjs" | "express" | "fastapi" | "flask" | "react" | "tensorflow" | "pytorch" | "numpy" | "sklearn" | "pandas" | "sql" | "go" | "rust" | "bash";
export type CodingCapability = "hello_world" | "crud_api" | "frontend_ui" | "search_filter" | "persistence_sqlite" | "auth_token" | "dockerfile" | "unit_tests" | "ml_mlp" | "ml_cnn" | "ml_rnn" | "ml_transformer" | "ml_autoencoder" | "ml_gnn" | "ml_rl_agent" | "ml_regularization" | "ml_train_eval" | "data_pipeline" | "data_or_cli";
export interface CodingProjectState {
    framework: CodingFramework;
    entity: string;
    plural: string;
    fields: string[];
    capabilities: CodingCapability[];
}
export interface SerializedCodingPolicy {
    version?: number;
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
    version?: number;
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
    codingPolicy?: SerializedCodingPolicy;
    guiPolicy?: SerializedGuiPolicy;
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
    capabilityProbs: Record<string, number>;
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
    clicked?: boolean;
}
export interface GuiPolicyStepDecision {
    elementIndex: number;
    element: GuiPolicyElement;
    action: "click" | "type" | "toggle";
    score: number;
    probability: number;
}
export declare function fnv1a32(s: string): number;
export declare function hashSubwordVec(text: string, dim?: number): Float32Array;
export declare function pluralizeNoun(word: string): string;
export declare function extractEntityFromPrompt(prompt: string, fallbackEntity?: string): {
    entity: string;
    plural: string;
    fields: string[];
};
export declare function emptyProjectState(): CodingProjectState;
export declare function projectStateFeatureVec(state: CodingProjectState, policyFrameworks?: string[], policyCapabilities?: CodingCapability[]): number[];
export declare function synthesizeCompositionalApp(framework: Exclude<CodingFramework, "none">, entity: string, plural: string, fields: string[], capabilities: CodingCapability[]): {
    files: Record<string, string>;
    markdownAnswer: string;
};
export declare class CodingRlPolicyRuntime {
    private readonly policy;
    private readonly meanVec;
    constructor(bundle: SerializedRlPolicyBundle);
    /** Detect whether a prompt is a Web/ML/Data coding or multi-turn project-edit request. */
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