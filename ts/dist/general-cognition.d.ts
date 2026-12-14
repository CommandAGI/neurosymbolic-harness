/**
 * General-Purpose Neurosymbolic Cognition, Everyday Reasoning, Office Writing,
 * Summarization, Financial/Rate Word Problems, & Warm Conversational Gateway.
 *
 * Designed from honest open-ended failure audits so DICK is genuinely useful for
 * everyday human conversation, life & startup brainstorming, office productivity,
 * everyday science/engineering/debugging, and seamless handoff to background subagents
 * and live workspace artifacts.
 */
export interface GeneralCognitionResult {
    handled: boolean;
    route: string;
    answer: string;
    /** Optional background subagent mission to launch asynchronously in the chat's workspace. */
    launchSubagentMission?: string;
    /** Optional real vanilla file to write into this chat's working directory. */
    workspaceFile?: {
        path: string;
        content: string;
        summary: string;
    };
}
export declare function trySolveWordProblem(prompt: string): GeneralCognitionResult | null;
export declare function trySummarizeText(prompt: string): GeneralCognitionResult | null;
export declare function tryOfficeAndEverydayTasks(prompt: string): GeneralCognitionResult | null;
export declare function tryEverydayScienceAndEngineering(prompt: string): GeneralCognitionResult | null;
export declare function tryConversationalAndMissionGateway(prompt: string, options?: {
    contextSubject?: string | null;
    history?: Array<{
        role: string;
        text?: string;
    }>;
}): GeneralCognitionResult | null;
export declare function unwrapDiscourseIdioms(prompt: string): string;
export declare function tryPragmaticAndTradeoffReasoning(rawPrompt: string): GeneralCognitionResult | null;
export declare function tryGeneralCognition(prompt: string, options?: {
    contextSubject?: string | null;
    history?: Array<{
        role: string;
        text?: string;
    }>;
}): GeneralCognitionResult | null;
//# sourceMappingURL=general-cognition.d.ts.map