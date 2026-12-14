/**
 * Stateful Multi-Turn Discourse, Code Refactoring, Complexity Analysis, Structural Rhetoric Critique,
 * and KG-Grounded Systems Tradeoff Engine (`ts/src/multiturn-discourse.ts`).
 *
 * Bridges the gap between single-turn typed operators and realistic multi-turn human engineering
 * conversations without calling any external LLM:
 *   1. Tracks code artifacts across turns (`extractLatestCodeArtifact`) for asymptotic complexity
 *      comparisons and AST/structural refactoring (`character-count tuple`, `TypeScript port`,
 *      `case-insensitive normalization`, `unit tests`, `edge-case guards`, `iterative/memoized`).
 *   2. Tracks draft copy/headlines + target audience + product mechanism across turns for quantitative
 *      buzzword/specificity critique and mechanism-first iterative rewrites.
 *   3. Synthesizes grounded multi-turn engineering & software-architecture discussions (Wirth's law &
 *      software bloat, Electron/Chromium memory anatomy, cross-platform desktop stacks, Tauri with
 *      TypeScript-only vs Rust IPC, WASM/unikernels vs containers, monolith vs microservices) backed
 *      by live local KG concepts (`researchFn`).
 */
export interface DiscourseHistoryTurn {
    role: string;
    text: string;
}
export interface GroundedConceptFact {
    name: string;
    definition: string;
    relations?: string[];
}
export interface MultiTurnDiscourseResult {
    handled: boolean;
    route: string;
    answer: string;
    pythonCodeToVerify?: string;
}
export interface ExtractedCodeArtifact {
    language: string;
    code: string;
    fnName: string | null;
    usesSort: boolean;
    usesCharCountTuple: boolean;
    usesCounter: boolean;
    usesRecursion: boolean;
    loopDepth: number;
    topicHint: "group_anagrams" | "two_sum" | "top_k" | "fibonacci" | "general";
}
export declare function extractLatestCodeArtifact(history: DiscourseHistoryTurn[]): ExtractedCodeArtifact | null;
export declare function hasHighPriorityMultiTurnContext(prompt: string, history?: DiscourseHistoryTurn[]): boolean;
export declare function tryMultiTurnDiscourse(opts: {
    prompt: string;
    history?: DiscourseHistoryTurn[];
    researchFn?: (topic: string) => GroundedConceptFact[];
}): MultiTurnDiscourseResult | null;
//# sourceMappingURL=multiturn-discourse.d.ts.map