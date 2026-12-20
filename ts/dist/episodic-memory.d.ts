/**
 * Native Episodic Working Memory & Discourse Entity Binding (`ts/src/episodic-memory.ts`).
 *
 * A core cognitive primitive of `@commandagi/neurosymbolic-harness`:
 *   - Maintains an ordered ring buffer of conversation turns (`role`, `text`, `entities`, `isQuestion`).
 *   - Resolves multi-turn meta-memory queries ("what did I just ask you?", "repeat it", "what were we
 *     talking about?") directly from episodic state — zero amnesia, zero dictionary hallucinations.
 *   - Resolves plural & singular anaphora ("those animals", "both of them", "them", "it") against the
 *     live active entity stack so downstream KG / symbolic / neural inference receives grounded referents.
 */
export interface EpisodicTurn {
    role: "user" | "assistant";
    text: string;
    entities: string[];
    isQuestion: boolean;
}
export interface EpisodicResolution {
    /** Direct answer when the user asks a meta-memory question (recall / repeat prior turn). */
    directAnswer?: string;
    route?: string;
    /** Rewritten prompt with demonstratives/pronouns resolved to active episodic entities. */
    resolvedPrompt: string;
    resolvedEntities: string[];
    wasResolved: boolean;
}
export declare function extractSalientEntities(text: string): string[];
/**
 * Inspect recent conversation turns and resolve:
 *   1. Direct episodic recall ("can you recall what I just asked you?", "repeat it", "what did I say?")
 *   2. Anaphoric entity resolution ("those animals", "both of them", "tell me more about them")
 */
export declare function resolveEpisodicMemory(prompt: string, history: Array<{
    role: string;
    text?: string;
    content?: string;
}>): EpisodicResolution;
//# sourceMappingURL=episodic-memory.d.ts.map