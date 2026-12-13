/**
 * Conversational Discourse, Live Fact/Alias Learning & Question Normalizer
 * for `@commandagi/neurosymbolic-harness` / DICK.
 *
 * Solves three fundamental natural-dialogue gaps:
 *   1. Live user teaching in natural prose (NOT just "remember that X is Y"):
 *        - "NN means neural network"
 *        - "CNN stands for convolutional neural network"
 *        - "by TF I mean TensorFlow"
 *        - "X is short for Y" / "define X as Y" / "X refers to Y"
 *      Immediately binds `alias(X) -> Y` in persistent memory AND expands `X -> Y`
 *      on subsequent turns (e.g. "can you make a NN in tensorflow?" -> "can you make a neural network in tensorflow?").
 *   2. Universal indirect & embedded question normalization:
 *        - "do you know what a NN is?" / "do you know what a NN is now?"
 *        - "what does NN stand for?" / "what does NN mean?"
 *        - "can you tell me what X is?" / "how does X work?"
 *   3. Compositional concept comparison parsing:
 *        - "what is the difference between PyTorch and TensorFlow?"
 *        - "compare TCP vs UDP"
 */
export interface LearnedAliasEntry {
    term: string;
    displayTerm: string;
    expansion: string;
    definition?: string;
    source: "user-taught" | "mined-acronym";
    learnedAt: string;
}
export interface AcronymRecord {
    acronym: string;
    expansion: string;
    category: string;
    definition: string;
    support?: number;
    source?: string;
}
export interface DiscourseTeachingResult {
    taught: true;
    entry: LearnedAliasEntry;
    reply: string;
}
export interface ParsedQuestion {
    kind: "definition" | "acronym_meaning" | "comparison" | "how_works" | "none";
    topic?: string;
    topicA?: string;
    topicB?: string;
    isConfirmationCheck?: boolean;
}
export declare class DiscourseMemory {
    private readonly userAliases;
    private readonly globalAcronyms;
    constructor(acronyms?: Record<string, AcronymRecord>);
    get acronymCount(): number;
    get userAliasCount(): number;
    loadUserAliases(entries: LearnedAliasEntry[] | Record<string, LearnedAliasEntry> | undefined | null): void;
    exportUserAliases(): LearnedAliasEntry[];
    /** Look up a term in user-taught aliases first (highest priority), then mined global acronyms. */
    lookupAlias(term: string): {
        displayTerm: string;
        expansion: string;
        definition?: string;
        source: string;
    } | null;
    /**
     * Detect natural conversational alias/definition teaching:
     *   "NN means neural network"
     *   "CNN stands for convolutional neural network"
     *   "by TF I mean TensorFlow"
     *   "X is short for Y" / "define X as Y" / "X refers to Y"
     */
    tryLearnFromUtterance(text: string): DiscourseTeachingResult | null;
    /**
     * Expand known user-taught aliases and unambiguous ML/CS acronyms inside a prompt so downstream
     * coding RLVR policies and KG lookups understand shorthand naturally!
     * Example: "can you make a NN in tf?" -> "can you make a neural network in tensorflow?"
     */
    expandAliasesInPrompt(text: string): {
        expanded: string;
        substitutions: Array<{
            from: string;
            to: string;
        }>;
    };
}
/**
 * Parse natural English questions into clean canonical targets, handling indirect/conversational
 * wrappers like "do you know what a NN is now?", "what does CNN stand for?", and "compare X vs Y".
 */
export declare function parseNaturalQuestion(text: string): ParsedQuestion;
/**
 * Resolve conversational coreference ("it", "that") against the chat's active topic when
 * the user follows up on a previous question (e.g. Turn 1: "what is tensorflow" ->
 * Turn 2: "how does it compare to pytorch?" or "can you make a neural network in it?").
 *
 * Intentionally does NOT rewrite "make it offer..." when a coding project state is already active
 * and the user is mutating that project rather than naming a framework!
 */
export declare function resolveTopicCoreference(text: string, activeTopic: string | null | undefined, hasActiveProject?: boolean): {
    resolved: string;
    replaced: boolean;
};
//# sourceMappingURL=discourse.d.ts.map