/**
 * Compositional Symbolic Cognition Engine for `@commandagi/neurosymbolic-harness`.
 *
 * Provides zero-external-LLM general-purpose capabilities directly inside the
 * neurosymbolic substrate:
 *   1. Persistent Working Memory (`WorkingMemory`) with multi-clause variable binding,
 *      recursive-descent arithmetic, linear equation solving (`2x + 5 = 17`),
 *      percentages, statistics, unit conversion, and boolean logic
 *      (e.g. `C=1, B=3, B/C=?` -> `3`).
 *   2. Extensible Concept & Fact Knowledge Graph (`ConceptGraph`) with typed semantic
 *      relations (`is_a`, `defined_as`, `properties`, `examples`, `related_to`),
 *      embedding-backed retrieval, and live user fact learning (`X is Y` / `remember ...`).
 *   3. Omni-Modal Uploaded File Analyzer (`analyzeAttachment`) for images (real RGBA
 *      pixel analysis via `fromImageTensor`), CSV/TSV tables, JSON documents, and text/code.
 */
export interface ReasoningStep {
    op: "bind" | "eval" | "solve" | "convert" | "stats" | "logic" | "lookup" | "learn" | "file" | "vm";
    detail: string;
}
export interface SymbolicResult {
    handled: boolean;
    answer: string;
    value?: number | string | boolean | Record<string, unknown>;
    steps: ReasoningStep[];
    confidence: number;
}
/**
 * Evaluate a mathematical expression with variable lookup, implicit multiplication (`2x`, `3(x+1)`),
 * functions (`sqrt(9)`), constants (`pi`, `e`), and power (`^` or `**`).
 */
export declare function evaluateMathExpression(raw: string, env?: Record<string, number>): number;
export declare class WorkingMemory {
    readonly vars: Record<string, number>;
    readonly facts: Map<string, string>;
    clear(): void;
    /**
     * Solve multi-clause symbolic reasoning inputs:
     *   - `C=1, B=3, B/C=?`
     *   - `let x = 5; y = 2x + 1; y^2`
     *   - `solve 2x + 5 = 17`
     *   - `15% of 240`
     *   - `100 km to miles` / `72 F to C` / `how many seconds in 2 hours?`
     *   - `mean of 4, 8, 15, 16, 23, 42`
     *   - Simple arithmetic word problems (`if I have 5 apples and buy 3 more, how many?`)
     */
    trySolve(rawInput: string): SymbolicResult | null;
}
export interface ConceptNode {
    id: string;
    name: string;
    aliases?: string[];
    category: string;
    definition: string;
    properties?: Record<string, string>;
    related?: string[];
    origin: "builtin" | "learned";
    vec?: Float32Array;
}
export declare class ConceptGraph {
    private readonly concepts;
    private readonly aliasIndex;
    readonly dim: number;
    constructor(dim?: number);
    getByName(name: string): ConceptNode | null;
    get size(): number;
    add(concept: Omit<ConceptNode, "vec">): ConceptNode;
    /** Learn a new fact from natural language like `remember that X is Y` or `define X as Y`. */
    tryLearnFact(text: string): SymbolicResult | null;
    /** Query the concept graph via exact lookup, category listing, comparison, or embedding similarity. */
    tryAnswer(rawInput: string): SymbolicResult | null;
    /** Extract every known concept node mentioned inside an arbitrary multi-sentence prompt. */
    extractMentionedConcepts(rawInput: string, limit?: number): ConceptNode[];
}
export interface UploadedFilePayload {
    name: string;
    mimeType: string;
    size: number;
    /** Decoded UTF-8 text for text/csv/json/code files. */
    text?: string;
    /** Decoded image stats & pixel summary for image/* files. */
    image?: {
        width: number;
        height: number;
        dominantColorName: string;
        dominantRgb: [number, number, number];
        meanBrightness: number;
        salientPoint?: {
            x: number;
            y: number;
        };
        palette?: Array<{
            name: string;
            rgb: [number, number, number];
            share: number;
        }>;
        edgeDensity?: number;
        looksLikeUiScreenshot?: boolean;
    };
}
export declare function classifyRgbColorName(r: number, g: number, b: number): string;
export declare function analyzeUploadedFiles(files: UploadedFilePayload[], query: string): SymbolicResult | null;
//# sourceMappingURL=cognition.d.ts.map