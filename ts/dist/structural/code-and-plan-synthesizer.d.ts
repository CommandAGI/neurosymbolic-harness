/**
 * Compositional Verified Python Code Synthesizer, Execution Roadmap/Checklist Planner,
 * and Format-Constrained Grounded Concept Comparator (`ts/src/structural/code-and-plan-synthesizer.ts`).
 *
 * Eliminates all sham placeholder scripts (`print("Executed cleanly")`) and regex tail-chopped
 * checklists by synthesizing genuinely executable, postcondition-verified domain programs and
 * structured engineering roadmaps.
 */
export interface SynthesizedPythonProgram {
    filename: string;
    code: string;
    domain: string;
    expectedStdoutPattern: RegExp;
    description: string;
}
/**
 * Synthesizes real, self-contained, zero-stub Python 3 standard-library programs across
 * dynamical systems, computational neuroscience, physics/control ODEs, ML from scratch,
 * algorithms, data structures, and data processing. Returns `null` (fail-closed!) when
 * the requested program cannot be honestly synthesized without external dependencies.
 */
export declare function synthesizeVerifiedPythonProgram(prompt: string, explicitFilename?: string | null): SynthesizedPythonProgram | null;
export declare function isGoalDrivenChecklistRequest(prompt: string): boolean;
export declare function synthesizeDomainExecutionChecklist(prompt: string, priorTopic?: string | null): {
    title: string;
    topic: string;
    items: string[];
    markdownSummary: string;
};
export interface FormatConstraintSpec {
    cleanedQuery: string;
    exactSentences?: number;
    maxBullets?: number;
    brief?: boolean;
}
export declare function extractFormatConstraints(rawPrompt: string): FormatConstraintSpec;
export declare function formatGroundedComparison(a: {
    name: string;
    category: string;
    definition: string;
    rels?: Array<{
        rel: string;
        dst: string;
    }>;
}, b: {
    name: string;
    category: string;
    definition: string;
    rels?: Array<{
        rel: string;
        dst: string;
    }>;
}, constraint: FormatConstraintSpec, similarity: number | null): string;
//# sourceMappingURL=code-and-plan-synthesizer.d.ts.map