/**
 * Graph-to-Code Materializer (`materializeToTypeScript` / `materializeToPython`)
 * & Architectural Telemetry Inspector (`inspectArchitecture`).
 *
 * Compiles a `NeurosymbolicHarness` (its coarse-grained symbolic motif graph +
 * embedded low-rank neural constants) into standalone, human-readable TypeScript
 * or Python source code where every motif materializes as a semantically named
 * function with explicit conditional guards and embedded numerical constants.
 *
 * Supports an optional `semanticNamer` hook (e.g. an LLM pass during offline
 * compilation) that assigns crisp, domain-meaningful function & variable names
 * to induced subgraphs so the resulting codebase literally spells out the
 * cognitive/process structure it executes.
 */
import { type NeurosymbolicHarness } from "./harness.js";
import { type Motif } from "./library.js";
export interface ArchitectureReport {
    id: string;
    name: string;
    motifsTotal: number;
    motifsBuiltin: number;
    motifsInduced: number;
    patternNodesTotal: number;
    patternEdgesTotal: number;
    guardExpressionsTotal: number;
    /** Distinct hand-authored / builtin numerical constants (motif priorities, thresholds, builtin prototypes). */
    handAuthoredConstants: number;
    /** Learned numerical parameters (low-rank associator P, Q, edge factors U_r/V_r, readout W, induced prototypes). */
    learnedParameters: number;
    embeddingDim: number;
    associatorRank: number;
    edgeFactorCount: number;
    domains: Record<string, number>;
    outputModalities: Record<string, number>;
    snapshotBytes: number;
}
export interface MaterializeOptions {
    /** Optional semantic namer (e.g. LLM-assigned cognitive process names for induced motifs). */
    semanticNamer?: (motif: Motif) => {
        fnName?: string;
        doc?: string;
    } | Promise<{
        fnName?: string;
        doc?: string;
    }>;
    /** Module header comment / model variant label. */
    moduleTitle?: string;
}
export declare function inspectArchitecture(harness: NeurosymbolicHarness): ArchitectureReport;
/**
 * Materialize a `NeurosymbolicHarness` into standalone, human-readable TypeScript code.
 * Every motif becomes a semantically named function with embedded numerical constants,
 * explicit structural specification, and an executable `createMaterializedHarness()` entry point.
 */
export declare function materializeToTypeScript(harness: NeurosymbolicHarness, opts?: MaterializeOptions): Promise<{
    code: string;
    report: ArchitectureReport;
    functions: string[];
}>;
/**
 * Materialize a `NeurosymbolicHarness` into standalone, human-readable Python code.
 * Every motif becomes a semantically named Python function with embedded numerical constants.
 */
export declare function materializeToPython(harness: NeurosymbolicHarness, opts?: MaterializeOptions): Promise<{
    code: string;
    report: ArchitectureReport;
    functions: string[];
}>;
//# sourceMappingURL=materialize.d.ts.map