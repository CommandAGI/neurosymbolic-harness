/**
 * Graph-to-Code Compiler (`materializeToTypeScript` / `materializeToPython`)
 * & Provenance-Aware Architectural Telemetry Inspector (`inspectArchitecture`).
 *
 * Key upgrades:
 *   1. **Honest Parameter Provenance:** `inspectArchitecture()` strictly separates:
 *        - `handAuthoredConstants` (priorities, thresholds, untouched builtin prototypes)
 *        - `initializedUntrainedParameters` (allocated neural matrices with 0 training updates)
 *        - `empiricallyTrainedParameters` (ONLY parameters that actually received gradient/EMA updates!)
 *        - `inducedSymbolicStructures` (autonomously abstracted motifs, nodes, edges, effects)
 *   2. **Real Structural Compilation (not just JSON serialization):**
 *        Compiles every motif's symbolic node checks, edge constraints, and `expr` guards
 *        into native, readable `if (...)` TypeScript / Python functions alongside embedded constants!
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
    preconditionsTotal: number;
    effectsTotal: number;
    /** Hand-authored numerical constants (priorities, thresholds, untouched builtin prototypes). */
    handAuthoredConstants: number;
    /** Allocated neural parameters that have NOT yet received any empirical training update. */
    initializedUntrainedParameters: number;
    /** Numerical parameters that HAVE actually been updated by empirical learning / gradient steps. */
    empiricallyTrainedParameters: number;
    /** Count of autonomously induced symbolic structures (motifs + pattern nodes + pattern edges + effects). */
    inducedSymbolicStructures: number;
    provenance: {
        neuralEnabled: boolean;
        assocUpdates: number;
        readoutUpdates: number;
        edgeFactorUpdates: number;
        motifsModifiedByExperience: number;
        motifsAutonomouslyInduced: number;
        persistentWorld: boolean;
        defaultHorizon: number;
    };
    embeddingDim: number;
    associatorRank: number;
    edgeFactorCount: number;
    domains: Record<string, number>;
    outputModalities: Record<string, number>;
    snapshotBytes: number;
}
export interface MaterializeOptions {
    semanticNamer?: (motif: Motif) => {
        fnName?: string;
        doc?: string;
    } | Promise<{
        fnName?: string;
        doc?: string;
    }>;
    moduleTitle?: string;
}
export declare function inspectArchitecture(harness: NeurosymbolicHarness): ArchitectureReport;
/**
 * Compile a `NeurosymbolicHarness` into standalone TypeScript with BOTH:
 *  - Compiled native `if (...)` symbolic guard checkers (`check<Motif>(bindings)`)
 *  - Embedded numerical prototype & low-rank association constants
 *  - Executable `createMaterializedHarness()` and `run()` entry points
 */
export declare function materializeToTypeScript(harness: NeurosymbolicHarness, opts?: MaterializeOptions): Promise<{
    code: string;
    report: ArchitectureReport;
    functions: string[];
}>;
/**
 * Compile a `NeurosymbolicHarness` into standalone Python with compiled native `if` guard
 * functions + embedded numerical constants.
 */
export declare function materializeToPython(harness: NeurosymbolicHarness, opts?: MaterializeOptions): Promise<{
    code: string;
    report: ArchitectureReport;
    functions: string[];
}>;
//# sourceMappingURL=materialize.d.ts.map