/**
 * Wake–Compile–Sleep Abstraction Compiler (`AbstractionCompiler`)
 *
 * Mines verified multi-step execution traces (`PlanExecutionResult`), anti-unifies
 * recurring operator chains across distinct input bindings into typed macro-operators
 * (`induced.<domain>.<slug>`), evaluates them on held-out positive AND negative probes,
 * computes MDL description-length compression and `breakEvenCalls` amortization
 * (matching `contracts/reference/cost_model.py`), and admits only passing macro-operators!
 */
import { ClaimGraph, DefinitionGraph, type PlanExecutionResult } from "./four-graphs.js";
export interface RecordedVerifiedTrace {
    traceId: string;
    operatorSequence: string[];
    initialInputs: Record<string, unknown>;
    finalValue: Record<string, unknown>;
    baselineControllerPasses: number;
    baselineTotalMs: number;
    worldSnapshot?: Record<string, unknown>;
}
export interface InducedMacroCandidateReport {
    operatorId: string;
    sourceSequence: string[];
    supportCount: number;
    mdlBitsSaved: number;
    buildCostMs: number;
    baselineControllerCostUnits: number;
    compiledControllerCostUnits: number;
    breakEvenCallCount: number | null;
    heldOutPositivePassRate: number;
    negativeRejectionRate: number;
    admitted: boolean;
    rejectionReason?: string;
}
export declare class AbstractionCompiler {
    private traces;
    recordVerifiedTrace(planIds: string[], initialInputs: Record<string, unknown>, execResult: PlanExecutionResult, worldSnapshot?: Record<string, unknown>): void;
    getTraceCount(): number;
    /**
     * Sleep-phase compilation:
     * Groups verified multi-step traces by structural operator sequence,
     * anti-unifies external unbound input ports, runs held-out positive & negative
     * validation, computes MDL & break-even calls, and promotes passing macros!
     */
    compileAndPromote(params: {
        definitionGraph: DefinitionGraph;
        claimGraph: ClaimGraph;
        minSupport?: number;
        maxBreakEvenCalls?: number;
        heldOutPositiveCases?: Array<{
            sequence: string[];
            inputs: Record<string, unknown>;
            world?: Record<string, unknown>;
        }>;
        adversarialNegativeCases?: Array<{
            sequence: string[];
            inputs: Record<string, unknown>;
            world?: Record<string, unknown>;
        }>;
    }): InducedMacroCandidateReport[];
}
//# sourceMappingURL=abstraction-compiler.d.ts.map