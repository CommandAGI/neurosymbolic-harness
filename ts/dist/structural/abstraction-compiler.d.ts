/**
 * Wake–Compile–Sleep Abstraction Compiler (`AbstractionCompiler`)
 *
 * Mines verified multi-step execution traces (`PlanExecutionResult`), anti-unifies
 * recurring operator chains across distinct input bindings into typed macro-operators
 * (`induced.<domain>.<slug>`), evaluates them on held-out positive AND negative probes,
 * computes MDL description-length compression and `breakEvenCalls` amortization
 * (matching `contracts/reference/cost_model.py`), and admits only passing macro-operators!
 */
import { BeliefWorldGraph, ClaimGraph, DefinitionGraph, ExecutionGraph, type PlanExecutionResult } from "./four-graphs.js";
import { type Outcome } from "./types-and-units.js";
export type TypedControlFlowNode = {
    kind: "call";
    operatorId: string;
} | {
    kind: "seq";
    steps: TypedControlFlowNode[];
} | {
    kind: "branch_if";
    worldPredicateKey: string;
    expectedTruthy: boolean;
    thenNode: TypedControlFlowNode;
    elseNode?: TypedControlFlowNode;
} | {
    kind: "bounded_retry";
    maxAttempts: number;
    attemptBody: TypedControlFlowNode;
    onViolation: string;
    recoveryBody: TypedControlFlowNode;
};
export declare function countControlFlowNodes(node: TypedControlFlowNode): number;
/**
 * Semantics-preserving algebraic / e-graph rewrite simplifier:
 *   1. Associative flattening: `seq(seq(A, B), C) -> seq(A, B, C)`
 *   2. Singleton unwrapping: `seq(A) -> A`
 *   3. Idempotent collapse: `seq(..., call(f), call(f), ...) -> seq(..., call(f), ...)` for `f in IDEMPOTENT_OPERATORS`
 *   4. Branch diamond folding: `branch_if(p, X, X) -> X`
 *   5. Common prefix/suffix hoisting out of `branch_if(p, seq(A, R), seq(A, S))`
 */
export declare function simplifyControlFlowIr(node: TypedControlFlowNode): TypedControlFlowNode;
export declare function executeControlFlowIr(node: TypedControlFlowNode, execGraph: ExecutionGraph, initialInputs: Record<string, unknown>, beliefGraph: BeliefWorldGraph): {
    outcome: Outcome<Record<string, unknown>>;
    bindings: Record<string, unknown>;
    executedOps: string[];
};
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
    /**
     * Guarded-Branching & Bounded-Retry Sleep Induction (`06_DISCOVERY_AND_LEARNING.md` §6.2, `E05`):
     * Aligns clean traces (e.g. `find_control -> fill_input -> click_submit`) with modal-recovery
     * traces (e.g. `find_control -> fill_input -> dismiss_modal -> click_submit`), simplifies via
     * `simplifyControlFlowIr`, validates across clean, modal-interrupted, and sticky-unrecoverable
     * adversarial worlds, and promotes a single guarded bounded-retry operator!
     */
    compileGuardedAndLoopingPrograms(params: {
        definitionGraph: DefinitionGraph;
        claimGraph: ClaimGraph;
        cleanHeldOutWorlds: Array<{
            inputs: Record<string, unknown>;
            world: Record<string, unknown>;
        }>;
        recoverableFailureWorlds: Array<{
            inputs: Record<string, unknown>;
            world: Record<string, unknown>;
        }>;
        unrecoverableAdversarialWorlds: Array<{
            inputs: Record<string, unknown>;
            world: Record<string, unknown>;
        }>;
    }): InducedMacroCandidateReport & {
        astNodesBeforeSimplify: number;
        astNodesAfterSimplify: number;
        programIr: TypedControlFlowNode;
    };
}
//# sourceMappingURL=abstraction-compiler.d.ts.map