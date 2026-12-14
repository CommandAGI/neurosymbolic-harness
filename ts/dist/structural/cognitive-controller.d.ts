/**
 * Compositional Learned & Typed Cognitive Controller (`StructuralCognitiveRuntime`)
 *
 * Generalizes fixed-class routing (`DickCircuitEnergyNet`) into a dynamic compositional
 * controller over `DefinitionGraph` operator/bridge signature cards, `ClaimGraph` epistemic
 * governance, `BeliefWorldGraph` WorkingTaskFrame + DocumentFacts, `ExecutionGraph`
 * fail-closed execution/refinement, and `AbstractionCompiler` Wake-Compile-Sleep induction.
 */
import { AbstractionCompiler, type InducedMacroCandidateReport } from "./abstraction-compiler.js";
import { BeliefWorldGraph, ClaimGraph, DefinitionGraph, ExecutionGraph, type ControllerCandidateCard, type KnowledgeClaim, type KnowledgePack, type PlanExecutionResult, type RevocationReport } from "./four-graphs.js";
import { type BudgetSpec, type CostBreakdown, type Outcome, type VerificationRequirement } from "./types-and-units.js";
export interface ControllerStateView {
    prompt: string;
    hasActiveTaskFrame: boolean;
    activeTaskGoal: string | null;
    activeTargetOperatorId: string | null;
    hasUploadedDocument: boolean;
    latestDocumentDomain: string | null;
    hasUiControls: boolean;
    detectedUnitTokens: string[];
    boundKeys?: string[];
    isContinuationTrigger: boolean;
}
export interface ControllerCandidateScore {
    candidateId: string;
    energyCompat: number;
    calibratedProb: number;
    expectedInfoGain: number;
    predictedCostMs: number;
    epistemicUncertainty: number;
    verificationRequirement: VerificationRequirement;
    utilityScore: number;
}
export type ExternalNeuralControllerScorer = (state: ControllerStateView, cards: ControllerCandidateCard[]) => Promise<{
    scores: ControllerCandidateScore[];
    calibratedEnergyThreshold: number;
    controllerFlops: number;
    controllerWallMs: number;
} | null>;
export interface WorkspaceFileInput {
    name: string;
    content: string;
    mimeType?: string;
}
export interface WorkspaceMutationSpec {
    path: string;
    content: string;
    reason: string;
}
export interface StructuralTurnResult {
    handled: boolean;
    abstained: boolean;
    responseText: string;
    outcome: Outcome<Record<string, unknown>>;
    selectedPlan: string[];
    candidateScores: ControllerCandidateScore[];
    controllerBackend: "pytorch_cognitive_controller" | "typed_signature_bilinear";
    calibratedEnergyThreshold: number;
    quarantinedClaimsMatched: KnowledgeClaim[];
    workspaceMutations: WorkspaceMutationSpec[];
    executionTrace?: PlanExecutionResult;
    costBreakdown: CostBreakdown;
}
/**
 * Extracts typed physical, mathematical, financial, and UI parameter bindings
 * from natural-language prompts without collapsing mismatched units (so fail-closed
 * dimensional checking catches errors such as "length = 5 kg"!).
 */
export declare function extractTypedBindingsFromPrompt(prompt: string): {
    bindings: Record<string, unknown>;
    detectedUnits: string[];
    domainSignals: string[];
};
/**
 * Pure structural signature-alignment scorer used when PyTorch daemon is offline
 * OR combined with calibrated learned energy scores from `DickCognitiveControllerNet`.
 * Operates strictly over the `ControllerCandidateCard` fields (`domain, title, input_signature, preconditions, postconditions`).
 */
export declare function scoreCandidatesByTypedSignature(state: ControllerStateView, bindings: Record<string, unknown>, cards: ControllerCandidateCard[]): ControllerCandidateScore[];
export declare class StructuralCognitiveRuntime {
    readonly definitionGraph: DefinitionGraph;
    readonly claimGraph: ClaimGraph;
    readonly executionGraph: ExecutionGraph;
    readonly abstractionCompiler: AbstractionCompiler;
    private sessions;
    private externalScorer;
    calibratedEnergyThreshold: number;
    constructor(options?: {
        includeDefaultPacks?: boolean;
        includeHeldOutPack?: boolean;
        externalScorer?: ExternalNeuralControllerScorer;
    });
    setExternalNeuralScorer(scorer: ExternalNeuralControllerScorer | null): void;
    registerPack(pack: KnowledgePack): void;
    getSessionBeliefGraph(sessionId: string): BeliefWorldGraph;
    revokeClaim(claimId: string, reason: string): RevocationReport;
    runSleepAbstractionPass(maxBreakEvenCalls?: number): InducedMacroCandidateReport[];
    /**
     * Executes a full Structural Intelligence cognitive turn:
     *  1. Ingests any newly uploaded workspace files cleanly via `document.html_structured_extract`
     *     (stripping `<style>`/`<script>`/`data:*;base64` FIRST!).
     *  2. Checks `ClaimGraph` for quarantined hypothesis queries (never asserting unproved hypotheses as fact!).
     *  3. Scores all admitted operators & bridges dynamically via `DickCognitiveControllerNet` (or typed signature scorer).
     *  4. Resolves WorkingTaskFrame continuations (e.g. `"thats the data you need. now go"` -> grounds active venture model in uploaded deck!).
     *  5. Executes selected operator/bridge sequence fail-closed with independent verification & automatic bridge refinement.
     */
    runTurn(params: {
        sessionId: string;
        prompt: string;
        uploadedFiles?: WorkspaceFileInput[];
        rawWorldState?: Record<string, unknown>;
        budget?: BudgetSpec;
        explicitBindings?: Record<string, unknown>;
    }): Promise<StructuralTurnResult>;
}
/**
 * Automatic Multi-Step Typed Port-Chaining DAG Composer (`05_ARCHITECTURE_AND_EXECUTION.md` §5.3):
 * Given initial available binding names `initialAvailableKeys` and a target output port name or type
 * `goalOutputNameOrType`, performs bounded breadth-first forward port-signature search (`maxDepth <= 4`)
 * over all admitted operators in `DefinitionGraph` to synthesize the shortest type-valid execution chain
 * `[op_1, op_2, ..., op_k]` where every operator's `requiredInputs` are satisfied by `initialAvailableKeys`
 * union the output ports produced by earlier steps!
 */
export declare function synthesizeTypedOperatorChain(definitionGraph: DefinitionGraph, initialAvailableKeys: Iterable<string>, goalOutputNamesOrTypes: string | string[], maxDepth?: number): {
    found: boolean;
    operatorChain: string[];
    producedPorts: string[];
};
//# sourceMappingURL=cognitive-controller.d.ts.map