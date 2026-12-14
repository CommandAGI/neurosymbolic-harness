/**
 * The Four-Graph Boundary for Structural Intelligence:
 *   1. DefinitionGraph — content-addressed immutable typed operators, bridges, and packs
 *   2. ClaimGraph      — epistemic propositions, admission checks, quarantine, revocation cascade
 *   3. BeliefWorldGraph— session-scoped working state, WorkingTaskFrame, document facts, policy-only observation filter
 *   4. ExecutionGraph  — budgeted typed DAG executor with bridge guard refinement & fail-closed verification
 */
import { type AdmissionStatus, type BudgetSpec, type CostBreakdown, type EpistemicKind, type EvidenceRecord, type Outcome, type Quantity, type Ref, type ScopeSpec, type VerificationRequirement } from "./types-and-units.js";
export interface OperatorPortSpec {
    name: string;
    type: string;
    unit?: string | null;
    constraints?: string[];
    optional?: boolean;
}
export type ImplementationKind = "pure_ir" | "reference_solver" | "native_kernel" | "learned" | "tool" | "formal_checker";
export interface OperatorContract {
    schema_version: "0.1";
    ref: Ref;
    title: string;
    admission: AdmissionStatus;
    scope: ScopeSpec;
    evidence: EvidenceRecord[];
    dependencies: Ref[];
    input: OperatorPortSpec[];
    output: OperatorPortSpec[];
    preconditions: string[];
    postconditions: string[];
    effects: string[];
    implementation: {
        kind: ImplementationKind;
        binding: string;
        ready: boolean;
    };
    failure_modes: string[];
    budget: BudgetSpec;
}
export type BridgeKind = "exact" | "bounded_analytic" | "numerical_surrogate" | "learned_grounding" | "learned_causal" | "procedural" | "semantic" | "hypothesis";
export interface BridgeContract {
    schema_version: "0.1";
    ref: Ref;
    title: string;
    admission: AdmissionStatus;
    scope: ScopeSpec;
    evidence: EvidenceRecord[];
    dependencies: Ref[];
    bridge_kind: BridgeKind;
    source_model: Ref;
    target_model: Ref;
    projection: string;
    intervention_map: string | null;
    refinement: string | null;
    invertibility: "invertible" | "many_to_one" | "partial" | "unknown";
    guard: string[];
    validation: {
        metric: string;
        target: number | null;
        observed: number | null;
        status: "planned" | "passed" | "failed" | "inconclusive";
        coverage?: number | null;
        notes?: string;
    };
    failure_policy: string;
    cost_profile: {
        status: "unmeasured" | "measured";
        wall_ms: number | null;
        reference_wall_ms: number | null;
        hardware?: string | null;
    };
}
export interface KnowledgeClaim {
    schema_version: "0.1";
    ref: Ref;
    title: string;
    admission: AdmissionStatus;
    scope: ScopeSpec;
    evidence: EvidenceRecord[];
    dependencies: Ref[];
    epistemic_kind: EpistemicKind;
    statement: string;
    formal_statement?: string | null;
    formal_theory?: string | null;
    confidence: number | null;
    source_license: string | null;
    contradicts?: Ref[];
}
export interface OperatorExecutionContext {
    inputs: Record<string, unknown>;
    quantities: Record<string, Quantity>;
    beliefGraph: BeliefWorldGraph;
    claimGraph: ClaimGraph;
    definitionGraph: DefinitionGraph;
    budget: BudgetSpec;
}
export interface RegisteredOperator {
    contract: OperatorContract;
    domain: string;
    packId: string;
    requiredInputs: string[];
    verificationRequirement: VerificationRequirement;
    execute: (ctx: OperatorExecutionContext) => Outcome<Record<string, unknown>>;
    verifyIndependent: (inputs: Record<string, unknown>, result: Record<string, unknown>, ctx: OperatorExecutionContext) => {
        ok: boolean;
        verifierName: string;
        detail: string;
    };
}
export interface BridgeGuardEvaluation {
    withinGuard: boolean;
    estimatedRelativeError: number | null;
    requestedTolerance: number;
    reason: string;
    projectedInputs?: Record<string, unknown>;
}
export interface RegisteredBridge {
    contract: BridgeContract;
    domain: string;
    packId: string;
    evaluateGuard: (inputs: Record<string, unknown>, quantities: Record<string, Quantity>) => BridgeGuardEvaluation;
}
export interface KnowledgePack {
    packId: string;
    version: string;
    domain: string;
    description: string;
    heldOutFromControllerTraining?: boolean;
    claims: KnowledgeClaim[];
    operators: RegisteredOperator[];
    bridges: RegisteredBridge[];
}
/**
 * Typed Signature Card consumed by DickCognitiveControllerNet (Python & TS).
 * Contains ZERO task-specific hardcoded trigger words — only typed structural signature!
 */
export interface ControllerCandidateCard {
    id: string;
    revision: string;
    kind: "operator" | "bridge";
    pack_id: string;
    domain: string;
    title: string;
    context: string;
    assumptions: string[];
    input_signature: Array<{
        name: string;
        type: string;
        unit: string | null;
    }>;
    output_signature: Array<{
        name: string;
        type: string;
        unit: string | null;
    }>;
    preconditions: string[];
    postconditions: string[];
    effects: string[];
    implementation_kind: string;
    verification_requirement: VerificationRequirement;
    cost_prior_ms: number;
    is_induced?: boolean;
    held_out_pack?: boolean;
}
export declare class DefinitionGraph {
    private operators;
    private bridges;
    private packs;
    registerOperator(op: RegisteredOperator): Ref;
    registerBridge(bridge: RegisteredBridge): Ref;
    registerPack(pack: KnowledgePack, claimGraph?: ClaimGraph): void;
    unregisterPack(packId: string): void;
    getOperator(id: string): RegisteredOperator | undefined;
    getBridge(id: string): RegisteredBridge | undefined;
    listAdmittedOperators(): RegisteredOperator[];
    listAdmittedBridges(): RegisteredBridge[];
    listPacks(): KnowledgePack[];
    setAdmissionStatus(id: string, status: AdmissionStatus): boolean;
    /**
     * Serializes all currently admitted operators & bridges into uniform
     * typed signature cards for DickCognitiveControllerNet scoring.
     */
    toControllerCards(): ControllerCandidateCard[];
    serializedLibraryBytes(): number;
}
export interface RevocationReport {
    revokedRootId: string;
    reason: string;
    affectedClaims: string[];
    affectedOperators: string[];
    affectedBridges: string[];
    invalidatedCacheEntries: number;
}
export declare class ClaimGraph {
    private claims;
    private materializationCache;
    registerClaim(claim: KnowledgeClaim): Ref;
    getClaim(id: string): KnowledgeClaim | undefined;
    listClaims(filter?: {
        admission?: AdmissionStatus;
        epistemicKind?: EpistemicKind;
    }): KnowledgeClaim[];
    searchClaims(query: string): KnowledgeClaim[];
    cacheMaterialized(key: string, value: unknown, dependsOn: string[]): void;
    getCachedMaterialized(key: string): unknown | undefined;
    /**
     * Dependency-directed revocation cascade:
     * Revokes `rootId`, quarantines all downstream claims/operators/bridges
     * whose dependency closure reaches `rootId`, and purges stale cache entries.
     */
    revokeClaim(rootId: string, reason: string, definitionGraph?: DefinitionGraph): RevocationReport;
}
export type SlotProvenance = "user_explicit" | "document_extracted" | "estimated_prior" | "missing";
export interface TaskFrameSlot {
    name: string;
    value: unknown;
    unit?: string | null;
    provenance: SlotProvenance;
    sourceLocator?: string;
    confidence: number;
}
export interface WorkingTaskFrame {
    frameId: string;
    createdAtTurn: number;
    updatedAtTurn: number;
    activeGoal: string;
    domain: string;
    targetOperatorId: string;
    slots: Record<string, TaskFrameSlot>;
    missingRequiredSlots: string[];
    targetArtifactPath?: string;
    status: "awaiting_premises" | "estimated_ready_for_grounding" | "grounded_completed";
    lastSummary?: string;
}
export interface ExtractedDocumentFact {
    key: string;
    value: number | string;
    unit?: string;
    rawText: string;
    locator: string;
    confidence: number;
}
export interface ExtractedDocumentRecord {
    fileName: string;
    mimeType: string;
    originalBytes: number;
    cleanedChars: number;
    strippedBase64Count: number;
    title: string;
    ventureOrEntityName: string | null;
    domainHint: string;
    headings: string[];
    facts: ExtractedDocumentFact[];
    tables: Array<{
        title: string;
        rows: string[][];
    }>;
    cleanExcerpt: string;
    ingestedAtTurn: number;
}
export declare class BeliefWorldGraph {
    readonly sessionId: string;
    turnIndex: number;
    private policyVisibleWorld;
    private oracleKeysBlocked;
    private activeTaskFrame;
    private documents;
    private beliefs;
    constructor(sessionId: string);
    /**
     * Enforces strict observation boundary: evaluator/simulator oracle state
     * is stripped before reaching any planner, controller, or operator!
     */
    ingestWorldState(rawWorld: Record<string, unknown>): Record<string, unknown>;
    private stripOracleFields;
    getPolicyVisibleWorld(): Record<string, unknown>;
    getBlockedOracleKeys(): string[];
    setActiveTaskFrame(frame: WorkingTaskFrame): void;
    getActiveTaskFrame(): WorkingTaskFrame | null;
    clearActiveTaskFrame(): void;
    addExtractedDocument(doc: ExtractedDocumentRecord): void;
    getExtractedDocuments(): ExtractedDocumentRecord[];
    getLatestDocument(): ExtractedDocumentRecord | null;
    setBelief(key: string, value: unknown, source: string, _confidence?: number): void;
    getBelief(key: string): unknown;
    exportBeliefs(): Array<[string, {
        value: unknown;
        source: string;
        turn: number;
    }]>;
    restoreBeliefs(entries: Array<[string, unknown]>): void;
}
export interface ExecutionStepRecord {
    stepIndex: number;
    targetId: string;
    targetKind: "operator" | "bridge";
    executedOperatorId: string;
    bridgeEvaluation?: BridgeGuardEvaluation;
    refinedToReference?: boolean;
    outcome: Outcome<Record<string, unknown>>;
}
export interface PlanExecutionResult {
    finalOutcome: Outcome<Record<string, unknown>>;
    steps: ExecutionStepRecord[];
    totalCost: CostBreakdown;
}
export declare class ExecutionGraph {
    private readonly definitionGraph;
    private readonly claimGraph;
    constructor(definitionGraph: DefinitionGraph, claimGraph: ClaimGraph);
    /**
     * Executes a single admitted operator or cross-resolution bridge fail-closed.
     */
    executeSingle(targetId: string, rawInputs: Record<string, unknown>, beliefGraph: BeliefWorldGraph, budget?: BudgetSpec): PlanExecutionResult;
    /**
     * Executes a multi-step typed pipeline `op_1 -> op_2 -> ... -> op_k`,
     * threading outputs of earlier steps into inputs of downstream steps,
     * enforcing budgets, dimensional checks, bridge guards, and independent verifiers.
     */
    executeSequence(planIds: string[], initialInputs: Record<string, unknown>, beliefGraph: BeliefWorldGraph, budget?: BudgetSpec): PlanExecutionResult;
    private validateAndBindPorts;
}
//# sourceMappingURL=four-graphs.d.ts.map