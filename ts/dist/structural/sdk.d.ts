/**
 * Dossier Workstream W8 (`08_RUNTIME_AND_DEPLOYMENT.md` §8.5, `P6-01`, `E13`):
 * Canonical 10-Verb Offline-Safe Structural Intelligence Public SDK:
 *
 *   1. `openPack(packsOrOptions, policy)`     -> `PackHandle`
 *   2. `openSession(packHandle, perms, seed)` -> `SessionHandle`
 *   3. `observe(session, typedObservation)`   -> `GraphDelta`
 *   4. `propose(session, goal, budget)`       -> `ProposedPlan`
 *   5. `execute(session, plan, budget)`       -> `SessionExecutionRecord`
 *   6. `verify(session, execRecord, contract)`-> `VerificationReport`
 *   7. `learn(session, experience, policy)`   -> `InducedMacroCandidateReport[]`
 *   8. `snapshot(session)`                    -> `StructuralSessionSnapshot`
 *   9. `restore(session, snap)`               -> `void`
 *  10. `inspect(session, refId)`              -> `ProvenanceInspectionReport`
 *
 * Enforces:
 *   - Strict offline execution (`policy.offlineOnly === true` never performs network I/O),
 *   - Capability & effect sandboxing (`permissions.allowToolSubprocesses`, `allowedDomains`),
 *   - Deterministic state snapshot / rollback,
 *   - Full cost, provenance, and independent verification attribution.
 */
import type { InducedMacroCandidateReport } from "./abstraction-compiler.js";
import { StructuralCognitiveRuntime } from "./cognitive-controller.js";
import type { KnowledgePack, PlanExecutionResult } from "./four-graphs.js";
import { type BudgetSpec, type CostBreakdown, type Outcome, type ProvenanceMode } from "./types-and-units.js";
export interface PackOpenPolicy {
    offlineOnly?: boolean;
    includeHeldOutSciencePack?: boolean;
    externalScorer?: ConstructorParameters<typeof StructuralCognitiveRuntime>[0] extends infer O ? O extends {
        externalScorer?: infer S;
    } ? S : never : never;
}
export interface PackHandle {
    readonly packHandleId: string;
    readonly offlineOnly: boolean;
    readonly runtime: StructuralCognitiveRuntime;
    readonly packIds: string[];
    readonly admittedOperatorCount: number;
    readonly admittedBridgeCount: number;
    readonly libraryBytes: number;
}
export interface SessionPermissions {
    allowToolSubprocesses?: boolean;
    allowUiMutations?: boolean;
    allowedDomains?: string[] | "*";
    maxWallMs?: number;
}
export interface SessionHandle {
    readonly sessionId: string;
    readonly packHandle: PackHandle;
    readonly permissions: Required<SessionPermissions>;
    readonly seed: number;
    sequenceNumber: number;
    lastCost: CostBreakdown;
}
export interface TypedObservation {
    worldState?: Record<string, unknown>;
    document?: {
        fileName: string;
        content: string;
        mimeType?: string;
    };
    beliefs?: Record<string, unknown>;
}
export interface GraphDelta {
    sequenceNumber: number;
    sessionId: string;
    addedBeliefKeys: string[];
    ingestedDocumentTitle: string | null;
    blockedOracleKeys: string[];
    visibleWorldKeys: string[];
}
export interface ProposedPlan {
    status: "ready" | "unknown" | "denied";
    selectedOperatorIds: string[];
    bindings: Record<string, unknown>;
    topEnergyCompat: number | null;
    epistemicUncertainty: number | null;
    reason?: string;
}
export interface SessionExecutionRecord {
    sessionId: string;
    plan: ProposedPlan;
    outcome: Outcome<Record<string, unknown>>;
    trace?: PlanExecutionResult;
    mode: "symbolic_verified" | "hybrid_controller" | "denied_or_abstained";
}
export interface VerificationReport {
    ok: boolean;
    statusMatch: boolean;
    independentVerifierPassed: boolean;
    checkedPostconditions: string[];
    provenanceMode: ProvenanceMode;
    violations: string[];
}
export interface StructuralSessionSnapshot {
    snapshotVersion: "0.1";
    sessionId: string;
    sequenceNumber: number;
    seed: number;
    policyVisibleWorld: Record<string, unknown>;
    activeTaskFrame: unknown;
    beliefEntries: Array<[string, unknown]>;
}
export interface ProvenanceInspectionReport {
    found: boolean;
    refId: string;
    kind: "operator" | "bridge" | "claim" | "unknown";
    revision: string | null;
    admission: string | null;
    domain: string | null;
    dependencies: string[];
    evidenceCount: number;
    measuredSessionCost: CostBreakdown;
}
export declare function openPack(customPacks?: KnowledgePack[], policy?: PackOpenPolicy): PackHandle;
export declare function openSession(packHandle: PackHandle, permissions?: SessionPermissions, seed?: number): SessionHandle;
export declare function observe(session: SessionHandle, obs: TypedObservation): GraphDelta;
export declare function propose(session: SessionHandle, goalPrompt: string, explicitBindings?: Record<string, unknown>): ProposedPlan;
export declare function execute(session: SessionHandle, plan: ProposedPlan, budget?: BudgetSpec): SessionExecutionRecord;
export interface VerificationContract {
    expectedStatus?: Outcome["status"];
    requiredOutputKeys?: string[];
    requireIndependentVerifier?: boolean;
}
export declare function verify(sessionOrExpectedStatus: SessionHandle | Outcome["status"], execRecord: SessionExecutionRecord, contractOrKeys?: VerificationContract | string[]): VerificationReport;
export declare function learn(session: SessionHandle, maxBreakEvenCalls?: number): InducedMacroCandidateReport[];
export declare function snapshot(session: SessionHandle): StructuralSessionSnapshot;
export declare function restore(session: SessionHandle, snap: StructuralSessionSnapshot): void;
export declare function inspect(session: SessionHandle, refId: string): ProvenanceInspectionReport;
//# sourceMappingURL=sdk.d.ts.map