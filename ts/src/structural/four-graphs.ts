/**
 * The Four-Graph Boundary for Structural Intelligence:
 *   1. DefinitionGraph — content-addressed immutable typed operators, bridges, and packs
 *   2. ClaimGraph      — epistemic propositions, admission checks, quarantine, revocation cascade
 *   3. BeliefWorldGraph— session-scoped working state, WorkingTaskFrame, document facts, policy-only observation filter
 *   4. ExecutionGraph  — budgeted typed DAG executor with bridge guard refinement & fail-closed verification
 */

import {
  addCosts,
  computeContentRevision,
  DimensionalMismatchError,
  emptyCostBreakdown,
  parseQuantity,
  type AdmissionStatus,
  type BudgetSpec,
  type CostBreakdown,
  type EpistemicKind,
  type EvidenceRecord,
  type Outcome,
  type Quantity,
  type Ref,
  type ScopeSpec,
  type VerificationRequirement,
} from "./types-and-units.js";

// ============================================================================
// Schema-Compatible Contracts (contracts/specs/{operator,bridge,knowledge,experiment}.schema.json)
// ============================================================================

export interface OperatorPortSpec {
  name: string;
  type: string;
  unit?: string | null;
  constraints?: string[];
  optional?: boolean;
}

export type ImplementationKind =
  | "pure_ir"
  | "reference_solver"
  | "native_kernel"
  | "learned"
  | "tool"
  | "formal_checker";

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

export type BridgeKind =
  | "exact"
  | "bounded_analytic"
  | "numerical_surrogate"
  | "learned_grounding"
  | "learned_causal"
  | "procedural"
  | "semantic"
  | "hypothesis";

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
  verifyIndependent: (
    inputs: Record<string, unknown>,
    result: Record<string, unknown>,
    ctx: OperatorExecutionContext
  ) => { ok: boolean; verifierName: string; detail: string };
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
  evaluateGuard: (
    inputs: Record<string, unknown>,
    quantities: Record<string, Quantity>
  ) => BridgeGuardEvaluation;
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
  input_signature: Array<{ name: string; type: string; unit: string | null }>;
  output_signature: Array<{ name: string; type: string; unit: string | null }>;
  preconditions: string[];
  postconditions: string[];
  effects: string[];
  implementation_kind: string;
  verification_requirement: VerificationRequirement;
  cost_prior_ms: number;
  is_induced?: boolean;
  held_out_pack?: boolean;
}

// ============================================================================
// 1. DefinitionGraph
// ============================================================================

export class DefinitionGraph {
  private operators = new Map<string, RegisteredOperator>();
  private bridges = new Map<string, RegisteredBridge>();
  private packs = new Map<string, KnowledgePack>();

  public registerOperator(op: RegisteredOperator): Ref {
    const c = op.contract;
    if (!c.ref.revision || c.ref.revision.startsWith("auto")) {
      c.ref.revision = computeContentRevision(c);
    }
    if (c.admission === "admitted") {
      if (!c.implementation.ready) {
        throw new Error(`Cannot admit operator ${c.ref.id}: implementation.ready is false`);
      }
      const hasChecked = c.evidence.some((e) => e.status === "checked");
      if (!hasChecked) {
        throw new Error(`Cannot admit operator ${c.ref.id}: requires at least one checked evidence item`);
      }
    }
    this.operators.set(c.ref.id, op);
    return c.ref;
  }

  public registerBridge(bridge: RegisteredBridge): Ref {
    const c = bridge.contract;
    if (!c.ref.revision || c.ref.revision.startsWith("auto")) {
      c.ref.revision = computeContentRevision(c);
    }
    if (c.guard.length === 0) {
      throw new Error(`Bridge ${c.ref.id} must declare at least one explicit guard condition`);
    }
    if (c.admission === "admitted") {
      if (c.validation.status !== "passed") {
        throw new Error(`Cannot admit bridge ${c.ref.id}: validation.status must be 'passed'`);
      }
      const hasChecked = c.evidence.some((e) => e.status === "checked");
      if (!hasChecked) {
        throw new Error(`Cannot admit bridge ${c.ref.id}: requires checked validation evidence`);
      }
    }
    this.bridges.set(c.ref.id, bridge);
    return c.ref;
  }

  public registerPack(pack: KnowledgePack, claimGraph?: ClaimGraph): void {
    if (claimGraph) {
      for (const cl of pack.claims) {
        claimGraph.registerClaim(cl);
      }
    }
    for (const op of pack.operators) {
      this.registerOperator(op);
    }
    for (const br of pack.bridges) {
      this.registerBridge(br);
    }
    this.packs.set(pack.packId, pack);
  }

  public unregisterPack(packId: string): void {
    const pack = this.packs.get(packId);
    if (!pack) return;
    for (const op of pack.operators) {
      this.operators.delete(op.contract.ref.id);
    }
    for (const br of pack.bridges) {
      this.bridges.delete(br.contract.ref.id);
    }
    this.packs.delete(packId);
  }

  public getOperator(id: string): RegisteredOperator | undefined {
    return this.operators.get(id);
  }

  public getBridge(id: string): RegisteredBridge | undefined {
    return this.bridges.get(id);
  }

  public listAdmittedOperators(): RegisteredOperator[] {
    return Array.from(this.operators.values()).filter(
      (o) => o.contract.admission === "admitted"
    );
  }

  public listAdmittedBridges(): RegisteredBridge[] {
    return Array.from(this.bridges.values()).filter(
      (b) => b.contract.admission === "admitted"
    );
  }

  public listPacks(): KnowledgePack[] {
    return Array.from(this.packs.values());
  }

  public setAdmissionStatus(id: string, status: AdmissionStatus): boolean {
    const op = this.operators.get(id);
    if (op) {
      op.contract.admission = status;
      return true;
    }
    const br = this.bridges.get(id);
    if (br) {
      br.contract.admission = status;
      return true;
    }
    return false;
  }

  /**
   * Serializes all currently admitted operators & bridges into uniform
   * typed signature cards for DickCognitiveControllerNet scoring.
   */
  public toControllerCards(): ControllerCandidateCard[] {
    const cards: ControllerCandidateCard[] = [];
    for (const op of this.listAdmittedOperators()) {
      const c = op.contract;
      const pack = this.packs.get(op.packId);
      // Strip optional ports from signature card contract view or preserve standard schema fields
      cards.push({
        id: c.ref.id,
        revision: c.ref.revision,
        kind: "operator",
        pack_id: op.packId,
        domain: op.domain,
        title: c.title,
        context: c.scope.context,
        assumptions: c.scope.assumptions,
        input_signature: c.input.map((p) => ({
          name: p.name,
          type: p.type,
          unit: p.unit ?? null,
        })),
        output_signature: c.output.map((p) => ({
          name: p.name,
          type: p.type,
          unit: p.unit ?? null,
        })),
        preconditions: c.preconditions,
        postconditions: c.postconditions,
        effects: c.effects,
        implementation_kind: c.implementation.kind,
        verification_requirement: op.verificationRequirement,
        cost_prior_ms: c.budget.wall_ms,
        is_induced: c.ref.id.startsWith("induced."),
        held_out_pack: Boolean(pack?.heldOutFromControllerTraining),
      });
    }
    for (const br of this.listAdmittedBridges()) {
      const c = br.contract;
      const pack = this.packs.get(br.packId);
      const targetOp = this.operators.get(c.target_model.id);
      cards.push({
        id: c.ref.id,
        revision: c.ref.revision,
        kind: "bridge",
        pack_id: br.packId,
        domain: br.domain,
        title: c.title,
        context: c.scope.context,
        assumptions: c.scope.assumptions,
        input_signature: targetOp
          ? targetOp.contract.input.map((p) => ({
              name: p.name,
              type: p.type,
              unit: p.unit ?? null,
            }))
          : [],
        output_signature: targetOp
          ? targetOp.contract.output.map((p) => ({
              name: p.name,
              type: p.type,
              unit: p.unit ?? null,
            }))
          : [],
        preconditions: c.guard,
        postconditions: [c.validation.metric],
        effects: [],
        implementation_kind: c.bridge_kind,
        verification_requirement: "numerical_reference",
        cost_prior_ms: c.cost_profile.wall_ms ?? 5,
        is_induced: false,
        held_out_pack: Boolean(pack?.heldOutFromControllerTraining),
      });
    }
    return cards;
  }

  public serializedLibraryBytes(): number {
    const payload = {
      operators: Array.from(this.operators.values()).map((o) => o.contract),
      bridges: Array.from(this.bridges.values()).map((b) => b.contract),
    };
    return new TextEncoder().encode(JSON.stringify(payload)).length;
  }
}

// ============================================================================
// 2. ClaimGraph (Epistemic Governance, Quarantine, Dependency-Directed Revocation)
// ============================================================================

export interface RevocationReport {
  revokedRootId: string;
  reason: string;
  affectedClaims: string[];
  affectedOperators: string[];
  affectedBridges: string[];
  invalidatedCacheEntries: number;
}

export class ClaimGraph {
  private claims = new Map<string, KnowledgeClaim>();
  private materializationCache = new Map<string, { value: unknown; dependsOn: string[] }>();

  public registerClaim(claim: KnowledgeClaim): Ref {
    if (!claim.ref.revision || claim.ref.revision.startsWith("auto")) {
      claim.ref.revision = computeContentRevision(claim);
    }
    // Fail-closed schema & epistemic governance rules:
    // 1. Hypothesis claims MUST NEVER be admitted as established truth.
    if (claim.epistemic_kind === "hypothesis" && claim.admission === "admitted") {
      throw new Error(
        `Epistemic governance violation: hypothesis claim '${claim.ref.id}' cannot have admission='admitted' (must be 'quarantined' or 'candidate').`
      );
    }
    // 2. Formal theorems require formal_statement, formal_theory, and a checked proof.
    if (claim.epistemic_kind === "formal_theorem" && claim.admission === "admitted") {
      if (!claim.formal_statement || !claim.formal_theory) {
        throw new Error(
          `Formal theorem '${claim.ref.id}' requires non-empty formal_statement and formal_theory for admission.`
        );
      }
      const hasCheckedProof = claim.evidence.some(
        (e) => e.kind === "proof" && e.status === "checked"
      );
      if (!hasCheckedProof) {
        throw new Error(
          `Formal theorem '${claim.ref.id}' requires checked proof evidence for admission.`
        );
      }
    }
    this.claims.set(claim.ref.id, claim);
    return claim.ref;
  }

  public getClaim(id: string): KnowledgeClaim | undefined {
    return this.claims.get(id);
  }

  public listClaims(filter?: { admission?: AdmissionStatus; epistemicKind?: EpistemicKind }): KnowledgeClaim[] {
    return Array.from(this.claims.values()).filter((c) => {
      if (filter?.admission && c.admission !== filter.admission) return false;
      if (filter?.epistemicKind && c.epistemic_kind !== filter.epistemicKind) return false;
      return true;
    });
  }

  public searchClaims(query: string): KnowledgeClaim[] {
    const terms = query
      .toLowerCase()
      .replace(/[^a-z0-9_.\s-]/g, " ")
      .split(/\s+/)
      .filter((t) => t.length >= 3);
    if (terms.length === 0) return [];
    const scored: Array<{ claim: KnowledgeClaim; score: number }> = [];
    for (const c of this.claims.values()) {
      const hay = `${c.ref.id} ${c.title} ${c.statement} ${c.scope.context}`.toLowerCase();
      let hits = 0;
      for (const t of terms) {
        if (hay.includes(t)) hits++;
      }
      if (hits > 0) {
        scored.push({ claim: c, score: hits / terms.length });
      }
    }
    scored.sort((a, b) => b.score - a.score);
    return scored.map((s) => s.claim);
  }

  public cacheMaterialized(key: string, value: unknown, dependsOn: string[]): void {
    this.materializationCache.set(key, { value, dependsOn });
  }

  public getCachedMaterialized(key: string): unknown | undefined {
    return this.materializationCache.get(key)?.value;
  }

  /**
   * Dependency-directed revocation cascade:
   * Revokes `rootId`, quarantines all downstream claims/operators/bridges
   * whose dependency closure reaches `rootId`, and purges stale cache entries.
   */
  public revokeClaim(
    rootId: string,
    reason: string,
    definitionGraph?: DefinitionGraph
  ): RevocationReport {
    const root = this.claims.get(rootId);
    if (root) {
      root.admission = "revoked";
      root.evidence.push({
        kind: "counterexample",
        locator: `revocation:${new Date().toISOString()}`,
        status: "checked",
        notes: reason,
      });
    }

    const poisoned = new Set<string>([rootId]);
    const affectedClaims: string[] = [];
    let changed = true;
    while (changed) {
      changed = false;
      for (const c of this.claims.values()) {
        if (poisoned.has(c.ref.id)) continue;
        if (c.dependencies.some((d) => poisoned.has(d.id))) {
          if (c.admission === "admitted" || c.admission === "candidate") {
            c.admission = "quarantined";
          }
          poisoned.add(c.ref.id);
          affectedClaims.push(c.ref.id);
          changed = true;
        }
      }
    }

    const affectedOperators: string[] = [];
    const affectedBridges: string[] = [];
    if (definitionGraph) {
      for (const op of definitionGraph.listAdmittedOperators()) {
        if (op.contract.dependencies.some((d) => poisoned.has(d.id))) {
          definitionGraph.setAdmissionStatus(op.contract.ref.id, "quarantined");
          poisoned.add(op.contract.ref.id);
          affectedOperators.push(op.contract.ref.id);
        }
      }
      for (const br of definitionGraph.listAdmittedBridges()) {
        if (
          br.contract.dependencies.some((d) => poisoned.has(d.id)) ||
          poisoned.has(br.contract.source_model.id) ||
          poisoned.has(br.contract.target_model.id)
        ) {
          definitionGraph.setAdmissionStatus(br.contract.ref.id, "quarantined");
          poisoned.add(br.contract.ref.id);
          affectedBridges.push(br.contract.ref.id);
        }
      }
    }

    let invalidatedCacheEntries = 0;
    for (const [key, entry] of Array.from(this.materializationCache.entries())) {
      if (entry.dependsOn.some((id) => poisoned.has(id))) {
        this.materializationCache.delete(key);
        invalidatedCacheEntries++;
      }
    }

    return {
      revokedRootId: rootId,
      reason,
      affectedClaims,
      affectedOperators,
      affectedBridges,
      invalidatedCacheEntries,
    };
  }
}

// ============================================================================
// 3. BeliefWorldGraph (Session Working State, Task Frame, Document Facts, Oracle Filter)
// ============================================================================

export type SlotProvenance =
  | "user_explicit"
  | "document_extracted"
  | "estimated_prior"
  | "missing";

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
  tables: Array<{ title: string; rows: string[][] }>;
  cleanExcerpt: string;
  ingestedAtTurn: number;
}

const ORACLE_KEY_PATTERN = /^(?:oracle_|_oracle|_hidden|__evaluator|reward_fn|ground_truth|secret_)/i;

export class BeliefWorldGraph {
  public readonly sessionId: string;
  public turnIndex = 0;
  private policyVisibleWorld: Record<string, unknown> = {};
  private oracleKeysBlocked: string[] = [];
  private activeTaskFrame: WorkingTaskFrame | null = null;
  private documents: ExtractedDocumentRecord[] = [];
  private beliefs = new Map<string, { value: unknown; source: string; turn: number }>();

  constructor(sessionId: string) {
    this.sessionId = sessionId;
  }

  /**
   * Enforces strict observation boundary: evaluator/simulator oracle state
   * is stripped before reaching any planner, controller, or operator!
   */
  public ingestWorldState(rawWorld: Record<string, unknown>): Record<string, unknown> {
    const clean = this.stripOracleFields(rawWorld, "") as Record<string, unknown>;
    this.policyVisibleWorld = clean;
    return clean;
  }

  private stripOracleFields(obj: unknown, pathPrefix: string): unknown {
    if (obj === null || typeof obj !== "object") return obj;
    if (Array.isArray(obj)) {
      return obj.map((item, idx) => this.stripOracleFields(item, `${pathPrefix}[${idx}]`));
    }
    const out: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(obj as Record<string, unknown>)) {
      if (ORACLE_KEY_PATTERN.test(k)) {
        this.oracleKeysBlocked.push(pathPrefix ? `${pathPrefix}.${k}` : k);
        continue;
      }
      out[k] = this.stripOracleFields(v, pathPrefix ? `${pathPrefix}.${k}` : k);
    }
    return out;
  }

  public getPolicyVisibleWorld(): Record<string, unknown> {
    return this.policyVisibleWorld;
  }

  public getBlockedOracleKeys(): string[] {
    return [...this.oracleKeysBlocked];
  }

  public setActiveTaskFrame(frame: WorkingTaskFrame): void {
    this.activeTaskFrame = frame;
  }

  public getActiveTaskFrame(): WorkingTaskFrame | null {
    return this.activeTaskFrame;
  }

  public clearActiveTaskFrame(): void {
    this.activeTaskFrame = null;
  }

  public addExtractedDocument(doc: ExtractedDocumentRecord): void {
    // Replace same-named document if re-uploaded in the same session
    this.documents = this.documents.filter((d) => d.fileName !== doc.fileName);
    this.documents.push(doc);
  }

  public getExtractedDocuments(): ExtractedDocumentRecord[] {
    return [...this.documents];
  }

  public getLatestDocument(): ExtractedDocumentRecord | null {
    return this.documents.length > 0 ? this.documents[this.documents.length - 1] : null;
  }

  public setBelief(key: string, value: unknown, source: string, _confidence?: number): void {
    this.beliefs.set(key, { value, source, turn: this.turnIndex });
  }

  public getBelief(key: string): unknown {
    return this.beliefs.get(key)?.value;
  }

  public exportBeliefs(): Array<[string, { value: unknown; source: string; turn: number }]> {
    return JSON.parse(JSON.stringify(Array.from(this.beliefs.entries())));
  }

  public restoreBeliefs(entries: Array<[string, unknown]>): void {
    this.beliefs.clear();
    for (const [k, raw] of entries) {
      if (raw && typeof raw === "object" && "value" in (raw as Record<string, unknown>)) {
        const rec = raw as { value: unknown; source?: string; turn?: number };
        this.beliefs.set(k, {
          value: rec.value,
          source: rec.source ?? "snapshot_restore",
          turn: rec.turn ?? this.turnIndex,
        });
      } else {
        this.beliefs.set(k, { value: raw, source: "snapshot_restore", turn: this.turnIndex });
      }
    }
  }
}

// ============================================================================
// 4. ExecutionGraph (Budgeted Fail-Closed Typed Plan Executor)
// ============================================================================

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

export class ExecutionGraph {
  private readonly definitionGraph: DefinitionGraph;
  private readonly claimGraph: ClaimGraph;

  constructor(definitionGraph: DefinitionGraph, claimGraph: ClaimGraph) {
    this.definitionGraph = definitionGraph;
    this.claimGraph = claimGraph;
  }

  /**
   * Executes a single admitted operator or cross-resolution bridge fail-closed.
   */
  public executeSingle(
    targetId: string,
    rawInputs: Record<string, unknown>,
    beliefGraph: BeliefWorldGraph,
    budget: BudgetSpec = { wall_ms: 2000, max_steps: 8, max_tool_calls: 4 }
  ): PlanExecutionResult {
    return this.executeSequence([targetId], rawInputs, beliefGraph, budget);
  }

  /**
   * Executes a multi-step typed pipeline `op_1 -> op_2 -> ... -> op_k`,
   * threading outputs of earlier steps into inputs of downstream steps,
   * enforcing budgets, dimensional checks, bridge guards, and independent verifiers.
   */
  public executeSequence(
    planIds: string[],
    initialInputs: Record<string, unknown>,
    beliefGraph: BeliefWorldGraph,
    budget: BudgetSpec = { wall_ms: 2500, max_steps: 10, max_tool_calls: 6 }
  ): PlanExecutionResult {
    const tStart = performance.now();
    let totalCost = emptyCostBreakdown();
    const steps: ExecutionStepRecord[] = [];
    const workingInputs: Record<string, unknown> = { ...initialInputs };

    if (planIds.length === 0) {
      return {
        finalOutcome: {
          status: "unknown",
          summary: "Empty execution plan: no admitted operator selected.",
          epistemic_kind: "contextual",
          provenance_mode: "abstained_unknown",
          confidence: null,
          evidence: [],
          verified: false,
          cost: totalCost,
        },
        steps,
        totalCost,
      };
    }

    if (planIds.length > budget.max_steps) {
      return {
        finalOutcome: {
          status: "out_of_budget",
          summary: `Plan length ${planIds.length} exceeds budget.max_steps=${budget.max_steps}.`,
          epistemic_kind: "contextual",
          provenance_mode: "abstained_unknown",
          confidence: null,
          evidence: [],
          verified: false,
          cost: totalCost,
        },
        steps,
        totalCost,
      };
    }

    let lastOutcome: Outcome<Record<string, unknown>> | null = null;

    for (let i = 0; i < planIds.length; i++) {
      const elapsed = performance.now() - tStart;
      if (elapsed > budget.wall_ms) {
        const outOfBudget: Outcome<Record<string, unknown>> = {
          status: "out_of_budget",
          summary: `Execution exceeded wall_ms budget (${elapsed.toFixed(1)} ms > ${budget.wall_ms} ms) before step ${i + 1}.`,
          epistemic_kind: "contextual",
          provenance_mode: "abstained_unknown",
          confidence: null,
          evidence: [],
          verified: false,
          cost: totalCost,
        };
        return { finalOutcome: outOfBudget, steps, totalCost };
      }

      const targetId = planIds[i];
      const bridge = this.definitionGraph.getBridge(targetId);
      let op: RegisteredOperator | undefined;
      let bridgeEval: BridgeGuardEvaluation | undefined;
      let refinedToReference = false;
      let bridgeRefUsed: Ref | null = null;
      let refinedFromBridgeRef: Ref | null = null;

      if (bridge) {
        if (bridge.contract.admission !== "admitted") {
          const denied: Outcome<Record<string, unknown>> = {
            status: "denied",
            summary: `Bridge '${targetId}' is not admitted (current status: ${bridge.contract.admission}). Fail-closed refusal.`,
            epistemic_kind: "contextual",
            provenance_mode: "abstained_unknown",
            confidence: null,
            evidence: bridge.contract.evidence,
            verified: false,
            cost: emptyCostBreakdown(),
          };
          steps.push({
            stepIndex: i,
            targetId,
            targetKind: "bridge",
            executedOperatorId: targetId,
            outcome: denied,
          });
          return { finalOutcome: denied, steps, totalCost };
        }

        // First validate dimensional compatibility against source/target ports before guard
        const refOp = this.definitionGraph.getOperator(bridge.contract.source_model.id);
        const fastOp = this.definitionGraph.getOperator(bridge.contract.target_model.id);
        const portCheckOp = refOp ?? fastOp;
        let parsedQuantities: Record<string, Quantity> = {};
        if (portCheckOp) {
          const portValidation = this.validateAndBindPorts(portCheckOp, workingInputs);
          if (portValidation.invalidOutcome) {
            steps.push({
              stepIndex: i,
              targetId,
              targetKind: "bridge",
              executedOperatorId: portCheckOp.contract.ref.id,
              outcome: portValidation.invalidOutcome,
            });
            totalCost = addCosts(totalCost, portValidation.invalidOutcome.cost);
            return { finalOutcome: portValidation.invalidOutcome, steps, totalCost };
          }
          parsedQuantities = portValidation.quantities;
        }

        bridgeEval = bridge.evaluateGuard(workingInputs, parsedQuantities);
        if (bridgeEval.withinGuard && fastOp && fastOp.contract.admission === "admitted") {
          op = fastOp;
          bridgeRefUsed = bridge.contract.ref;
          if (bridgeEval.projectedInputs) {
            Object.assign(workingInputs, bridgeEval.projectedInputs);
          }
        } else if (refOp && refOp.contract.admission === "admitted") {
          // Guard failed -> AUTOMATIC FAIL-SAFE REFINEMENT to high-fidelity source_model!
          op = refOp;
          refinedToReference = true;
          refinedFromBridgeRef = bridge.contract.ref;
        } else {
          const guardFail: Outcome<Record<string, unknown>> = {
            status: "unknown",
            summary: `Bridge '${targetId}' guard failed (${bridgeEval.reason}) and no admitted reference solver '${bridge.contract.source_model.id}' is available.`,
            epistemic_kind: "conditional_model",
            provenance_mode: "abstained_unknown",
            confidence: null,
            violations: [bridgeEval.reason],
            evidence: bridge.contract.evidence,
            verified: false,
            cost: emptyCostBreakdown(),
          };
          steps.push({
            stepIndex: i,
            targetId,
            targetKind: "bridge",
            executedOperatorId: bridge.contract.source_model.id,
            bridgeEvaluation: bridgeEval,
            outcome: guardFail,
          });
          return { finalOutcome: guardFail, steps, totalCost };
        }
      } else {
        op = this.definitionGraph.getOperator(targetId);
      }

      if (!op) {
        const missingOp: Outcome<Record<string, unknown>> = {
          status: "failed",
          summary: `Operator or bridge '${targetId}' is not registered in DefinitionGraph.`,
          epistemic_kind: "contextual",
          provenance_mode: "abstained_unknown",
          confidence: null,
          evidence: [],
          verified: false,
          cost: emptyCostBreakdown(),
        };
        return { finalOutcome: missingOp, steps, totalCost };
      }

      if (op.contract.admission !== "admitted") {
        const denied: Outcome<Record<string, unknown>> = {
          status: "denied",
          summary: `Operator '${op.contract.ref.id}' cannot execute because its admission status is '${op.contract.admission}'.`,
          epistemic_kind: "contextual",
          provenance_mode: "abstained_unknown",
          confidence: null,
          evidence: op.contract.evidence,
          verified: false,
          cost: emptyCostBreakdown(),
        };
        steps.push({
          stepIndex: i,
          targetId,
          targetKind: bridge ? "bridge" : "operator",
          executedOperatorId: op.contract.ref.id,
          outcome: denied,
        });
        return { finalOutcome: denied, steps, totalCost };
      }

      // Port binding & fail-closed dimensional / missing-premise checking
      const portBind = this.validateAndBindPorts(op, workingInputs);
      if (portBind.invalidOutcome) {
        steps.push({
          stepIndex: i,
          targetId,
          targetKind: bridge ? "bridge" : "operator",
          executedOperatorId: op.contract.ref.id,
          bridgeEvaluation: bridgeEval,
          refinedToReference,
          outcome: portBind.invalidOutcome,
        });
        totalCost = addCosts(totalCost, portBind.invalidOutcome.cost);
        return { finalOutcome: portBind.invalidOutcome, steps, totalCost };
      }

      const tSolve0 = performance.now();
      const ctx: OperatorExecutionContext = {
        inputs: workingInputs,
        quantities: portBind.quantities,
        beliefGraph,
        claimGraph: this.claimGraph,
        definitionGraph: this.definitionGraph,
        budget,
      };

      let outcome: Outcome<Record<string, unknown>>;
      try {
        outcome = op.execute(ctx);
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        outcome = {
          status: err instanceof DimensionalMismatchError ? "invalid" : "failed",
          summary: `Operator '${op.contract.ref.id}' threw error: ${msg}`,
          epistemic_kind: "contextual",
          provenance_mode: "abstained_unknown",
          confidence: null,
          violations: [msg],
          evidence: [],
          verified: false,
          cost: emptyCostBreakdown(),
        };
      }
      const solverMs = performance.now() - tSolve0;

      // Independent FAIL-CLOSED verification whenever outcome claims status === "ok"!
      let verifierMs = 0;
      if (outcome.status === "ok" && outcome.value) {
        const tVer0 = performance.now();
        const ver = op.verifyIndependent(workingInputs, outcome.value, ctx);
        verifierMs = performance.now() - tVer0;
        if (!ver.ok) {
          outcome = {
            ...outcome,
            status: "failed",
            verified: false,
            verifier_name: ver.verifierName,
            summary: `Fail-closed independent verifier '${ver.verifierName}' rejected output of '${op.contract.ref.id}': ${ver.detail}`,
            violations: [...(outcome.violations ?? []), ver.detail],
          };
        } else {
          outcome = {
            ...outcome,
            verified: true,
            verifier_name: ver.verifierName,
            bridge_used: bridgeRefUsed,
            refined_from_bridge: refinedFromBridgeRef,
            evidence: [
              ...outcome.evidence,
              {
                kind: op.verificationRequirement === "formal_proof" ? "proof" : "test",
                locator: `verifier:${ver.verifierName}@${op.contract.ref.id}`,
                status: "checked",
                checker: ver.verifierName,
                notes: bridgeEval
                  ? refinedToReference
                    ? `Refined from bridge (${bridgeEval.reason}); ${ver.detail}`
                    : `Bridge guard passed (${bridgeEval.reason}); ${ver.detail}`
                  : ver.detail,
              },
            ],
          };
          if (op.contract.ref.id.startsWith("induced.")) {
            outcome.provenance_mode = "induced_abstraction";
          }
        }
      }

      const stepWallMs = solverMs + verifierMs;
      outcome.cost = addCosts(outcome.cost, {
        wall_ms: stepWallMs,
        solver_ms: solverMs,
        verifier_ms: verifierMs,
      });
      totalCost = addCosts(totalCost, outcome.cost);

      steps.push({
        stepIndex: i,
        targetId,
        targetKind: bridge ? "bridge" : "operator",
        executedOperatorId: op.contract.ref.id,
        bridgeEvaluation: bridgeEval,
        refinedToReference,
        outcome,
      });

      lastOutcome = outcome;
      if (outcome.status !== "ok") {
        // Fail-closed halt on invalid, unknown, denied, failed, out_of_budget
        return { finalOutcome: outcome, steps, totalCost };
      }

      // Thread step outputs into workingInputs for downstream steps in composition
      if (outcome.value) {
        Object.assign(workingInputs, outcome.value);
      }
    }

    totalCost.wall_ms = Math.max(totalCost.wall_ms, performance.now() - tStart);
    const finalOut = lastOutcome!;
    finalOut.cost = totalCost;
    return { finalOutcome: finalOut, steps, totalCost };
  }

  private validateAndBindPorts(
    op: RegisteredOperator,
    inputs: Record<string, unknown>
  ): {
    quantities: Record<string, Quantity>;
    invalidOutcome?: Outcome<Record<string, unknown>>;
  } {
    const quantities: Record<string, Quantity> = {};
    const missing: string[] = [];

    for (const reqName of op.requiredInputs) {
      if (inputs[reqName] === undefined || inputs[reqName] === null || inputs[reqName] === "") {
        missing.push(reqName);
      }
    }

    // Even before returning missing premises, validate any PROVIDED quantities so unit errors fail closed immediately!
    for (const port of op.contract.input) {
      const rawVal = inputs[port.name];
      if (rawVal === undefined || rawVal === null || rawVal === "") continue;
      if (port.type.startsWith("Quantity[") && port.unit) {
        try {
          const q = parseQuantity(rawVal as string | number | Quantity, port.unit);
          quantities[port.name] = q;
        } catch (err) {
          const msg = err instanceof Error ? err.message : String(err);
          return {
            quantities,
            invalidOutcome: {
              status: "invalid",
              summary: `Invalid unit or quantity for parameter '${port.name}' of '${op.contract.ref.id}': ${msg}`,
              epistemic_kind: "contextual",
              provenance_mode: "abstained_unknown",
              confidence: null,
              violations: [msg],
              evidence: [],
              verified: true,
              verifier_name: "dimensional_port_checker",
              cost: emptyCostBreakdown(),
            },
          };
        }
      }
    }

    if (missing.length > 0) {
      return {
        quantities,
        invalidOutcome: {
          status: "unknown",
          summary: `Cannot execute '${op.contract.ref.id}': missing required input parameter(s): ${missing.join(", ")}.`,
          epistemic_kind: "conditional_model",
          provenance_mode: "abstained_unknown",
          confidence: null,
          missing_premises: missing,
          evidence: [],
          verified: true,
          verifier_name: "precondition_port_checker",
          cost: emptyCostBreakdown(),
        },
      };
    }

    return { quantities };
  }
}
