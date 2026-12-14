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
import {
  extractTypedBindingsFromPrompt,
  scoreCandidatesByTypedSignature,
  StructuralCognitiveRuntime,
  type ControllerStateView,
} from "./cognitive-controller.js";
import type {
  KnowledgePack,
  PlanExecutionResult,
} from "./four-graphs.js";
import { groundAffordancesAndRoles } from "./role-grounder.js";
import {
  type BudgetSpec,
  type CostBreakdown,
  emptyCostBreakdown,
  type Outcome,
  type ProvenanceMode,
} from "./types-and-units.js";

export interface PackOpenPolicy {
  offlineOnly?: boolean;
  includeHeldOutSciencePack?: boolean;
  externalScorer?: ConstructorParameters<typeof StructuralCognitiveRuntime>[0] extends infer O
    ? O extends { externalScorer?: infer S }
      ? S
      : never
    : never;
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
  document?: { fileName: string; content: string; mimeType?: string };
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

let _packCounter = 0;
let _sessCounter = 0;

export function openPack(
  customPacks?: KnowledgePack[],
  policy: PackOpenPolicy = {}
): PackHandle {
  const offlineOnly = policy.offlineOnly ?? true;
  const runtime = new StructuralCognitiveRuntime({
    includeHeldOutPack: policy.includeHeldOutSciencePack ?? false,
    // In strict offlineOnly mode, refuse remote HTTP scorers unless an explicit in-process scorer is supplied
    externalScorer: offlineOnly ? undefined : policy.externalScorer,
  });

  if (customPacks && customPacks.length > 0) {
    for (const pk of customPacks) {
      runtime.registerPack(pk);
    }
  }

  _packCounter += 1;
  return {
    packHandleId: `pack-handle-${_packCounter}`,
    offlineOnly,
    runtime,
    packIds: runtime.definitionGraph.listPacks().map((p) => p.packId),
    admittedOperatorCount: runtime.definitionGraph.listAdmittedOperators().length,
    admittedBridgeCount: runtime.definitionGraph.listAdmittedBridges().length,
    libraryBytes: runtime.definitionGraph.serializedLibraryBytes(),
  };
}

export function openSession(
  packHandle: PackHandle,
  permissions: SessionPermissions = {},
  seed = 1337
): SessionHandle {
  _sessCounter += 1;
  const sessionId = `struct-sess-${seed}-${_sessCounter}`;
  packHandle.runtime.getSessionBeliefGraph(sessionId);
  return {
    sessionId,
    packHandle,
    permissions: {
      allowToolSubprocesses: permissions.allowToolSubprocesses ?? true,
      allowUiMutations: permissions.allowUiMutations ?? true,
      allowedDomains: permissions.allowedDomains ?? "*",
      maxWallMs: permissions.maxWallMs ?? 2500,
    },
    seed,
    sequenceNumber: 0,
    lastCost: emptyCostBreakdown(),
  };
}

export function observe(
  session: SessionHandle,
  obs: TypedObservation
): GraphDelta {
  const bg = session.packHandle.runtime.getSessionBeliefGraph(session.sessionId);
  session.sequenceNumber += 1;
  const addedBeliefKeys: string[] = [];
  let ingestedDocumentTitle: string | null = null;

  if (obs.worldState) {
    bg.ingestWorldState(obs.worldState);
  }
  if (obs.beliefs) {
    for (const [k, v] of Object.entries(obs.beliefs)) {
      bg.setBelief(k, v, "sdk_observe");
      addedBeliefKeys.push(k);
    }
  }
  if (obs.document) {
    const res = session.packHandle.runtime.executionGraph.executeSingle(
      "document.html_structured_extract",
      { file_name: obs.document.fileName, content: obs.document.content },
      bg
    );
    if (res.finalOutcome.status === "ok" && res.finalOutcome.value) {
      const rec = res.finalOutcome.value.extracted_document as { title?: string } | undefined;
      ingestedDocumentTitle = rec?.title ?? obs.document.fileName;
    }
  }

  return {
    sequenceNumber: session.sequenceNumber,
    sessionId: session.sessionId,
    addedBeliefKeys,
    ingestedDocumentTitle,
    blockedOracleKeys: bg.getBlockedOracleKeys(),
    visibleWorldKeys: Object.keys(bg.getPolicyVisibleWorld()),
  };
}

export function propose(
  session: SessionHandle,
  goalPrompt: string,
  explicitBindings: Record<string, unknown> = {}
): ProposedPlan {
  const rt = session.packHandle.runtime;
  const bg = rt.getSessionBeliefGraph(session.sessionId);

  // Quarantined hypothesis gate
  const matchedHyp = (goalPrompt.length >= 4 ? rt.claimGraph.searchClaims(goalPrompt) : []).filter(
    (c) =>
      c.admission === "quarantined" &&
      ((/poincar[eé]/i.test(goalPrompt) && /electromagn|maxwell|sphere|cosmolog|space/i.test(goalPrompt) && c.ref.id.includes("poincare")) ||
        (/(?:riemann\s+hypothesis|\brh\b)/i.test(goalPrompt) && /(?:prove|proof|chebyshev|lcm|solved|true)/i.test(goalPrompt) && c.ref.id.includes("rh")))
  );
  if (matchedHyp.length > 0) {
    return {
      status: "unknown",
      selectedOperatorIds: [],
      bindings: {},
      topEnergyCompat: null,
      epistemicUncertainty: 0.96,
      reason: `Goal invokes quarantined unproved hypothesis '${matchedHyp[0].ref.id}'.`,
    };
  }

  const ext = extractTypedBindingsFromPrompt(goalPrompt);
  const gr = groundAffordancesAndRoles(goalPrompt, ext.bindings);
  const bindings: Record<string, unknown> = { ...gr.bindings, ...explicitBindings };
  const allSignals = [...new Set([...ext.domainSignals, ...gr.inferredDomainSignals])];

  const cards = rt.definitionGraph.toControllerCards();
  const stateView: ControllerStateView = {
    prompt: goalPrompt,
    hasActiveTaskFrame: Boolean(bg.getActiveTaskFrame()),
    activeTaskGoal: bg.getActiveTaskFrame()?.activeGoal ?? null,
    activeTargetOperatorId: bg.getActiveTaskFrame()?.targetOperatorId ?? null,
    hasUploadedDocument: Boolean(bg.getLatestDocument()),
    latestDocumentDomain: bg.getLatestDocument()?.domainHint ?? null,
    hasUiControls: Array.isArray(bg.getPolicyVisibleWorld().controls),
    detectedUnitTokens: ext.detectedUnits,
    boundKeys: Object.keys(bindings),
    isContinuationTrigger: false,
  };

  const scores = scoreCandidatesByTypedSignature(stateView, bindings, cards);
  if (scores.length === 0) {
    return {
      status: "unknown",
      selectedOperatorIds: [],
      bindings,
      topEnergyCompat: null,
      epistemicUncertainty: 1.0,
      reason: "No admitted candidate operators in DefinitionGraph.",
    };
  }

  let selectedId = scores[0].candidateId;
  const signalMap: Array<[string, string]> = [
    ["pendulum", "mechanics.bridge.pendulum.linearized"],
    ["acoustics", "acoustics.bridge.thin_tube_approximation"],
    ["thermodynamics.phase", "thermodynamics.phase.immersion_and_calorimetry"],
    ["cs.complexity", "cs.complexity.circuit_depth_and_carry_analysis"],
    ["decision.triage", "decision.triage.multi_criteria_matrix"],
    ["engineering.power", "engineering.power.battery_runtime"],
    ["engineering.signal", "engineering.signal.adc_bandwidth_storage"],
    ["finance.unit_economics", "finance.unit_economics.cohort_margin"],
    ["software.debug", "software.debug.code_bug_doctor"],
    ["physics.paradox", "physics.paradox.premise_and_domain_guard"],
    ["chemistry.reaction", "chemistry.reaction.balance_and_conservation"],
    ["biology.kinetics", "biology.kinetics.enzyme_and_compartment_dynamics"],
    ["software.patch", "software.patch.synthesize_and_verify"],
    ["science.experiment", "science.experiment.discriminating_design"],
    ["logic.sat", "logic.sat.dpll_and_unsat_core"],
    ["probability.bayes", "probability.bayes.diagnostic_and_updating"],
    ["robotics.kinematics", "robotics.kinematics.planar_ik_and_jacobian"],
    ["control.lti", "control.lti.pid_routh_hurwitz_stability"],
    ["finance.modeling", "finance.venture_model_synthesizer"],
  ];
  for (const [sig, target] of signalMap) {
    if (allSignals.includes(sig)) {
      const exists = rt.definitionGraph.getOperator(target) ?? rt.definitionGraph.getBridge(target);
      if (exists?.contract.admission === "admitted") {
        selectedId = target;
        break;
      }
    }
  }

  const top = scores.find((s) => s.candidateId === selectedId) ?? scores[0];
  if (top.energyCompat > rt.calibratedEnergyThreshold && allSignals.length === 0 && Object.keys(explicitBindings).length === 0) {
    return {
      status: "unknown",
      selectedOperatorIds: [],
      bindings,
      topEnergyCompat: top.energyCompat,
      epistemicUncertainty: top.epistemicUncertainty,
      reason: `Best candidate '${top.candidateId}' exceeded calibrated energy threshold (${top.energyCompat} > ${rt.calibratedEnergyThreshold}).`,
    };
  }

  return {
    status: "ready",
    selectedOperatorIds: [selectedId],
    bindings,
    topEnergyCompat: top.energyCompat,
    epistemicUncertainty: top.epistemicUncertainty,
  };
}

export function execute(
  session: SessionHandle,
  plan: ProposedPlan,
  budget?: BudgetSpec
): SessionExecutionRecord {
  const rt = session.packHandle.runtime;
  const bg = rt.getSessionBeliefGraph(session.sessionId);
  const effBudget: BudgetSpec = budget ?? {
    wall_ms: session.permissions.maxWallMs,
    max_steps: 8,
    max_tool_calls: session.permissions.allowToolSubprocesses ? 4 : 0,
  };

  if (plan.status !== "ready" || plan.selectedOperatorIds.length === 0) {
    return {
      sessionId: session.sessionId,
      plan,
      mode: "denied_or_abstained",
      outcome: {
        status: plan.status === "denied" ? "denied" : "unknown",
        summary: plan.reason ?? "Plan is not executable.",
        epistemic_kind: "contextual",
        provenance_mode: "abstained_unknown",
        confidence: null,
        evidence: [],
        verified: true,
        cost: emptyCostBreakdown(),
      },
    };
  }

  // Enforce session capability & domain permissions BEFORE executing any operator!
  for (const opId of plan.selectedOperatorIds) {
    const op = rt.definitionGraph.getOperator(opId);
    const br = rt.definitionGraph.getBridge(opId);
    const dom = op?.domain ?? br?.domain ?? "";
    if (
      session.permissions.allowedDomains !== "*" &&
      !session.permissions.allowedDomains.some((a) => dom === a || dom.startsWith(`${a}.`))
    ) {
      return {
        sessionId: session.sessionId,
        plan,
        mode: "denied_or_abstained",
        outcome: {
          status: "denied",
          summary: `Permission denied: domain '${dom}' is not in session allowedDomains.`,
          epistemic_kind: "contextual",
          provenance_mode: "abstained_unknown",
          confidence: null,
          violations: ["domain_permission_denied"],
          evidence: [],
          verified: true,
          cost: emptyCostBreakdown(),
        },
      };
    }
    if (op && op.contract.implementation.kind === "tool") {
      if (dom === "computer.workflow" && !session.permissions.allowUiMutations) {
        return {
          sessionId: session.sessionId,
          plan,
          mode: "denied_or_abstained",
          outcome: {
            status: "denied",
            summary: `Permission denied: UI mutation operator '${opId}' blocked by allowUiMutations=false.`,
            epistemic_kind: "contextual",
            provenance_mode: "abstained_unknown",
            confidence: null,
            violations: ["ui_mutation_permission_denied"],
            evidence: [],
            verified: true,
            cost: emptyCostBreakdown(),
          },
        };
      }
      if (dom !== "computer.workflow" && !session.permissions.allowToolSubprocesses) {
        return {
          sessionId: session.sessionId,
          plan,
          mode: "denied_or_abstained",
          outcome: {
            status: "denied",
            summary: `Permission denied: external tool subprocess '${opId}' blocked by allowToolSubprocesses=false.`,
            epistemic_kind: "contextual",
            provenance_mode: "abstained_unknown",
            confidence: null,
            violations: ["tool_subprocess_permission_denied"],
            evidence: [],
            verified: true,
            cost: emptyCostBreakdown(),
          },
        };
      }
    }
  }

  const trace = rt.executionGraph.executeSequence(
    plan.selectedOperatorIds,
    plan.bindings,
    bg,
    effBudget
  );
  session.lastCost = trace.totalCost;
  session.sequenceNumber += 1;

  if (plan.selectedOperatorIds.length >= 2 && trace.finalOutcome.status === "ok" && trace.finalOutcome.verified) {
    rt.abstractionCompiler.recordVerifiedTrace(
      plan.selectedOperatorIds,
      plan.bindings,
      trace,
      bg.getPolicyVisibleWorld()
    );
  }

  return {
    sessionId: session.sessionId,
    plan,
    outcome: trace.finalOutcome,
    trace,
    mode: session.packHandle.offlineOnly ? "symbolic_verified" : "hybrid_controller",
  };
}

export interface VerificationContract {
  expectedStatus?: Outcome["status"];
  requiredOutputKeys?: string[];
  requireIndependentVerifier?: boolean;
}

export function verify(
  sessionOrExpectedStatus: SessionHandle | Outcome["status"],
  execRecord: SessionExecutionRecord,
  contractOrKeys: VerificationContract | string[] = []
): VerificationReport {
  const expectedStatus: Outcome["status"] =
    typeof sessionOrExpectedStatus === "string"
      ? sessionOrExpectedStatus
      : Array.isArray(contractOrKeys)
        ? "ok"
        : contractOrKeys.expectedStatus ?? "ok";
  const requiredOutputKeys: string[] = Array.isArray(contractOrKeys)
    ? contractOrKeys
    : contractOrKeys.requiredOutputKeys ?? [];
  const requireVerifier =
    Array.isArray(contractOrKeys) || contractOrKeys.requireIndependentVerifier !== false;
  const out = execRecord.outcome;
  const statusMatch = out.status === expectedStatus;
  const val = (out.value ?? {}) as Record<string, unknown>;
  const missingKeys = requiredOutputKeys.filter((k) => val[k] === undefined);
  const violations = [...(out.violations ?? [])];
  if (missingKeys.length > 0) {
    violations.push(`missing_expected_outputs:${missingKeys.join(",")}`);
  }
  const verOk = requireVerifier ? out.verified : true;
  return {
    ok: statusMatch && verOk && missingKeys.length === 0,
    statusMatch,
    independentVerifierPassed: out.verified,
    checkedPostconditions: requiredOutputKeys.filter((k) => val[k] !== undefined),
    provenanceMode: out.provenance_mode,
    violations,
  };
}

export function learn(
  session: SessionHandle,
  maxBreakEvenCalls = 25
): InducedMacroCandidateReport[] {
  return session.packHandle.runtime.runSleepAbstractionPass(maxBreakEvenCalls);
}

export function snapshot(session: SessionHandle): StructuralSessionSnapshot {
  const bg = session.packHandle.runtime.getSessionBeliefGraph(session.sessionId);
  const frame = bg.getActiveTaskFrame();
  return {
    snapshotVersion: "0.1",
    sessionId: session.sessionId,
    sequenceNumber: session.sequenceNumber,
    seed: session.seed,
    policyVisibleWorld: JSON.parse(JSON.stringify(bg.getPolicyVisibleWorld())),
    activeTaskFrame: frame ? JSON.parse(JSON.stringify(frame)) : null,
    beliefEntries: bg.exportBeliefs(),
  };
}

export function restore(
  session: SessionHandle,
  snap: StructuralSessionSnapshot
): void {
  const bg = session.packHandle.runtime.getSessionBeliefGraph(session.sessionId);
  session.sequenceNumber = snap.sequenceNumber;
  // Clear and restore policy-visible world and beliefs deterministically
  const curWorld = bg.getPolicyVisibleWorld();
  for (const k of Object.keys(curWorld)) {
    delete curWorld[k];
  }
  bg.ingestWorldState(JSON.parse(JSON.stringify(snap.policyVisibleWorld)));
  bg.restoreBeliefs(snap.beliefEntries ?? []);
  if (snap.activeTaskFrame) {
    bg.setActiveTaskFrame(JSON.parse(JSON.stringify(snap.activeTaskFrame)));
  } else {
    bg.clearActiveTaskFrame();
  }
}

export function inspect(
  session: SessionHandle,
  refId: string
): ProvenanceInspectionReport {
  const rt = session.packHandle.runtime;
  const op = rt.definitionGraph.getOperator(refId);
  if (op) {
    return {
      found: true,
      refId,
      kind: "operator",
      revision: op.contract.ref.revision,
      admission: op.contract.admission,
      domain: op.domain,
      dependencies: op.contract.dependencies.map((d) => d.id),
      evidenceCount: op.contract.evidence.length,
      measuredSessionCost: session.lastCost,
    };
  }
  const br = rt.definitionGraph.getBridge(refId);
  if (br) {
    return {
      found: true,
      refId,
      kind: "bridge",
      revision: br.contract.ref.revision,
      admission: br.contract.admission,
      domain: br.domain,
      dependencies: br.contract.dependencies.map((d) => d.id),
      evidenceCount: br.contract.evidence.length,
      measuredSessionCost: session.lastCost,
    };
  }
  const cl = rt.claimGraph.getClaim(refId);
  if (cl) {
    return {
      found: true,
      refId,
      kind: "claim",
      revision: cl.ref.revision,
      admission: cl.admission,
      domain: cl.epistemic_kind,
      dependencies: cl.dependencies.map((d) => d.id),
      evidenceCount: cl.evidence.length,
      measuredSessionCost: session.lastCost,
    };
  }
  return {
    found: false,
    refId,
    kind: "unknown",
    revision: null,
    admission: null,
    domain: null,
    dependencies: [],
    evidenceCount: 0,
    measuredSessionCost: session.lastCost,
  };
}
