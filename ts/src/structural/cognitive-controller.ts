/**
 * Compositional Learned & Typed Cognitive Controller (`StructuralCognitiveRuntime`)
 *
 * Generalizes fixed-class routing (`DickCircuitEnergyNet`) into a dynamic compositional
 * controller over `DefinitionGraph` operator/bridge signature cards, `ClaimGraph` epistemic
 * governance, `BeliefWorldGraph` WorkingTaskFrame + DocumentFacts, `ExecutionGraph`
 * fail-closed execution/refinement, and `AbstractionCompiler` Wake-Compile-Sleep induction.
 */

import {
  AbstractionCompiler,
  type InducedMacroCandidateReport,
} from "./abstraction-compiler.js";
import {
  BeliefWorldGraph,
  ClaimGraph,
  DefinitionGraph,
  ExecutionGraph,
  type ControllerCandidateCard,
  type ExtractedDocumentRecord,
  type KnowledgeClaim,
  type KnowledgePack,
  type PlanExecutionResult,
  type RevocationReport,
} from "./four-graphs.js";
import {
  createDefaultTrainingPacks,
  createHeldOutSciencePack,
} from "./packs.js";
import {
  groundAffordancesAndRoles,
  tryResolvePhysicsTaskFrameFollowUp,
} from "./role-grounder.js";
import { SparseOperatorRoutingIndex } from "./sparse-routing-index.js";
import {
  addCosts,
  emptyCostBreakdown,
  type BudgetSpec,
  type CostBreakdown,
  type Outcome,
  type VerificationRequirement,
} from "./types-and-units.js";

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
  energyCompat: number; // Lower energy = stronger semantic & type compatibility
  calibratedProb: number; // Calibrated P(compatible | state, card) in [0, 1]
  expectedInfoGain: number; // [0, 1]
  predictedCostMs: number; // >= 0
  epistemicUncertainty: number; // [0, 1]
  verificationRequirement: VerificationRequirement;
  utilityScore: number;
}

export type ExternalNeuralControllerScorer = (
  state: ControllerStateView,
  cards: ControllerCandidateCard[]
) => Promise<{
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

const CONTINUATION_TRIGGER_RE =
  /^\s*(?:that'?s\s+the\s+data(?:\s+you\s+need)?[\s.,!]*now\s+go|now\s+go|go\s+ahead|use\s+(?:that|this|the\s+(?:deck|file|data|doc|upload))|update\s+(?:it|the\s+model)\s*(?:with\s+(?:that|this))?|run\s+it\s+(?:now|with\s+that)|re-?run(?:\s+it)?|apply\s+(?:that|this)\s+data)\b/i;

/**
 * Extracts typed physical, mathematical, financial, and UI parameter bindings
 * from natural-language prompts without collapsing mismatched units (so fail-closed
 * dimensional checking catches errors such as "length = 5 kg"!).
 */
export function extractTypedBindingsFromPrompt(prompt: string): {
  bindings: Record<string, unknown>;
  detectedUnits: string[];
  domainSignals: string[];
} {
  const bindings: Record<string, unknown> = {};
  const detectedUnits: string[] = [];
  const domainSignals: string[] = [];
  const lower = prompt.toLowerCase();

  const unitTokenRe =
    /\b([+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?)\s*(m\/s\^2|m\/s2|m\/s|km\/h|N\/m|kg\/s|g\/mol|kg\/mol|kOhm|MOhm|Ohm|ohm|Ω|uF|µF|nF|pF|mF|kPa|MPa|Pa|atm|bar|kHz|MHz|Hz|degC|°C|deg|degrees|degree|rad|radians|radian|cm|mm|km|m|kg|mg|g|mol|mmol|L|liter|liters|mL|ms|sec|seconds|second|min|hr|s|K|V|mV|A|mA|F)\b/g;
  let um: RegExpExecArray | null;
  while ((um = unitTokenRe.exec(prompt)) !== null) {
    detectedUnits.push(um[2]);
  }

  // Named parameter pattern helper (captures raw "<number> <unit>" string so port validator checks dimensions!)
  const captureNamedQuantity = (patterns: RegExp[]): string | undefined => {
    for (const re of patterns) {
      const m = prompt.match(re);
      if (m && m[1]) return m[1].trim();
    }
    return undefined;
  };

  // Pendulum / acoustics length
  const lenVal = captureNamedQuantity([
    /\b(?:length|rod|string|wire|\bL)\s*(?:is|=|:|of)?\s*([+-]?\d+(?:\.\d+)?\s*(?:cm|mm|km|m|in|ft|kg|g|s|Hz|N)\b)/i,
    /\b([+-]?\d+(?:\.\d+)?\s*(?:cm|mm|m))\s+(?:long\s+)?(?:simple\s+)?pendulum\b/i,
  ]);
  if (lenVal) {
    if (/\b(?:tube|pipe|resonator|organ|flute|acoustic)\b/i.test(prompt)) {
      bindings.tube_length = lenVal;
    } else if (
      !/\b(?:biot|lumped[-\s]*capacitance|convection|thermal\s+conductivity|reynolds|froude|darcy|poiseuille|focal\s+length|diopter|wavelength|compton|brewster|stokes|hertzian)\b/i.test(
        prompt,
      )
    ) {
      bindings.length = lenVal;
    }
  }

  // Tube length & radius & sound speed for acoustics (held-out pack)
  const tubeLen = captureNamedQuantity([
    /\b(?:tube|pipe|resonator)\s+(?:of\s+)?length\s*(?:is|=|:)?\s*([+-]?\d+(?:\.\d+)?\s*[a-zA-Z^0-9/°]+)/i,
  ]);
  if (tubeLen) bindings.tube_length = tubeLen;

  const tubeRad = captureNamedQuantity([
    /\bradius\s*(?:is|=|:|of|\br\s*=)?\s*([+-]?\d+(?:\.\d+)?\s*[a-zA-Z^0-9/°]+)/i,
  ]);
  if (tubeRad) bindings.tube_radius = tubeRad;

  const soundSpd = captureNamedQuantity([
    /\b(?:sound\s+speed|speed\s+of\s+sound|\bc)\s*(?:is|=|:|of)?\s*([+-]?\d+(?:\.\d+)?\s*(?:m\/s|km\/h|[a-zA-Z/]+))/i,
  ]);
  if (soundSpd) bindings.sound_speed = soundSpd;

  // Gravity
  const gravVal = captureNamedQuantity([
    /\b(?:gravity|\bg)\s*(?:is|=|:|of)?\s*([+-]?\d+(?:\.\d+)?\s*(?:m\/s\^2|m\/s2|[a-zA-Z^0-9/]+))/i,
  ]);
  if (gravVal) bindings.gravity = gravVal;

  // Amplitude / initial angle
  const ampVal = captureNamedQuantity([
    /\b(?:amplitude|angle|theta_?0?|displaced\s+by|released\s+(?:from|at))\s*(?:is|=|:|of)?\s*([+-]?\d+(?:\.\d+)?\s*(?:°|deg|degrees|degree|rad|radians|radian|m|kg))/i,
    /\bat\s+([+-]?\d+(?:\.\d+)?\s*(?:°|deg|degrees|rad|radians))\b/i,
  ]);
  if (ampVal) bindings.amplitude = ampVal;

  // Damping & driving
  const dampPerMass = prompt.match(/\b(?:damping(?:_per_mass)?|gamma)\s*(?:is|=|:|of)?\s*([+-]?\d+(?:\.\d+)?)/i);
  if (dampPerMass) {
    if (/\bspring|stiffness|hooke\b/i.test(prompt)) {
      bindings.damping = `${dampPerMass[1]} kg/s`;
    } else {
      bindings.damping_per_mass = Number(dampPerMass[1]);
    }
  } else if (/\bdamped\s+pendulum\b/i.test(prompt)) {
    bindings.damping_per_mass = 0.25;
  }

  const tolMatch = prompt.match(/\btolerance\s*(?:is|=|:|of|<=?)?\s*([0-9]+(?:\.[0-9]+)?)\s*(%)?/i);
  if (tolMatch) {
    const rawT = Number(tolMatch[1]);
    bindings.tolerance = tolMatch[2] === "%" ? rawT / 100 : rawT;
  }

  // Spring-mass
  const massVal = captureNamedQuantity([
    /\bmass\s*(?:is|=|:|of|\bm\s*=)?\s*([+-]?\d+(?:\.\d+)?\s*(?:kg|g|mg|lb|m|s))/i,
  ]);
  if (massVal) bindings.mass = massVal;

  const stiffVal = captureNamedQuantity([
    /\b(?:stiffness|spring\s+constant|\bk)\s*(?:is|=|:|of)?\s*([+-]?\d+(?:\.\d+)?\s*(?:N\/m|kg|m))/i,
  ]);
  if (stiffVal) bindings.stiffness = stiffVal;

  // RC circuit
  const resVal = captureNamedQuantity([
    /\b(?:resistance|resistor|\bR)\s*(?:is|=|:|of)?\s*([+-]?\d+(?:\.\d+)?\s*(?:kOhm|MOhm|Ohm|ohm|Ω|kohm|kg|m))/i,
  ]);
  if (resVal) bindings.resistance = resVal;

  const capVal = captureNamedQuantity([
    /\b(?:capacitance|capacitor|\bC)\s*(?:is|=|:|of)?\s*([+-]?\d+(?:\.\d+)?\s*(?:uF|µF|nF|pF|mF|F|s|kg))/i,
  ]);
  if (capVal) bindings.capacitance = capVal;

  // Chemistry ideal gas (held-out pack)
  const molVal = captureNamedQuantity([
    /\b(?:moles?|\bn)\s*(?:is|=|:|of)?\s*([+-]?\d+(?:\.\d+)?\s*(?:mmol|mol|kg|m))\b/i,
    /\b([+-]?\d+(?:\.\d+)?\s*(?:mmol|mol))\b/i,
  ]);
  if (molVal) bindings.moles = molVal;

  const tempVal = captureNamedQuantity([
    /\b(?:temperature|\bT)\s*(?:is|=|:|at|of)?\s*([+-]?\d+(?:\.\d+)?\s*(?:K|degC|°C|m|kg))\b/i,
    /\b([+-]?\d+(?:\.\d+)?\s*(?:K|degC|°C))\b/i,
  ]);
  if (tempVal) bindings.temperature = tempVal;

  const volVal = captureNamedQuantity([
    /\b(?:volume|\bV)\s*(?:is|=|:|in|of)?\s*([+-]?\d+(?:\.\d+)?\s*(?:m\^3|L|liter|liters|mL|kg|s))\b/i,
    /\b([+-]?\d+(?:\.\d+)?\s*(?:m\^3|L|liter|liters|mL))\b/i,
  ]);
  if (volVal) bindings.volume = volVal;

  // Domain signals (for structural card alignment when neural daemon is offline)
  if (/\bpendulum\b/.test(lower)) domainSignals.push("pendulum", "physics.mechanics");
  if (/\bspring|oscillator|stiffness\b/.test(lower)) domainSignals.push("spring", "physics.mechanics");
  if (
    !/\b(?:op[-\s]*amp|operational\s+amplifier|rlc|inductor|biot|lumped[-\s]*capacitance|thermal\s+time\s+constant|convection)\b/.test(lower) &&
    (/\bresist(?:or|ance)\b[\s\S]*\bcapacit(?:or|ance)\b|\bcapacit(?:or|ance)\b[\s\S]*\bresist(?:or|ance)\b|\brc\s+(?:circuit|filter|network|low[-\s]*pass|high[-\s]*pass)\b|\bcutoff\s+frequency\b|\btime\s+constant\b/.test(
      lower,
    ))
  ) {
    domainSignals.push("rc", "physics.electronics");
  }
  if (
    !/\b(van\s+der\s+waals|covolume|real[-\s]+gas|peng[-\s]*robinson|redlich[-\s]*kwong|virial)\b/i.test(lower) &&
    /\bideal\s+gas|moles?\b.*\bkelvin|\bpv\s*=\s*nrt|stoichiometr/i.test(lower)
  ) {
    domainSignals.push("ideal_gas", "chemistry.stoichiometry");
  }
  if (
    /\b(?:acoustic\s+(?:pipe|tube|resonator|duct|cavity|waveguide)|(?:pipe|tube)\s+resonator|open\s+pipe|open-open\s+tube|organ\s+pipe|fundamental\s+frequency\s+of\s+a?\s*(?:tube|pipe))\b/i.test(
      lower,
    )
  ) {
    domainSignals.push("acoustics", "acoustics.modal");
  }
  if (
    /\b(?:model\s+(?:my|our|the)\s+financials|financial\s+model|unit\s+economics\s+model|operating\s+model|36-month\s+model|5-year\s+financial|pro\s*forma|p&l\s+model|cash\s*flow\s+model|runway\s+model)\b/i.test(
      lower
    )
  ) {
    domainSignals.push("finance.modeling");
    if (/\bbci|brain|neural|hardware|device|eeg|headset|robotics|asic\b/i.test(lower)) {
      bindings.venture_domain = "bci_hardware_startup";
    } else if (/\bsaas|software\b/i.test(lower)) {
      bindings.venture_domain = "saas_software_startup";
    } else {
      bindings.venture_domain = "technology_venture";
    }
  }

  return { bindings, detectedUnits, domainSignals };
}

/**
 * Pure structural signature-alignment scorer used when PyTorch daemon is offline
 * OR combined with calibrated learned energy scores from `DickCognitiveControllerNet`.
 * Operates strictly over the `ControllerCandidateCard` fields (`domain, title, input_signature, preconditions, postconditions`).
 */
export function scoreCandidatesByTypedSignature(
  state: ControllerStateView,
  bindings: Record<string, unknown>,
  cards: ControllerCandidateCard[]
): ControllerCandidateScore[] {
  const promptTokens = new Set(
    state.prompt
      .toLowerCase()
      .replace(/[^a-z0-9_.\s-]/g, " ")
      .split(/\s+/)
      .filter((t) => t.length >= 2)
  );
  const boundKeys = new Set(Object.keys(bindings));

  const scored: ControllerCandidateScore[] = cards.map((card) => {
    const cardText = `${card.id} ${card.domain} ${card.title} ${card.context} ${card.assumptions.join(" ")} ${card.postconditions.join(" ")}`.toLowerCase();
    const cardTokens = cardText
      .replace(/[^a-z0-9_.\s-]/g, " ")
      .split(/\s+/)
      .filter((t) => t.length >= 3);

    let lexOverlap = 0;
    const seenCardTok = new Set<string>();
    for (const tok of cardTokens) {
      if (seenCardTok.has(tok)) continue;
      seenCardTok.add(tok);
      if (promptTokens.has(tok)) lexOverlap += 1;
    }
    const lexScore = lexOverlap / Math.max(4, Math.sqrt(seenCardTok.size) * 2.0);

    // Typed port signature match: fraction of operator's input ports bound by current bindings!
    let boundMatch = 0;
    for (const port of card.input_signature) {
      if (boundKeys.has(port.name)) boundMatch += 1;
    }
    const portCoverage =
      card.input_signature.length > 0
        ? boundMatch / Math.min(3, card.input_signature.length)
        : 0;

    // Prefer cross-resolution bridge over raw unguarded approximation when both match
    const bridgeBonus = card.kind === "bridge" && portCoverage > 0 ? 0.35 : 0;

    // Task-frame continuation boost
    const continuationBonus =
      state.isContinuationTrigger &&
      state.activeTargetOperatorId &&
      card.id === state.activeTargetOperatorId
        ? 2.2
        : 0;

    // Induced macro bonus when all ports match (saved search passes!)
    const macroBonus = card.is_induced && portCoverage >= 0.66 ? 0.3 : 0;

    const rawLogit =
      -2.2 + 3.4 * lexScore + 2.6 * portCoverage + bridgeBonus + continuationBonus + macroBonus;
    const energyCompat = -rawLogit; // Lower energy = better compatibility
    const calibratedProb = 1 / (1 + Math.exp(energyCompat));
    const expectedInfoGain = Math.min(0.99, Math.max(0.05, 0.35 + 0.45 * calibratedProb + (state.hasUploadedDocument ? 0.15 : 0)));
    const predictedCostMs = card.cost_prior_ms;
    const epistemicUncertainty = Math.max(0.02, Math.min(0.98, 1 - calibratedProb * (0.65 + 0.35 * Math.min(1, portCoverage + (continuationBonus > 0 ? 1 : 0)))));

    // Compositional utility: -E + 1.2 * IG - 0.08 * log(1 + cost) - 0.9 * uncertainty
    const utilityScore =
      -energyCompat +
      1.2 * expectedInfoGain -
      0.08 * Math.log1p(predictedCostMs) -
      0.9 * epistemicUncertainty;

    return {
      candidateId: card.id,
      energyCompat: Number(energyCompat.toFixed(4)),
      calibratedProb: Number(calibratedProb.toFixed(4)),
      expectedInfoGain: Number(expectedInfoGain.toFixed(4)),
      predictedCostMs,
      epistemicUncertainty: Number(epistemicUncertainty.toFixed(4)),
      verificationRequirement: card.verification_requirement,
      utilityScore: Number(utilityScore.toFixed(4)),
    };
  });

  scored.sort((a, b) => b.utilityScore - a.utilityScore);
  return scored;
}

export class StructuralCognitiveRuntime {
  public readonly definitionGraph: DefinitionGraph;
  public readonly claimGraph: ClaimGraph;
  public readonly executionGraph: ExecutionGraph;
  public readonly abstractionCompiler: AbstractionCompiler;
  private sessions = new Map<string, BeliefWorldGraph>();
  private externalScorer: ExternalNeuralControllerScorer | null = null;
  public calibratedEnergyThreshold = -0.15; // Require E_compat <= -0.15 (calibratedProb >= ~0.54) to act

  constructor(options?: {
    includeDefaultPacks?: boolean;
    includeHeldOutPack?: boolean;
    externalScorer?: ExternalNeuralControllerScorer;
  }) {
    this.definitionGraph = new DefinitionGraph();
    this.claimGraph = new ClaimGraph();
    this.executionGraph = new ExecutionGraph(this.definitionGraph, this.claimGraph);
    this.abstractionCompiler = new AbstractionCompiler();
    if (options?.externalScorer) {
      this.externalScorer = options.externalScorer;
    }
    if (options?.includeDefaultPacks !== false) {
      for (const pack of createDefaultTrainingPacks()) {
        this.definitionGraph.registerPack(pack, this.claimGraph);
      }
    }
    if (options?.includeHeldOutPack) {
      this.definitionGraph.registerPack(createHeldOutSciencePack(), this.claimGraph);
    }
  }

  public setExternalNeuralScorer(scorer: ExternalNeuralControllerScorer | null): void {
    this.externalScorer = scorer;
  }

  public registerPack(pack: KnowledgePack): void {
    this.definitionGraph.registerPack(pack, this.claimGraph);
  }

  public getSessionBeliefGraph(sessionId: string): BeliefWorldGraph {
    let bg = this.sessions.get(sessionId);
    if (!bg) {
      bg = new BeliefWorldGraph(sessionId);
      this.sessions.set(sessionId, bg);
    }
    return bg;
  }

  public revokeClaim(claimId: string, reason: string): RevocationReport {
    return this.claimGraph.revokeClaim(claimId, reason, this.definitionGraph);
  }

  public runSleepAbstractionPass(maxBreakEvenCalls = 50): InducedMacroCandidateReport[] {
    return this.abstractionCompiler.compileAndPromote({
      definitionGraph: this.definitionGraph,
      claimGraph: this.claimGraph,
      minSupport: 2,
      maxBreakEvenCalls,
    });
  }

  /**
   * Executes a full Structural Intelligence cognitive turn:
   *  1. Ingests any newly uploaded workspace files cleanly via `document.html_structured_extract`
   *     (stripping `<style>`/`<script>`/`data:*;base64` FIRST!).
   *  2. Checks `ClaimGraph` for quarantined hypothesis queries (never asserting unproved hypotheses as fact!).
   *  3. Scores all admitted operators & bridges dynamically via `DickCognitiveControllerNet` (or typed signature scorer).
   *  4. Resolves WorkingTaskFrame continuations (e.g. `"thats the data you need. now go"` -> grounds active venture model in uploaded deck!).
   *  5. Executes selected operator/bridge sequence fail-closed with independent verification & automatic bridge refinement.
   */
  public async runTurn(params: {
    sessionId: string;
    prompt: string;
    uploadedFiles?: WorkspaceFileInput[];
    rawWorldState?: Record<string, unknown>;
    budget?: BudgetSpec;
    explicitBindings?: Record<string, unknown>;
  }): Promise<StructuralTurnResult> {
    const t0 = performance.now();
    let cost = emptyCostBreakdown();
    const bg = this.getSessionBeliefGraph(params.sessionId);
    bg.turnIndex += 1;

    if (params.rawWorldState) {
      bg.ingestWorldState(params.rawWorldState);
    }

    const prompt = (params.prompt ?? "").trim();
    const workspaceMutations: WorkspaceMutationSpec[] = [];

    // Step 1: Structured ingestion of any uploaded workspace files (base64-safe!)
    let newlyIngestedDoc: ExtractedDocumentRecord | null = null;
    if (params.uploadedFiles && params.uploadedFiles.length > 0) {
      for (const f of params.uploadedFiles) {
        if (!f.content || f.content.length === 0) continue;
        const ingestExec = this.executionGraph.executeSingle(
          "document.html_structured_extract",
          { file_name: f.name, content: f.content, mime_type: f.mimeType },
          bg
        );
        cost = addCosts(cost, ingestExec.totalCost);
        if (ingestExec.finalOutcome.status === "ok" && ingestExec.finalOutcome.value) {
          newlyIngestedDoc = ingestExec.finalOutcome.value
            .extracted_document as ExtractedDocumentRecord;
        }
      }
    }

    // If the turn was purely a file upload with an empty prompt (or simple "here is the file"),
    // summarize the clean structured extraction (zero base64 noise!) and report TaskFrame readiness!
    const activeFrame = bg.getActiveTaskFrame();
    if (newlyIngestedDoc && prompt.length === 0) {
      const factBullets = newlyIngestedDoc.facts
        .slice(0, 8)
        .map((f) => `- \`${f.key}\`: **${f.value}${f.unit ? ` ${f.unit}` : ""}** *(source: ${f.locator})*`)
        .join("\n");
      const frameHint = activeFrame
        ? `\n\nActive task frame **${activeFrame.activeGoal}** (\`${activeFrame.targetArtifactPath ?? activeFrame.targetOperatorId}\`) is ready — say **"go"** to re-materialize it with these extracted figures.`
        : "";
      const summary =
        `Ingested **${newlyIngestedDoc.title}** (\`${newlyIngestedDoc.fileName}\`, ${(newlyIngestedDoc.originalBytes / 1024).toFixed(1)} KB; stripped ${newlyIngestedDoc.strippedBase64Count} embedded base64 assets → ${(newlyIngestedDoc.cleanedChars / 1024).toFixed(1)} KB clean structured text, **${newlyIngestedDoc.facts.length}** cited quantitative metrics):\n\n` +
        (factBullets || `- Clean excerpt: ${newlyIngestedDoc.cleanExcerpt.slice(0, 320)}...`) +
        frameHint;

      cost.wall_ms = performance.now() - t0;
      const out: Outcome<Record<string, unknown>> = {
        status: "ok",
        value: { extracted_document: newlyIngestedDoc },
        summary,
        epistemic_kind: "contextual",
        provenance_mode: "retrieved_knowledge",
        confidence: 0.97,
        evidence: newlyIngestedDoc.facts.slice(0, 5).map((f) => ({
          kind: "source",
          locator: f.locator,
          status: "checked",
        })),
        verified: true,
        verifier_name: "document_hygiene_and_citation_verifier",
        cost,
      };
      return {
        handled: true,
        abstained: false,
        responseText: summary,
        outcome: out,
        selectedPlan: ["document.html_structured_extract"],
        candidateScores: [],
        controllerBackend: "typed_signature_bilinear",
        calibratedEnergyThreshold: this.calibratedEnergyThreshold,
        quarantinedClaimsMatched: [],
        workspaceMutations,
        costBreakdown: cost,
      };
    }

    // Step 2: Check Epistemic Quarantine in ClaimGraph (e.g. Poincare EM ontology, RH equivalence)
    const tRet0 = performance.now();
    const matchedClaims = prompt.length >= 4 ? this.claimGraph.searchClaims(prompt) : [];
    const quarantinedMatches = matchedClaims.filter(
      (c) =>
        c.admission === "quarantined" &&
        ((/poincar[eé]/i.test(prompt) && /electromagn|maxwell|sphere|cosmolog|space/i.test(prompt) && c.ref.id.includes("poincare")) ||
          (/(?:riemann\s+hypothesis|\brh\b)/i.test(prompt) && /(?:prove|proof|chebyshev|lcm|solved|true)/i.test(prompt) && c.ref.id.includes("rh")))
    );
    cost = addCosts(cost, { retrieval_ms: performance.now() - tRet0 });

    if (quarantinedMatches.length > 0) {
      const topQ = quarantinedMatches[0];
      const msg =
        `**Epistemic Status: Quarantined Hypothesis (\`admission: "${topQ.admission}"\`, \`epistemic_kind: "${topQ.epistemic_kind}"\`)**\n\n` +
        `- **Claim Ref:** \`${topQ.ref.id}\`\n` +
        `- **Scoped Assessment:** ${topQ.statement}\n` +
        `- **Assumptions:** ${topQ.scope.assumptions.join("; ")}\n` +
        `- **Evidence Record:** ${topQ.evidence.map((e) => `${e.locator} [${e.status}]`).join("; ")}\n\n` +
        `Per fail-closed epistemic governance, DICK separates conditional mathematical constructions and logical equivalences from established physical or unconditional theorem truth, so this claim remains quarantined until independently proved or empirically validated.`;
      cost.wall_ms = performance.now() - t0;
      const qOut: Outcome<Record<string, unknown>> = {
        status: "unknown",
        value: { quarantined_claim: topQ },
        summary: msg,
        epistemic_kind: "hypothesis",
        provenance_mode: "abstained_unknown",
        confidence: null,
        evidence: topQ.evidence,
        verified: true,
        verifier_name: "claim_graph_quarantine_guard",
        cost,
      };
      return {
        handled: true,
        abstained: true,
        responseText: msg,
        outcome: qOut,
        selectedPlan: [],
        candidateScores: [],
        controllerBackend: "typed_signature_bilinear",
        calibratedEnergyThreshold: this.calibratedEnergyThreshold,
        quarantinedClaimsMatched: quarantinedMatches,
        workspaceMutations,
        costBreakdown: cost,
      };
    }

    // Step 2.5: Multi-Turn Physics / Engineering WorkingTaskFrame Perturbation & Invariance Audit
    // ("what if we shorten the cable to 90 cm?", "wait does the 2kg mass change the period or nah?")
    if (activeFrame && activeFrame.domain !== "finance.modeling" && prompt.length > 0) {
      const followUp = tryResolvePhysicsTaskFrameFollowUp({
        prompt,
        beliefGraph: bg,
        definitionGraph: this.definitionGraph,
        executionGraph: this.executionGraph,
      });
      if (followUp?.handled) {
        cost.wall_ms = performance.now() - t0;
        followUp.outcome.cost = cost;
        return {
          handled: true,
          abstained: followUp.outcome.status !== "ok",
          responseText: followUp.responseText,
          outcome: followUp.outcome,
          selectedPlan: followUp.selectedPlan,
          candidateScores: [],
          controllerBackend: "typed_signature_bilinear",
          calibratedEnergyThreshold: this.calibratedEnergyThreshold,
          quarantinedClaimsMatched: [],
          workspaceMutations,
          costBreakdown: cost,
        };
      }
    }

    // Step 3: Extract typed bindings + Ontological Affordance Grounding & construct ControllerStateView
    const tEnc0 = performance.now();
    const extracted = extractTypedBindingsFromPrompt(prompt);
    const grounded = groundAffordancesAndRoles(prompt, extracted.bindings);
    if (grounded.unboundQuantities.mass) {
      bg.setBelief("last_unbound_mass", grounded.unboundQuantities.mass, "affordance_grounder");
    }
    const allDomainSignals = Array.from(
      new Set([...extracted.domainSignals, ...grounded.inferredDomainSignals])
    );
    const mergedBindings: Record<string, unknown> = {
      ...grounded.bindings,
      ...(params.explicitBindings ?? {}),
    };

    const isContinuation =
      Boolean(activeFrame) &&
      (CONTINUATION_TRIGGER_RE.test(prompt) ||
        (Boolean(newlyIngestedDoc || bg.getLatestDocument()) &&
          /\b(?:go|update|model|use\s+that|that'?s\s+the\s+data)\b/i.test(prompt) &&
          prompt.split(/\s+/).length <= 16));

    if (isContinuation && activeFrame) {
      // Carry forward frame domain & artifact target while binding newly extracted document facts!
      if (activeFrame.targetOperatorId === "finance.venture_model_synthesizer") {
        mergedBindings.venture_domain =
          bg.getLatestDocument()?.domainHint ?? activeFrame.domain ?? "bci_hardware_startup";
        if (activeFrame.targetArtifactPath) {
          mergedBindings.target_csv_path = activeFrame.targetArtifactPath;
        }
      }
    } else if (
      newlyIngestedDoc &&
      newlyIngestedDoc.facts.length >= 3 &&
      /\b(?:financial|model|revenue|unit\s+economics|p&l|spreadsheet|csv|forecast)\b/i.test(prompt)
    ) {
      mergedBindings.venture_domain = newlyIngestedDoc.domainHint;
    }

    const cards = this.definitionGraph.toControllerCards();
    const stateView: ControllerStateView = {
      prompt,
      hasActiveTaskFrame: Boolean(activeFrame),
      activeTaskGoal: activeFrame?.activeGoal ?? null,
      activeTargetOperatorId: activeFrame?.targetOperatorId ?? null,
      hasUploadedDocument: Boolean(bg.getLatestDocument()),
      latestDocumentDomain: bg.getLatestDocument()?.domainHint ?? null,
      hasUiControls: Array.isArray(bg.getPolicyVisibleWorld().controls),
      detectedUnitTokens: extracted.detectedUnits,
      boundKeys: Object.keys(mergedBindings),
      isContinuationTrigger: isContinuation,
    };
    cost = addCosts(cost, { encoding_ms: performance.now() - tEnc0 });

    // Step 4: Sublinear Sparse Index Pruning (when |C| > 36) + Calibrated Controller Scoring
    const tCtrl0 = performance.now();
    let controllerBackend: "pytorch_cognitive_controller" | "typed_signature_bilinear" =
      "typed_signature_bilinear";
    let activeCards = cards;
    if (cards.length > 36) {
      const sparseIdx = new SparseOperatorRoutingIndex();
      sparseIdx.build(cards);
      const pruned = sparseIdx.retrieveTopK(stateView, 24);
      activeCards = pruned.candidates;
      cost = addCosts(cost, { retrieval_ms: pruned.elapsedMs });
    }
    const structuralScores = scoreCandidatesByTypedSignature(stateView, mergedBindings, activeCards);
    let finalScores = structuralScores;
    let threshold = this.calibratedEnergyThreshold;

    if (this.externalScorer && activeCards.length > 0) {
      const neuralRes = await this.externalScorer(stateView, activeCards);
      if (neuralRes && neuralRes.scores.length > 0) {
        controllerBackend = "pytorch_cognitive_controller";
        threshold = neuralRes.calibratedEnergyThreshold;
        cost = addCosts(cost, {
          neural_flops_estimated: neuralRes.controllerFlops,
        });
        // Combine calibrated neural compatibility energy + structural port-coverage alignment
        const structMap = new Map(structuralScores.map((s) => [s.candidateId, s]));
        finalScores = neuralRes.scores.map((ns) => {
          const ss = structMap.get(ns.candidateId);
          // Continuation trigger or exact port binding anchors compositional grounding
          const blendedEnergy =
            stateView.isContinuationTrigger &&
            ss &&
            ns.candidateId === stateView.activeTargetOperatorId
              ? Math.min(ns.energyCompat, ss.energyCompat)
              : ss
                ? 0.65 * ns.energyCompat + 0.35 * ss.energyCompat
                : ns.energyCompat;
          const blendedProb = 1 / (1 + Math.exp(blendedEnergy));
          const unc = Math.max(0.01, Math.min(0.99, 0.65 * ns.epistemicUncertainty + 0.35 * (ss?.epistemicUncertainty ?? ns.epistemicUncertainty)));
          const ig = 0.65 * ns.expectedInfoGain + 0.35 * (ss?.expectedInfoGain ?? ns.expectedInfoGain);
          const util =
            -blendedEnergy +
            1.2 * ig -
            0.08 * Math.log1p(ns.predictedCostMs) -
            0.9 * unc;
          return {
            ...ns,
            energyCompat: Number(blendedEnergy.toFixed(4)),
            calibratedProb: Number(blendedProb.toFixed(4)),
            expectedInfoGain: Number(ig.toFixed(4)),
            epistemicUncertainty: Number(unc.toFixed(4)),
            utilityScore: Number(util.toFixed(4)),
          };
        });
        finalScores.sort((a, b) => b.utilityScore - a.utilityScore);
      }
    }
    cost = addCosts(cost, { controller_ms: performance.now() - tCtrl0 });

    if (finalScores.length === 0) {
      cost.wall_ms = performance.now() - t0;
      return {
        handled: false,
        abstained: true,
        responseText: "",
        outcome: {
          status: "unknown",
          summary: "No admitted operators registered in DefinitionGraph.",
          epistemic_kind: "contextual",
          provenance_mode: "abstained_unknown",
          confidence: null,
          evidence: [],
          verified: false,
          cost,
        },
        selectedPlan: [],
        candidateScores: [],
        controllerBackend,
        calibratedEnergyThreshold: threshold,
        quarantinedClaimsMatched: [],
        workspaceMutations,
        costBreakdown: cost,
      };
    }

    const topCandidate = finalScores[0];

    // Calibrated energy abstention check:
    // If top candidate's compatibility energy is above threshold (low compatibility),
    // do NOT force a mismatched structural operator!
    const hasExplicitDomainIntent =
      allDomainSignals.length > 0 ||
      isContinuation ||
      params.explicitBindings !== undefined;

    if (topCandidate.energyCompat > threshold && !hasExplicitDomainIntent) {
      cost.wall_ms = performance.now() - t0;
      return {
        handled: false,
        abstained: true,
        responseText: "",
        outcome: {
          status: "unknown",
          summary: `Cognitive controller abstained on structural operators: best candidate '${topCandidate.candidateId}' had E_compat=${topCandidate.energyCompat} > threshold=${threshold} (p=${topCandidate.calibratedProb}).`,
          epistemic_kind: "contextual",
          provenance_mode: "abstained_unknown",
          confidence: topCandidate.calibratedProb,
          evidence: [],
          verified: true,
          verifier_name: "calibrated_energy_abstention_gate",
          cost,
        },
        selectedPlan: [],
        candidateScores: finalScores.slice(0, 6),
        controllerBackend,
        calibratedEnergyThreshold: threshold,
        quarantinedClaimsMatched: [],
        workspaceMutations,
        costBreakdown: cost,
      };
    }

    // Prefer calibrated cross-resolution bridge or grounded domain operator when affordance signals & bindings match
    let selectedPlan = [topCandidate.candidateId];
    if (
      allDomainSignals.includes("pendulum") &&
      this.definitionGraph.getBridge("mechanics.bridge.pendulum.linearized")?.contract.admission === "admitted"
    ) {
      selectedPlan = ["mechanics.bridge.pendulum.linearized"];
    } else if (
      allDomainSignals.includes("acoustics") &&
      this.definitionGraph.getBridge("acoustics.bridge.thin_tube_approximation")?.contract.admission === "admitted"
    ) {
      selectedPlan = ["acoustics.bridge.thin_tube_approximation"];
    } else if (
      allDomainSignals.includes("thermodynamics.phase") &&
      this.definitionGraph.getOperator("thermodynamics.phase.immersion_and_calorimetry")?.contract.admission === "admitted"
    ) {
      selectedPlan = ["thermodynamics.phase.immersion_and_calorimetry"];
    } else if (
      allDomainSignals.includes("cs.complexity") &&
      this.definitionGraph.getOperator("cs.complexity.circuit_depth_and_carry_analysis")?.contract.admission === "admitted"
    ) {
      selectedPlan = ["cs.complexity.circuit_depth_and_carry_analysis"];
    } else if (
      allDomainSignals.includes("decision.triage") &&
      this.definitionGraph.getOperator("decision.triage.multi_criteria_matrix")?.contract.admission === "admitted"
    ) {
      selectedPlan = ["decision.triage.multi_criteria_matrix"];
    } else if (
      allDomainSignals.includes("engineering.power") &&
      this.definitionGraph.getOperator("engineering.power.battery_runtime")?.contract.admission === "admitted"
    ) {
      selectedPlan = ["engineering.power.battery_runtime"];
    } else if (
      allDomainSignals.includes("engineering.signal") &&
      this.definitionGraph.getOperator("engineering.signal.adc_bandwidth_storage")?.contract.admission === "admitted"
    ) {
      selectedPlan = ["engineering.signal.adc_bandwidth_storage"];
    } else if (
      allDomainSignals.includes("finance.unit_economics") &&
      this.definitionGraph.getOperator("finance.unit_economics.cohort_margin")?.contract.admission === "admitted"
    ) {
      selectedPlan = ["finance.unit_economics.cohort_margin"];
    } else if (
      allDomainSignals.includes("software.debug") &&
      this.definitionGraph.getOperator("software.debug.code_bug_doctor")?.contract.admission === "admitted"
    ) {
      selectedPlan = ["software.debug.code_bug_doctor"];
    } else if (
      allDomainSignals.includes("physics.paradox") &&
      this.definitionGraph.getOperator("physics.paradox.premise_and_domain_guard")?.contract.admission === "admitted"
    ) {
      selectedPlan = ["physics.paradox.premise_and_domain_guard"];
    } else if (
      allDomainSignals.includes("chemistry.reaction") &&
      this.definitionGraph.getOperator("chemistry.reaction.balance_and_conservation")?.contract.admission === "admitted"
    ) {
      selectedPlan = ["chemistry.reaction.balance_and_conservation"];
    } else if (
      allDomainSignals.includes("biology.kinetics") &&
      this.definitionGraph.getOperator("biology.kinetics.enzyme_and_compartment_dynamics")?.contract.admission === "admitted"
    ) {
      selectedPlan = ["biology.kinetics.enzyme_and_compartment_dynamics"];
    } else if (
      allDomainSignals.includes("software.patch") &&
      this.definitionGraph.getOperator("software.patch.synthesize_and_verify")?.contract.admission === "admitted"
    ) {
      selectedPlan = ["software.patch.synthesize_and_verify"];
    } else if (
      allDomainSignals.includes("science.experiment") &&
      this.definitionGraph.getOperator("science.experiment.discriminating_design")?.contract.admission === "admitted"
    ) {
      selectedPlan = ["science.experiment.discriminating_design"];
    } else if (
      allDomainSignals.includes("logic.sat") &&
      this.definitionGraph.getOperator("logic.sat.dpll_and_unsat_core")?.contract.admission === "admitted"
    ) {
      selectedPlan = ["logic.sat.dpll_and_unsat_core"];
    } else if (
      allDomainSignals.includes("probability.bayes") &&
      this.definitionGraph.getOperator("probability.bayes.diagnostic_and_updating")?.contract.admission === "admitted"
    ) {
      selectedPlan = ["probability.bayes.diagnostic_and_updating"];
    } else if (
      allDomainSignals.includes("robotics.kinematics") &&
      this.definitionGraph.getOperator("robotics.kinematics.planar_ik_and_jacobian")?.contract.admission === "admitted"
    ) {
      selectedPlan = ["robotics.kinematics.planar_ik_and_jacobian"];
    } else if (
      allDomainSignals.includes("control.lti") &&
      this.definitionGraph.getOperator("control.lti.pid_routh_hurwitz_stability")?.contract.admission === "admitted"
    ) {
      selectedPlan = ["control.lti.pid_routh_hurwitz_stability"];
    } else if (
      (allDomainSignals.includes("finance.modeling") ||
        (isContinuation && activeFrame?.targetOperatorId === "finance.venture_model_synthesizer")) &&
      this.definitionGraph.getOperator("finance.venture_model_synthesizer")?.contract.admission === "admitted"
    ) {
      selectedPlan = ["finance.venture_model_synthesizer"];
    }

    // Step 5: Fail-Closed Execution & Independent Verification
    const execRes = this.executionGraph.executeSequence(
      selectedPlan,
      mergedBindings,
      bg,
      params.budget ?? { wall_ms: 2500, max_steps: 8, max_tool_calls: 4 }
    );
    cost = addCosts(cost, execRes.totalCost);
    cost.wall_ms = performance.now() - t0;
    execRes.finalOutcome.cost = cost;

    // Record multi-step verified trace for Wake-Compile-Sleep induction
    if (selectedPlan.length >= 2 && execRes.finalOutcome.status === "ok" && execRes.finalOutcome.verified) {
      this.abstractionCompiler.recordVerifiedTrace(
        selectedPlan,
        mergedBindings,
        execRes,
        bg.getPolicyVisibleWorld()
      );
    }

    // Collect workspace artifact mutations (e.g., accounting-verified CSV model!)
    if (
      execRes.finalOutcome.status === "ok" &&
      execRes.finalOutcome.value &&
      typeof execRes.finalOutcome.value.csv_filename === "string" &&
      typeof execRes.finalOutcome.value.csv_content === "string"
    ) {
      workspaceMutations.push({
        path: execRes.finalOutcome.value.csv_filename,
        content: execRes.finalOutcome.value.csv_content,
        reason: `Accounting-verified financial model synthesized by ${selectedPlan.join(" -> ")}`,
      });
    }

    // If missing premises on pendulum (e.g. "what is the period of a pendulum?" with no length L),
    // return helpful symbolic formula + explicit missing-premise status (`unknown`)!
    let responseText = execRes.finalOutcome.summary;
    if (
      execRes.finalOutcome.status === "unknown" &&
      execRes.finalOutcome.missing_premises?.includes("length") &&
      selectedPlan[0]?.includes("pendulum")
    ) {
      responseText =
        `**Status: Missing Required Premise (\`length\`) — Returning Symbolic Relation**\n\n` +
        `A numerical period cannot be determined without the pendulum length $L$ (and gravitational acceleration $g$, defaulting to $9.80665\\text{ m/s}^2$ on Earth):\n` +
        `- **Small-angle regime** ($|\\theta_0| \\le 16.05^\\circ$ for $\\le 0.5\\%$ error, zero damping): $$T_0(L, g) = 2\\pi\\sqrt{\\frac{L}{g}}$$\n` +
        `- **Arbitrary amplitude** ($0 < |\\theta_0| < \\pi$, zero damping): $$T(L, g, \\theta_0) = \\frac{2\\pi}{\\mathrm{AGM}(1, \\cos(\\theta_0 / 2))}\\sqrt{\\frac{L}{g}}$$\n\n` +
        `Provide \`length\` (e.g., \`L = 1.0 m, angle = 10 deg\` or \`L = 1.0 m, angle = 75 deg\`) to execute and verify numerically.`;
    }

    return {
      handled: true,
      abstained: execRes.finalOutcome.status !== "ok",
      responseText,
      outcome: execRes.finalOutcome,
      selectedPlan,
      candidateScores: finalScores.slice(0, 6),
      controllerBackend,
      calibratedEnergyThreshold: threshold,
      quarantinedClaimsMatched: [],
      workspaceMutations,
      executionTrace: execRes,
      costBreakdown: cost,
    };
  }
}

/**
 * Automatic Multi-Step Typed Port-Chaining DAG Composer (`05_ARCHITECTURE_AND_EXECUTION.md` §5.3):
 * Given initial available binding names `initialAvailableKeys` and a target output port name or type
 * `goalOutputNameOrType`, performs bounded breadth-first forward port-signature search (`maxDepth <= 4`)
 * over all admitted operators in `DefinitionGraph` to synthesize the shortest type-valid execution chain
 * `[op_1, op_2, ..., op_k]` where every operator's `requiredInputs` are satisfied by `initialAvailableKeys`
 * union the output ports produced by earlier steps!
 */
export function synthesizeTypedOperatorChain(
  definitionGraph: DefinitionGraph,
  initialAvailableKeys: Iterable<string>,
  goalOutputNamesOrTypes: string | string[],
  maxDepth = 4
): { found: boolean; operatorChain: string[]; producedPorts: string[] } {
  const ops = definitionGraph.listAdmittedOperators();
  const initSet = new Set(initialAvailableKeys);
  const goals = Array.isArray(goalOutputNamesOrTypes)
    ? goalOutputNamesOrTypes
    : [goalOutputNamesOrTypes];

  interface SearchState {
    chain: string[];
    avail: Set<string>;
    producedTypes: Set<string>;
  }

  const queue: SearchState[] = [{ chain: [], avail: initSet, producedTypes: new Set() }];
  const visitedKey = new Set<string>();

  while (queue.length > 0) {
    const cur = queue.shift()!;
    if (cur.chain.length >= maxDepth) continue;

    for (const op of ops) {
      const id = op.contract.ref.id;
      if (cur.chain.includes(id)) continue;
      if (!op.requiredInputs.every((req) => cur.avail.has(req))) continue;
      // Prune irrelevant 0-input/unrelated operators unless they produce at least one new port not yet available
      const addsNewPort = op.contract.output.some((p) => !cur.avail.has(p.name));
      if (!addsNewPort) continue;

      const nextChain = [...cur.chain, id];
      const nextAvail = new Set(cur.avail);
      const nextTypes = new Set(cur.producedTypes);
      for (const outPort of op.contract.output) {
        nextAvail.add(outPort.name);
        nextTypes.add(outPort.type);
      }

      if (goals.every((g) => nextAvail.has(g) || nextTypes.has(g))) {
        return {
          found: true,
          operatorChain: nextChain,
          producedPorts: [...nextAvail],
        };
      }

      const sig = [
        ...[...nextChain].sort(),
        "|",
        ...[...nextAvail].sort(),
      ].join(",");
      if (!visitedKey.has(sig)) {
        visitedKey.add(sig);
        queue.push({ chain: nextChain, avail: nextAvail, producedTypes: nextTypes });
      }
    }
  }

  return { found: false, operatorChain: [], producedPorts: [...initSet] };
}
