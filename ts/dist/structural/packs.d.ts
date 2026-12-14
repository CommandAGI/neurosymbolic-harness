/**
 * Executable Vertical Knowledge Packs for Structural Intelligence:
 *   1. pack.foundation.algebra   — Quantity formulas, linear/quadratic solver, fail-closed formal proof checker, quarantined hypotheses
 *   2. pack.mechanics.classical  — Pendulum small-angle + AGM/RK4 nonlinear/damped reference + calibrated linearized bridge, spring-mass, projectile, RC circuit
 *   3. pack.document.and.finance — Base64-safe HTML/table document extractor + accounting-verified venture financial model synthesizer
 *   4. pack.computer.and.software— Policy-visible UI operators (with ambiguity refusal & zero oracle leak) + verified code synthesis
 *   5. pack.heldout.science      — Held-out test-time pack (ideal gas stoichiometry + acoustic resonator bridge) NEVER shown during neural controller training
 */
import type { ExtractedDocumentRecord, KnowledgePack } from "./four-graphs.js";
export declare function agm(a0: number, b0: number): number;
export declare function exactNonlinearPendulumPeriodSec(lengthM: number, gravityMps2: number, theta0Rad: number): number;
/**
 * Adaptive 4th-order Runge-Kutta integrator for nonlinear damped/driven pendulum:
 *   theta'' + (damping_per_mass) * theta' + (g/L) * sin(theta) = drive_amp * cos(drive_omega * t)
 */
export declare function integrateNonlinearPendulumRk4(params: {
    lengthM: number;
    gravityMps2: number;
    theta0Rad: number;
    omega0RadPerSec?: number;
    dampingPerMass?: number;
    driveAmpRadPerSec2?: number;
    driveOmegaRadPerSec?: number;
    dtSec?: number;
    maxTimeSec?: number;
}): {
    periodSec: number | null;
    finalThetaRad: number;
    finalOmegaRadPerSec: number;
    energyDriftRel: number;
    zeroCrossings: number;
};
export interface ProofCertificateStep {
    id: string;
    rule: "premise" | "definition" | "algebraic_identity" | "induction_base" | "induction_step" | "contradiction" | "modus_ponens" | "prime_divisibility" | "parity_lemma";
    claim: string;
    premises?: string[];
}
export interface ProofCertificate {
    theorem_id: string;
    goal: string;
    formal_theory: string;
    allowed_axioms: string[];
    steps: ProofCertificateStep[];
}
export declare function verifyFormalProofCertificate(cert: ProofCertificate): {
    valid: boolean;
    reason: string;
    checkedSteps: number;
};
export declare function createFoundationAlgebraPack(): KnowledgePack;
export declare function createClassicalMechanicsPack(): KnowledgePack;
/**
 * General-purpose HTML / Markdown / CSV structured document extractor.
 * CRITICAL FIX: Strips `<style>`, `<script>`, `<svg>`, and `data:*;base64,...`
 * BEFORE applying any text budget so multi-megabyte HTML pitch decks with embedded
 * base64 fonts/images preserve 100% of `<body>` slides, tables, BOMs, and financials!
 */
export declare function extractStructuredDocumentFacts(params: {
    fileName: string;
    content: string;
    mimeType?: string;
    turnIndex?: number;
}): ExtractedDocumentRecord;
export interface VentureFinancialScheduleRow {
    periodLabel: string;
    unitsSold: number;
    aspUsd: number;
    unitCogsUsd: number;
    hwRevenueUsd: number;
    softwareArrUsd: number;
    totalRevenueUsd: number;
    hwCogsUsd: number;
    softwareCogsUsd: number;
    totalCogsUsd: number;
    grossProfitUsd: number;
    grossMarginPct: number;
    rndOpexUsd: number;
    opsComplianceOpexUsd: number;
    gtmAdminOpexUsd: number;
    totalOpexUsd: number;
    ebitdaUsd: number;
    netFinancingUsd: number;
    endingCashUsd: number;
}
export declare function createDocumentAndFinancePack(): KnowledgePack;
export interface PolicyVisibleUiControl {
    id: string;
    role: "button" | "textbox" | "checkbox" | "select" | "link";
    label: string;
    value?: string;
    disabled?: boolean;
    section?: string;
}
export declare function createComputerAndSoftwarePack(): KnowledgePack;
export declare function createHeldOutSciencePack(): KnowledgePack;
export declare function createThermodynamicsPack(): KnowledgePack;
export declare function createCsAndDecisionsPack(): KnowledgePack;
export declare function createEngineeringAndDebuggingPack(): KnowledgePack;
export declare function createDefaultTrainingPacks(): KnowledgePack[];
//# sourceMappingURL=packs.d.ts.map