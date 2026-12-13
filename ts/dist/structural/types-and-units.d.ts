/**
 * Canonical Types, Content-Addressed References, Cost Accounting, and
 * 8-Dimension Fail-Closed Dimensional Quantity Algebra for Structural Intelligence.
 *
 * 100% browser / edge-isolate / Node compatible (zero Node-only built-in imports).
 */
export interface Ref {
    id: string;
    revision: string;
}
export type AdmissionStatus = "candidate" | "quarantined" | "admitted" | "deprecated" | "revoked";
export type EpistemicKind = "axiom" | "definition" | "formal_theorem" | "conditional_model" | "empirical" | "contextual" | "hypothesis" | "refuted";
export type EvidenceKind = "proof" | "measurement" | "source" | "test" | "hypothesis" | "counterexample";
export type EvidenceStatus = "unchecked" | "checked" | "failed" | "superseded";
export interface EvidenceRecord {
    kind: EvidenceKind;
    locator: string;
    status: EvidenceStatus;
    sha256?: string | null;
    checker?: string | null;
    notes?: string;
}
export interface ScopeSpec {
    context: string;
    assumptions: string[];
    valid_from?: string | null;
    valid_to?: string | null;
    jurisdiction?: string | null;
    notes?: string;
}
export interface BudgetSpec {
    wall_ms: number;
    max_steps: number;
    max_bytes?: number;
    max_tool_calls?: number;
}
export type ProvenanceMode = "memorized_neural" | "handcrafted_motif" | "retrieved_knowledge" | "executable_reasoning" | "induced_abstraction" | "learned_generalization" | "abstained_unknown";
export type VerificationRequirement = "formal_proof" | "numerical_reference" | "sandbox_test" | "source_attribution" | "abstain";
export interface CostBreakdown {
    wall_ms: number;
    encoding_ms: number;
    retrieval_ms: number;
    controller_ms: number;
    solver_ms: number;
    verifier_ms: number;
    neural_flops_estimated: number;
    bytes_read: number;
    peak_bytes: number;
    tool_calls: number;
    energy_j: number | null;
}
export declare function emptyCostBreakdown(): CostBreakdown;
export declare function addCosts(a: CostBreakdown, b: Partial<CostBreakdown>): CostBreakdown;
export type OutcomeStatus = "ok" | "unknown" | "invalid" | "out_of_budget" | "denied" | "failed";
export interface Outcome<T = Record<string, unknown>> {
    status: OutcomeStatus;
    value?: T;
    summary: string;
    epistemic_kind: EpistemicKind;
    provenance_mode: ProvenanceMode;
    confidence: number | null;
    uncertainty_interval?: [number, number] | null;
    missing_premises?: string[];
    violations?: string[];
    evidence: EvidenceRecord[];
    verified: boolean;
    verifier_name?: string;
    bridge_used?: Ref | null;
    refined_from_bridge?: Ref | null;
    cost: CostBreakdown;
}
export declare function canonicalizeValue(val: unknown): unknown;
export declare function canonicalJson(val: unknown): string;
export declare function sha256Hex(input: string | Uint8Array): string;
export declare function computeContentRevision(recordWithoutRevision: unknown): string;
export declare function denseWeightFlops(activeParams: number, passes?: number): number;
export declare function lowRankMessageFlops(edges: number, width: number, rank: number): number;
export declare function kvBytes(layers: number, tokens: number, kvHeads: number, headDim: number, elementBytes: number, batch?: number): number;
export declare function fastWeightBytes(layers: number, heads: number, headDim: number, elementBytes: number, batch?: number): number;
export declare function breakEvenCalls(buildCost: number, baselineCost: number, compiledCost: number): number | null;
export type DimensionVector = readonly [
    number,
    number,
    number,
    number,
    number,
    number,
    number,
    number
];
export declare const DIM_DIMENSIONLESS: DimensionVector;
export declare const DIM_LENGTH: DimensionVector;
export declare const DIM_AREA: DimensionVector;
export declare const DIM_VOLUME: DimensionVector;
export declare const DIM_MASS: DimensionVector;
export declare const DIM_TIME: DimensionVector;
export declare const DIM_FREQUENCY: DimensionVector;
export declare const DIM_VELOCITY: DimensionVector;
export declare const DIM_ACCELERATION: DimensionVector;
export declare const DIM_FORCE: DimensionVector;
export declare const DIM_PRESSURE: DimensionVector;
export declare const DIM_ENERGY: DimensionVector;
export declare const DIM_POWER: DimensionVector;
export declare const DIM_STIFFNESS: DimensionVector;
export declare const DIM_DAMPING: DimensionVector;
export declare const DIM_CURRENT: DimensionVector;
export declare const DIM_VOLTAGE: DimensionVector;
export declare const DIM_RESISTANCE: DimensionVector;
export declare const DIM_CAPACITANCE: DimensionVector;
export declare const DIM_TEMPERATURE: DimensionVector;
export declare const DIM_SUBSTANCE: DimensionVector;
export declare const DIM_MOLAR_MASS: DimensionVector;
export declare const DIM_CURRENCY: DimensionVector;
export declare const DIM_CASH_FLOW_RATE: DimensionVector;
export interface UnitSpec {
    canonical: string;
    dims: DimensionVector;
    scaleToSi: number;
    offsetToSi?: number;
}
export declare const UNIT_TABLE: Record<string, UnitSpec>;
export declare class DimensionalMismatchError extends Error {
    readonly expectedDims: DimensionVector;
    readonly actualDims: DimensionVector;
    constructor(message: string, expectedDims: DimensionVector, actualDims: DimensionVector);
}
export interface Quantity {
    /** Value stored in canonical SI (or USD) base units */
    siValue: number;
    /** 1-sigma standard uncertainty in canonical SI units (0 when exact) */
    siSigma: number;
    /** 8-component base dimension vector */
    dims: DimensionVector;
    /** Display unit originally provided or requested */
    displayUnit: string;
}
export declare function dimsEqual(a: DimensionVector, b: DimensionVector): boolean;
export declare function formatDims(d: DimensionVector): string;
export declare function makeQuantity(value: number, unit?: string, sigmaInUnit?: number): Quantity;
export declare function parseQuantity(raw: string | number | Quantity, expectedUnit?: string): Quantity;
export declare function assertCompatibleUnit(q: Quantity, expectedUnit: string): void;
export declare function quantityInUnit(q: Quantity, targetUnit: string): {
    value: number;
    sigma: number;
};
export declare function addQuantities(a: Quantity, b: Quantity): Quantity;
export declare function subQuantities(a: Quantity, b: Quantity): Quantity;
export declare function mulQuantities(a: Quantity, b: Quantity): Quantity;
export declare function divQuantities(a: Quantity, b: Quantity): Quantity;
export declare function powQuantity(a: Quantity, exponent: number): Quantity;
export declare function sqrtQuantity(a: Quantity): Quantity;
//# sourceMappingURL=types-and-units.d.ts.map