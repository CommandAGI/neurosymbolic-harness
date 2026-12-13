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

export type AdmissionStatus =
  | "candidate"
  | "quarantined"
  | "admitted"
  | "deprecated"
  | "revoked";

export type EpistemicKind =
  | "axiom"
  | "definition"
  | "formal_theorem"
  | "conditional_model"
  | "empirical"
  | "contextual"
  | "hypothesis"
  | "refuted";

export type EvidenceKind =
  | "proof"
  | "measurement"
  | "source"
  | "test"
  | "hypothesis"
  | "counterexample";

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

export type ProvenanceMode =
  | "memorized_neural"
  | "handcrafted_motif"
  | "retrieved_knowledge"
  | "executable_reasoning"
  | "induced_abstraction"
  | "learned_generalization"
  | "abstained_unknown";

export type VerificationRequirement =
  | "formal_proof"
  | "numerical_reference"
  | "sandbox_test"
  | "source_attribution"
  | "abstain";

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

export function emptyCostBreakdown(): CostBreakdown {
  return {
    wall_ms: 0,
    encoding_ms: 0,
    retrieval_ms: 0,
    controller_ms: 0,
    solver_ms: 0,
    verifier_ms: 0,
    neural_flops_estimated: 0,
    bytes_read: 0,
    peak_bytes: 0,
    tool_calls: 0,
    energy_j: null,
  };
}

export function addCosts(a: CostBreakdown, b: Partial<CostBreakdown>): CostBreakdown {
  return {
    wall_ms: a.wall_ms + (b.wall_ms ?? 0),
    encoding_ms: a.encoding_ms + (b.encoding_ms ?? 0),
    retrieval_ms: a.retrieval_ms + (b.retrieval_ms ?? 0),
    controller_ms: a.controller_ms + (b.controller_ms ?? 0),
    solver_ms: a.solver_ms + (b.solver_ms ?? 0),
    verifier_ms: a.verifier_ms + (b.verifier_ms ?? 0),
    neural_flops_estimated: a.neural_flops_estimated + (b.neural_flops_estimated ?? 0),
    bytes_read: a.bytes_read + (b.bytes_read ?? 0),
    peak_bytes: Math.max(a.peak_bytes, b.peak_bytes ?? 0),
    tool_calls: a.tool_calls + (b.tool_calls ?? 0),
    energy_j:
      a.energy_j !== null && b.energy_j !== undefined && b.energy_j !== null
        ? a.energy_j + b.energy_j
        : a.energy_j ?? b.energy_j ?? null,
  };
}

export type OutcomeStatus =
  | "ok"
  | "unknown"
  | "invalid"
  | "out_of_budget"
  | "denied"
  | "failed";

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

// ============================================================================
// Pure deterministic UTF-8 SHA-256 & Canonical JSON (TS <-> Python parity)
// Matches Python: json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
// ============================================================================

export function canonicalizeValue(val: unknown): unknown {
  if (val === null || typeof val !== "object") {
    return val;
  }
  if (Array.isArray(val)) {
    return val.map(canonicalizeValue);
  }
  const obj = val as Record<string, unknown>;
  const sortedKeys = Object.keys(obj)
    .filter((k) => obj[k] !== undefined)
    .sort();
  const out: Record<string, unknown> = {};
  for (const k of sortedKeys) {
    out[k] = canonicalizeValue(obj[k]);
  }
  return out;
}

export function canonicalJson(val: unknown): string {
  return JSON.stringify(canonicalizeValue(val));
}

const SHA256_K = new Uint32Array([
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
]);

function rotr32(x: number, n: number): number {
  return (x >>> n) | (x << (32 - n));
}

export function sha256Hex(input: string | Uint8Array): string {
  const bytes =
    typeof input === "string" ? new TextEncoder().encode(input) : input;
  const bitLenHi = Math.floor((bytes.length * 8) / 0x100000000);
  const bitLenLo = (bytes.length * 8) >>> 0;

  const paddedLen = (((bytes.length + 9 + 63) >> 6) << 6);
  const buf = new Uint8Array(paddedLen);
  buf.set(bytes);
  buf[bytes.length] = 0x80;
  const dv = new DataView(buf.buffer);
  dv.setUint32(paddedLen - 8, bitLenHi, false);
  dv.setUint32(paddedLen - 4, bitLenLo, false);

  let h0 = 0x6a09e667;
  let h1 = 0xbb67ae85;
  let h2 = 0x3c6ef372;
  let h3 = 0xa54ff53a;
  let h4 = 0x510e527f;
  let h5 = 0x9b05688c;
  let h6 = 0x1f83d9ab;
  let h7 = 0x5be0cd19;

  const w = new Uint32Array(64);
  for (let offset = 0; offset < paddedLen; offset += 64) {
    for (let i = 0; i < 16; i++) {
      w[i] = dv.getUint32(offset + i * 4, false);
    }
    for (let i = 16; i < 64; i++) {
      const s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >>> 3);
      const s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >>> 10);
      w[i] = (w[i - 16] + s0 + w[i - 7] + s1) >>> 0;
    }

    let a = h0;
    let b = h1;
    let c = h2;
    let d = h3;
    let e = h4;
    let f = h5;
    let g = h6;
    let h = h7;

    for (let i = 0; i < 64; i++) {
      const S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
      const ch = (e & f) ^ (~e & g);
      const temp1 = (h + S1 + ch + SHA256_K[i] + w[i]) >>> 0;
      const S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
      const maj = (a & b) ^ (a & c) ^ (b & c);
      const temp2 = (S0 + maj) >>> 0;

      h = g;
      g = f;
      f = e;
      e = (d + temp1) >>> 0;
      d = c;
      c = b;
      b = a;
      a = (temp1 + temp2) >>> 0;
    }

    h0 = (h0 + a) >>> 0;
    h1 = (h1 + b) >>> 0;
    h2 = (h2 + c) >>> 0;
    h3 = (h3 + d) >>> 0;
    h4 = (h4 + e) >>> 0;
    h5 = (h5 + f) >>> 0;
    h6 = (h6 + g) >>> 0;
    h7 = (h7 + h) >>> 0;
  }

  return [h0, h1, h2, h3, h4, h5, h6, h7]
    .map((v) => v.toString(16).padStart(8, "0"))
    .join("");
}

export function computeContentRevision(recordWithoutRevision: unknown): string {
  const clone = JSON.parse(canonicalJson(recordWithoutRevision)) as Record<string, unknown>;
  if (clone.ref && typeof clone.ref === "object") {
    const r = { ...(clone.ref as Record<string, unknown>) };
    delete r.revision;
    clone.ref = r;
  }
  return `sha256:${sha256Hex(canonicalJson(clone))}`;
}

// ============================================================================
// Cost Accounting Primitives (Exact parity with contracts/reference/cost_model.py)
// ============================================================================

export function denseWeightFlops(activeParams: number, passes = 1): number {
  if (activeParams < 0 || passes < 0) throw new Error("cost model inputs must be nonnegative");
  return 2 * activeParams * passes;
}

export function lowRankMessageFlops(edges: number, width: number, rank: number): number {
  if (edges < 0 || width < 0 || rank < 0) throw new Error("cost model inputs must be nonnegative");
  return 4 * edges * width * rank;
}

export function kvBytes(
  layers: number,
  tokens: number,
  kvHeads: number,
  headDim: number,
  elementBytes: number,
  batch = 1
): number {
  if ([layers, tokens, kvHeads, headDim, elementBytes, batch].some((x) => x < 0)) {
    throw new Error("cost model inputs must be nonnegative");
  }
  return 2 * layers * tokens * kvHeads * headDim * elementBytes * batch;
}

export function fastWeightBytes(
  layers: number,
  heads: number,
  headDim: number,
  elementBytes: number,
  batch = 1
): number {
  if ([layers, heads, headDim, elementBytes, batch].some((x) => x < 0)) {
    throw new Error("cost model inputs must be nonnegative");
  }
  return layers * heads * headDim * headDim * elementBytes * batch;
}

export function breakEvenCalls(
  buildCost: number,
  baselineCost: number,
  compiledCost: number
): number | null {
  if (buildCost < 0 || baselineCost < 0 || compiledCost < 0) {
    throw new Error("cost model inputs must be nonnegative");
  }
  const saving = baselineCost - compiledCost;
  return saving > 0 ? Math.ceil(buildCost / saving) : null;
}

// ============================================================================
// 8-Dimension Fail-Closed Quantity & Unit Algebra
// Dimensions: [L (m), M (kg), T (s), I (A), Theta (K), N (mol), J (cd), Currency (USD)]
// ============================================================================

export type DimensionVector = readonly [
  number, // 0: Length (m)
  number, // 1: Mass (kg)
  number, // 2: Time (s)
  number, // 3: Electric current (A)
  number, // 4: Thermodynamic temperature (K)
  number, // 5: Amount of substance (mol)
  number, // 6: Luminous intensity (cd)
  number, // 7: Currency (USD)
];

export const DIM_DIMENSIONLESS: DimensionVector = [0, 0, 0, 0, 0, 0, 0, 0];
export const DIM_LENGTH: DimensionVector = [1, 0, 0, 0, 0, 0, 0, 0];
export const DIM_AREA: DimensionVector = [2, 0, 0, 0, 0, 0, 0, 0];
export const DIM_VOLUME: DimensionVector = [3, 0, 0, 0, 0, 0, 0, 0];
export const DIM_MASS: DimensionVector = [0, 1, 0, 0, 0, 0, 0, 0];
export const DIM_TIME: DimensionVector = [0, 0, 1, 0, 0, 0, 0, 0];
export const DIM_FREQUENCY: DimensionVector = [0, 0, -1, 0, 0, 0, 0, 0];
export const DIM_VELOCITY: DimensionVector = [1, 0, -1, 0, 0, 0, 0, 0];
export const DIM_ACCELERATION: DimensionVector = [1, 0, -2, 0, 0, 0, 0, 0];
export const DIM_FORCE: DimensionVector = [1, 1, -2, 0, 0, 0, 0, 0];
export const DIM_PRESSURE: DimensionVector = [-1, 1, -2, 0, 0, 0, 0, 0];
export const DIM_ENERGY: DimensionVector = [2, 1, -2, 0, 0, 0, 0, 0];
export const DIM_POWER: DimensionVector = [2, 1, -3, 0, 0, 0, 0, 0];
export const DIM_STIFFNESS: DimensionVector = [0, 1, -2, 0, 0, 0, 0, 0]; // N/m = kg/s^2
export const DIM_DAMPING: DimensionVector = [0, 1, -1, 0, 0, 0, 0, 0]; // N*s/m = kg/s
export const DIM_CURRENT: DimensionVector = [0, 0, 0, 1, 0, 0, 0, 0];
export const DIM_VOLTAGE: DimensionVector = [2, 1, -3, -1, 0, 0, 0, 0];
export const DIM_RESISTANCE: DimensionVector = [2, 1, -3, -2, 0, 0, 0, 0];
export const DIM_CAPACITANCE: DimensionVector = [-2, -1, 4, 2, 0, 0, 0, 0];
export const DIM_TEMPERATURE: DimensionVector = [0, 0, 0, 0, 1, 0, 0, 0];
export const DIM_SUBSTANCE: DimensionVector = [0, 0, 0, 0, 0, 1, 0, 0];
export const DIM_MOLAR_MASS: DimensionVector = [0, 1, 0, 0, 0, -1, 0, 0]; // kg/mol
export const DIM_CURRENCY: DimensionVector = [0, 0, 0, 0, 0, 0, 0, 1];
export const DIM_CASH_FLOW_RATE: DimensionVector = [0, 0, -1, 0, 0, 0, 0, 1];

export interface UnitSpec {
  canonical: string;
  dims: DimensionVector;
  scaleToSi: number;
  offsetToSi?: number; // e.g. degC -> K (+273.15)
}

export const UNIT_TABLE: Record<string, UnitSpec> = {
  // Dimensionless / angles / ratios
  "": { canonical: "1", dims: DIM_DIMENSIONLESS, scaleToSi: 1 },
  "1": { canonical: "1", dims: DIM_DIMENSIONLESS, scaleToSi: 1 },
  unitless: { canonical: "1", dims: DIM_DIMENSIONLESS, scaleToSi: 1 },
  unit: { canonical: "unit", dims: DIM_DIMENSIONLESS, scaleToSi: 1 },
  units: { canonical: "unit", dims: DIM_DIMENSIONLESS, scaleToSi: 1 },
  rad: { canonical: "rad", dims: DIM_DIMENSIONLESS, scaleToSi: 1 },
  radian: { canonical: "rad", dims: DIM_DIMENSIONLESS, scaleToSi: 1 },
  radians: { canonical: "rad", dims: DIM_DIMENSIONLESS, scaleToSi: 1 },
  deg: { canonical: "rad", dims: DIM_DIMENSIONLESS, scaleToSi: Math.PI / 180 },
  degree: { canonical: "rad", dims: DIM_DIMENSIONLESS, scaleToSi: Math.PI / 180 },
  degrees: { canonical: "rad", dims: DIM_DIMENSIONLESS, scaleToSi: Math.PI / 180 },
  "°": { canonical: "rad", dims: DIM_DIMENSIONLESS, scaleToSi: Math.PI / 180 },
  "%": { canonical: "1", dims: DIM_DIMENSIONLESS, scaleToSi: 0.01 },
  percent: { canonical: "1", dims: DIM_DIMENSIONLESS, scaleToSi: 0.01 },

  // Length
  m: { canonical: "m", dims: DIM_LENGTH, scaleToSi: 1 },
  meter: { canonical: "m", dims: DIM_LENGTH, scaleToSi: 1 },
  meters: { canonical: "m", dims: DIM_LENGTH, scaleToSi: 1 },
  cm: { canonical: "m", dims: DIM_LENGTH, scaleToSi: 0.01 },
  centimeter: { canonical: "m", dims: DIM_LENGTH, scaleToSi: 0.01 },
  centimeters: { canonical: "m", dims: DIM_LENGTH, scaleToSi: 0.01 },
  mm: { canonical: "m", dims: DIM_LENGTH, scaleToSi: 0.001 },
  millimeter: { canonical: "m", dims: DIM_LENGTH, scaleToSi: 0.001 },
  millimeters: { canonical: "m", dims: DIM_LENGTH, scaleToSi: 0.001 },
  km: { canonical: "m", dims: DIM_LENGTH, scaleToSi: 1000 },
  in: { canonical: "m", dims: DIM_LENGTH, scaleToSi: 0.0254 },
  ft: { canonical: "m", dims: DIM_LENGTH, scaleToSi: 0.3048 },

  // Area & Volume
  "m^2": { canonical: "m^2", dims: DIM_AREA, scaleToSi: 1 },
  "cm^2": { canonical: "m^2", dims: DIM_AREA, scaleToSi: 1e-4 },
  "m^3": { canonical: "m^3", dims: DIM_VOLUME, scaleToSi: 1 },
  L: { canonical: "m^3", dims: DIM_VOLUME, scaleToSi: 1e-3 },
  liter: { canonical: "m^3", dims: DIM_VOLUME, scaleToSi: 1e-3 },
  liters: { canonical: "m^3", dims: DIM_VOLUME, scaleToSi: 1e-3 },
  mL: { canonical: "m^3", dims: DIM_VOLUME, scaleToSi: 1e-6 },

  // Mass
  kg: { canonical: "kg", dims: DIM_MASS, scaleToSi: 1 },
  kilogram: { canonical: "kg", dims: DIM_MASS, scaleToSi: 1 },
  kilograms: { canonical: "kg", dims: DIM_MASS, scaleToSi: 1 },
  g: { canonical: "kg", dims: DIM_MASS, scaleToSi: 1e-3 },
  gram: { canonical: "kg", dims: DIM_MASS, scaleToSi: 1e-3 },
  grams: { canonical: "kg", dims: DIM_MASS, scaleToSi: 1e-3 },
  mg: { canonical: "kg", dims: DIM_MASS, scaleToSi: 1e-6 },
  lb: { canonical: "kg", dims: DIM_MASS, scaleToSi: 0.45359237 },

  // Time & Frequency
  s: { canonical: "s", dims: DIM_TIME, scaleToSi: 1 },
  sec: { canonical: "s", dims: DIM_TIME, scaleToSi: 1 },
  second: { canonical: "s", dims: DIM_TIME, scaleToSi: 1 },
  seconds: { canonical: "s", dims: DIM_TIME, scaleToSi: 1 },
  ms: { canonical: "s", dims: DIM_TIME, scaleToSi: 1e-3 },
  us: { canonical: "s", dims: DIM_TIME, scaleToSi: 1e-6 },
  min: { canonical: "s", dims: DIM_TIME, scaleToSi: 60 },
  minute: { canonical: "s", dims: DIM_TIME, scaleToSi: 60 },
  minutes: { canonical: "s", dims: DIM_TIME, scaleToSi: 60 },
  hr: { canonical: "s", dims: DIM_TIME, scaleToSi: 3600 },
  h: { canonical: "s", dims: DIM_TIME, scaleToSi: 3600 },
  hour: { canonical: "s", dims: DIM_TIME, scaleToSi: 3600 },
  hours: { canonical: "s", dims: DIM_TIME, scaleToSi: 3600 },
  day: { canonical: "s", dims: DIM_TIME, scaleToSi: 86400 },
  month: { canonical: "s", dims: DIM_TIME, scaleToSi: 30.4375 * 86400 },
  yr: { canonical: "s", dims: DIM_TIME, scaleToSi: 365.25 * 86400 },
  year: { canonical: "s", dims: DIM_TIME, scaleToSi: 365.25 * 86400 },
  Hz: { canonical: "Hz", dims: DIM_FREQUENCY, scaleToSi: 1 },
  hz: { canonical: "Hz", dims: DIM_FREQUENCY, scaleToSi: 1 },
  kHz: { canonical: "Hz", dims: DIM_FREQUENCY, scaleToSi: 1e3 },
  MHz: { canonical: "Hz", dims: DIM_FREQUENCY, scaleToSi: 1e6 },
  "1/s": { canonical: "Hz", dims: DIM_FREQUENCY, scaleToSi: 1 },
  "rad/s": { canonical: "Hz", dims: DIM_FREQUENCY, scaleToSi: 1 },

  // Mechanics
  "m/s": { canonical: "m/s", dims: DIM_VELOCITY, scaleToSi: 1 },
  "km/h": { canonical: "m/s", dims: DIM_VELOCITY, scaleToSi: 1 / 3.6 },
  "m/s^2": { canonical: "m/s^2", dims: DIM_ACCELERATION, scaleToSi: 1 },
  "m/s2": { canonical: "m/s^2", dims: DIM_ACCELERATION, scaleToSi: 1 },
  N: { canonical: "N", dims: DIM_FORCE, scaleToSi: 1 },
  kN: { canonical: "N", dims: DIM_FORCE, scaleToSi: 1e3 },
  "N/m": { canonical: "N/m", dims: DIM_STIFFNESS, scaleToSi: 1 },
  "kg/s": { canonical: "kg/s", dims: DIM_DAMPING, scaleToSi: 1 },
  "N*s/m": { canonical: "kg/s", dims: DIM_DAMPING, scaleToSi: 1 },
  Pa: { canonical: "Pa", dims: DIM_PRESSURE, scaleToSi: 1 },
  kPa: { canonical: "Pa", dims: DIM_PRESSURE, scaleToSi: 1e3 },
  MPa: { canonical: "Pa", dims: DIM_PRESSURE, scaleToSi: 1e6 },
  atm: { canonical: "Pa", dims: DIM_PRESSURE, scaleToSi: 101325 },
  bar: { canonical: "Pa", dims: DIM_PRESSURE, scaleToSi: 1e5 },
  J: { canonical: "J", dims: DIM_ENERGY, scaleToSi: 1 },
  kJ: { canonical: "J", dims: DIM_ENERGY, scaleToSi: 1e3 },
  W: { canonical: "W", dims: DIM_POWER, scaleToSi: 1 },
  kW: { canonical: "W", dims: DIM_POWER, scaleToSi: 1e3 },

  // Electromagnetism
  A: { canonical: "A", dims: DIM_CURRENT, scaleToSi: 1 },
  mA: { canonical: "A", dims: DIM_CURRENT, scaleToSi: 1e-3 },
  V: { canonical: "V", dims: DIM_VOLTAGE, scaleToSi: 1 },
  mV: { canonical: "V", dims: DIM_VOLTAGE, scaleToSi: 1e-3 },
  Ohm: { canonical: "Ohm", dims: DIM_RESISTANCE, scaleToSi: 1 },
  ohm: { canonical: "Ohm", dims: DIM_RESISTANCE, scaleToSi: 1 },
  "Ω": { canonical: "Ohm", dims: DIM_RESISTANCE, scaleToSi: 1 },
  kOhm: { canonical: "Ohm", dims: DIM_RESISTANCE, scaleToSi: 1e3 },
  kohm: { canonical: "Ohm", dims: DIM_RESISTANCE, scaleToSi: 1e3 },
  MOhm: { canonical: "Ohm", dims: DIM_RESISTANCE, scaleToSi: 1e6 },
  F: { canonical: "F", dims: DIM_CAPACITANCE, scaleToSi: 1 },
  mF: { canonical: "F", dims: DIM_CAPACITANCE, scaleToSi: 1e-3 },
  uF: { canonical: "F", dims: DIM_CAPACITANCE, scaleToSi: 1e-6 },
  "µF": { canonical: "F", dims: DIM_CAPACITANCE, scaleToSi: 1e-6 },
  nF: { canonical: "F", dims: DIM_CAPACITANCE, scaleToSi: 1e-9 },
  pF: { canonical: "F", dims: DIM_CAPACITANCE, scaleToSi: 1e-12 },

  // Chemistry & Thermodynamics
  K: { canonical: "K", dims: DIM_TEMPERATURE, scaleToSi: 1 },
  degC: { canonical: "K", dims: DIM_TEMPERATURE, scaleToSi: 1, offsetToSi: 273.15 },
  "°C": { canonical: "K", dims: DIM_TEMPERATURE, scaleToSi: 1, offsetToSi: 273.15 },
  mol: { canonical: "mol", dims: DIM_SUBSTANCE, scaleToSi: 1 },
  mmol: { canonical: "mol", dims: DIM_SUBSTANCE, scaleToSi: 1e-3 },
  "g/mol": { canonical: "kg/mol", dims: DIM_MOLAR_MASS, scaleToSi: 1e-3 },
  "kg/mol": { canonical: "kg/mol", dims: DIM_MOLAR_MASS, scaleToSi: 1 },
  "J/(mol*K)": {
    canonical: "J/(mol*K)",
    dims: [2, 1, -2, 0, -1, -1, 0, 0],
    scaleToSi: 1,
  },

  // Currency / Finance
  USD: { canonical: "USD", dims: DIM_CURRENCY, scaleToSi: 1 },
  $: { canonical: "USD", dims: DIM_CURRENCY, scaleToSi: 1 },
  kUSD: { canonical: "USD", dims: DIM_CURRENCY, scaleToSi: 1e3 },
  MUSD: { canonical: "USD", dims: DIM_CURRENCY, scaleToSi: 1e6 },
  "USD/month": {
    canonical: "USD/s",
    dims: DIM_CASH_FLOW_RATE,
    scaleToSi: 1 / (30.4375 * 86400),
  },
  "USD/year": {
    canonical: "USD/s",
    dims: DIM_CASH_FLOW_RATE,
    scaleToSi: 1 / (365.25 * 86400),
  },
};

export class DimensionalMismatchError extends Error {
  public readonly expectedDims: DimensionVector;
  public readonly actualDims: DimensionVector;

  constructor(message: string, expectedDims: DimensionVector, actualDims: DimensionVector) {
    super(message);
    this.name = "DimensionalMismatchError";
    this.expectedDims = expectedDims;
    this.actualDims = actualDims;
  }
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

export function dimsEqual(a: DimensionVector, b: DimensionVector): boolean {
  for (let i = 0; i < 8; i++) {
    if (Math.abs(a[i] - b[i]) > 1e-9) return false;
  }
  return true;
}

export function formatDims(d: DimensionVector): string {
  const names = ["m", "kg", "s", "A", "K", "mol", "cd", "USD"];
  const parts: string[] = [];
  for (let i = 0; i < 8; i++) {
    if (Math.abs(d[i]) > 1e-9) {
      parts.push(d[i] === 1 ? names[i] : `${names[i]}^${d[i]}`);
    }
  }
  return parts.length > 0 ? parts.join("*") : "1";
}

export function makeQuantity(
  value: number,
  unit: string = "1",
  sigmaInUnit: number = 0
): Quantity {
  if (!Number.isFinite(value) || !Number.isFinite(sigmaInUnit) || sigmaInUnit < 0) {
    throw new Error(`Invalid non-finite quantity value=${value} sigma=${sigmaInUnit}`);
  }
  const trimmed = unit.trim();
  const spec = UNIT_TABLE[trimmed];
  if (!spec) {
    throw new Error(`Unknown unit '${trimmed}' in fail-closed unit registry`);
  }
  const offset = spec.offsetToSi ?? 0;
  return {
    siValue: (value + offset) * spec.scaleToSi,
    siSigma: sigmaInUnit * spec.scaleToSi,
    dims: spec.dims,
    displayUnit: trimmed || "1",
  };
}

export function parseQuantity(raw: string | number | Quantity, expectedUnit?: string): Quantity {
  if (typeof raw === "object" && raw !== null && "siValue" in raw && "dims" in raw) {
    if (expectedUnit) {
      assertCompatibleUnit(raw, expectedUnit);
    }
    return raw;
  }
  if (typeof raw === "number") {
    return makeQuantity(raw, expectedUnit ?? "1", 0);
  }
  const s = String(raw).trim();
  // Match currency prefix like "$5,000" or "$250k" or "$2.5M"
  const currMatch = s.match(/^\$\s*([+-]?\d[\d,]*(?:\.\d+)?)\s*([kKmMbB])?$/);
  if (currMatch) {
    const base = Number(currMatch[1].replace(/,/g, ""));
    const multChar = (currMatch[2] ?? "").toLowerCase();
    const mult =
      multChar === "k" ? 1e3 : multChar === "m" ? 1e6 : multChar === "b" ? 1e9 : 1;
    const q = makeQuantity(base * mult, "USD");
    if (expectedUnit) assertCompatibleUnit(q, expectedUnit);
    return q;
  }
  // Match value +/- sigma unit OR value unit
  const m = s.match(
    /^([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*(?:\+\/-\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?))?\s*(.*)$/
  );
  if (!m) {
    throw new Error(`Cannot parse quantity from '${s}'`);
  }
  const val = Number(m[1]);
  const sig = m[2] ? Number(m[2]) : 0;
  const unitStr = (m[3] || expectedUnit || "1").trim();
  const q = makeQuantity(val, unitStr, sig);
  if (expectedUnit) {
    assertCompatibleUnit(q, expectedUnit);
  }
  return q;
}

export function assertCompatibleUnit(q: Quantity, expectedUnit: string): void {
  const spec = UNIT_TABLE[expectedUnit.trim()];
  if (!spec) {
    throw new Error(`Unknown expected unit '${expectedUnit}'`);
  }
  if (!dimsEqual(q.dims, spec.dims)) {
    throw new DimensionalMismatchError(
      `Dimensional mismatch: expected '${expectedUnit}' [${formatDims(spec.dims)}], got '${q.displayUnit}' [${formatDims(q.dims)}]`,
      spec.dims,
      q.dims
    );
  }
}

export function quantityInUnit(q: Quantity, targetUnit: string): { value: number; sigma: number } {
  const spec = UNIT_TABLE[targetUnit.trim()];
  if (!spec) {
    throw new Error(`Unknown target unit '${targetUnit}'`);
  }
  if (!dimsEqual(q.dims, spec.dims)) {
    throw new DimensionalMismatchError(
      `Cannot convert [${formatDims(q.dims)}] to '${targetUnit}' [${formatDims(spec.dims)}]`,
      spec.dims,
      q.dims
    );
  }
  const offset = spec.offsetToSi ?? 0;
  return {
    value: q.siValue / spec.scaleToSi - offset,
    sigma: q.siSigma / spec.scaleToSi,
  };
}

export function addQuantities(a: Quantity, b: Quantity): Quantity {
  if (!dimsEqual(a.dims, b.dims)) {
    throw new DimensionalMismatchError(
      `Cannot add quantities with incompatible dimensions [${formatDims(a.dims)}] + [${formatDims(b.dims)}]`,
      a.dims,
      b.dims
    );
  }
  return {
    siValue: a.siValue + b.siValue,
    siSigma: Math.hypot(a.siSigma, b.siSigma),
    dims: a.dims,
    displayUnit: formatDims(a.dims),
  };
}

export function subQuantities(a: Quantity, b: Quantity): Quantity {
  if (!dimsEqual(a.dims, b.dims)) {
    throw new DimensionalMismatchError(
      `Cannot subtract quantities with incompatible dimensions [${formatDims(a.dims)}] - [${formatDims(b.dims)}]`,
      a.dims,
      b.dims
    );
  }
  return {
    siValue: a.siValue - b.siValue,
    siSigma: Math.hypot(a.siSigma, b.siSigma),
    dims: a.dims,
    displayUnit: formatDims(a.dims),
  };
}

export function mulQuantities(a: Quantity, b: Quantity): Quantity {
  const dims: DimensionVector = [
    a.dims[0] + b.dims[0],
    a.dims[1] + b.dims[1],
    a.dims[2] + b.dims[2],
    a.dims[3] + b.dims[3],
    a.dims[4] + b.dims[4],
    a.dims[5] + b.dims[5],
    a.dims[6] + b.dims[6],
    a.dims[7] + b.dims[7],
  ];
  const val = a.siValue * b.siValue;
  const sigma = Math.hypot(b.siValue * a.siSigma, a.siValue * b.siSigma);
  return {
    siValue: val,
    siSigma: sigma,
    dims,
    displayUnit: formatDims(dims),
  };
}

export function divQuantities(a: Quantity, b: Quantity): Quantity {
  if (Math.abs(b.siValue) < 1e-30) {
    throw new Error("Division by zero in Quantity algebra");
  }
  const dims: DimensionVector = [
    a.dims[0] - b.dims[0],
    a.dims[1] - b.dims[1],
    a.dims[2] - b.dims[2],
    a.dims[3] - b.dims[3],
    a.dims[4] - b.dims[4],
    a.dims[5] - b.dims[5],
    a.dims[6] - b.dims[6],
    a.dims[7] - b.dims[7],
  ];
  const val = a.siValue / b.siValue;
  const sigma = Math.hypot(
    a.siSigma / b.siValue,
    (a.siValue * b.siSigma) / (b.siValue * b.siValue)
  );
  return {
    siValue: val,
    siSigma: sigma,
    dims,
    displayUnit: formatDims(dims),
  };
}

export function powQuantity(a: Quantity, exponent: number): Quantity {
  const dims: DimensionVector = [
    a.dims[0] * exponent,
    a.dims[1] * exponent,
    a.dims[2] * exponent,
    a.dims[3] * exponent,
    a.dims[4] * exponent,
    a.dims[5] * exponent,
    a.dims[6] * exponent,
    a.dims[7] * exponent,
  ];
  if (a.siValue < 0 && !Number.isInteger(exponent)) {
    throw new Error(`Fractional power ${exponent} of negative quantity ${a.siValue}`);
  }
  const val = Math.pow(a.siValue, exponent);
  const sigma =
    a.siValue === 0 && exponent >= 1
      ? 0
      : Math.abs(exponent * Math.pow(a.siValue, exponent - 1)) * a.siSigma;
  return {
    siValue: val,
    siSigma: sigma,
    dims,
    displayUnit: formatDims(dims),
  };
}

export function sqrtQuantity(a: Quantity): Quantity {
  if (a.siValue < 0) {
    throw new Error(`Square root of negative quantity ${a.siValue}`);
  }
  return powQuantity(a, 0.5);
}
