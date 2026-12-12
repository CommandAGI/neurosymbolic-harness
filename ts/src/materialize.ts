/**
 * Graph-to-Code Materializer (`materializeToTypeScript` / `materializeToPython`)
 * & Architectural Telemetry Inspector (`inspectArchitecture`).
 *
 * Compiles a `NeurosymbolicHarness` (its coarse-grained symbolic motif graph +
 * embedded low-rank neural constants) into standalone, human-readable TypeScript
 * or Python source code where every motif materializes as a semantically named
 * function with explicit conditional guards and embedded numerical constants.
 *
 * Supports an optional `semanticNamer` hook (e.g. an LLM pass during offline
 * compilation) that assigns crisp, domain-meaningful function & variable names
 * to induced subgraphs so the resulting codebase literally spells out the
 * cognitive/process structure it executes.
 */

import { type NeurosymbolicHarness } from "./harness.js";
import { type Motif } from "./library.js";

export interface ArchitectureReport {
  id: string;
  name: string;
  motifsTotal: number;
  motifsBuiltin: number;
  motifsInduced: number;
  patternNodesTotal: number;
  patternEdgesTotal: number;
  guardExpressionsTotal: number;
  /** Distinct hand-authored / builtin numerical constants (motif priorities, thresholds, builtin prototypes). */
  handAuthoredConstants: number;
  /** Learned numerical parameters (low-rank associator P, Q, edge factors U_r/V_r, readout W, induced prototypes). */
  learnedParameters: number;
  embeddingDim: number;
  associatorRank: number;
  edgeFactorCount: number;
  domains: Record<string, number>;
  outputModalities: Record<string, number>;
  snapshotBytes: number;
}

export interface MaterializeOptions {
  /** Optional semantic namer (e.g. LLM-assigned cognitive process names for induced motifs). */
  semanticNamer?: (motif: Motif) => { fnName?: string; doc?: string } | Promise<{ fnName?: string; doc?: string }>;
  /** Module header comment / model variant label. */
  moduleTitle?: string;
}

export function inspectArchitecture(harness: NeurosymbolicHarness): ArchitectureReport {
  const snap = harness.snapshot();
  const motifs = harness.library.list();
  let motifsBuiltin = 0;
  let motifsInduced = 0;
  let patternNodesTotal = 0;
  let patternEdgesTotal = 0;
  let guardExpressionsTotal = 0;
  let handAuthoredConstants = 0;
  let inducedPrototypeParams = 0;
  const domains: Record<string, number> = {};
  const outputModalities: Record<string, number> = {};

  for (const m of motifs) {
    domains[m.domain] = (domains[m.domain] ?? 0) + 1;
    outputModalities[m.output.kind] = (outputModalities[m.output.kind] ?? 0) + 1;
    patternNodesTotal += m.pattern.nodes.length;
    patternEdgesTotal += m.pattern.edges.length;
    if (m.pattern.guard) guardExpressionsTotal += 1;
    for (const pn of m.pattern.nodes) {
      if (pn.guard) guardExpressionsTotal += 1;
      if (pn.minSim !== undefined) handAuthoredConstants += 1;
    }
    for (const pe of m.pattern.edges) {
      if (pe.minWeight !== undefined) handAuthoredConstants += 1;
    }
    handAuthoredConstants += 1; // priority
    if (m.stats.origin === "induced") {
      motifsInduced += 1;
      inducedPrototypeParams += m.prototype?.length ?? 0;
    } else {
      motifsBuiltin += 1;
      handAuthoredConstants += m.prototype?.length ?? 0;
    }
  }

  const assoc = snap.associator;
  const edgeFactorKeys = Object.keys(assoc.edgeFactors ?? {});
  const edgeFactorParams = edgeFactorKeys.reduce(
    (s, k) => s + assoc.edgeFactors[k].u.length + assoc.edgeFactors[k].v.length,
    0,
  );
  const learnedParameters =
    assoc.assocP.length + assoc.assocQ.length + assoc.readoutW.length + edgeFactorParams + inducedPrototypeParams;

  return {
    id: harness.id,
    name: harness.name,
    motifsTotal: motifs.length,
    motifsBuiltin,
    motifsInduced,
    patternNodesTotal,
    patternEdgesTotal,
    guardExpressionsTotal,
    handAuthoredConstants,
    learnedParameters,
    embeddingDim: assoc.dim,
    associatorRank: assoc.rank,
    edgeFactorCount: edgeFactorKeys.length,
    domains,
    outputModalities,
    snapshotBytes: JSON.stringify(snap).length,
  };
}

function toCamelCase(text: string): string {
  const words = text
    .replace(/[^A-Za-z0-9]+/g, " ")
    .trim()
    .split(/\s+/)
    .filter(Boolean);
  if (!words.length) return "processMotif";
  const out = words
    .map((w, i) => {
      const low = w.toLowerCase();
      return i === 0 ? low : low[0].toUpperCase() + low.slice(1);
    })
    .join("");
  return /^[0-9]/.test(out) ? `m_${out}` : out;
}

function toSnakeCase(text: string): string {
  const words = text
    .replace(/[^A-Za-z0-9]+/g, " ")
    .trim()
    .split(/\s+/)
    .filter(Boolean)
    .map((w) => w.toLowerCase());
  const out = words.join("_") || "process_motif";
  return /^[0-9]/.test(out) ? `m_${out}` : out;
}

function fmtVec(arr: number[] | undefined): string {
  if (!arr) return "[]";
  return `[${arr.map((v) => Number(v.toFixed(5))).join(", ")}]`;
}

/**
 * Materialize a `NeurosymbolicHarness` into standalone, human-readable TypeScript code.
 * Every motif becomes a semantically named function with embedded numerical constants,
 * explicit structural specification, and an executable `createMaterializedHarness()` entry point.
 */
export async function materializeToTypeScript(
  harness: NeurosymbolicHarness,
  opts: MaterializeOptions = {},
): Promise<{ code: string; report: ArchitectureReport; functions: string[] }> {
  const report = inspectArchitecture(harness);
  const snap = harness.snapshot();
  const motifs = harness.library.list();
  const usedNames = new Set<string>();
  const functions: string[] = [];

  const uniqueName = (base: string) => {
    let name = base;
    let i = 2;
    while (usedNames.has(name)) {
      name = `${base}${i++}`;
    }
    usedNames.add(name);
    return name;
  };

  const lines: string[] = [
    "/**",
    ` * Materialized Neurosymbolic Process Codebase — ${opts.moduleTitle ?? harness.name} (${harness.id})`,
    " * Auto-compiled from a NeurosymbolicHarness subgraph library + embedded low-rank constants.",
    " *",
    ` * Architecture Report:`,
    ` *   Motifs:               ${report.motifsTotal} (${report.motifsBuiltin} builtin, ${report.motifsInduced} induced)`,
    ` *   Pattern Graph:        ${report.patternNodesTotal} nodes, ${report.patternEdgesTotal} edges, ${report.guardExpressionsTotal} symbolic guards`,
    ` *   Hand-Authored Consts: ${report.handAuthoredConstants}`,
    ` *   Learned Parameters:   ${report.learnedParameters} (dim=${report.embeddingDim}, rank=${report.associatorRank})`,
    " */",
    'import { NeurosymbolicHarness, SubgraphLibrary, LowRankTypedAssociator, type Motif, type OmniInput, type OmniGraph } from "@commandagi/neurosymbolic-harness";',
    "",
    "export const ARCHITECTURE_REPORT = " + JSON.stringify(report, null, 2) + " as const;",
    "",
    "// Embedded low-rank subsymbolic association constants (P, Q, readoutW, edgeFactors)",
    `export const EMBEDDED_ASSOCIATOR = ${JSON.stringify(snap.associator)} as const;`,
    "",
  ];

  const motifBuilders: string[] = [];
  for (const m of motifs) {
    const named = opts.semanticNamer ? await opts.semanticNamer(m) : {};
    const fnName = uniqueName(toCamelCase(named.fnName ?? m.name ?? m.id));
    const doc = named.doc ?? m.description ?? `Process motif (${m.domain} -> ${m.output.kind}, origin=${m.stats.origin})`;
    functions.push(fnName);
    motifBuilders.push(`${fnName}()`);

    lines.push(`/** ${doc} */`);
    lines.push(`export function ${fnName}(): Motif {`);
    lines.push(`  const PROTOTYPE_CONST = ${fmtVec(m.prototype)};`);
    lines.push(`  return {`);
    lines.push(`    id: ${JSON.stringify(m.id)},`);
    lines.push(`    name: ${JSON.stringify(m.name)},`);
    if (m.description) lines.push(`    description: ${JSON.stringify(m.description)},`);
    lines.push(`    domain: ${JSON.stringify(m.domain)},`);
    lines.push(`    priority: ${m.priority},`);
    if (m.fallbackOnly) lines.push(`    fallbackOnly: true,`);
    lines.push(`    pattern: ${JSON.stringify(m.pattern)},`);
    lines.push(`    output: ${JSON.stringify(m.output)},`);
    lines.push(`    prototype: PROTOTYPE_CONST,`);
    lines.push(`    stats: ${JSON.stringify(m.stats)},`);
    lines.push(`  };`);
    lines.push(`}`);
    lines.push("");
  }

  lines.push("/** Instantiate the compiled neurosymbolic model directly from its materialized process functions. */");
  lines.push("export function createMaterializedHarness(): NeurosymbolicHarness {");
  lines.push(`  const motifs: Motif[] = [${motifBuilders.join(", ")}];`);
  lines.push(`  const library = new SubgraphLibrary({ dim: ${report.embeddingDim}, motifs, includeBuiltins: false });`);
  lines.push("  const associator = LowRankTypedAssociator.fromJSON(EMBEDDED_ASSOCIATOR as any);");
  lines.push(`  return new NeurosymbolicHarness({ id: ${JSON.stringify(harness.id)}, name: ${JSON.stringify(harness.name)}, confidenceThreshold: ${harness.confidenceThreshold}, library, associator });`);
  lines.push("}");
  lines.push("");
  lines.push("export async function run(input: OmniGraph | OmniInput) {");
  lines.push("  return createMaterializedHarness().decide(input);");
  lines.push("}");
  lines.push("");

  return { code: lines.join("\n"), report, functions };
}

/**
 * Materialize a `NeurosymbolicHarness` into standalone, human-readable Python code.
 * Every motif becomes a semantically named Python function with embedded numerical constants.
 */
export async function materializeToPython(
  harness: NeurosymbolicHarness,
  opts: MaterializeOptions = {},
): Promise<{ code: string; report: ArchitectureReport; functions: string[] }> {
  const report = inspectArchitecture(harness);
  const snap = harness.snapshot();
  const motifs = harness.library.list();
  const usedNames = new Set<string>();
  const functions: string[] = [];

  const uniqueName = (base: string) => {
    let name = base;
    let i = 2;
    while (usedNames.has(name)) {
      name = `${base}_${i++}`;
    }
    usedNames.add(name);
    return name;
  };

  const pyJson = (v: unknown) =>
    JSON.stringify(v)
      .replace(/\btrue\b/g, "True")
      .replace(/\bfalse\b/g, "False")
      .replace(/\bnull\b/g, "None");

  const lines: string[] = [
    `"""Materialized Neurosymbolic Process Codebase — ${opts.moduleTitle ?? harness.name} (${harness.id})`,
    "",
    "Auto-compiled from a NeurosymbolicHarness subgraph library + embedded low-rank constants.",
    `Motifs: ${report.motifsTotal} (${report.motifsBuiltin} builtin, ${report.motifsInduced} induced)`,
    `Pattern Graph: ${report.patternNodesTotal} nodes, ${report.patternEdgesTotal} edges, ${report.guardExpressionsTotal} symbolic guards`,
    `Hand-Authored Constants: ${report.handAuthoredConstants} | Learned Parameters: ${report.learnedParameters} (dim=${report.embeddingDim}, rank=${report.associatorRank})`,
    '"""',
    "from __future__ import annotations",
    "from neurosymbolic_harness import LowRankTypedAssociator, NeurosymbolicHarness, SubgraphLibrary",
    "",
    `ARCHITECTURE_REPORT = ${pyJson(report)}`,
    `EMBEDDED_ASSOCIATOR = ${pyJson(snap.associator)}`,
    "",
  ];

  const motifCalls: string[] = [];
  for (const m of motifs) {
    const named = opts.semanticNamer ? await opts.semanticNamer(m) : {};
    const fnName = uniqueName(toSnakeCase(named.fnName ?? m.name ?? m.id));
    const doc = named.doc ?? m.description ?? `Process motif (${m.domain} -> ${m.output.kind}, origin=${m.stats.origin})`;
    functions.push(fnName);
    motifCalls.push(`${fnName}()`);

    lines.push(`def ${fnName}() -> dict:`);
    lines.push(`    """${doc}"""`);
    lines.push(`    prototype_const = ${fmtVec(m.prototype)}`);
    lines.push(`    return {`);
    lines.push(`        "id": ${pyJson(m.id)},`);
    lines.push(`        "name": ${pyJson(m.name)},`);
    if (m.description) lines.push(`        "description": ${pyJson(m.description)},`);
    lines.push(`        "domain": ${pyJson(m.domain)},`);
    lines.push(`        "priority": ${m.priority},`);
    if (m.fallbackOnly) lines.push(`        "fallbackOnly": True,`);
    lines.push(`        "pattern": ${pyJson(m.pattern)},`);
    lines.push(`        "output": ${pyJson(m.output)},`);
    lines.push(`        "prototype": prototype_const,`);
    lines.push(`        "stats": ${pyJson(m.stats)},`);
    lines.push(`    }`);
    lines.push("");
  }

  lines.push("def create_materialized_harness() -> NeurosymbolicHarness:");
  lines.push(`    motifs = [${motifCalls.join(", ")}]`);
  lines.push(`    library = SubgraphLibrary(dim=${report.embeddingDim}, motifs=motifs, include_builtins=False)`);
  lines.push("    associator = LowRankTypedAssociator.from_json(EMBEDDED_ASSOCIATOR)");
  lines.push(`    return NeurosymbolicHarness(harness_id=${pyJson(harness.id)}, name=${pyJson(harness.name)}, confidence_threshold=${harness.confidenceThreshold}, library=library, associator=associator)`);
  lines.push("");
  lines.push("def run(inp):");
  lines.push("    return create_materialized_harness().decide(inp)");
  lines.push("");

  return { code: lines.join("\n"), report, functions };
}
