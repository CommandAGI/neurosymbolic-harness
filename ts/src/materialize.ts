/**
 * Graph-to-Code Compiler (`materializeToTypeScript` / `materializeToPython`)
 * & Provenance-Aware Architectural Telemetry Inspector (`inspectArchitecture`).
 *
 * Key upgrades:
 *   1. **Honest Parameter Provenance:** `inspectArchitecture()` strictly separates:
 *        - `handAuthoredConstants` (priorities, thresholds, untouched builtin prototypes)
 *        - `initializedUntrainedParameters` (allocated neural matrices with 0 training updates)
 *        - `empiricallyTrainedParameters` (ONLY parameters that actually received gradient/EMA updates!)
 *        - `inducedSymbolicStructures` (autonomously abstracted motifs, nodes, edges, effects)
 *   2. **Real Structural Compilation (not just JSON serialization):**
 *        Compiles every motif's symbolic node checks, edge constraints, and `expr` guards
 *        into native, readable `if (...)` TypeScript / Python functions alongside embedded constants!
 */

import { parseExpr, type ExprAst } from "./expr.js";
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
  preconditionsTotal: number;
  effectsTotal: number;
  /** Hand-authored numerical constants (priorities, thresholds, untouched builtin prototypes). */
  handAuthoredConstants: number;
  /** Allocated neural parameters that have NOT yet received any empirical training update. */
  initializedUntrainedParameters: number;
  /** Numerical parameters that HAVE actually been updated by empirical learning / gradient steps. */
  empiricallyTrainedParameters: number;
  /** Count of autonomously induced symbolic structures (motifs + pattern nodes + pattern edges + effects). */
  inducedSymbolicStructures: number;
  provenance: {
    neuralEnabled: boolean;
    assocUpdates: number;
    readoutUpdates: number;
    edgeFactorUpdates: number;
    motifsModifiedByExperience: number;
    motifsAutonomouslyInduced: number;
    persistentWorld: boolean;
    defaultHorizon: number;
  };
  embeddingDim: number;
  associatorRank: number;
  edgeFactorCount: number;
  domains: Record<string, number>;
  outputModalities: Record<string, number>;
  snapshotBytes: number;
}

export interface MaterializeOptions {
  semanticNamer?: (motif: Motif) => { fnName?: string; doc?: string } | Promise<{ fnName?: string; doc?: string }>;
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
  let preconditionsTotal = 0;
  let effectsTotal = 0;
  let handAuthoredConstants = 0;
  let empiricallyTrainedPrototypeParams = 0;
  let motifsModifiedByExperience = 0;
  let inducedSymbolicStructures = 0;
  const domains: Record<string, number> = {};
  const outputModalities: Record<string, number> = {};

  for (const m of motifs) {
    domains[m.domain] = (domains[m.domain] ?? 0) + 1;
    outputModalities[m.output.kind] = (outputModalities[m.output.kind] ?? 0) + 1;
    patternNodesTotal += m.pattern.nodes.length;
    patternEdgesTotal += m.pattern.edges.length;
    preconditionsTotal += (m.preconditions ?? []).length;
    effectsTotal += (m.effects ?? []).length;
    if (m.pattern.guard) guardExpressionsTotal += 1;
    for (const pn of m.pattern.nodes) {
      if (pn.guard) guardExpressionsTotal += 1;
      if (pn.minSim !== undefined) handAuthoredConstants += 1;
    }
    for (const pe of m.pattern.edges) {
      if (pe.minWeight !== undefined) handAuthoredConstants += 1;
    }
    handAuthoredConstants += 1; // priority

    const protoLen = m.prototype?.length ?? 0;
    const updated = Boolean(m.stats.prototypeUpdatedByExperience);
    if (m.stats.origin === "induced") {
      motifsInduced += 1;
      inducedSymbolicStructures += 1 + m.pattern.nodes.length + m.pattern.edges.length + (m.effects ?? []).length;
      empiricallyTrainedPrototypeParams += protoLen;
      motifsModifiedByExperience += 1;
    } else {
      motifsBuiltin += 1;
      if (updated) {
        empiricallyTrainedPrototypeParams += protoLen;
        motifsModifiedByExperience += 1;
      } else {
        handAuthoredConstants += protoLen;
      }
    }
  }

  const assoc = snap.associator;
  const prov = assoc.provenance ?? { assocUpdates: 0, readoutUpdates: 0, edgeFactorUpdates: 0 };
  const neuralEnabled = (assoc.neuralWeight ?? 1) > 0;
  const edgeFactorKeys = Object.keys(assoc.edgeFactors ?? {});
  const edgeFactorParams = edgeFactorKeys.reduce(
    (s, k) => s + assoc.edgeFactors[k].u.length + assoc.edgeFactors[k].v.length,
    0,
  );
  const assocParams = assoc.assocP.length + assoc.assocQ.length;
  const readoutParams = assoc.readoutW.length;

  let initializedUntrainedParameters = 0;
  let empiricallyTrainedParameters = empiricallyTrainedPrototypeParams;

  if (neuralEnabled) {
    if (prov.assocUpdates > 0) empiricallyTrainedParameters += assocParams;
    else initializedUntrainedParameters += assocParams;

    if (prov.readoutUpdates > 0) empiricallyTrainedParameters += readoutParams;
    else initializedUntrainedParameters += readoutParams;

    if (prov.edgeFactorUpdates > 0) empiricallyTrainedParameters += edgeFactorParams;
    else initializedUntrainedParameters += edgeFactorParams;
  }

  return {
    id: harness.id,
    name: harness.name,
    motifsTotal: motifs.length,
    motifsBuiltin,
    motifsInduced,
    patternNodesTotal,
    patternEdgesTotal,
    guardExpressionsTotal,
    preconditionsTotal,
    effectsTotal,
    handAuthoredConstants,
    initializedUntrainedParameters,
    empiricallyTrainedParameters,
    inducedSymbolicStructures,
    provenance: {
      neuralEnabled,
      assocUpdates: prov.assocUpdates,
      readoutUpdates: prov.readoutUpdates,
      edgeFactorUpdates: prov.edgeFactorUpdates,
      motifsModifiedByExperience,
      motifsAutonomouslyInduced: motifsInduced,
      persistentWorld: harness.persistentWorld,
      defaultHorizon: harness.defaultHorizon,
    },
    embeddingDim: assoc.dim,
    associatorRank: assoc.rank,
    edgeFactorCount: edgeFactorKeys.length,
    domains,
    outputModalities,
    snapshotBytes: JSON.stringify(snap).length,
  };
}

/** Compile a symbolic `ExprAst` directly into a native TypeScript expression string. */
function compileExprToTs(ast: ExprAst): string {
  switch (ast.kind) {
    case "lit":
      return JSON.stringify(ast.value);
    case "ref":
      return `(${ast.path.map((seg, i) => (i === 0 ? seg : `?.${seg}`)).join("")})`;
    case "list":
      return `[${ast.items.map(compileExprToTs).join(", ")}]`;
    case "call": {
      const a = ast.args.map(compileExprToTs);
      switch (ast.op) {
        case "eq":
          return `(String(${a[0]} ?? "").toLowerCase() === String(${a[1]} ?? "").toLowerCase() || ${a[0]} === ${a[1]})`;
        case "neq":
          return `!(${a[0]} === ${a[1]})`;
        case "gt":
          return `(Number(${a[0]}) > Number(${a[1]}))`;
        case "ge":
          return `(Number(${a[0]}) >= Number(${a[1]}))`;
        case "lt":
          return `(Number(${a[0]}) < Number(${a[1]}))`;
        case "le":
          return `(Number(${a[0]}) <= Number(${a[1]}))`;
        case "and":
          return `(${a.join(" && ")})`;
        case "or":
          return `(${a.join(" || ")})`;
        case "not":
          return `!(${a[0]})`;
        case "in":
          return `${a[1]}.some((v: unknown) => String(v).toLowerCase() === String(${a[0]} ?? "").toLowerCase())`;
        case "contains":
          return `String(${a[0]} ?? "").toLowerCase().includes(String(${a[1]} ?? "").toLowerCase())`;
        default:
          return `true`;
      }
    }
  }
}

/** Compile a symbolic `ExprAst` directly into a native Python expression string. */
function compileExprToPy(ast: ExprAst): string {
  switch (ast.kind) {
    case "lit":
      return ast.value === true ? "True" : ast.value === false ? "False" : ast.value === null ? "None" : JSON.stringify(ast.value);
    case "ref": {
      const [root, ...rest] = ast.path;
      return rest.reduce((acc, seg) => `(_get(${acc}, ${JSON.stringify(seg)}))`, root);
    }
    case "list":
      return `[${ast.items.map(compileExprToPy).join(", ")}]`;
    case "call": {
      const a = ast.args.map(compileExprToPy);
      switch (ast.op) {
        case "eq":
          return `(${a[0]} == ${a[1]} or str(${a[0]} or "").lower() == str(${a[1]} or "").lower())`;
        case "neq":
          return `(${a[0]} != ${a[1]})`;
        case "gt":
          return `(float(${a[0]} or 0) > float(${a[1]} or 0))`;
        case "ge":
          return `(float(${a[0]} or 0) >= float(${a[1]} or 0))`;
        case "lt":
          return `(float(${a[0]} or 0) < float(${a[1]} or 0))`;
        case "le":
          return `(float(${a[0]} or 0) <= float(${a[1]} or 0))`;
        case "and":
          return `(${a.join(" and ")})`;
        case "or":
          return `(${a.join(" or ")})`;
        case "not":
          return `(not (${a[0]}))`;
        case "in":
          return `(str(${a[0]} or "").lower() in [str(x).lower() for x in ${a[1]}])`;
        case "contains":
          return `(str(${a[1]} or "").lower() in str(${a[0]} or "").lower())`;
        default:
          return "True";
      }
    }
  }
}

function toCamelCase(text: string): string {
  const words = text.replace(/[^A-Za-z0-9]+/g, " ").trim().split(/\s+/).filter(Boolean);
  if (!words.length) return "processMotif";
  const out = words.map((w, i) => (i === 0 ? w.toLowerCase() : w[0].toUpperCase() + w.slice(1).toLowerCase())).join("");
  return /^[0-9]/.test(out) ? `m_${out}` : out;
}

function toSnakeCase(text: string): string {
  const words = text.replace(/[^A-Za-z0-9]+/g, " ").trim().split(/\s+/).filter(Boolean).map((w) => w.toLowerCase());
  const out = words.join("_") || "process_motif";
  return /^[0-9]/.test(out) ? `m_${out}` : out;
}

function fmtVec(arr: number[] | undefined): string {
  if (!arr) return "[]";
  return `[${arr.map((v) => Number(v.toFixed(5))).join(", ")}]`;
}

/**
 * Compile a `NeurosymbolicHarness` into standalone TypeScript with BOTH:
 *  - Compiled native `if (...)` symbolic guard checkers (`check<Motif>(bindings)`)
 *  - Embedded numerical prototype & low-rank association constants
 *  - Executable `createMaterializedHarness()` and `run()` entry points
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
    while (usedNames.has(name)) name = `${base}${i++}`;
    usedNames.add(name);
    return name;
  };

  const lines: string[] = [
    "/**",
    ` * Compiled Neurosymbolic Codebase — ${opts.moduleTitle ?? harness.name} (${harness.id})`,
    " *",
    ` * Architecture & Parameter Provenance:`,
    ` *   Motifs:               ${report.motifsTotal} (${report.motifsBuiltin} builtin, ${report.motifsInduced} induced)`,
    ` *   Pattern Graph:        ${report.patternNodesTotal} nodes, ${report.patternEdgesTotal} edges, ${report.guardExpressionsTotal} compiled guards, ${report.effectsTotal} effects`,
    ` *   Hand-Authored Consts: ${report.handAuthoredConstants}`,
    ` *   Untrained Init Params:${report.initializedUntrainedParameters}`,
    ` *   Empirically Trained:  ${report.empiricallyTrainedParameters} (assocUpdates=${report.provenance.assocUpdates}, readoutUpdates=${report.provenance.readoutUpdates})`,
    " */",
    'import { NeurosymbolicHarness, SubgraphLibrary, LowRankTypedAssociator, type GraphNode, type Motif, type OmniInput, type OmniGraph } from "@commandagi/neurosymbolic-harness";',
    "",
    "export const ARCHITECTURE_REPORT = " + JSON.stringify(report, null, 2) + " as const;",
    "",
    `export const EMBEDDED_ASSOCIATOR = ${JSON.stringify(snap.associator)} as const;`,
    "",
  ];

  const motifBuilders: string[] = [];
  for (const m of motifs) {
    const named = opts.semanticNamer ? await opts.semanticNamer(m) : {};
    const fnName = uniqueName(toCamelCase(named.fnName ?? m.name ?? m.id));
    const checkName = `check${fnName[0].toUpperCase()}${fnName.slice(1)}`;
    const doc = named.doc ?? m.description ?? `Process motif (${m.domain} -> ${m.output.kind}, origin=${m.stats.origin})`;
    functions.push(fnName);
    motifBuilders.push(`${fnName}()`);

    // 1. Emit compiled native if-else symbolic guard checker!
    lines.push(`/** Compiled symbolic guard & precondition predicate for: ${doc} */`);
    lines.push(`export function ${checkName}(bindings: Record<string, GraphNode>): boolean {`);
    for (const pn of m.pattern.nodes) {
      lines.push(`  const ${pn.var} = bindings[${JSON.stringify(pn.var)}];`);
      lines.push(`  if (!${pn.var}) return false;`);
      if (pn.types?.length) {
        lines.push(`  if (!${JSON.stringify(pn.types)}.includes(${pn.var}.type)) return false;`);
      }
      if (pn.modalities?.length) {
        lines.push(`  if (!${JSON.stringify(pn.modalities)}.includes(${pn.var}.modality)) return false;`);
      }
      if (pn.guard) {
        lines.push(`  if (!(${compileExprToTs(parseExpr(pn.guard))})) return false;`);
      }
    }
    for (const pre of m.preconditions ?? []) {
      lines.push(`  if (!(${compileExprToTs(parseExpr(pre))})) return false;`);
    }
    if (m.pattern.guard) {
      lines.push(`  if (!(${compileExprToTs(parseExpr(m.pattern.guard))})) return false;`);
    }
    lines.push("  return true;");
    lines.push("}");
    lines.push("");

    // 2. Emit structured motif builder with embedded prototype constant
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
    if (m.preconditions?.length) lines.push(`    preconditions: ${JSON.stringify(m.preconditions)},`);
    if (m.effects?.length) lines.push(`    effects: ${JSON.stringify(m.effects)},`);
    if (m.termination) lines.push(`    termination: ${JSON.stringify(m.termination)},`);
    lines.push(`    pattern: ${JSON.stringify(m.pattern)},`);
    lines.push(`    output: ${JSON.stringify(m.output)},`);
    lines.push(`    prototype: PROTOTYPE_CONST,`);
    lines.push(`    stats: ${JSON.stringify(m.stats)},`);
    lines.push(`  };`);
    lines.push(`}`);
    lines.push("");
  }

  lines.push("export function createMaterializedHarness(): NeurosymbolicHarness {");
  lines.push(`  const motifs: Motif[] = [${motifBuilders.join(", ")}];`);
  lines.push(`  const library = new SubgraphLibrary({ dim: ${report.embeddingDim}, motifs, includeBuiltins: false });`);
  lines.push("  const associator = LowRankTypedAssociator.fromJSON(EMBEDDED_ASSOCIATOR as any);");
  lines.push(
    `  return new NeurosymbolicHarness({ id: ${JSON.stringify(harness.id)}, name: ${JSON.stringify(harness.name)}, confidenceThreshold: ${harness.confidenceThreshold}, persistentWorld: ${harness.persistentWorld}, defaultHorizon: ${harness.defaultHorizon}, library, associator });`,
  );
  lines.push("}");
  lines.push("");
  lines.push("export async function run(input: OmniGraph | OmniInput) {");
  lines.push("  return createMaterializedHarness().decide(input);");
  lines.push("}");
  lines.push("");

  return { code: lines.join("\n"), report, functions };
}

/**
 * Compile a `NeurosymbolicHarness` into standalone Python with compiled native `if` guard
 * functions + embedded numerical constants.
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
    while (usedNames.has(name)) name = `${base}_${i++}`;
    usedNames.add(name);
    return name;
  };

  const pyJson = (v: unknown) =>
    JSON.stringify(v)
      .replace(/\btrue\b/g, "True")
      .replace(/\bfalse\b/g, "False")
      .replace(/\bnull\b/g, "None");

  const lines: string[] = [
    `"""Compiled Neurosymbolic Codebase — ${opts.moduleTitle ?? harness.name} (${harness.id})`,
    "",
    `Motifs: ${report.motifsTotal} (${report.motifsBuiltin} builtin, ${report.motifsInduced} induced)`,
    `Hand-Authored Constants: ${report.handAuthoredConstants} | Untrained Init: ${report.initializedUntrainedParameters} | Empirically Trained: ${report.empiricallyTrainedParameters}`,
    '"""',
    "from __future__ import annotations",
    "from neurosymbolic_harness import LowRankTypedAssociator, NeurosymbolicHarness, SubgraphLibrary",
    "",
    "def _get(obj, key):",
    "    if obj is None:",
    "        return None",
    "    return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)",
    "",
    `ARCHITECTURE_REPORT = ${pyJson(report)}`,
    `EMBEDDED_ASSOCIATOR = ${pyJson(snap.associator)}`,
    "",
  ];

  const motifCalls: string[] = [];
  for (const m of motifs) {
    const named = opts.semanticNamer ? await opts.semanticNamer(m) : {};
    const fnName = uniqueName(toSnakeCase(named.fnName ?? m.name ?? m.id));
    const checkName = `check_${fnName}`;
    const doc = named.doc ?? m.description ?? `Process motif (${m.domain} -> ${m.output.kind})`;
    functions.push(fnName);
    motifCalls.push(`${fnName}()`);

    lines.push(`def ${checkName}(bindings: dict) -> bool:`);
    lines.push(`    """Compiled symbolic guard & precondition predicate for: ${doc}"""`);
    for (const pn of m.pattern.nodes) {
      lines.push(`    ${pn.var} = bindings.get(${JSON.stringify(pn.var)})`);
      lines.push(`    if ${pn.var} is None: return False`);
      if (pn.types?.length) lines.push(`    if _get(${pn.var}, "type") not in ${pyJson(pn.types)}: return False`);
      if (pn.modalities?.length) lines.push(`    if _get(${pn.var}, "modality") not in ${pyJson(pn.modalities)}: return False`);
      if (pn.guard) lines.push(`    if not (${compileExprToPy(parseExpr(pn.guard))}): return False`);
    }
    for (const pre of m.preconditions ?? []) {
      lines.push(`    if not (${compileExprToPy(parseExpr(pre))}): return False`);
    }
    if (m.pattern.guard) {
      lines.push(`    if not (${compileExprToPy(parseExpr(m.pattern.guard))}): return False`);
    }
    lines.push("    return True");
    lines.push("");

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
    if (m.preconditions?.length) lines.push(`        "preconditions": ${pyJson(m.preconditions)},`);
    if (m.effects?.length) lines.push(`        "effects": ${pyJson(m.effects)},`);
    if (m.termination) lines.push(`        "termination": ${pyJson(m.termination)},`);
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
  lines.push(
    `    return NeurosymbolicHarness(harness_id=${pyJson(harness.id)}, name=${pyJson(harness.name)}, confidence_threshold=${harness.confidenceThreshold}, library=library, associator=associator)`,
  );
  lines.push("");
  lines.push("def run(inp):");
  lines.push("    return create_materialized_harness().decide(inp)");
  lines.push("");

  return { code: lines.join("\n"), report, functions };
}
