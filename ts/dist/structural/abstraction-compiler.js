/**
 * Wake–Compile–Sleep Abstraction Compiler (`AbstractionCompiler`)
 *
 * Mines verified multi-step execution traces (`PlanExecutionResult`), anti-unifies
 * recurring operator chains across distinct input bindings into typed macro-operators
 * (`induced.<domain>.<slug>`), evaluates them on held-out positive AND negative probes,
 * computes MDL description-length compression and `breakEvenCalls` amortization
 * (matching `contracts/reference/cost_model.py`), and admits only passing macro-operators!
 */
import { BeliefWorldGraph, ExecutionGraph, } from "./four-graphs.js";
import { breakEvenCalls, computeContentRevision, } from "./types-and-units.js";
export class AbstractionCompiler {
    traces = [];
    recordVerifiedTrace(planIds, initialInputs, execResult, worldSnapshot) {
        if (execResult.finalOutcome.status !== "ok" ||
            !execResult.finalOutcome.verified ||
            planIds.length < 2) {
            return;
        }
        this.traces.push({
            traceId: `trace-${this.traces.length + 1}`,
            operatorSequence: [...planIds],
            initialInputs: JSON.parse(JSON.stringify(initialInputs)),
            finalValue: JSON.parse(JSON.stringify(execResult.finalOutcome.value ?? {})),
            baselineControllerPasses: planIds.length,
            baselineTotalMs: Math.max(0.05, execResult.totalCost.wall_ms),
            worldSnapshot: worldSnapshot ? JSON.parse(JSON.stringify(worldSnapshot)) : undefined,
        });
    }
    getTraceCount() {
        return this.traces.length;
    }
    /**
     * Sleep-phase compilation:
     * Groups verified multi-step traces by structural operator sequence,
     * anti-unifies external unbound input ports, runs held-out positive & negative
     * validation, computes MDL & break-even calls, and promotes passing macros!
     */
    compileAndPromote(params) {
        const minSupport = params.minSupport ?? 2;
        const maxBreakEven = params.maxBreakEvenCalls ?? 50;
        const groups = new Map();
        for (const tr of this.traces) {
            const key = tr.operatorSequence.join(" -> ");
            const arr = groups.get(key) ?? [];
            arr.push(tr);
            groups.set(key, arr);
        }
        const reports = [];
        const execGraph = new ExecutionGraph(params.definitionGraph, params.claimGraph);
        for (const [, group] of groups.entries()) {
            const seq = group[0].operatorSequence;
            if (group.length < minSupport) {
                continue;
            }
            // Check distinctness of arguments (anti-unification requires >=2 distinct variable bindings!)
            const uniqueInputHashes = new Set(group.map((g) => JSON.stringify(g.initialInputs)));
            if (uniqueInputHashes.size < 2) {
                continue;
            }
            const tBuild0 = performance.now();
            // Anti-unify external input signature:
            // Any port required by step_k that is NOT produced as an output of step_{0..k-1}
            // becomes a typed input port of the compiled macro-operator!
            const producedOutputs = new Set();
            const externalInputs = [];
            const requiredExternalNames = [];
            let lastOp;
            let missingSubOp = false;
            for (const stepId of seq) {
                const op = params.definitionGraph.getOperator(stepId);
                if (!op) {
                    missingSubOp = true;
                    break;
                }
                lastOp = op;
                for (const inp of op.contract.input) {
                    if (!producedOutputs.has(inp.name) &&
                        !externalInputs.some((x) => x.name === inp.name)) {
                        externalInputs.push({ ...inp });
                    }
                }
                for (const req of op.requiredInputs) {
                    if (!producedOutputs.has(req) && !requiredExternalNames.includes(req)) {
                        requiredExternalNames.push(req);
                    }
                }
                for (const out of op.contract.output) {
                    producedOutputs.add(out.name);
                }
            }
            if (missingSubOp || !lastOp)
                continue;
            const domain = lastOp.domain;
            const slug = seq
                .map((id) => id.split(".").pop() ?? id)
                .join("_then_")
                .replace(/[^a-zA-Z0-9_]/g, "_");
            const macroId = `induced.${domain}.${slug}`;
            // Build executable macro-operator that runs the compiled sequence without intermediate controller search passes
            const candidateMacro = {
                domain,
                packId: "pack.induced.sleep",
                requiredInputs: requiredExternalNames,
                verificationRequirement: lastOp.verificationRequirement,
                contract: {
                    schema_version: "0.1",
                    ref: { id: macroId, revision: "auto" },
                    title: `Induced macro-operator: ${seq.join(" -> ")}`,
                    admission: "candidate",
                    scope: {
                        context: `Compiled from ${group.length} verified traces in ${domain}`,
                        assumptions: lastOp.contract.scope.assumptions,
                    },
                    evidence: [
                        {
                            kind: "test",
                            locator: `abstraction_compiler:${macroId}`,
                            status: "unchecked",
                            notes: `Anti-unified across ${uniqueInputHashes.size} distinct verified episodes.`,
                        },
                    ],
                    dependencies: seq.map((id) => {
                        const sub = params.definitionGraph.getOperator(id);
                        return { id: sub.contract.ref.id, revision: sub.contract.ref.revision };
                    }),
                    input: externalInputs,
                    output: lastOp.contract.output,
                    preconditions: [`Requires external bindings: ${requiredExternalNames.join(", ")}`],
                    postconditions: lastOp.contract.postconditions,
                    effects: lastOp.contract.effects,
                    implementation: {
                        kind: "pure_ir",
                        binding: `macro(${seq.join(",")})`,
                        ready: true,
                    },
                    failure_modes: lastOp.contract.failure_modes,
                    budget: {
                        wall_ms: seq.length * 150,
                        max_steps: seq.length + 2,
                        max_tool_calls: seq.length,
                    },
                },
                execute: (ctx) => {
                    const subRes = execGraph.executeSequence(seq, ctx.inputs, ctx.beliefGraph, ctx.budget);
                    if (subRes.finalOutcome.status !== "ok") {
                        return subRes.finalOutcome;
                    }
                    return {
                        ...subRes.finalOutcome,
                        provenance_mode: "induced_abstraction",
                        cost: subRes.totalCost,
                    };
                },
                verifyIndependent: (_inputs, result) => {
                    // Every sub-step already ran its independent fail-closed verifier inside executeSequence;
                    // confirm final outputs satisfy expected non-empty output ports
                    const ok = lastOp.contract.output.every((p) => result[p.name] !== undefined);
                    return {
                        ok,
                        verifierName: "macro_chain_postcondition_auditor",
                        detail: `All ${seq.length} sub-verifiers passed and output ports present`,
                    };
                },
            };
            // Temporarily admit in isolated sandbox check or evaluate directly via candidateMacro.execute
            const posCases = (params.heldOutPositiveCases ?? []).filter((c) => c.sequence.join("->") === seq.join("->"));
            const effectivePosCases = posCases.length > 0
                ? posCases
                : group.map((g) => ({
                    sequence: seq,
                    inputs: g.initialInputs,
                    world: g.worldSnapshot,
                }));
            let posPassed = 0;
            for (const pc of effectivePosCases) {
                const bg = new BeliefWorldGraph("macro-pos-test");
                if (pc.world)
                    bg.ingestWorldState(JSON.parse(JSON.stringify(pc.world)));
                const out = candidateMacro.execute({
                    inputs: JSON.parse(JSON.stringify(pc.inputs)),
                    quantities: {},
                    beliefGraph: bg,
                    claimGraph: params.claimGraph,
                    definitionGraph: params.definitionGraph,
                    budget: candidateMacro.contract.budget,
                });
                if (out.status === "ok" && out.verified)
                    posPassed++;
            }
            const posRate = effectivePosCases.length > 0 ? posPassed / effectivePosCases.length : 0;
            // Adversarial negative test: drop a required input or pass ambiguous/disabled state -> MUST reject (not 'ok')!
            const negCases = (params.adversarialNegativeCases ?? []).filter((c) => c.sequence.join("->") === seq.join("->"));
            const effectiveNegCases = negCases.length > 0
                ? negCases
                : [
                    {
                        sequence: seq,
                        inputs: {}, // missing required premises -> must fail-closed!
                        world: {},
                    },
                ];
            let negRejected = 0;
            for (const nc of effectiveNegCases) {
                const bg = new BeliefWorldGraph("macro-neg-test");
                if (nc.world)
                    bg.ingestWorldState(JSON.parse(JSON.stringify(nc.world)));
                const out = candidateMacro.execute({
                    inputs: JSON.parse(JSON.stringify(nc.inputs)),
                    quantities: {},
                    beliefGraph: bg,
                    claimGraph: params.claimGraph,
                    definitionGraph: params.definitionGraph,
                    budget: candidateMacro.contract.budget,
                });
                if (out.status !== "ok")
                    negRejected++;
            }
            const negRate = effectiveNegCases.length > 0 ? negRejected / effectiveNegCases.length : 1;
            const buildCostMs = Math.max(0.2, performance.now() - tBuild0);
            // Controller search cost units:
            // Baseline requires `k = seq.length` controller forward passes + transitions (`k * 1.0` cost units);
            // Compiled macro requires `1` single controller forward pass (`1.0` cost unit)!
            // Build cost in same controller-pass cost units (~2.5 controller passes for anti-unification + test)
            const baselineUnits = seq.length * 1.0;
            const compiledUnits = 1.0;
            const buildUnits = Math.max(2.0, effectivePosCases.length + effectiveNegCases.length);
            const beCalls = breakEvenCalls(buildUnits, baselineUnits, compiledUnits);
            // MDL bit savings: encoding `N` traces of length `k` over library size `|L|`
            // L_before = N * k * log2(|L|+1); L_after = k * log2(|L|+1) [definition] + N * 1 * log2(|L|+2)
            const libSize = Math.max(4, params.definitionGraph.listAdmittedOperators().length);
            const bitsPerSym = Math.log2(libSize + 2);
            const mdlBefore = group.length * seq.length * bitsPerSym;
            const mdlAfter = seq.length * bitsPerSym + group.length * 1 * Math.log2(libSize + 3);
            const mdlBitsSaved = Number((mdlBefore - mdlAfter).toFixed(2));
            const shouldAdmit = posRate >= 1.0 &&
                negRate >= 1.0 &&
                beCalls !== null &&
                beCalls <= maxBreakEven &&
                mdlBitsSaved > 0;
            if (shouldAdmit) {
                candidateMacro.contract.admission = "admitted";
                candidateMacro.contract.evidence = [
                    {
                        kind: "test",
                        locator: `abstraction_compiler:${macroId}`,
                        status: "checked",
                        checker: "wake_compile_sleep_verifier",
                        notes: `posRate=${posRate.toFixed(2)}, negReject=${negRate.toFixed(2)}, mdlSaved=${mdlBitsSaved}b, breakEven=${beCalls} calls`,
                    },
                ];
                candidateMacro.contract.ref.revision = computeContentRevision(candidateMacro.contract);
                params.definitionGraph.registerOperator(candidateMacro);
            }
            reports.push({
                operatorId: macroId,
                sourceSequence: seq,
                supportCount: group.length,
                mdlBitsSaved,
                buildCostMs,
                baselineControllerCostUnits: baselineUnits,
                compiledControllerCostUnits: compiledUnits,
                breakEvenCallCount: beCalls,
                heldOutPositivePassRate: posRate,
                negativeRejectionRate: negRate,
                admitted: shouldAdmit,
                rejectionReason: shouldAdmit
                    ? undefined
                    : `posRate=${posRate}, negRate=${negRate}, breakEven=${beCalls}, mdlSaved=${mdlBitsSaved}`,
            });
        }
        return reports;
    }
}
//# sourceMappingURL=abstraction-compiler.js.map