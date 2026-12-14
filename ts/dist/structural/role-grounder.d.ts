/**
 * Ontological Affordance & Dimensional Role Grounder + Multi-Turn Counterfactual
 * Perturbation & Symbolic Parameter-Invariance Engine (`ts/src/structural/role-grounder.ts`).
 *
 * Bridges messy human physical/engineering phrasing (e.g. "hang a 2kg sensor pod from a
 * 1.8m cable on a crane and the wind gusts it out to like 50 degrees, how slow is it swinging?"
 * -> "what if we shorten the cable to 90 cm?" -> "wait does the 2kg mass change the period or nah?")
 * into typed operator port bindings, counterfactual re-executions, and invariance proofs.
 */
import type { BeliefWorldGraph, DefinitionGraph, ExecutionGraph } from "./four-graphs.js";
import { type Outcome, type Quantity } from "./types-and-units.js";
export interface ExtractedQuantityMention {
    rawToken: string;
    value: number;
    unit: string;
    quantity: Quantity;
    isAngle: boolean;
    contextWindow: string;
}
export declare function scanQuantitiesInPrompt(prompt: string): ExtractedQuantityMention[];
/**
 * Ontological Affordance Grounding:
 * Maps natural physical descriptions (cables, cranes, pods, gusts, ice in hot oil, carry in addition,
 * multi-startup triage) to typed operator bindings without requiring literal variable names!
 */
export declare function groundAffordancesAndRoles(prompt: string, baseBindings: Record<string, unknown>): {
    bindings: Record<string, unknown>;
    unboundQuantities: Record<string, string>;
    inferredDomainSignals: string[];
};
export declare function tryResolvePhysicsTaskFrameFollowUp(params: {
    prompt: string;
    beliefGraph: BeliefWorldGraph;
    definitionGraph: DefinitionGraph;
    executionGraph: ExecutionGraph;
}): {
    handled: boolean;
    responseText: string;
    outcome: Outcome<Record<string, unknown>>;
    selectedPlan: string[];
} | null;
//# sourceMappingURL=role-grounder.d.ts.map