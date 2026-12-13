/**
 * Pearl Structural Causal Model (SCM) & Do-Calculus Engine (Pearl 1995 / 2000).
 *
 * Operationalizes all three rungs of the Ladder of Causation:
 *   - Rung 1 (Association / Observation)   : P(Y = 1 | E) via exact enumeration over DAG variables
 *   - Rung 2 (Intervention / Do-Calculus)  : P(Y = 1 | do(X = x)) via graph mutilation (cutting PA_X -> X)
 *   - Rung 3 (Counterfactuals)             : P(Y_x = 1 | E) via Abduction -> Action -> Prediction!
 *
 * Also integrates with external ConceptNet `Causes` edges & live user causal assertions
 * ("rain causes wet grass", "sprinkler causes wet grass", "wet grass causes slippery ground")
 * so the system answers natural intervention & counterfactual queries directly.
 */
import type { KnowledgeGraphAdapter } from "./logic-tms.js";
export interface CausalNode {
    name: string;
    parents: Array<{
        parent: string;
        strength: number;
    }>;
    basePrior: number;
}
export interface CounterfactualResult {
    queryVar: string;
    observed: Record<string, 0 | 1>;
    intervention: Record<string, 0 | 1>;
    probObserved: number;
    probIntervened: number;
    probCounterfactual: number;
    explanation: string;
}
export declare class StructuralCausalModel {
    private readonly nodes;
    constructor();
    ensureNode(rawName: string, basePrior?: number): CausalNode;
    addCausalEdge(rawCause: string, rawEffect: string, strength?: number, causePrior?: number): void;
    getVariables(): string[];
    /** Local conditional probability P(V=1 | assignment to parents) under Noisy-OR structural equation. */
    private localProb;
    /** Topological order of active causal subgraph (capped at 12 vars for exact enumeration). */
    private topoSort;
    /** Collect connected component containing `seedVars` (up to 10 variables for exact Bayesian inference). */
    private relevantSubgraph;
    /** Rung 1 & Rung 2: Compute P(queryVar = 1 | evidence, do(intervention)) via exact enumeration & graph mutilation. */
    queryProbability(rawQueryVar: string, evidence?: Record<string, 0 | 1>, intervention?: Record<string, 0 | 1>): number;
    /**
     * Rung 3 Counterfactual: P(Y_{do(X=x)} = 1 | Observed E)
     * Implements Pearl's exact 3-step Abduction -> Action -> Prediction over latent exogenous causes!
     */
    counterfactual(rawQueryVar: string, observed: Record<string, 0 | 1>, intervention: Record<string, 0 | 1>): CounterfactualResult;
    /** Trace causal chain(s) from cause -> effect across BOTH local SCM and SQLite ConceptNet `Causes` edges! */
    traceCausalChain(rawCause: string, rawEffect: string, kg?: KnowledgeGraphAdapter | null): string[];
    /** Parse single OR compound natural causal statements ("X causes Y", "rain causes wet pavement, and sprinklers also cause wet pavement") to expand the live SCM! */
    tryLearnCausalStatement(text: string): {
        cause: string;
        effect: string;
        reply: string;
    } | null;
    /** Answer natural intervention & counterfactual queries ("what happens if we intervene on rain=0 given wet grass=1?", "if it rained and the sprinkler was off, and the pavement is wet, would the pavement still be wet if it hadn't rained?"). */
    tryAnswerCausalQuery(text: string, kg?: KnowledgeGraphAdapter | null): {
        handled: true;
        answer: string;
    } | null;
}
//# sourceMappingURL=causal.d.ts.map