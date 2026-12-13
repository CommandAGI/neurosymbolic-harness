/**
 * Undiscounted Soft–Hard Causal Proof-Based Long-Horizon Planner (`SoftHardProofPlanner`).
 *
 * Synthesizes OpenAI's 2025–2026 proof-based reasoning paradigm (IMO Gold -> First Proof ->
 * natural-language soft intuition coupled with formal/executable kernel checking) with
 * graph-based neurosymbolic planning over BOTH:
 *   1. Mathematical Conjectures & Formal Proof Search (with Lean 4 skeleton export, automatic
 *      counterexample falsification, and strict honesty on open Millennium Prize obligations).
 *   2. Long-Horizon Softly-Defined OS / Multi-App Workflows (Slack + GitHub + Cursor IDE)
 *      where standard discounted Q-learning ($\gamma^t \to 0$) collapses beyond ~15 steps,
 *      while undiscounted AND-OR Lemma Decomposition + Hard State-Diff Witnesses plan cleanly
 *      over arbitrary horizons (30–500+ steps) with zero discount decay!
 */
import { UnifiedWorkspaceWorld, type SimulationFidelityMetadata, type WorkspaceAction } from "./env-contracts.js";
export type ObligationStatus = "HARD_VERIFIED" | "SOFT_HEURISTIC" | "OPEN_OBLIGATION" | "FALSIFIED";
export interface ProofNode {
    id: string;
    goal: string;
    tactic: string;
    status: ObligationStatus;
    confidence: number;
    witness: string;
    children: ProofNode[];
}
export interface CachedProofLemma {
    id: string;
    name: string;
    domain: "math" | "os_workflow";
    preconditions: string[];
    postconditions: string[];
    stepCountCompressed: number;
    actions?: WorkspaceAction[];
    verifiedCount: number;
    softReliability: number;
}
export interface MathProofReport {
    goal: string;
    verdict: ObligationStatus;
    root: ProofNode;
    lean4Skeleton: string;
    counterexample?: string;
    depth: number;
    hardVerifiedLeaves: number;
    openObligations: number;
    latencyMs: number;
    markdownSummary: string;
}
export interface WorkflowProofReport {
    goal: string;
    verdict: ObligationStatus;
    root: ProofNode;
    executedActions: WorkspaceAction[];
    lemmasUsed: string[];
    lemmasInduced: CachedProofLemma[];
    effectiveHorizonSteps: number;
    compressedLemmaSteps: number;
    discountedQSignalAtHorizon: number;
    proofUndiscountedConfidence: number;
    stateDiffVerification: ReturnType<UnifiedWorkspaceWorld["verifyIncidentWorkflowDiff"]>;
    fidelity: SimulationFidelityMetadata;
    latencyMs: number;
    markdownSummary: string;
}
/**
 * Undiscounted Soft–Hard Causal Proof Planner with Reusable Lemma Cache.
 */
export declare class SoftHardProofPlanner {
    private readonly lemmaCache;
    constructor();
    registerLemma(lemma: CachedProofLemma): void;
    listLemmas(): CachedProofLemma[];
    /**
     * Soft–Hard Mathematical Proof Search:
     *   1. Always runs fast automated counterexample falsification FIRST (never waste search on false statements!).
     *   2. Decomposes goals via AND-OR backward subgoals into HARD_VERIFIED leaves or explicit OPEN_OBLIGATION gaps.
     *   3. Exports a clean Lean 4 theorem skeleton (with exact `sorry` markers strictly on open obligations!).
     */
    proveMathGoal(rawGoal: string): MathProofReport;
    private finalizeMathReport;
    /**
     * Long-Horizon Soft–Hard Proof-Based OS Workflow Planner:
     * Solves cross-app Slack + GitHub + Cursor workflows via undiscounted AND-OR Lemma Decomposition,
     * verifies every subgoal against the live `<100 µs` deterministic world state, caches verified
     * sub-workflows as reusable `ProofLemma` skills, and compares undiscounted proof confidence (`1.0`)
     * against discounted Q-learning signal decay (`gamma^H`).
     */
    proveWorkflowGoal(goal: string, world?: UnifiedWorkspaceWorld, options?: {
        modality?: "gui" | "api" | "mcp";
        gamma?: number;
        horizonMultiplier?: number;
    }): WorkflowProofReport;
}
//# sourceMappingURL=proof-planner.d.ts.map