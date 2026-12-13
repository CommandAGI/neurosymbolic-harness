/**
 * Evidence-Grounded Application Contract Compiler (Trace2World Pattern) &
 * Unified Multi-App Deterministic Workspace (Slack + GitHub + Cursor IDE)
 * with Explicit Simulation Fidelity Metadata.
 *
 * Core Invariants:
 *   1. GUI == API == MCP State Parity:
 *      Every action via GUI click/type, REST API call, or MCP tool call mutates the EXACT SAME
 *      deterministic state store (`UnifiedWorkspaceState`). Never duplicate business logic.
 *   2. Explicit Speed-vs-Fidelity Metadata:
 *      Honest telemetry comparing this `<100 µs` deterministic micro-world against trace-reconstructed
 *      apps (Trace2World/WebHarbor) and full Linux VMs / unkernels (QEMU/KVM/ComputaCo heavy).
 *   3. Independent State-Diff Reward Verifiers (Agent-Diff / WebArena-Verified pattern):
 *      Rewards check exact post-state diffs & collateral-damage invariants independently of the agent.
 *   4. Trace2World Semantic Contract Compiler (`compileContractFromTraces`):
 *      Extracts state schemas, action preconditions/postconditions, and replay verifiers directly
 *      from partial interaction traces BEFORE implementation.
 */
export type FidelityTier = "micro_deterministic" | "trace_reconstructed" | "full_vm_unkernel";
export type InteractionModality = "gui" | "api" | "mcp";
export interface SimulationFidelityMetadata {
    fidelityTier: FidelityTier;
    environmentId: string;
    apps: string[];
    measuredStepLatencyUs: number;
    measuredSnapshotLatencyUs: number;
    deterministicReplay: boolean;
    workflowParityScore: number;
    speedupVsFullVm: string;
    tradeoffNote: string;
    knownLimitations: string[];
}
export interface SlackMessage {
    id: string;
    channel: string;
    author: string;
    text: string;
    threadTs?: string;
    reactions: string[];
}
export interface GitHubIssue {
    number: number;
    title: string;
    body: string;
    state: "open" | "closed";
    labels: string[];
    assignee?: string;
}
export interface GitHubPullRequest {
    number: number;
    title: string;
    branch: string;
    diff: string;
    state: "open" | "merged" | "closed";
    ciStatus: "pending" | "passing" | "failing";
    reviews: Array<{
        reviewer: string;
        status: "approved" | "changes_requested";
    }>;
}
export interface UnifiedWorkspaceState {
    persona: {
        name: string;
        handle: string;
        email: string;
        role: string;
    };
    slack: {
        activeChannel: string;
        channels: Record<string, SlackMessage[]>;
    };
    github: {
        repo: string;
        defaultBranch: string;
        currentBranch: string;
        issues: GitHubIssue[];
        pullRequests: GitHubPullRequest[];
    };
    cursor: {
        openFile: string;
        files: Record<string, string>;
        diagnostics: Array<{
            file: string;
            line: number;
            message: string;
        }>;
        lastTestRun: {
            passed: boolean;
            output: string;
        } | null;
    };
    actionLog: Array<{
        step: number;
        app: string;
        modality: InteractionModality;
        op: string;
        args: Record<string, unknown>;
    }>;
}
export interface WorkspaceAction {
    app: "slack" | "github" | "cursor";
    modality: InteractionModality;
    op: string;
    args: Record<string, unknown>;
}
export interface WorkspaceStepResult {
    ok: boolean;
    latencyUs: number;
    changedPaths: string[];
    observation: string;
    error?: string;
}
/**
 * Deterministic, forkable, `<100 µs` Unified Professional OS Workspace
 * (Slack + GitHub + Cursor IDE) with strict GUI === API === MCP state parity.
 */
export declare class UnifiedWorkspaceWorld {
    private state;
    private stepLatenciesUs;
    private snapshotLatenciesUs;
    constructor(initial?: UnifiedWorkspaceState);
    static createSeededCompanyWorld(): UnifiedWorkspaceState;
    /** Sub-100µs deterministic state snapshot/fork (fast structural clone, zero VM copy overhead!). */
    snapshot(): UnifiedWorkspaceState;
    restore(snap: UnifiedWorkspaceState): void;
    fork(): UnifiedWorkspaceWorld;
    getState(): Readonly<UnifiedWorkspaceState>;
    /**
     * Execute ANY action through GUI, API, or MCP against ONE single business-logic reducer.
     * Guarantees 100% GUI === API === MCP parity!
     */
    act(action: WorkspaceAction): WorkspaceStepResult;
    /** Independent Agent-Diff style state-diff verifier for the seeded incident workflow. */
    verifyIncidentWorkflowDiff(): {
        passed: boolean;
        checks: Array<{
            id: string;
            passed: boolean;
            detail: string;
        }>;
        score: number;
    };
    /** Explicit Simulation Fidelity Metadata (honest speed-vs-fidelity disclosure vs full unkernel/VM!). */
    getFidelityMetadata(): SimulationFidelityMetadata;
}
export interface RecordedInteractionTrace {
    traceId: string;
    app: string;
    modality: InteractionModality;
    op: string;
    args: Record<string, unknown>;
    beforeState: Record<string, unknown>;
    afterState: Record<string, unknown>;
}
export interface CompiledActionContract {
    app: string;
    op: string;
    observedModalities: InteractionModality[];
    argKeys: string[];
    preconditionKeys: string[];
    mutatedStateKeys: string[];
    supportCount: number;
    deterministicParity: number;
}
export interface CompiledEnvironmentSpec {
    apps: string[];
    stateSchemaKeys: string[];
    actionContracts: CompiledActionContract[];
    replayParityScore: number;
    fidelity: SimulationFidelityMetadata;
}
/**
 * Trace2World Pattern: Reconstruct semantic state schemas, action contracts (preconditions &
 * mutated state diffs), and GUI/API/MCP parity metrics directly from recorded partial interaction traces!
 */
export declare function compileContractFromTraces(traces: RecordedInteractionTrace[]): CompiledEnvironmentSpec;
//# sourceMappingURL=env-contracts.d.ts.map