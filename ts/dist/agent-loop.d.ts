/**
 * Closed-Loop Autonomous Workspace Agent (`WorkspaceAgentLoop`).
 *
 * Operates directly over a chat's real working directory (`ChatWorkspaceManager`):
 *   Observe (list files + read focused file) -> Plan multi-step file/exec actions
 *   -> Act (write/edit vanilla `.3d.tsx`, `.vse.json`, `.world.json`, `checklist.md`, `notes.md`, `.py`, `.html`)
 *   -> Verify (run code in sandbox / validate scene & timeline integrity)
 *   -> Surface every touched file cleanly to the UI.
 */
import { ChatWorkspaceManager } from "./workspace.js";
import { type ResearchedFact } from "./subagents.js";
export interface AgentStepRecord {
    tool: string;
    args: Record<string, unknown>;
    ok: boolean;
    summary: string;
    path?: string;
    stdout?: string;
    stderr?: string;
}
export interface WorkspaceAgentTurnResult {
    handled: boolean;
    answer: string;
    steps: AgentStepRecord[];
    touchedFiles: string[];
    focusedFile?: string;
    traceLines: string[];
}
export declare function runWorkspaceAgentTurn(params: {
    workspaces: ChatWorkspaceManager;
    chatId: string | number;
    prompt: string;
    activeFile?: string | null;
    contextSubject?: string | null;
    researchFn?: (topic: string) => ResearchedFact[];
}): Promise<WorkspaceAgentTurnResult>;
//# sourceMappingURL=agent-loop.d.ts.map