/**
 * Node.js-only runtime exports (per-chat filesystem workspaces & autonomous workspace agent loop).
 * Kept cleanly separate from `./index.js` so `@commandagi/neurosymbolic-harness` stays 100%
 * browser / Cloudflare Worker / edge-isolate compatible.
 */
export {
  ChatWorkspaceManager,
  appendChecklistItems,
  clear3dTsxElements,
  format3dPartJsx,
  inferFileSurfaceKind,
  insert3dTsxElements,
  parse3dTsx,
  parseChecklist,
  parseVseDocument,
  parseWorldDocument,
  removeLast3dTsxElement,
  toggleChecklistLine,
  type BlankFileKind,
  type ChecklistItem,
  type FileSurfaceKind,
  type Parsed3DPart,
  type ShellRunResult,
  type VseClip,
  type VseDocument,
  type WorkspaceChangeEvent,
  type WorkspaceFileMeta,
  type WorldDocument,
  type WorldEntity,
} from "./workspace.js";

export {
  runWorkspaceAgentTurn,
  type AgentStepRecord,
  type WorkspaceAgentTurnResult,
} from "./agent-loop.js";

export {
  ARTIFACT_KINDS,
  BackgroundSubagentOrchestrator,
  buildDomainSlideDeck,
  createBlankArtifact,
  extractTopicFromPrompt,
  getBlankContentForArtifact,
  type ArtifactKind,
  type BackgroundSubagentRun,
  type BackgroundSubagentStep,
  type BlankArtifactContent,
  type EdaComponent,
  type EdaDocument,
  type EdaNet,
  type EdaPin,
  type MissionDomain,
  type ResearchedFact,
  type SlideDeckDocument,
  type SlideItem,
  type SpawnMissionTeamResult,
  type SubagentEvent,
  type SubagentStatus,
} from "./subagents.js";
