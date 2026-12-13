/**
 * Node.js-only runtime exports (per-chat filesystem workspaces & autonomous workspace agent loop).
 * Kept cleanly separate from `./index.js` so `@commandagi/neurosymbolic-harness` stays 100%
 * browser / Cloudflare Worker / edge-isolate compatible.
 */
export { ChatWorkspaceManager, appendChecklistItems, clear3dTsxElements, format3dPartJsx, inferFileSurfaceKind, insert3dTsxElements, parse3dTsx, parseChecklist, parseVseDocument, parseWorldDocument, removeLast3dTsxElement, toggleChecklistLine, } from "./workspace.js";
export { runWorkspaceAgentTurn, } from "./agent-loop.js";
export { ARTIFACT_KINDS, BackgroundSubagentOrchestrator, buildDomainSlideDeck, createBlankArtifact, extractTopicFromPrompt, getBlankContentForArtifact, } from "./subagents.js";
//# sourceMappingURL=node.js.map