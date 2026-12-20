/**
 * @commandagi/neurosymbolic-harness
 *
 * Unified omni-modal neurosymbolic harness:
 *   - Universal typed attributed `OmniGraph` for ANY input/output structure
 *   - Omni-modal encoders: image tensor walls, saccade graphs, token strings, formal parse trees, UX graphs, worlds
 *   - Low-rank typed neural subsymbolic associator (O(|E| * d * r))
 *   - Pre-provided + learnable symbolic `SubgraphLibrary` with online motif induction
 *   - Hierarchical graph coarsening & coarse-grained symbolic planner
 */

export {
  OmniGraph,
  composeGraphs,
  computeSpectralEffectiveRank,
  cosineSimilarity,
  hashString,
  hashTextEmbedding,
  l2Normalize,
  toFloat32,
  type EffectiveRankStats,
  type GraphDelta,
  type GraphEdge,
  type GraphNode,
  type ModalityKind,
  type SerializedGraphEdge,
  type SerializedGraphNode,
  type SerializedOmniGraph,
  type SpatialCoords,
} from "./graph.js";

export { evaluateExpr, fillTemplate, parseExpr, resolvePath, type ExprAst } from "./expr.js";

export {
  encodeOmniInput,
  fromConversation,
  fromImageTensor,
  fromKinematicGraph,
  fromParseTree,
  fromSaccadeGraph,
  fromTokenString,
  fromUxGraph,
  fromVideoFrames,
  fromWorldState,
  parseSentenceToTree,
  type DialogueTurnInput,
  type ImageTensorInput,
  type KinematicGraphInput,
  type OmniInput,
  type ParseTreeNode,
  type RobotJointInput,
  type SaccadeFixation,
  type SaccadeGraphInput,
  type TokenNodeInput,
  type UxNodeInput,
  type VideoFramesInput,
  type WorldToolOrDevice,
} from "./encoders.js";

export {
  LowRankAnnIndex,
  LowRankTypedAssociator,
  fitVectorDim,
  type FlopBreakdown,
  type NeuralBackend,
  type NeuralConfig,
  type NeuralProvenance,
  type SerializedAssociator,
} from "./neural.js";

export {
  SubgraphLibrary,
  compileMotifPlan,
  createBuiltinMotifs,
  extractCausalSubgraph,
  type CompiledMotifPlan,
  type Motif,
  type MotifEffect,
  type MotifOutputTemplate,
  type MotifPatternEdge,
  type MotifPatternNode,
  type MotifStats,
  type OutputModality,
  type SerializedSubgraphLibrary,
} from "./library.js";

export {
  WorldDynamicsModel,
  coarsenGraph,
  decodeMotifMatch,
  matchMotifs,
  planCoarse,
  planMultiStep,
  type CoarseMetrics,
  type CoarseSupergraph,
  type CoarseSupernode,
  type CounterfactualPlan,
  type DecodedOutput,
  type MotifMatch,
} from "./planner.js";

export {
  NeurosymbolicHarness,
  createNeurosymbolicHarness,
  type BackstopHandler,
  type DecideOptions,
  type DecisionTrace,
  type HarnessSnapshot,
  type LatencyBreakdownMs,
  type NeurosymbolicDecision,
  type NeurosymbolicHarnessOptions,
} from "./harness.js";

export {
  VARIANT_SPECS,
  createVariant,
  type HarnessVariantName,
} from "./variants.js";

export {
  inspectArchitecture,
  materializeToPython,
  materializeToTypeScript,
  type ArchitectureReport,
  type MaterializeOptions,
} from "./materialize.js";

export {
  ConceptGraph,
  WorkingMemory,
  analyzeUploadedFiles,
  classifyRgbColorName,
  evaluateMathExpression,
  type ConceptNode,
  type ReasoningStep,
  type SymbolicResult,
  type UploadedFilePayload,
} from "./cognition.js";

export {
  EXTENDED_CONCEPTS,
  tryBasicKnowledgeAndTools,
  tryGenerateCode,
} from "./knowledge.js";

export {
  ComputaCoClient,
  canonicalizeAppName,
  decomposeGuiInstruction,
  liftSceneElementsToUxNodes,
  type ClosedLoopGuiStepTrace,
  type ComputaCoClientOptions,
  type ComputaCoSceneElement,
  type ComputaCoVmActionResult,
  type ComputaCoVmSession,
  type GuiSubgoal,
} from "./computaco.js";

export {
  ToolRegistry,
  registerCommandAgiResourceStubs,
  type ToolCategory,
  type ToolDefinition,
  type ToolExecutionResult,
} from "./tools.js";

export {
  LearnedTokenEmbeddings,
  type LearnedVocabJson,
} from "./learned-embeddings.js";

export {
  DiscourseMemory,
  parseNaturalQuestion,
  resolveTopicCoreference,
  type AcronymRecord,
  type DiscourseTeachingResult,
  type LearnedAliasEntry,
  type ParsedQuestion,
} from "./discourse.js";

export {
  CodingRlPolicyRuntime,
  GuiRlPolicyRuntime,
  emptyProjectState,
  extractEntityFromPrompt,
  fnv1a32,
  hashSubwordVec,
  pluralizeNoun,
  projectStateFeatureVec,
  synthesizeCompositionalApp,
  type CodingCapability,
  type CodingFramework,
  type CodingPolicyDecision,
  type CodingProjectState,
  type GuiPolicyElement,
  type GuiPolicyStepDecision,
  type SerializedCodingPolicy,
  type SerializedGuiPolicy,
  type SerializedRlPolicyBundle,
} from "./rl-policy.js";

export {
  ProbabilisticLogicTMS,
  parseBeliefAssertion,
  parseInlineLogicPremisesAndQuery,
  parsePolarOrRelationalQuery,
  type Belief,
  type BeliefJustification,
  type BeliefRevisionReport,
  type KgRuleRow,
  type KgTripleEdge,
  type KnowledgeGraphAdapter,
  type ProofPath,
  type ProofResult,
} from "./logic-tms.js";

export {
  StructuralCausalModel,
  type CausalNode,
  type CounterfactualResult,
} from "./causal.js";

export {
  SpreadingActivationMemory,
  type DisambiguatedSenseResult,
  type WordSenseCandidate,
} from "./spreading-activation.js";

export {
  MetacognitiveTracker,
  damerauLevenshtein,
  fuzzyGroundCodingPrompt,
  synthesizeElectronDesktopApp,
  type FuzzyGroundResult,
  type StrategyStats,
} from "./program-synth.js";

export { BpeTokenizer } from "./bpe-tokenizer.js";

export {
  buildGroundedFactHypothesis,
  classifyQuestionType,
  extractBioFacts,
  runParallelVerifierEnsemble,
  type CandidateInput,
  type CodeExecutionResult,
  type ExtractedBioFact,
  type GroundedDoc,
  type ParallelCodeExecutor,
  type ParallelVerificationReport,
  type QuestionType,
  type VerifiedCandidate,
  type VerifierCheckResult,
} from "./verifiers.js";

export {
  UnifiedWorkspaceWorld,
  compileContractFromTraces,
  type CompiledActionContract,
  type CompiledEnvironmentSpec,
  type FidelityTier,
  type GitHubIssue,
  type GitHubPullRequest,
  type InteractionModality,
  type RecordedInteractionTrace,
  type SimulationFidelityMetadata,
  type SlackMessage,
  type UnifiedWorkspaceState,
  type WorkspaceAction,
  type WorkspaceStepResult,
} from "./env-contracts.js";

export {
  SoftHardProofPlanner,
  type CachedProofLemma,
  type MathProofReport,
  type ObligationStatus,
  type ProofNode,
  type WorkflowProofReport,
} from "./proof-planner.js";

export {
  StudioDocumentStore,
  renderCadToTsx,
  type CadDocData,
  type CadPrimitive,
  type MusicDocData,
  type MusicTrack,
  type RobotSimData,
  type StudioDocKind,
  type StudioDocument,
  type StudioRevision,
  type VideoClip,
  type VideoDocData,
  type World3DData,
  type WorldEntity3D,
} from "./studio.js";

export {
  tryConversationalAndMissionGateway,
  tryEverydayScienceAndEngineering,
  tryGeneralCognition,
  tryOfficeAndEverydayTasks,
  trySolveWordProblem,
  trySummarizeText,
  type GeneralCognitionResult,
} from "./general-cognition.js";

export {
  extractSalientEntities,
  resolveEpisodicMemory,
  type EpisodicResolution,
  type EpisodicTurn,
} from "./episodic-memory.js";

export {
  classifyDesignDomain,
  composeProjectAndSubsystem,
  extractExplicitArchitectureSubject,
  extractExplicitDesignKickoffSubject,
  extractSketchRequest,
  inferDesignDialogueFrame,
  runDesignDialogueTurn,
  slugifySubject,
  synthesizeVectorBlueprintSvg,
  titleCaseSubject,
  type DesignDialogueFrame,
  type DesignDialogueResult,
  type DesignDomainKind,
  type DesignHistoryTurn,
  type DesignWorkspaceMutation,
} from "./conversational-design.js";

export {
  tryEverydayBrainstormingAndPlanning,
  trySymbolicMathAndPuzzles,
  trySystemsAndMechanismReasoning,
} from "./systems-and-life.js";

export {
  analyzeWorkspaceOrUploadedFiles,
  type FileIntelligenceResult,
  type TextFileInput,
} from "./uploaded-file-intelligence.js";

export {
  extractLatestCodeArtifact,
  hasHighPriorityMultiTurnContext,
  tryMultiTurnDiscourse,
  type DiscourseHistoryTurn,
  type ExtractedCodeArtifact,
  type GroundedConceptFact,
  type MultiTurnDiscourseResult,
} from "./multiturn-discourse.js";

export {
  EpistemicComprehensionEngine,
  OnlineComprehensionCalibrator,
  type ComprehensionGap,
  type ComprehensionGapKind,
  type ComprehensionProbeResult,
  type EpistemicComprehensionOptions,
  type ExtractedClaimKind,
  type ExtractedTextClaim,
  type MetacognitiveCalibrationStep,
  type TextIngestionReport,
} from "./epistemic-comprehension.js";

export * from "./structural/index.js";
