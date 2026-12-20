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
export { OmniGraph, composeGraphs, computeSpectralEffectiveRank, cosineSimilarity, hashString, hashTextEmbedding, l2Normalize, toFloat32, } from "./graph.js";
export { evaluateExpr, fillTemplate, parseExpr, resolvePath } from "./expr.js";
export { encodeOmniInput, fromConversation, fromImageTensor, fromKinematicGraph, fromParseTree, fromSaccadeGraph, fromTokenString, fromUxGraph, fromVideoFrames, fromWorldState, parseSentenceToTree, } from "./encoders.js";
export { LowRankAnnIndex, LowRankTypedAssociator, fitVectorDim, } from "./neural.js";
export { SubgraphLibrary, compileMotifPlan, createBuiltinMotifs, extractCausalSubgraph, } from "./library.js";
export { WorldDynamicsModel, coarsenGraph, decodeMotifMatch, matchMotifs, planCoarse, planMultiStep, } from "./planner.js";
export { NeurosymbolicHarness, createNeurosymbolicHarness, } from "./harness.js";
export { VARIANT_SPECS, createVariant, } from "./variants.js";
export { inspectArchitecture, materializeToPython, materializeToTypeScript, } from "./materialize.js";
export { ConceptGraph, WorkingMemory, analyzeUploadedFiles, classifyRgbColorName, evaluateMathExpression, } from "./cognition.js";
export { EXTENDED_CONCEPTS, tryBasicKnowledgeAndTools, tryGenerateCode, } from "./knowledge.js";
export { ComputaCoClient, canonicalizeAppName, decomposeGuiInstruction, liftSceneElementsToUxNodes, } from "./computaco.js";
export { ToolRegistry, registerCommandAgiResourceStubs, } from "./tools.js";
export { LearnedTokenEmbeddings, } from "./learned-embeddings.js";
export { DiscourseMemory, parseNaturalQuestion, resolveTopicCoreference, } from "./discourse.js";
export { CodingRlPolicyRuntime, GuiRlPolicyRuntime, emptyProjectState, extractEntityFromPrompt, fnv1a32, hashSubwordVec, pluralizeNoun, projectStateFeatureVec, synthesizeCompositionalApp, } from "./rl-policy.js";
export { ProbabilisticLogicTMS, parseBeliefAssertion, parseInlineLogicPremisesAndQuery, parsePolarOrRelationalQuery, } from "./logic-tms.js";
export { StructuralCausalModel, } from "./causal.js";
export { SpreadingActivationMemory, } from "./spreading-activation.js";
export { MetacognitiveTracker, damerauLevenshtein, fuzzyGroundCodingPrompt, synthesizeElectronDesktopApp, } from "./program-synth.js";
export { BpeTokenizer } from "./bpe-tokenizer.js";
export { buildGroundedFactHypothesis, classifyQuestionType, extractBioFacts, runParallelVerifierEnsemble, } from "./verifiers.js";
export { UnifiedWorkspaceWorld, compileContractFromTraces, } from "./env-contracts.js";
export { SoftHardProofPlanner, } from "./proof-planner.js";
export { StudioDocumentStore, renderCadToTsx, } from "./studio.js";
export { tryConversationalAndMissionGateway, tryEverydayScienceAndEngineering, tryGeneralCognition, tryOfficeAndEverydayTasks, trySolveWordProblem, trySummarizeText, } from "./general-cognition.js";
export { extractSalientEntities, resolveEpisodicMemory, } from "./episodic-memory.js";
export { classifyDesignDomain, composeProjectAndSubsystem, extractExplicitArchitectureSubject, extractExplicitDesignKickoffSubject, extractSketchRequest, inferDesignDialogueFrame, runDesignDialogueTurn, slugifySubject, synthesizeVectorBlueprintSvg, titleCaseSubject, } from "./conversational-design.js";
export { tryEverydayBrainstormingAndPlanning, trySymbolicMathAndPuzzles, trySystemsAndMechanismReasoning, } from "./systems-and-life.js";
export { analyzeWorkspaceOrUploadedFiles, } from "./uploaded-file-intelligence.js";
export { extractLatestCodeArtifact, hasHighPriorityMultiTurnContext, tryMultiTurnDiscourse, } from "./multiturn-discourse.js";
export { EpistemicComprehensionEngine, OnlineComprehensionCalibrator, } from "./epistemic-comprehension.js";
export * from "./structural/index.js";
//# sourceMappingURL=index.js.map