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
  cosineSimilarity,
  hashString,
  hashTextEmbedding,
  l2Normalize,
  toFloat32,
  type EffectiveRankStats,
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
  LowRankTypedAssociator,
  fitVectorDim,
  type NeuralBackend,
  type NeuralConfig,
  type SerializedAssociator,
} from "./neural.js";

export {
  SubgraphLibrary,
  createBuiltinMotifs,
  type Motif,
  type MotifOutputTemplate,
  type MotifPatternEdge,
  type MotifPatternNode,
  type MotifStats,
  type OutputModality,
  type SerializedSubgraphLibrary,
} from "./library.js";

export {
  coarsenGraph,
  decodeMotifMatch,
  matchMotifs,
  planCoarse,
  type CoarseSupergraph,
  type CoarseSupernode,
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
  type NeurosymbolicDecision,
  type NeurosymbolicHarnessOptions,
} from "./harness.js";

export {
  inspectArchitecture,
  materializeToPython,
  materializeToTypeScript,
  type ArchitectureReport,
  type MaterializeOptions,
} from "./materialize.js";
