/**
 * Omni-Modal Input Encoders — lift ANY data structure into an `OmniGraph`.
 *
 * Supported first-class structures:
 *   1. Solid wall of image tensors     (`fromImageTensor`) — (H, W, C) pixels or (Gh, Gw, D) patch tensors
 *   2. Saccade graph of embeddings     (`fromSaccadeGraph`) — foveated fixations + spatial/temporal gaze edges
 *   3. String graph of token embeddings(`fromTokenString`) — 1D sequence + dilated skip-edges
 *   4. Formally parsed sentence tree   (`fromParseTree`, `parseSentenceToTree`) — constituency / dependency AST
 *   5. GUI / UX accessibility graph    (`fromUxGraph`) — ComputaCo UxGraph & CommandAGI observe()
 *   6. World / Device / Skill graphs   (`fromWorldState`, `fromSkillDoc`)
 *   7. Multi-modal bundle composition  (`encodeOmniInput`)
 */
import { OmniGraph } from "./graph.js";
export interface ImageTensorInput {
    height: number;
    width: number;
    channels: number;
    /** Row-major flat buffer of length height * width * channels (normalized 0..1 or 0..255). */
    data: Float32Array | readonly number[];
    /** Optional patch size to pool dense pixel walls into patch grid nodes (default 1 = 1 node per cell). */
    patchSize?: number;
    /** Include 8-connected diagonal neighbors in addition to 4-connected grid edges (default false). */
    connectDiagonals?: boolean;
    /** Build hierarchical 2x2 quadtree pyramid levels above the patch grid to reduce graph diameter (default 1). */
    pyramidLevels?: number;
    /** Target embedding dimension per node (default 32). */
    dim?: number;
}
/**
 * Lift a solid wall of image tensors (H x W x C pixels OR Gh x Gw x D patch embeddings)
 * into a sparse spatial lattice + optional multi-scale quadtree OmniGraph.
 */
export declare function fromImageTensor(input: ImageTensorInput, id?: string): OmniGraph;
export interface SaccadeFixation {
    id?: string;
    x: number;
    y: number;
    scale?: number;
    t?: number;
    embedding: Float32Array | readonly number[];
    label?: string;
    salience?: number;
    visited?: boolean;
    attrs?: Record<string, unknown>;
}
export interface SaccadeGraphInput {
    fixations: SaccadeFixation[];
    /** Connect spatially nearby fixations within `spatialRadius` (default 0.25 for normalized coords or 160 for pixels). */
    spatialRadius?: number;
    /** Optional explicit edges `[{ src, dst, type? }]`. */
    edges?: Array<{
        src: string;
        dst: string;
        type?: string;
        weight?: number;
    }>;
    viewport?: {
        width: number;
        height: number;
    };
}
/**
 * Lift a foveated saccade graph of image embeddings into an OmniGraph with
 * temporal `saccade_next`, spatial `saccade_near`, and `return_fixation` edges
 * carrying relative `(dx, dy, dscale, dt)` tensors.
 */
export declare function fromSaccadeGraph(input: SaccadeGraphInput, id?: string): OmniGraph;
export interface TokenNodeInput {
    id?: string;
    text: string;
    embedding?: Float32Array | readonly number[];
    pos?: string;
    attrs?: Record<string, unknown>;
}
/**
 * Lift a 1D string of tokens + embeddings into a sparse sequential graph with
 * `next`, `prev`, and dilated skip-edges (`skip_2`, `skip_4`) for O(log L) diameter.
 */
export declare function fromTokenString(input: string | readonly string[] | readonly TokenNodeInput[], opts?: {
    id?: string;
    dim?: number;
    skipStrides?: number[];
}): OmniGraph;
export interface ParseTreeNode {
    id?: string;
    /** Syntactic category or token text (e.g. "S", "VP", "NP", "V", "N", "LIT"). */
    type: string;
    label: string;
    role?: string;
    embedding?: Float32Array | readonly number[];
    attrs?: Record<string, unknown>;
    children?: ParseTreeNode[];
}
/**
 * Lightweight formal phrase-structure parser turning natural-language commands/sentences
 * into a formal constituency + semantic-role tree (`S -> VP(V, NP/LIT, PP(P, NP))`).
 * External parsers (SpaCy, Tree-Sitter, Stanza, Benepar) can pass their AST directly to `fromParseTree`.
 */
export declare function parseSentenceToTree(sentence: string, tokenEmbeddings?: Record<string, Float32Array | readonly number[]>): ParseTreeNode;
/**
 * Lift a formal parse tree (constituency or dependency AST) into a typed OmniGraph.
 * Bottom-up pools child token embeddings into phrase embeddings whenever phrase vectors are omitted.
 */
export declare function fromParseTree(treeOrSentence: ParseTreeNode | string, opts?: {
    id?: string;
    dim?: number;
    tokenEmbeddings?: Record<string, Float32Array | readonly number[]>;
}): OmniGraph;
export interface UxNodeInput {
    id?: string;
    interaction?: string;
    role?: string;
    label?: string;
    name?: string;
    text?: string;
    value?: string;
    enabled?: boolean;
    focused?: boolean;
    bounds?: {
        x: number;
        y: number;
        width?: number;
        height?: number;
        w?: number;
        h?: number;
    };
    box?: [number, number, number, number];
    parent?: string;
    embedding?: Float32Array | readonly number[];
    attrs?: Record<string, unknown>;
}
/**
 * Lift a GUI / DOM / UX Graph (ComputaCo `UxGraph` OR CommandAGI `observe()`) into an OmniGraph.
 */
export declare function fromUxGraph(ux: {
    nodes?: UxNodeInput[];
    elements?: UxNodeInput[];
    items?: UxNodeInput[];
    app?: string;
    window?: string;
}, opts?: {
    id?: string;
    dim?: number;
}): OmniGraph;
export interface WorldToolOrDevice {
    id: string;
    name: string;
    type?: string;
    description?: string;
    params?: string[];
    embedding?: Float32Array | readonly number[];
    attrs?: Record<string, unknown>;
}
/**
 * Lift CommandAGI world tools / devices / channels / skills into an OmniGraph.
 */
export declare function fromWorldState(world: {
    tools?: WorldToolOrDevice[];
    devices?: WorldToolOrDevice[];
    entities?: WorldToolOrDevice[];
    relations?: Array<{
        src: string;
        dst: string;
        type: string;
        weight?: number;
    }>;
}, opts?: {
    id?: string;
    dim?: number;
}): OmniGraph;
export interface DialogueTurnInput {
    id?: string;
    role: "user" | "assistant" | "system" | string;
    text: string;
    t?: number;
    embedding?: Float32Array | readonly number[];
    attrs?: Record<string, unknown>;
}
/**
 * Lift a multi-turn conversation into a typed dialogue OmniGraph (`dialogue_turn` nodes
 * linked by `reply_to` edges, plus a formal parse tree attached to the latest user turn).
 */
export declare function fromConversation(turns: readonly DialogueTurnInput[], opts?: {
    id?: string;
    dim?: number;
}): OmniGraph;
export interface RobotJointInput {
    id: string;
    name?: string;
    position: number;
    velocity?: number;
    target?: number;
    parent?: string;
    limits?: [number, number];
    embedding?: Float32Array | readonly number[];
}
export interface KinematicGraphInput {
    joints: readonly RobotJointInput[];
    goalPose?: readonly number[];
    endEffectorPose?: readonly number[];
    controlMode?: "velocity" | "torque" | "position_delta";
}
/**
 * Lift a robot kinematic chain + goal pose into a typed `motor` OmniGraph for continuous control.
 */
export declare function fromKinematicGraph(input: KinematicGraphInput, opts?: {
    id?: string;
    dim?: number;
}): OmniGraph;
export interface VideoFramesInput {
    frames: readonly ImageTensorInput[];
    dim?: number;
}
/**
 * Lift a temporal sequence of image tensor walls `[frame_{t-1}, frame_t, ...]` into a
 * spatio-temporal `video` OmniGraph with `temporal_next` edges carrying measured per-patch
 * feature velocity (ΔX = X_t - X_{t-1}) for vision next-frame prediction.
 */
export declare function fromVideoFrames(input: VideoFramesInput, id?: string): OmniGraph;
/** Omni-modal input accepted directly by `NeurosymbolicHarness.decide(...)`. */
export interface OmniInput {
    /** Pre-built OmniGraph (merged with any other modalities present). */
    graph?: OmniGraph;
    /** Solid wall of image tensors (H x W x C or Gh x Gw x D). */
    image?: ImageTensorInput;
    /** Temporal sequence of image tensor walls for vision next-frame prediction. */
    video?: VideoFramesInput | readonly ImageTensorInput[];
    /** Foveated saccade graph of image embeddings. */
    saccades?: SaccadeGraphInput | SaccadeFixation[];
    /** 1D string graph of token embeddings. */
    tokens?: string | readonly string[] | readonly TokenNodeInput[];
    /** Multi-turn dialogue / conversation history. */
    conversation?: readonly DialogueTurnInput[];
    /** Robot kinematic joint/goal state for continuous robot control. */
    robot?: KinematicGraphInput;
    /** Natural-language sentence or goal (automatically parsed into a formal parse tree). */
    sentence?: string;
    goal?: string;
    /** Pre-parsed constituency/dependency AST. */
    parseTree?: ParseTreeNode;
    /** GUI / DOM / UX accessibility graph. */
    ux?: {
        nodes?: UxNodeInput[];
        elements?: UxNodeInput[];
        items?: UxNodeInput[];
        app?: string;
        window?: string;
    };
    /** CommandAGI world tools / devices / entities. */
    world?: {
        tools?: WorldToolOrDevice[];
        devices?: WorldToolOrDevice[];
        entities?: WorldToolOrDevice[];
        relations?: Array<{
            src: string;
            dst: string;
            type: string;
            weight?: number;
        }>;
    };
    /** Optional raw query embedding (e.g. from CLIP / text encoder) for direct neural matching against image/saccade graphs. */
    queryEmbedding?: Float32Array | readonly number[];
    queryLabel?: string;
    /** Desired output modalities (omit to allow any matched motif head). */
    outputModes?: string[];
    meta?: Record<string, unknown>;
}
/**
 * Lift ANY single-modality or heterogeneous multi-modal input into one unified `OmniGraph`.
 */
export declare function encodeOmniInput(input: OmniGraph | OmniInput, opts?: {
    dim?: number;
}): OmniGraph;
//# sourceMappingURL=encoders.d.ts.map