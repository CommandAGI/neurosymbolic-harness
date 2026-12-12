/**
 * OmniGraph — Universal Typed Attributed Graph with Dense Subsymbolic Embeddings.
 *
 * Every input and output modality — a solid wall of image tensors, a foveated saccade
 * graph of image embeddings, a 1D string graph of token embeddings, a tree graph of
 * token embeddings from a formally parsed sentence, a GUI/UX accessibility graph, a
 * robotics kinematic tree, or a CommandAGI world/skill DAG — lifts into this one
 * sparse typed attributed graph representation:
 *
 *   G = (V, E, tau_V, tau_E, X_V, X_E)
 *
 * Sparse typed neighborhoods + motif coarsening collapse the search space's effective
 * rank from O(|V|^2) dense all-pairs interactions down to O(|E| + |M|).
 */
export type ModalityKind = "image" | "video" | "saccade" | "tokens" | "dialogue" | "parse_tree" | "ux" | "world" | "skill" | "audio" | "motor" | "custom";
export interface SpatialCoords {
    x: number;
    y: number;
    w?: number;
    h?: number;
    z?: number;
    scale?: number;
}
export interface GraphNode {
    id: string;
    type: string;
    modality: ModalityKind;
    label?: string;
    attrs: Record<string, unknown>;
    /** Dense subsymbolic embedding vector (arbitrary dim, projected to model dim on demand). */
    vec?: Float32Array;
    spatial?: SpatialCoords;
    /** Optional timestamp / sequence step. */
    t?: number;
}
export interface GraphEdge {
    id: string;
    src: string;
    dst: string;
    type: string;
    weight: number;
    attrs: Record<string, unknown>;
    /** Optional edge feature tensor (e.g. relative saccade vector [dx, dy, dscale, dt]). */
    vec?: Float32Array;
}
export interface SerializedGraphNode {
    id: string;
    type: string;
    modality: ModalityKind;
    label?: string;
    attrs?: Record<string, unknown>;
    vec?: number[];
    spatial?: SpatialCoords;
    t?: number;
}
export interface SerializedGraphEdge {
    id?: string;
    src: string;
    dst: string;
    type: string;
    weight?: number;
    attrs?: Record<string, unknown>;
    vec?: number[];
}
export interface SerializedOmniGraph {
    version: 1;
    id?: string;
    meta?: Record<string, unknown>;
    nodes: SerializedGraphNode[];
    edges: SerializedGraphEdge[];
}
export interface EffectiveRankStats {
    nodeCount: number;
    edgeCount: number;
    /** Number of all-pairs interactions dense attention would compute: N * N. */
    densePairs: number;
    /** Sparsity ratio: |E| / max(1, N^2). */
    edgeDensity: number;
    /** Effective search-space compression ratio: max(1, N^2) / max(1, |E|). */
    sparseSpeedupFactor: number;
    avgDegree: number;
    modalities: ModalityKind[];
    nodeTypes: Record<string, number>;
    edgeTypes: Record<string, number>;
}
/** Convert any numeric array or typed array into a Float32Array copy. */
export declare function toFloat32(v: Float32Array | readonly number[] | undefined | null): Float32Array | undefined;
/** Deterministic FNV-1a hash used for reproducible feature hashing when external neural encoders are absent. */
export declare function hashString(s: string, seed?: number): number;
/**
 * Fast, deterministic character n-gram + word semantic hashing into a normalized Float32Array.
 * Gives zero-dependency subsymbolic lexical similarity (e.g. "Submit" ~ "submit_btn", "Save" ~ "Saving")
 * whenever an external neural embedding model is not supplied.
 */
export declare function hashTextEmbedding(text: string, dim?: number): Float32Array;
export declare function l2Normalize(vec: Float32Array): Float32Array;
export declare function cosineSimilarity(a: Float32Array | undefined, b: Float32Array | undefined): number;
export declare class OmniGraph {
    readonly id: string;
    readonly meta: Record<string, unknown>;
    private readonly _nodes;
    private readonly _edges;
    private readonly _out;
    private readonly _in;
    private readonly _byType;
    private readonly _byModality;
    private _edgeSeq;
    constructor(opts?: {
        id?: string;
        meta?: Record<string, unknown>;
    });
    get nodeCount(): number;
    get edgeCount(): number;
    addNode(input: {
        id: string;
        type: string;
        modality?: ModalityKind;
        label?: string;
        attrs?: Record<string, unknown>;
        vec?: Float32Array | readonly number[];
        spatial?: SpatialCoords;
        t?: number;
    }): GraphNode;
    addEdge(input: {
        id?: string;
        src: string;
        dst: string;
        type: string;
        weight?: number;
        attrs?: Record<string, unknown>;
        vec?: Float32Array | readonly number[];
    }): GraphEdge;
    hasNode(id: string): boolean;
    getNode(id: string): GraphNode | undefined;
    nodes(): GraphNode[];
    edges(): GraphEdge[];
    outEdges(nodeId: string, edgeType?: string): GraphEdge[];
    inEdges(nodeId: string, edgeType?: string): GraphEdge[];
    nodesByType(type: string): GraphNode[];
    nodesByModality(modality: ModalityKind): GraphNode[];
    /** Extract the induced subgraph over `nodeIds` (plus optional 1-hop context). */
    inducedSubgraph(nodeIds: Iterable<string>, opts?: {
        expandHops?: number;
        id?: string;
    }): OmniGraph;
    clone(id?: string): OmniGraph;
    effectiveRankStats(): EffectiveRankStats;
    toJSON(): SerializedOmniGraph;
    static fromJSON(raw: SerializedOmniGraph): OmniGraph;
}
/**
 * Compose multiple modality graphs into one unified heterogeneous OmniGraph.
 * Optionally namespaces node IDs with `<prefix>:` when collisions would occur.
 */
export declare function composeGraphs(parts: Array<{
    prefix?: string;
    graph: OmniGraph;
}>, opts?: {
    id?: string;
    meta?: Record<string, unknown>;
}): OmniGraph;
//# sourceMappingURL=graph.d.ts.map