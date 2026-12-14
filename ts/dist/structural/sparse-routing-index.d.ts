/**
 * Dossier Workstream W1/W4 (`08_RUNTIME_AND_DEPLOYMENT.md` §8.2, `P4-03`, `E09`):
 *   1. `PackedCsrGraphIndex`: Flat typed `Uint32Array` / `Float32Array` Compressed Sparse Row
 *      (CSR) + Compressed Sparse Column (CSC) relation store with incremental delta buffer,
 *      revision watermarks, and zero object-per-edge heap overhead.
 *   2. `SparseOperatorRoutingIndex`: Sublinear two-stage candidate retriever combining typed
 *      input-port/unit inverted bitmasks + 64-bit deterministic SimHash LSH + sparse TF-IDF
 *      scoring so `DickCognitiveControllerNet` cross-attention only evaluates top-K (`K << |C|`)
 *      compatible candidates when library size scales to hundreds or thousands of operators.
 */
import type { ControllerCandidateCard } from "./four-graphs.js";
import type { ControllerStateView } from "./cognitive-controller.js";
export interface CsrEdgeInput {
    src: number;
    dst: number;
    relType: number;
    weight: number;
}
export declare class PackedCsrGraphIndex {
    readonly numNodes: number;
    readonly numEdges: number;
    readonly rowPtr: Uint32Array;
    readonly colIdx: Uint32Array;
    readonly relType: Uint16Array;
    readonly weights: Float32Array;
    readonly inColPtr: Uint32Array;
    readonly inRowIdx: Uint32Array;
    readonly inRelType: Uint16Array;
    revision: number;
    private deltaEdges;
    constructor(numNodes: number, edges: CsrEdgeInput[], revision?: number);
    appendDelta(edge: CsrEdgeInput): number;
    compact(): PackedCsrGraphIndex;
    queryOutNeighbors(src: number, filterRelType?: number, maxDegreeCap?: number): {
        neighbors: number[];
        truncated: boolean;
    };
    residentBytes(): number;
}
export declare class SparseOperatorRoutingIndex {
    private cards;
    private idf;
    private tokenPostings;
    private portPostings;
    private unitPostings;
    private simHashLo;
    private simHashHi;
    private cardNorms;
    build(cards: ControllerCandidateCard[]): void;
    /**
     * Retrieves top-K candidate cards in sublinear time via inverted port/unit/token postings + SimHash LSH bonus.
     */
    retrieveTopK(state: ControllerStateView, topK?: number): {
        candidates: ControllerCandidateCard[];
        activeEdgesVisited: number;
        elapsedMs: number;
    };
    residentBytes(): number;
}
//# sourceMappingURL=sparse-routing-index.d.ts.map