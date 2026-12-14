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
export class PackedCsrGraphIndex {
    numNodes;
    numEdges;
    rowPtr;
    colIdx;
    relType;
    weights;
    // Reverse CSC index for fast incoming-neighbor / dependency-invalidation queries
    inColPtr;
    inRowIdx;
    inRelType;
    revision;
    deltaEdges = [];
    constructor(numNodes, edges, revision = 1) {
        this.numNodes = numNodes;
        this.numEdges = edges.length;
        this.revision = revision;
        this.rowPtr = new Uint32Array(numNodes + 1);
        this.colIdx = new Uint32Array(edges.length);
        this.relType = new Uint16Array(edges.length);
        this.weights = new Float32Array(edges.length);
        for (const e of edges) {
            if (e.src >= 0 && e.src < numNodes) {
                this.rowPtr[e.src + 1] += 1;
            }
        }
        for (let i = 0; i < numNodes; i++) {
            this.rowPtr[i + 1] += this.rowPtr[i];
        }
        const writeCursor = new Uint32Array(this.rowPtr);
        for (const e of edges) {
            if (e.src < 0 || e.src >= numNodes)
                continue;
            const pos = writeCursor[e.src]++;
            this.colIdx[pos] = e.dst;
            this.relType[pos] = e.relType;
            this.weights[pos] = e.weight;
        }
        // Build CSC incoming adjacency
        this.inColPtr = new Uint32Array(numNodes + 1);
        this.inRowIdx = new Uint32Array(edges.length);
        this.inRelType = new Uint16Array(edges.length);
        for (const e of edges) {
            if (e.dst >= 0 && e.dst < numNodes) {
                this.inColPtr[e.dst + 1] += 1;
            }
        }
        for (let i = 0; i < numNodes; i++) {
            this.inColPtr[i + 1] += this.inColPtr[i];
        }
        const inCursor = new Uint32Array(this.inColPtr);
        for (const e of edges) {
            if (e.dst < 0 || e.dst >= numNodes)
                continue;
            const pos = inCursor[e.dst]++;
            this.inRowIdx[pos] = e.src;
            this.inRelType[pos] = e.relType;
        }
    }
    appendDelta(edge) {
        this.deltaEdges.push(edge);
        this.revision += 1;
        return this.revision;
    }
    compact() {
        if (this.deltaEdges.length === 0)
            return this;
        const all = [];
        for (let u = 0; u < this.numNodes; u++) {
            for (let p = this.rowPtr[u]; p < this.rowPtr[u + 1]; p++) {
                all.push({
                    src: u,
                    dst: this.colIdx[p],
                    relType: this.relType[p],
                    weight: this.weights[p],
                });
            }
        }
        all.push(...this.deltaEdges);
        return new PackedCsrGraphIndex(this.numNodes, all, this.revision);
    }
    queryOutNeighbors(src, filterRelType, maxDegreeCap = 256) {
        if (src < 0 || src >= this.numNodes)
            return { neighbors: [], truncated: false };
        const out = [];
        let truncated = false;
        const start = this.rowPtr[src];
        const end = this.rowPtr[src + 1];
        for (let p = start; p < end; p++) {
            if (filterRelType !== undefined && this.relType[p] !== filterRelType)
                continue;
            if (out.length >= maxDegreeCap) {
                truncated = true;
                break;
            }
            out.push(this.colIdx[p]);
        }
        for (const d of this.deltaEdges) {
            if (d.src === src && (filterRelType === undefined || d.relType === filterRelType)) {
                if (out.length >= maxDegreeCap) {
                    truncated = true;
                    break;
                }
                out.push(d.dst);
            }
        }
        return { neighbors: out, truncated };
    }
    residentBytes() {
        return (this.rowPtr.byteLength +
            this.colIdx.byteLength +
            this.relType.byteLength +
            this.weights.byteLength +
            this.inColPtr.byteLength +
            this.inRowIdx.byteLength +
            this.inRelType.byteLength +
            this.deltaEdges.length * 16);
    }
}
// ============================================================================
// Sublinear Inverted-Port + 64-Bit SimHash + Sparse TF-IDF Candidate Index
// ============================================================================
function fnv1a32(str, seed = 0x811c9dc5) {
    let h = seed >>> 0;
    for (let i = 0; i < str.length; i++) {
        h ^= str.charCodeAt(i);
        h = Math.imul(h, 0x01000193) >>> 0;
    }
    return h >>> 0;
}
function popcount32(x) {
    let v = x >>> 0;
    v = v - ((v >>> 1) & 0x55555555);
    v = (v & 0x33333333) + ((v >>> 2) & 0x33333333);
    return (((v + (v >>> 4)) & 0x0f0f0f0f) * 0x01010101) >>> 24;
}
function tokenizeForRouting(text) {
    return text
        .toLowerCase()
        .replace(/[^a-z0-9_]+/g, " ")
        .split(/\s+/)
        .filter((w) => w.length >= 2);
}
function computeSimHash64(tokens, idfMap) {
    const acc = new Float64Array(64);
    for (const tok of tokens) {
        const w = idfMap.get(tok) ?? 1.0;
        const hLo = fnv1a32(tok, 0x811c9dc5);
        const hHi = fnv1a32(tok, 0x9e3779b9);
        for (let b = 0; b < 32; b++) {
            acc[b] += ((hLo >>> b) & 1) === 1 ? w : -w;
            acc[32 + b] += ((hHi >>> b) & 1) === 1 ? w : -w;
        }
    }
    let lo = 0;
    let hi = 0;
    for (let b = 0; b < 32; b++) {
        if (acc[b] >= 0)
            lo |= 1 << b;
        if (acc[32 + b] >= 0)
            hi |= 1 << b;
    }
    return [lo >>> 0, hi >>> 0];
}
export class SparseOperatorRoutingIndex {
    cards = [];
    idf = new Map();
    tokenPostings = new Map();
    portPostings = new Map();
    unitPostings = new Map();
    simHashLo = new Uint32Array(0);
    simHashHi = new Uint32Array(0);
    cardNorms = new Float32Array(0);
    build(cards) {
        this.cards = [...cards];
        const N = cards.length;
        this.idf.clear();
        this.tokenPostings.clear();
        this.portPostings.clear();
        this.unitPostings.clear();
        const docTokens = [];
        const df = new Map();
        for (let i = 0; i < N; i++) {
            const c = cards[i];
            const text = `${c.id.replace(/\./g, " ")} ${c.domain.replace(/\./g, " ")} ${c.title} ${c.context} ${c.assumptions.join(" ")} ${c.input_signature.map((p) => `${p.name} ${p.type} ${p.unit ?? ""}`).join(" ")}`;
            const toks = tokenizeForRouting(text);
            docTokens.push(toks);
            const uniq = new Set(toks);
            for (const t of uniq) {
                df.set(t, (df.get(t) ?? 0) + 1);
            }
            for (const p of c.input_signature) {
                const pk = p.name.toLowerCase();
                const arr = this.portPostings.get(pk) ?? [];
                arr.push(i);
                this.portPostings.set(pk, arr);
                if (p.unit) {
                    const uk = p.unit.toLowerCase();
                    const uarr = this.unitPostings.get(uk) ?? [];
                    uarr.push(i);
                    this.unitPostings.set(uk, uarr);
                }
            }
        }
        for (const [tok, count] of df.entries()) {
            this.idf.set(tok, Math.log(1 + (N + 1) / (count + 0.5)));
        }
        const tempPostings = new Map();
        this.simHashLo = new Uint32Array(N);
        this.simHashHi = new Uint32Array(N);
        this.cardNorms = new Float32Array(N);
        for (let i = 0; i < N; i++) {
            const toks = docTokens[i];
            const [lo, hi] = computeSimHash64(toks, this.idf);
            this.simHashLo[i] = lo;
            this.simHashHi[i] = hi;
            const tf = new Map();
            for (const t of toks)
                tf.set(t, (tf.get(t) ?? 0) + 1);
            let normSq = 0;
            for (const [t, cnt] of tf.entries()) {
                const w = (1 + Math.log(cnt)) * (this.idf.get(t) ?? 1.0);
                normSq += w * w;
                const plist = tempPostings.get(t) ?? [];
                plist.push(i);
                tempPostings.set(t, plist);
            }
            this.cardNorms[i] = Math.sqrt(Math.max(1e-6, normSq));
        }
        for (const [t, list] of tempPostings.entries()) {
            this.tokenPostings.set(t, new Uint32Array(list));
        }
    }
    /**
     * Retrieves top-K candidate cards in sublinear time via inverted port/unit/token postings + SimHash LSH bonus.
     */
    retrieveTopK(state, topK = 16) {
        const t0 = performance.now();
        const N = this.cards.length;
        if (N <= topK) {
            return {
                candidates: this.cards,
                activeEdgesVisited: N,
                elapsedMs: performance.now() - t0,
            };
        }
        const acc = new Float32Array(N);
        const touched = [];
        const seen = new Uint8Array(N);
        let edgesVisited = 0;
        const addScore = (idx, delta) => {
            if (seen[idx] === 0) {
                seen[idx] = 1;
                touched.push(idx);
            }
            acc[idx] += delta;
        };
        // 1. Exact typed input-port & SI unit postings (highest structural specificity!)
        for (const bk of state.boundKeys ?? []) {
            const hits = this.portPostings.get(bk.toLowerCase());
            if (hits) {
                edgesVisited += hits.length;
                for (const idx of hits)
                    addScore(idx, 3.2);
            }
        }
        for (const ut of state.detectedUnitTokens ?? []) {
            const hits = this.unitPostings.get(ut.toLowerCase());
            if (hits) {
                edgesVisited += hits.length;
                for (const idx of hits)
                    addScore(idx, 1.8);
            }
        }
        // 2. Sparse inverted token postings (skip super-common tokens with DF > 0.65 * N)
        const qToks = tokenizeForRouting(`${state.prompt} ${state.activeTaskGoal ?? ""} ${state.latestDocumentDomain ?? ""}`);
        const [qLo, qHi] = computeSimHash64(qToks, this.idf);
        const uniqQ = [...new Set(qToks)];
        for (const qt of uniqQ) {
            const post = this.tokenPostings.get(qt);
            if (!post || post.length > N * 0.65)
                continue;
            const w = this.idf.get(qt) ?? 1.0;
            edgesVisited += post.length;
            for (let j = 0; j < post.length; j++) {
                const idx = post[j];
                addScore(idx, (w * w) / this.cardNorms[idx]);
            }
        }
        // 3. 64-bit SimHash LSH Hamming-similarity refinement on touched candidates (or LSH scan fallback if 0 touched)
        if (touched.length < Math.min(topK, N)) {
            for (let i = 0; i < N; i++) {
                if (seen[i] === 0) {
                    const ham = popcount32(qLo ^ this.simHashLo[i]) + popcount32(qHi ^ this.simHashHi[i]);
                    if (ham <= 26) {
                        addScore(i, ((64 - ham) / 64) * 0.8);
                    }
                }
            }
            edgesVisited += N;
        }
        else {
            for (const idx of touched) {
                const ham = popcount32(qLo ^ this.simHashLo[idx]) + popcount32(qHi ^ this.simHashHi[idx]);
                acc[idx] += ((64 - ham) / 64) * 0.75;
            }
        }
        touched.sort((a, b) => acc[b] - acc[a]);
        const selected = touched.slice(0, topK).map((i) => this.cards[i]);
        // Pad if fewer than topK touched
        if (selected.length < Math.min(topK, N)) {
            for (let i = 0; i < N && selected.length < topK; i++) {
                if (seen[i] === 0)
                    selected.push(this.cards[i]);
            }
        }
        return {
            candidates: selected,
            activeEdgesVisited: edgesVisited,
            elapsedMs: performance.now() - t0,
        };
    }
    residentBytes() {
        let postBytes = 0;
        for (const arr of this.tokenPostings.values())
            postBytes += arr.byteLength;
        return postBytes + this.simHashLo.byteLength + this.simHashHi.byteLength + this.cardNorms.byteLength;
    }
}
//# sourceMappingURL=sparse-routing-index.js.map