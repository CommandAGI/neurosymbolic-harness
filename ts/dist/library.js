/**
 * Pre-Provided + Learnable Subgraph Motif Library (`SubgraphLibrary`).
 *
 * Motifs are the coarse-grained symbolic building blocks of the neurosymbolic harness.
 * Each motif pairs:
 *   - **Symbolic structure:** typed pattern nodes, edge constraints, optional `expr` guards,
 *     and structured omni-modal output templates (`action | tool | saccade | tensor | tokens | graph | plan`).
 *   - **Subsymbolic neural prior:** a learnable prototype embedding vector + empirical
 *     utility / reward statistics updated online from experience.
 *
 * The library ships with omni-modal built-in motifs and supports online/offline
 * **subgraph induction** (`induceMotif`), outcome tracking (`recordOutcome`), drift pruning
 * (`prune`), and portable JSON serialization shared verbatim between TypeScript and Python.
 */
import { parseExpr } from "./expr.js";
import { cosineSimilarity, hashTextEmbedding, l2Normalize, toFloat32, } from "./graph.js";
export function createBuiltinMotifs(dim = 32) {
    const now = 0;
    const stats = (utility = 0.7) => ({
        matches: 0,
        successes: 0,
        failures: 0,
        avgReward: utility,
        utility,
        uncertainty: Number((1 - utility * 0.6).toFixed(3)),
        origin: "builtin",
        prototypeUpdatedByExperience: false,
        createdAt: now,
        updatedAt: now,
    });
    return [
        {
            id: "gui-type-into-field",
            name: "Type Text Into Associated GUI Field",
            description: "Matches a parsed type/enter/fill command with literal value and prepositional target associated with a UX input.",
            domain: "gui",
            priority: 0.94,
            pattern: {
                nodes: [
                    { var: "vp", types: ["parse_vp"], modalities: ["parse_tree"] },
                    {
                        var: "verb",
                        types: ["parse_v"],
                        modalities: ["parse_tree"],
                        guard: 'in(verb.label, ["type","enter","write","fill","input","set"])',
                    },
                    { var: "val", types: ["parse_lit", "parse_np"], modalities: ["parse_tree"] },
                    { var: "pp", types: ["parse_pp"], modalities: ["parse_tree"] },
                    { var: "field_np", types: ["parse_np"], modalities: ["parse_tree"] },
                    { var: "target", modalities: ["ux"], guard: "eq(target.attrs.enabled, true)" },
                ],
                edges: [
                    { src: "vp", dst: "verb", types: ["syn_verb"] },
                    { src: "vp", dst: "val", types: ["syn_value", "syn_obj"] },
                    { src: "vp", dst: "pp", types: ["syn_pp"] },
                    { src: "pp", dst: "field_np", types: ["syn_target", "syn_prep_obj"] },
                    { src: "field_np", dst: "target", types: ["neural_assoc"], minWeight: 0.35 },
                ],
            },
            preconditions: ["eq(target.attrs.enabled, true)"],
            effects: [
                { op: "set_attr", targetVar: "target", key: "value", value: "{val.label}" },
                { op: "set_attr", targetVar: "target", key: "hasValue", value: true },
            ],
            termination: "eq(target.attrs.hasValue, true)",
            output: {
                kind: "action",
                template: {
                    kind: "type",
                    text: "{val.label}",
                    x: "{target.spatial.x}",
                    y: "{target.spatial.y}",
                    target: {
                        interaction: "{target.attrs.interaction}",
                        label: "{target.label}",
                        role: "{target.attrs.role}",
                    },
                },
            },
            prototype: Array.from(hashTextEmbedding("type enter text input field gui", dim)),
            stats: stats(0.88),
        },
        {
            id: "gui-click-target",
            name: "Click Associated GUI Control",
            description: "Matches a parsed click/open/select verb-object phrase associated with an enabled UX control.",
            domain: "gui",
            priority: 0.9,
            pattern: {
                nodes: [
                    { var: "vp", types: ["parse_vp"], modalities: ["parse_tree"] },
                    {
                        var: "verb",
                        types: ["parse_v"],
                        modalities: ["parse_tree"],
                        guard: 'in(verb.label, ["click","press","tap","open","launch","select","choose","submit","save","close","focus"])',
                    },
                    { var: "obj", types: ["parse_np"], modalities: ["parse_tree"] },
                    { var: "target", modalities: ["ux"], guard: "eq(target.attrs.enabled, true)" },
                ],
                edges: [
                    { src: "vp", dst: "verb", types: ["syn_verb"] },
                    { src: "vp", dst: "obj", types: ["syn_obj"] },
                    { src: "obj", dst: "target", types: ["neural_assoc"], minWeight: 0.35 },
                ],
            },
            preconditions: ["eq(target.attrs.enabled, true)"],
            effects: [
                { op: "set_attr", targetVar: "target", key: "clicked", value: true },
                { op: "set_attr", targetVar: "target", key: "activated", value: true },
            ],
            termination: "eq(target.attrs.clicked, true)",
            output: {
                kind: "action",
                template: {
                    kind: "click",
                    x: "{target.spatial.x}",
                    y: "{target.spatial.y}",
                    target: {
                        interaction: "{target.attrs.interaction}",
                        label: "{target.label}",
                        role: "{target.attrs.role}",
                    },
                },
            },
            prototype: Array.from(hashTextEmbedding("click press open select button gui", dim)),
            stats: stats(0.86),
        },
        {
            id: "gui-submit-filled-form",
            name: "Submit Filled Form",
            description: "Coarse GUI motif: an already-filled input adjacent to an enabled Submit/Save/Send button.",
            domain: "gui",
            priority: 0.65,
            pattern: {
                nodes: [
                    { var: "field", types: ["ux_input"], modalities: ["ux"], guard: "eq(field.attrs.hasValue, true)" },
                    {
                        var: "btn",
                        types: ["ux_control"],
                        modalities: ["ux"],
                        guard: 'and(eq(btn.attrs.enabled, true), or(contains(btn.label, "submit"), contains(btn.label, "save"), contains(btn.label, "send"), contains(btn.label, "confirm")))',
                    },
                ],
                edges: [{ src: "field", dst: "btn", types: ["ux_near"] }],
            },
            preconditions: ["eq(field.attrs.hasValue, true)", "eq(btn.attrs.enabled, true)"],
            effects: [
                { op: "set_attr", targetVar: "btn", key: "submitted", value: true },
                { op: "set_attr", targetVar: "field", key: "submitted", value: true },
                { op: "mark_goal_done", targetVar: "btn" },
            ],
            termination: "eq(btn.attrs.submitted, true)",
            output: {
                kind: "action",
                template: {
                    kind: "click",
                    x: "{btn.spatial.x}",
                    y: "{btn.spatial.y}",
                    target: { interaction: "{btn.attrs.interaction}", label: "{btn.label}" },
                },
            },
            prototype: Array.from(hashTextEmbedding("submit save send form button", dim)),
            stats: stats(0.72),
        },
        {
            id: "parse-tree-tool-call",
            name: "Invoke Associated World Tool / Device",
            description: "Matches a formally parsed verb-object phrase associated with a CommandAGI tool or device node.",
            domain: "tool",
            priority: 0.91,
            pattern: {
                nodes: [
                    { var: "vp", types: ["parse_vp"], modalities: ["parse_tree"] },
                    { var: "verb", types: ["parse_v"], modalities: ["parse_tree"] },
                    { var: "obj", types: ["parse_np"], modalities: ["parse_tree"] },
                    { var: "tool", types: ["tool", "device"], modalities: ["world"] },
                ],
                edges: [
                    { src: "vp", dst: "verb", types: ["syn_verb"] },
                    { src: "vp", dst: "obj", types: ["syn_obj"] },
                    { src: "obj", dst: "tool", types: ["neural_assoc"], minWeight: 0.35 },
                ],
            },
            effects: [{ op: "set_attr", targetVar: "tool", key: "invoked", value: true }],
            termination: "eq(tool.attrs.invoked, true)",
            output: {
                kind: "tool",
                template: {
                    tool: "{tool.attrs.name}",
                    toolId: "{tool.id}",
                    args: {
                        verb: "{verb.label}",
                        target: "{obj.label}",
                    },
                },
            },
            prototype: Array.from(hashTextEmbedding("run invoke execute tool device world", dim)),
            stats: stats(0.85),
        },
        {
            id: "saccade-to-action",
            name: "Act On Associated Saccade Fixation",
            description: "Grounds a parsed phrase or query embedding directly onto a foveated saccade fixation without requiring a UX tree.",
            domain: "saccade",
            priority: 0.87,
            pattern: {
                nodes: [
                    { var: "anchor", types: ["parse_np", "query", "token"], modalities: ["parse_tree", "custom", "tokens"] },
                    { var: "fix", types: ["saccade_fixation"], modalities: ["saccade"] },
                ],
                edges: [{ src: "anchor", dst: "fix", types: ["neural_assoc"], minWeight: 0.38 }],
            },
            output: {
                kind: "action",
                template: {
                    kind: "click",
                    x: "{fix.spatial.x}",
                    y: "{fix.spatial.y}",
                    scale: "{fix.spatial.scale}",
                    target: { label: "{fix.label}", fixationId: "{fix.id}" },
                },
            },
            prototype: Array.from(hashTextEmbedding("saccade fixation gaze visual target click", dim)),
            stats: stats(0.82),
        },
        {
            id: "image-patch-localize",
            name: "Localize Query In Image Tensor Wall",
            description: "Grounds a query embedding or parsed phrase onto the best-associated spatial patch in a solid wall of image tensors.",
            domain: "vision",
            priority: 0.84,
            pattern: {
                nodes: [
                    { var: "anchor", types: ["query", "parse_np", "token"], modalities: ["custom", "parse_tree", "tokens"] },
                    { var: "patch", types: ["image_patch", "image_region"], modalities: ["image"] },
                ],
                edges: [{ src: "anchor", dst: "patch", types: ["neural_assoc"], minWeight: 0.35 }],
            },
            output: {
                kind: "action",
                template: {
                    kind: "click",
                    x: "{patch.spatial.x}",
                    y: "{patch.spatial.y}",
                    target: {
                        label: "{patch.label}",
                        patchId: "{patch.id}",
                        gx: "{patch.attrs.gx}",
                        gy: "{patch.attrs.gy}",
                    },
                },
            },
            prototype: Array.from(hashTextEmbedding("image tensor patch localize spatial region", dim)),
            stats: stats(0.8),
        },
        {
            id: "saccade-foveate-salient",
            name: "Active-Vision Saccade To Salient Region",
            description: "Directs the next foveated saccade toward the highest-salience visual patch or unvisited peripheral fixation.",
            domain: "saccade",
            priority: 0.52,
            pattern: {
                nodes: [
                    {
                        var: "region",
                        types: ["image_patch", "image_region", "saccade_fixation"],
                        modalities: ["image", "saccade"],
                        guard: "gt(region.attrs.salience, 0.15)",
                    },
                ],
                edges: [],
            },
            output: {
                kind: "saccade",
                template: {
                    x: "{region.spatial.x}",
                    y: "{region.spatial.y}",
                    scale: "{region.spatial.scale}",
                    salience: "{region.attrs.salience}",
                    sourceNode: "{region.id}",
                },
            },
            prototype: Array.from(hashTextEmbedding("foveate saccade salient visual patch look", dim)),
            stats: stats(0.68),
        },
        {
            id: "token-sequence-command",
            name: "Extract Command Pair From Token String Graph",
            description: "Matches an action token followed by an argument token in a 1D token-embedding string graph.",
            domain: "language",
            priority: 0.62,
            pattern: {
                nodes: [
                    {
                        var: "head",
                        types: ["token"],
                        modalities: ["tokens"],
                        guard: 'in(head.attrs.lower, ["click","open","run","find","summarize","reply","emit","say","go","select"])',
                    },
                    { var: "arg", types: ["token"], modalities: ["tokens"] },
                ],
                edges: [{ src: "head", dst: "arg", types: ["next"] }],
            },
            output: {
                kind: "tokens",
                template: {
                    tokens: ["{head.label}", "{arg.label}"],
                    text: "{head.label} {arg.label}",
                },
            },
            prototype: Array.from(hashTextEmbedding("token sequence command emit reply", dim)),
            stats: stats(0.7),
        },
        {
            id: "graph-rewrite-associate",
            name: "Cross-Modal Grounding Graph Rewrite",
            description: "Emits a structured graph delta linking an abstract language/query node to its grounded perceptual/world target.",
            domain: "omni",
            priority: 0.5,
            fallbackOnly: true,
            pattern: {
                nodes: [
                    { var: "src", modalities: ["parse_tree", "tokens", "custom"] },
                    { var: "dst", modalities: ["ux", "saccade", "image", "world", "motor"] },
                ],
                edges: [{ src: "src", dst: "dst", types: ["neural_assoc"], minWeight: 0.35 }],
            },
            output: {
                kind: "graph",
                template: {
                    addEdges: [{ src: "{src.id}", dst: "{dst.id}", type: "grounded_in" }],
                },
            },
            prototype: Array.from(hashTextEmbedding("graph rewrite ground link association", dim)),
            stats: stats(0.65),
        },
        {
            id: "dialogue-respond",
            name: "Conversational Dialogue Turn Response",
            description: "Matches the latest user turn in a multi-turn conversation graph and produces a grounded conversational response.",
            domain: "dialogue",
            priority: 0.85,
            pattern: {
                nodes: [
                    {
                        var: "turn",
                        types: ["dialogue_turn"],
                        modalities: ["dialogue"],
                        guard: 'and(eq(turn.attrs.role, "user"), eq(turn.attrs.isLatest, true))',
                    },
                ],
                edges: [],
            },
            output: {
                kind: "dialogue",
                template: {
                    role: "assistant",
                    inReplyTo: "{turn.id}",
                    isQuestion: "{turn.attrs.isQuestion}",
                    prompt: "{turn.attrs.text}",
                },
            },
            prototype: Array.from(hashTextEmbedding("conversation dialogue chat reply assistant answer", dim)),
            stats: stats(0.8),
        },
        {
            id: "robot-kinematic-control",
            name: "Robot Kinematic Joint & Goal Control",
            description: "Matches a robot joint targeting a goal pose and emits continuous joint delta/velocity control combining symbolic PD error with low-rank neural residual.",
            domain: "control",
            priority: 0.89,
            pattern: {
                nodes: [
                    { var: "joint", types: ["robot_joint"], modalities: ["motor"] },
                    { var: "goal", types: ["robot_goal"], modalities: ["motor"] },
                ],
                edges: [{ src: "joint", dst: "goal", types: ["targets_goal"] }],
            },
            output: {
                kind: "tensor",
                template: {
                    controlMode: "{joint.attrs.controlMode}",
                    jointId: "{joint.id}",
                    symbolicDelta: "{joint.attrs.error}",
                    poseDelta: "{goal.attrs.poseDelta}",
                    dim: 8,
                },
            },
            prototype: Array.from(hashTextEmbedding("robot joint kinematic motor torque velocity control", dim)),
            stats: stats(0.84),
        },
        {
            id: "vision-next-frame-predict",
            name: "Vision Next-Frame Patch Predictor",
            description: "Matches consecutive spatio-temporal video frame patches linked by temporal_next and extrapolates the next-frame tensor via temporal velocity + neural residual.",
            domain: "vision",
            priority: 0.88,
            pattern: {
                nodes: [
                    { var: "prev", types: ["video_patch"], modalities: ["video"] },
                    { var: "curr", types: ["video_patch_latest"], modalities: ["video"] },
                ],
                edges: [{ src: "prev", dst: "curr", types: ["temporal_next"] }],
            },
            output: {
                kind: "frame",
                template: {
                    patchKey: "{curr.attrs.patchKey}",
                    gx: "{curr.attrs.gx}",
                    gy: "{curr.attrs.gy}",
                    prevLuma: "{prev.attrs.luma}",
                    currLuma: "{curr.attrs.luma}",
                },
            },
            prototype: Array.from(hashTextEmbedding("video vision next frame predict motion patch", dim)),
            stats: stats(0.82),
        },
        {
            id: "text-completion-continue",
            name: "Text Completion Next-Token Continuation",
            description: "Matches any trailing token pair in a 1D token-embedding string graph to emit a next-token continuation & context vector.",
            domain: "language",
            priority: 0.56,
            pattern: {
                nodes: [
                    { var: "prev", types: ["token"], modalities: ["tokens"] },
                    { var: "last", types: ["token"], modalities: ["tokens"] },
                ],
                edges: [{ src: "prev", dst: "last", types: ["next"] }],
            },
            output: {
                kind: "tokens",
                template: {
                    mode: "completion",
                    prefix: "{prev.label} {last.label}",
                    anchorToken: "{last.label}",
                },
            },
            prototype: Array.from(hashTextEmbedding("text completion next token continue language", dim)),
            stats: stats(0.68),
        },
        {
            id: "continuous-control-readout",
            name: "Continuous Neural Control Tensor Readout",
            description: "Pools active perceptual/motor subgraph embeddings through the neural readout head to emit a continuous control vector.",
            domain: "control",
            priority: 0.48,
            fallbackOnly: true,
            pattern: {
                nodes: [{ var: "state", modalities: ["motor", "image", "saccade", "world", "ux"] }],
                edges: [],
            },
            output: {
                kind: "tensor",
                template: {
                    sourceNode: "{state.id}",
                    dim: 8,
                },
            },
            prototype: Array.from(hashTextEmbedding("continuous control motor tensor readout", dim)),
            stats: stats(0.65),
        },
    ];
}
/** Compile a motif's symbolic guards, preconditions, and join ordering ONCE for fast runtime execution. */
export function compileMotifPlan(motif) {
    const nodeGuards = new Map();
    for (const pn of motif.pattern.nodes) {
        if (pn.guard)
            nodeGuards.set(pn.var, parseExpr(pn.guard));
    }
    const globalGuard = motif.pattern.guard ? parseExpr(motif.pattern.guard) : undefined;
    const preconditionAsts = (motif.preconditions ?? []).map((p) => parseExpr(p));
    // Heuristic static join order: most-constrained nodes (explicit type, guard, high edge degree) first
    const degree = new Map();
    for (const pe of motif.pattern.edges) {
        degree.set(pe.src, (degree.get(pe.src) ?? 0) + 1);
        degree.set(pe.dst, (degree.get(pe.dst) ?? 0) + 1);
    }
    const specificity = (pn) => (pn.types?.length === 1 ? 4 : 0) +
        (pn.guard ? 3 : 0) +
        (pn.attrEq ? 3 : 0) +
        (pn.modalities?.length === 1 ? 2 : 0) +
        (degree.get(pn.var) ?? 0);
    const orderedVars = [...motif.pattern.nodes].sort((a, b) => specificity(b) - specificity(a));
    const edgesAtDepth = [];
    const boundSoFar = new Set();
    for (const pn of orderedVars) {
        edgesAtDepth.push(motif.pattern.edges.filter((pe) => (pe.src === pn.var && boundSoFar.has(pe.dst)) || (pe.dst === pn.var && boundSoFar.has(pe.src))));
        boundSoFar.add(pn.var);
    }
    return { motif, orderedVars, nodeGuards, globalGuard, preconditionAsts, edgesAtDepth };
}
/**
 * Autonomously discover the causally relevant subgraph in `graphBefore` that explains an
 * executed `output` (and optional post-state `graphAfter`) without needing manually supplied node IDs!
 */
export function extractCausalSubgraph(params) {
    const { graphBefore, output, graphAfter } = params;
    const maxNodes = params.maxNodes ?? 6;
    const payload = output.payload ?? {};
    const anchors = [];
    // 1. Identify changed nodes between graphBefore and graphAfter (strongest causal signal!)
    const inferredEffects = [];
    const changedIds = new Set();
    if (graphAfter) {
        for (const afterNode of graphAfter.nodes()) {
            const beforeNode = graphBefore.getNode(afterNode.id);
            if (!beforeNode)
                continue;
            for (const [k, v] of Object.entries(afterNode.attrs)) {
                if (JSON.stringify(beforeNode.attrs[k]) !== JSON.stringify(v)) {
                    changedIds.add(afterNode.id);
                }
            }
        }
        for (const cid of changedIds) {
            const bn = graphBefore.getNode(cid);
            if (bn)
                anchors.push(bn);
        }
    }
    // 2. Match target nodes referenced by the executed output (interaction, tool name, spatial coords, label)
    const targetObj = (payload.target && typeof payload.target === "object" ? payload.target : {});
    const targetInteraction = targetObj.interaction ?? payload.interaction ?? payload.toolId;
    const targetTool = payload.tool;
    const targetLabel = targetObj.label ?? payload.label;
    const targetX = typeof payload.x === "number" ? payload.x : null;
    const targetY = typeof payload.y === "number" ? payload.y : null;
    for (const n of graphBefore.nodes()) {
        if (anchors.some((a) => a.id === n.id))
            continue;
        if (targetInteraction && (n.id === targetInteraction || n.attrs.interaction === targetInteraction)) {
            anchors.push(n);
            continue;
        }
        if (targetTool && (n.attrs.name === targetTool || n.label === targetTool)) {
            anchors.push(n);
            continue;
        }
        if (targetLabel && n.label && String(n.label).toLowerCase() === String(targetLabel).toLowerCase()) {
            anchors.push(n);
            continue;
        }
        if (targetX !== null && targetY !== null && n.spatial) {
            if (Math.hypot(n.spatial.x - targetX, n.spatial.y - targetY) <= 24) {
                anchors.push(n);
            }
        }
    }
    // 3. Walk backward along high-signal edges (`neural_assoc`, `syn_*`, `ux_near`, `targets_goal`, `temporal_next`)
    const selected = new Set(anchors.map((a) => a.id));
    const queue = [...anchors.map((a) => a.id)];
    const causalEdgeTypes = new Set([
        "neural_assoc",
        "syn_obj",
        "syn_verb",
        "syn_value",
        "syn_target",
        "syn_prep_obj",
        "syn_pp",
        "ux_near",
        "targets_goal",
        "temporal_next",
    ]);
    while (queue.length > 0 && selected.size < maxNodes) {
        const curId = queue.shift();
        const incoming = graphBefore
            .inEdges(curId)
            .filter((e) => causalEdgeTypes.has(e.type))
            .sort((a, b) => b.weight - a.weight);
        for (const e of incoming) {
            if (selected.size >= maxNodes)
                break;
            if (!selected.has(e.src)) {
                selected.add(e.src);
                queue.push(e.src);
            }
        }
        // If we reached a parse_vp node, also pull in its direct verb + value children for a complete predicate motif!
        const curNode = graphBefore.getNode(curId);
        if (curNode?.type === "parse_vp") {
            for (const e of graphBefore.outEdges(curId)) {
                if (selected.size >= maxNodes)
                    break;
                if ((e.type === "syn_verb" || e.type === "syn_value") && !selected.has(e.dst)) {
                    selected.add(e.dst);
                }
            }
        }
    }
    // 4. Infer symbolic effects on selected nodes when graphAfter is available
    const activeNodeIds = [...selected];
    if (graphAfter) {
        const idToVar = new Map(activeNodeIds.map((id, i) => [id, `n${i}`]));
        for (const nid of activeNodeIds) {
            const beforeNode = graphBefore.getNode(nid);
            const afterNode = graphAfter.getNode(nid);
            if (!beforeNode || !afterNode)
                continue;
            for (const [k, v] of Object.entries(afterNode.attrs)) {
                if (JSON.stringify(beforeNode.attrs[k]) !== JSON.stringify(v)) {
                    inferredEffects.push({ op: "set_attr", targetVar: idToVar.get(nid), key: k, value: v });
                }
            }
        }
    }
    return { activeNodeIds, inferredEffects };
}
export class SubgraphLibrary {
    dim;
    _motifs = new Map();
    _compiled = new Map();
    _inducedSeq = 0;
    constructor(opts = {}) {
        this.dim = opts.dim ?? 32;
        if (opts.includeBuiltins !== false) {
            for (const m of createBuiltinMotifs(this.dim)) {
                this.add(m);
            }
        }
        for (const m of opts.motifs ?? []) {
            this.add(m);
        }
    }
    get size() {
        return this._motifs.size;
    }
    list() {
        return [...this._motifs.values()];
    }
    listCompiled() {
        return [...this._compiled.values()];
    }
    get(id) {
        return this._motifs.get(id);
    }
    getCompiled(id) {
        return this._compiled.get(id);
    }
    add(motif) {
        const copy = structuredClone(motif);
        // Normalize provenance defaults for older serialized libraries
        if (copy.stats.uncertainty === undefined)
            copy.stats.uncertainty = Number((1 - copy.stats.utility * 0.6).toFixed(3));
        if (copy.stats.prototypeUpdatedByExperience === undefined) {
            copy.stats.prototypeUpdatedByExperience = copy.stats.origin === "induced";
        }
        this._motifs.set(copy.id, copy);
        this._compiled.set(copy.id, compileMotifPlan(copy));
        return copy;
    }
    remove(id) {
        this._compiled.delete(id);
        return this._motifs.delete(id);
    }
    /**
     * Update a motif's empirical utility & neural prototype embedding from rollout feedback.
     * Uses exponential moving average (EMA) on both reward and prototype vector.
     */
    recordOutcome(motifId, opts) {
        const m = this._motifs.get(motifId);
        if (!m)
            return null;
        const reward = opts.reward ?? (opts.success ? 1 : -0.5);
        const alpha = opts.alpha ?? 0.2;
        m.stats.matches += 1;
        if (opts.success)
            m.stats.successes += 1;
        else
            m.stats.failures += 1;
        m.stats.avgReward = (1 - alpha) * m.stats.avgReward + alpha * reward;
        // Laplace-smoothed success rate blended with reward + calibrated Beta-variance uncertainty
        const total = m.stats.successes + m.stats.failures + 2;
        const successRate = (m.stats.successes + 1) / total;
        m.stats.utility = Math.max(0.05, Math.min(1.0, 0.6 * successRate + 0.4 * Math.max(0, Math.min(1, (m.stats.avgReward + 1) / 2))));
        m.stats.uncertainty = Number(Math.sqrt((successRate * (1 - successRate)) / (total + 1)).toFixed(4));
        m.stats.updatedAt = Date.now();
        if (opts.observedEmbedding && opts.success) {
            const prev = toFloat32(m.prototype) ?? new Float32Array(this.dim);
            const next = new Float32Array(this.dim);
            for (let i = 0; i < this.dim; i++) {
                next[i] = (1 - alpha) * (prev[i] ?? 0) + alpha * (opts.observedEmbedding[i] ?? 0);
            }
            m.prototype = Array.from(l2Normalize(next));
            m.stats.prototypeUpdatedByExperience = true;
        }
        return m;
    }
    /**
     * Induce a brand-new reusable symbolic+neural Motif from a concrete successful subgraph trace!
     *
     * 1. Extracts the active induced subgraph over `activeNodeIds` from `graph`.
     * 2. Lifts concrete nodes into typed pattern variables (`n0`, `n1`, ...), parameterizing
     *    concrete literal values in `output.template` into `{nK.label}` / `{nK.spatial.x}` slots.
     * 3. Pools the subgraph's embeddings into a learnable motif `prototype`.
     * 4. If an induced motif with identical structural signature and high prototype similarity (> 0.88)
     *    already exists, merges into it (reinforcing utility + EMA prototype) instead of duplicating.
     */
    induceMotif(params) {
        const sub = params.graph.inducedSubgraph(params.activeNodeIds);
        const subNodes = sub.nodes();
        if (subNodes.length === 0) {
            throw new Error("SubgraphLibrary.induceMotif: activeNodeIds matched no nodes in graph");
        }
        const idToVar = new Map();
        const pooled = new Float32Array(this.dim);
        for (let i = 0; i < subNodes.length; i++) {
            const n = subNodes[i];
            idToVar.set(n.id, `n${i}`);
            const emb = params.embeddings?.get(n.id) ?? n.vec;
            if (emb) {
                for (let d = 0; d < Math.min(this.dim, emb.length); d++)
                    pooled[d] += emb[d];
            }
        }
        const patternEdges = sub.edges().map((e) => ({
            src: idToVar.get(e.src),
            dst: idToVar.get(e.dst),
            types: [e.type],
            ...(e.type === "neural_assoc" ? { minWeight: Math.max(0.25, e.weight * 0.65) } : {}),
        }));
        // Track which nodes became open parameterized slots (so they generalize to unseen labels/coords!)
        const parameterizedVars = new Set();
        const parameterize = (val) => {
            if (typeof val === "string") {
                for (const n of subNodes) {
                    const v = idToVar.get(n.id);
                    if (n.label && val === n.label) {
                        parameterizedVars.add(v);
                        return `{${v}.label}`;
                    }
                    if (val === n.id) {
                        parameterizedVars.add(v);
                        return `{${v}.id}`;
                    }
                    if (n.attrs.interaction && val === n.attrs.interaction) {
                        parameterizedVars.add(v);
                        return `{${v}.attrs.interaction}`;
                    }
                    if (n.attrs.id && val === n.attrs.id) {
                        parameterizedVars.add(v);
                        return `{${v}.attrs.id}`;
                    }
                }
                return val;
            }
            if (typeof val === "number") {
                for (const n of subNodes) {
                    const v = idToVar.get(n.id);
                    if (n.spatial && Math.abs(val - n.spatial.x) < 1e-4) {
                        parameterizedVars.add(v);
                        return `{${v}.spatial.x}`;
                    }
                    if (n.spatial && Math.abs(val - n.spatial.y) < 1e-4) {
                        parameterizedVars.add(v);
                        return `{${v}.spatial.y}`;
                    }
                }
                return val;
            }
            if (Array.isArray(val))
                return val.map(parameterize);
            if (val && typeof val === "object") {
                const out = {};
                for (const [k, v] of Object.entries(val))
                    out[k] = parameterize(v);
                return out;
            }
            return val;
        };
        const parameterizedOutput = {
            kind: params.output.kind,
            template: parameterize(params.output.template),
            ...(params.output.witness ? { witness: params.output.witness } : {}),
        };
        const patternNodes = subNodes.map((n) => {
            const v = idToVar.get(n.id);
            const emb = params.embeddings?.get(n.id) ?? n.vec;
            const isOpenSlot = parameterizedVars.has(v);
            return {
                var: v,
                types: [n.type],
                modalities: [n.modality],
                ...(!isOpenSlot && emb
                    ? { prototype: Array.from(l2Normalize(new Float32Array(emb.slice(0, this.dim)))), minSim: 0.25 }
                    : {}),
            };
        });
        const protoVec = l2Normalize(pooled);
        const sig = this.structuralSignature(patternNodes, patternEdges, parameterizedOutput.kind);
        // Check for an existing induced motif with same structural signature + high prototype affinity
        for (const existing of this._motifs.values()) {
            if (existing.stats.origin !== "induced")
                continue;
            const eSig = this.structuralSignature(existing.pattern.nodes, existing.pattern.edges, existing.output.kind);
            if (eSig === sig && cosineSimilarity(toFloat32(existing.prototype), protoVec) >= 0.88) {
                this.recordOutcome(existing.id, {
                    success: (params.reward ?? 1) > 0,
                    reward: params.reward ?? 1,
                    observedEmbedding: protoVec,
                });
                return { motif: existing, merged: true };
            }
        }
        const now = Date.now();
        const id = `induced_${++this._inducedSeq}_${now.toString(36)}`;
        const reward = params.reward ?? 1.0;
        const initSuccesses = reward > 0 ? 1 : 0;
        const initFailures = reward > 0 ? 0 : 1;
        const initUtility = Math.max(0.05, Math.min(1.0, 0.6 * ((initSuccesses + 1) / (initSuccesses + initFailures + 2)) + 0.4 * Math.max(0, Math.min(1, (reward + 1) / 2))));
        const motif = {
            id,
            name: params.name ?? `Induced ${parameterizedOutput.kind} motif #${this._inducedSeq}`,
            domain: params.domain ?? "learned",
            priority: params.priority ?? 0.92,
            pattern: { nodes: patternNodes, edges: patternEdges },
            ...(params.preconditions?.length ? { preconditions: params.preconditions } : {}),
            ...(params.effects?.length ? { effects: params.effects } : {}),
            ...(params.termination ? { termination: params.termination } : {}),
            output: parameterizedOutput,
            prototype: Array.from(protoVec),
            stats: {
                matches: 1,
                successes: initSuccesses,
                failures: initFailures,
                avgReward: reward,
                utility: initUtility,
                uncertainty: 0.25,
                origin: "induced",
                prototypeUpdatedByExperience: true,
                validated: params.validated ?? false,
                createdAt: now,
                updatedAt: now,
            },
        };
        this.add(motif);
        return { motif: this._motifs.get(motif.id), merged: false };
    }
    /** Remove low-utility/drifting induced motifs that repeatedly failed. */
    prune(opts = {}) {
        const minUtility = opts.minUtility ?? 0.25;
        const minTrials = opts.minTrials ?? 5;
        const removed = [];
        for (const m of this._motifs.values()) {
            if (!opts.includeBuiltins && m.stats.origin === "builtin")
                continue;
            if (m.stats.matches >= minTrials && m.stats.utility < minUtility) {
                this._motifs.delete(m.id);
                removed.push(m.id);
            }
        }
        return removed;
    }
    structuralSignature(nodes, edges, outKind) {
        const nSig = nodes.map((n) => `${(n.modalities ?? []).join("|")}:${(n.types ?? []).join("|")}`).sort().join(",");
        const eSig = edges.map((e) => `${(e.types ?? []).join("|")}`).sort().join(",");
        return `${outKind}::${nSig}::${eSig}`;
    }
    toJSON() {
        return {
            version: 1,
            dim: this.dim,
            motifs: this.list().map((m) => structuredClone(m)),
        };
    }
    static fromJSON(raw) {
        return new SubgraphLibrary({
            dim: raw.dim ?? 32,
            motifs: raw.motifs ?? [],
            includeBuiltins: false,
        });
    }
}
//# sourceMappingURL=library.js.map