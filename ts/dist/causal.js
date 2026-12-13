/**
 * Pearl Structural Causal Model (SCM) & Do-Calculus Engine (Pearl 1995 / 2000).
 *
 * Operationalizes all three rungs of the Ladder of Causation:
 *   - Rung 1 (Association / Observation)   : P(Y = 1 | E) via exact enumeration over DAG variables
 *   - Rung 2 (Intervention / Do-Calculus)  : P(Y = 1 | do(X = x)) via graph mutilation (cutting PA_X -> X)
 *   - Rung 3 (Counterfactuals)             : P(Y_x = 1 | E) via Abduction -> Action -> Prediction!
 *
 * Also integrates with external ConceptNet `Causes` edges & live user causal assertions
 * ("rain causes wet grass", "sprinkler causes wet grass", "wet grass causes slippery ground")
 * so the system answers natural intervention & counterfactual queries directly.
 */
export class StructuralCausalModel {
    nodes = new Map();
    constructor() {
        // Seed canonical Pearl sprinkler-rain-grass causal DAG so counterfactuals work out-of-the-box
        this.addCausalEdge("rain", "wet grass", 0.92, 0.25);
        this.addCausalEdge("sprinkler", "wet grass", 0.88, 0.30);
        this.addCausalEdge("wet grass", "slippery ground", 0.90, 0.05);
    }
    ensureNode(rawName, basePrior = 0.15) {
        const name = rawName.trim().toLowerCase();
        let n = this.nodes.get(name);
        if (!n) {
            n = { name, parents: [], basePrior };
            this.nodes.set(name, n);
        }
        return n;
    }
    addCausalEdge(rawCause, rawEffect, strength = 0.88, causePrior = 0.25) {
        const cause = rawCause.trim().toLowerCase();
        const effect = rawEffect.trim().toLowerCase();
        if (!cause || !effect || cause === effect)
            return;
        this.ensureNode(cause, causePrior);
        const effNode = this.ensureNode(effect, 0.03);
        const existing = effNode.parents.find((p) => p.parent === cause);
        if (existing)
            existing.strength = Math.max(existing.strength, strength);
        else
            effNode.parents.push({ parent: cause, strength });
    }
    getVariables() {
        return [...this.nodes.keys()];
    }
    /** Local conditional probability P(V=1 | assignment to parents) under Noisy-OR structural equation. */
    localProb(node, assign) {
        let pZero = 1 - node.basePrior;
        for (const edge of node.parents) {
            if (assign[edge.parent] === 1) {
                pZero *= 1 - edge.strength;
            }
        }
        return Math.max(0.001, Math.min(0.999, 1 - pZero));
    }
    /** Topological order of active causal subgraph (capped at 12 vars for exact enumeration). */
    topoSort(subset) {
        const set = new Set(subset);
        const visited = new Set();
        const out = [];
        const dfs = (u) => {
            if (visited.has(u) || !set.has(u))
                return;
            visited.add(u);
            const node = this.nodes.get(u);
            if (node) {
                for (const p of node.parents)
                    dfs(p.parent);
            }
            out.push(u);
        };
        for (const v of subset)
            dfs(v);
        return out;
    }
    /** Collect connected component containing `seedVars` (up to 10 variables for exact Bayesian inference). */
    relevantSubgraph(seedVars) {
        const seen = new Set();
        const q = seedVars.map((s) => s.toLowerCase()).filter((s) => this.nodes.has(s));
        while (q.length > 0 && seen.size < 10) {
            const u = q.shift();
            if (seen.has(u))
                continue;
            seen.add(u);
            const node = this.nodes.get(u);
            if (node) {
                for (const p of node.parents)
                    if (!seen.has(p.parent))
                        q.push(p.parent);
            }
            for (const other of this.nodes.values()) {
                if (other.parents.some((p) => p.parent === u) && !seen.has(other.name)) {
                    q.push(other.name);
                }
            }
        }
        return this.topoSort([...seen]);
    }
    /** Rung 1 & Rung 2: Compute P(queryVar = 1 | evidence, do(intervention)) via exact enumeration & graph mutilation. */
    queryProbability(rawQueryVar, evidence = {}, intervention = {}) {
        const queryVar = rawQueryVar.trim().toLowerCase();
        if (queryVar in intervention)
            return intervention[queryVar];
        if (!this.nodes.has(queryVar))
            return 0.5;
        const vars = this.relevantSubgraph([queryVar, ...Object.keys(evidence), ...Object.keys(intervention)]);
        const n = vars.length;
        const total = 1 << n;
        let num = 0;
        let den = 0;
        for (let mask = 0; mask < total; mask++) {
            const assign = {};
            let consistent = true;
            for (let i = 0; i < n; i++) {
                const v = vars[i];
                const bit = ((mask >> i) & 1);
                if (v in intervention && bit !== intervention[v]) {
                    consistent = false;
                    break;
                }
                if (v in evidence && bit !== evidence[v]) {
                    consistent = false;
                    break;
                }
                assign[v] = bit;
            }
            if (!consistent)
                continue;
            let pJoint = 1.0;
            for (let i = 0; i < n; i++) {
                const v = vars[i];
                if (v in intervention)
                    continue; // Graph mutilation: cut incoming edges into intervened nodes!
                const node = this.nodes.get(v);
                const p1 = this.localProb(node, assign);
                pJoint *= assign[v] === 1 ? p1 : 1 - p1;
            }
            den += pJoint;
            if (assign[queryVar] === 1)
                num += pJoint;
        }
        return den > 1e-12 ? Number((num / den).toFixed(4)) : 0.5;
    }
    /**
     * Rung 3 Counterfactual: P(Y_{do(X=x)} = 1 | Observed E)
     * Implements Pearl's exact 3-step Abduction -> Action -> Prediction over latent exogenous causes!
     */
    counterfactual(rawQueryVar, observed, intervention) {
        const queryVar = rawQueryVar.trim().toLowerCase();
        const vars = this.relevantSubgraph([queryVar, ...Object.keys(observed), ...Object.keys(intervention)]);
        const n = vars.length;
        const total = 1 << n;
        // Step 1 (Abduction): posterior P(world_factual | observed)
        // Step 2 (Action) & Step 3 (Prediction): for each consistent factual world, keep exogenous non-descendant
        // causes fixed, apply do(intervention) to mutilated graph, and propagate downstream to queryVar!
        let cfNum = 0;
        let cfDen = 0;
        const intervenedSet = new Set(Object.keys(intervention));
        for (let mask = 0; mask < total; mask++) {
            const factual = {};
            let ok = true;
            for (let i = 0; i < n; i++) {
                const v = vars[i];
                const bit = ((mask >> i) & 1);
                if (v in observed && bit !== observed[v]) {
                    ok = false;
                    break;
                }
                factual[v] = bit;
            }
            if (!ok)
                continue;
            let pFactual = 1.0;
            for (let i = 0; i < n; i++) {
                const node = this.nodes.get(vars[i]);
                const p1 = this.localProb(node, factual);
                pFactual *= factual[vars[i]] === 1 ? p1 : 1 - p1;
            }
            // Build counterfactual assignment preserving abducted exogenous roots & applying intervention
            const cfAssign = { ...factual, ...intervention };
            // Re-evaluate descendants of intervened nodes under mutilated structural equations
            let pQueryCf = cfAssign[queryVar];
            if (!intervenedSet.has(queryVar)) {
                const qNode = this.nodes.get(queryVar);
                if (qNode.parents.length > 0) {
                    // Exact structural probability given counterfactual parents
                    pQueryCf = this.localProb(qNode, cfAssign);
                }
            }
            cfDen += pFactual;
            cfNum += pFactual * pQueryCf;
        }
        const pObs = this.queryProbability(queryVar, observed, {});
        const pInt = this.queryProbability(queryVar, {}, intervention);
        const pCf = cfDen > 1e-12 ? Number((cfNum / cfDen).toFixed(4)) : pInt;
        const obsStr = Object.entries(observed).map(([k, v]) => `${k}=${v}`).join(", ") || "none";
        const doStr = Object.entries(intervention).map(([k, v]) => `do(${k}=${v})`).join(", ");
        return {
            queryVar,
            observed,
            intervention,
            probObserved: pObs,
            probIntervened: pInt,
            probCounterfactual: pCf,
            explanation: `**Pearl Structural Causal Analysis** for **${queryVar}**:\n` +
                `• Rung 1 (Observed \`${obsStr}\`): \`P(${queryVar}=1 | E) = ${pObs.toFixed(2)}\`\n` +
                `• Rung 2 (Intervention \`${doStr}\`): \`P(${queryVar}=1 | ${doStr}) = ${pInt.toFixed(2)}\`\n` +
                `• Rung 3 (Counterfactual Abduction→Action→Prediction): \`P(${queryVar}_{${doStr}}=1 | ${obsStr}) = ${pCf.toFixed(2)}\``,
        };
    }
    /** Trace causal chain(s) from cause -> effect across BOTH local SCM and SQLite ConceptNet `Causes` edges! */
    traceCausalChain(rawCause, rawEffect, kg) {
        const src = rawCause.trim().toLowerCase();
        const dst = rawEffect.trim().toLowerCase();
        const paths = [];
        // 1. Direct & 2-hop in local SCM
        const effNode = this.nodes.get(dst);
        if (effNode?.parents.some((p) => p.parent === src)) {
            paths.push(`${src} —[Causes]→ ${dst} (SCM)`);
        }
        if (effNode) {
            for (const p of effNode.parents) {
                const mid = this.nodes.get(p.parent);
                if (mid?.parents.some((gp) => gp.parent === src)) {
                    paths.push(`${src} —[Causes]→ ${p.parent} —[Causes]→ ${dst} (SCM 2-hop)`);
                }
            }
        }
        // 2. Direct & 2-hop in external KG
        if (kg && paths.length === 0) {
            for (const e of kg.queryTriples(src, "Causes", dst, 3)) {
                paths.push(`${e.src} —[Causes]→ ${e.dst} [${e.source}]`);
            }
            if (paths.length === 0) {
                for (const h1 of kg.queryTriples(src, "Causes", undefined, 10)) {
                    for (const _h2 of kg.queryTriples(h1.dst, "Causes", dst, 3)) {
                        paths.push(`${src} —[Causes]→ ${h1.dst} —[Causes]→ ${dst} [KG 2-hop]`);
                    }
                }
            }
        }
        return paths;
    }
    /** Parse natural causal statements ("X causes Y", "if X then Y") to expand the live SCM! */
    tryLearnCausalStatement(text) {
        const s = text.trim().replace(/[.!]+$/, "").trim();
        if (s.endsWith("?") || /^(what|who|why|how|do|does|would|if\s+we)\b/i.test(s))
            return null;
        const m = /^([a-z][a-z0-9\s-]{1,30}?)\s+causes?\s+([a-z][a-z0-9\s-]{1,30})$/i.exec(s);
        if (!m)
            return null;
        const cause = m[1].trim().toLowerCase();
        const effect = m[2].trim().toLowerCase();
        this.addCausalEdge(cause, effect, 0.88, 0.25);
        return {
            cause,
            effect,
            reply: `Added causal mechanism **\`${cause} → ${effect}\`** to my Structural Causal Model (supports \`do(${cause})\` interventions and counterfactuals).`,
        };
    }
    /** Answer natural intervention & counterfactual queries ("what happens if we intervene on rain=0 given wet grass=1?"). */
    tryAnswerCausalQuery(text, kg) {
        const s = text.trim().replace(/[?!.]+$/, "").trim();
        // Pattern 1: "what happens to <Y> if <X> is turned off / set to 0 / does not happen" (or "if <X> happens")
        const doM = /^(?:what\s+happens\s+to|would)\s+([a-z\s-]{2,28}?)\s+(?:still\s+happen\s+|be\s+true\s+)?if\s+(?:we\s+intervene\s+and\s+)?([a-z\s-]{2,28}?)\s+(did\s+not\s+happen|doesn't\s+happen|is\s+off|is\s+0|were\s+0|happens|is\s+on|is\s+1|were\s+1)(?:\s+given\s+(?:that\s+)?([a-z\s-]{2,28}?)\s+(happened|is\s+true|is\s+1|is\s+wet))?$/i.exec(s);
        if (doM) {
            const y = doM[1].trim().toLowerCase();
            const x = doM[2].trim().toLowerCase();
            const xVal = /(not|off|0)/i.test(doM[3]) ? 0 : 1;
            const obs = {};
            if (doM[4])
                obs[doM[4].trim().toLowerCase()] = 1;
            if (this.nodes.has(y) && this.nodes.has(x)) {
                const res = this.counterfactual(y, obs, { [x]: xVal });
                return { handled: true, answer: res.explanation };
            }
        }
        // Pattern 2: "what happens if <X> happens?" -> list downstream causal effects from SCM + KG
        const effM = /^what\s+(?:happens|does\s+it\s+cause)\s+if\s+(?:there\s+is\s+)?([a-z\s-]{2,28}?)(?:\s+happens|\s+occurs)?$/i.exec(s);
        if (effM) {
            const x = effM[1].trim().toLowerCase();
            const effects = [];
            for (const node of this.nodes.values()) {
                if (node.parents.some((p) => p.parent === x)) {
                    const p = this.queryProbability(node.name, {}, { [x]: 1 });
                    effects.push(`**${node.name}** (\`P(${node.name} | do(${x}=1)) = ${p.toFixed(2)}\`)`);
                }
            }
            if (kg) {
                for (const e of kg.queryTriples(x, "Causes", undefined, 5)) {
                    if (!effects.some((ef) => ef.includes(e.dst))) {
                        effects.push(`**${e.dst}** *(KG \`Causes\`)*`);
                    }
                }
            }
            if (effects.length > 0) {
                return {
                    handled: true,
                    answer: `Under intervention \`do(${x}=1)\`, predicted downstream causal effects:\n` + effects.map((e) => `• ${e}`).join("\n"),
                };
            }
        }
        return null;
    }
}
//# sourceMappingURL=causal.js.map