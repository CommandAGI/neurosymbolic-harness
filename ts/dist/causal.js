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
    /** Parse single OR compound natural causal statements ("X causes Y", "rain causes wet pavement, and sprinklers also cause wet pavement") to expand the live SCM! */
    tryLearnCausalStatement(text) {
        const s = text.trim().replace(/[.!]+$/, "").trim();
        if (s.endsWith("?") || /^(what|who|why|how|do|does|would|if\s+(?:we|it))\b/i.test(s))
            return null;
        const normalizeConcept = (raw) => {
            let c = raw
                .trim()
                .toLowerCase()
                .replace(/^(?:a|an|the)\s+/, "")
                .replace(/\b(?:also|can|often|usually|directly|typically)\b/g, " ")
                .replace(/\s+/g, " ")
                .trim();
            // Singularize regular plural head nouns ("sprinklers" -> "sprinkler") while preserving "-ss" ("grass")
            if (c.length > 4 && c.endsWith("s") && !c.endsWith("ss") && !c.endsWith("us") && !c.endsWith("is")) {
                c = c.slice(0, -1);
            }
            return c;
        };
        const clauses = s.split(/\s*,\s*(?:and\s+)?|\s+and\s+|\s*;\s*/i).map((x) => x.trim()).filter(Boolean);
        const learned = [];
        for (const cl of clauses) {
            const m = /^([a-z][a-z0-9\s-]{1,34}?)\s+(?:also\s+|can\s+|directly\s+)?causes?\s+([a-z][a-z0-9\s-]{1,34})$/i.exec(cl);
            if (!m)
                return null; // Require every clause in a causal assertion to be a valid causal relation
            const cause = normalizeConcept(m[1]);
            const effect = normalizeConcept(m[2]);
            if (!cause || !effect)
                return null;
            this.addCausalEdge(cause, effect, 0.94, 0.03);
            learned.push({ cause, effect });
        }
        if (learned.length === 0)
            return null;
        const edgeList = learned.map((e) => `**\`${e.cause} → ${e.effect}\`**`).join(", ");
        return {
            cause: learned[0].cause,
            effect: learned[0].effect,
            reply: `Added ${learned.length > 1 ? `${learned.length} causal mechanisms` : "causal mechanism"} ${edgeList} to my Structural Causal Model (supports \`do()\` interventions and Pearl Rung-3 counterfactuals).`,
        };
    }
    /** Answer natural intervention & counterfactual queries ("what happens if we intervene on rain=0 given wet grass=1?", "if it rained and the sprinkler was off, and the pavement is wet, would the pavement still be wet if it hadn't rained?"). */
    tryAnswerCausalQuery(text, kg) {
        const s = text.trim().replace(/[?!.]+$/, "").trim();
        // Pattern 0: Inline Causal Model Specification + Explicit Pearl `do(X = v)` Intervention / Abduction Query!
        // e.g. "in a causal model where rain and sprinkler cause slippery road and slippery road causes accident, what happens if we intervene do(sprinkler = 0) after observing a slippery road?"
        const explicitDoM = /\bdo\s*\(\s*([a-zA-Z][a-zA-Z0-9_\s-]{1,28}?)\s*=\s*(0|1|off|on|false|true)\s*\)/i.exec(s);
        if (explicitDoM) {
            const normVar = (raw) => raw
                .trim()
                .toLowerCase()
                .replace(/_/g, " ")
                .replace(/^(?:(?:and|or|a|an|the)\s+)+/i, "")
                .replace(/\s+/g, " ")
                .trim();
            const whereM = /\bwhere\s+([\s\S]+?)(?:,\s*(?:what|how|would|if)\b|\s+what\s+happens\b)/i.exec(s);
            if (whereM) {
                const edgeMatches = [
                    ...whereM[1].matchAll(/([a-zA-Z][a-zA-Z0-9_\s-]{1,42}?)\s+causes?\s+([a-zA-Z][a-zA-Z0-9_\s-]{1,30}?)(?=\s+and\s+[a-zA-Z][a-zA-Z0-9_\s-]{1,30}?\s+causes?\b|,|$)/gi),
                ];
                for (const em of edgeMatches) {
                    const rawCauses = em[1].split(/\s+and\s+/i).map(normVar).filter(Boolean);
                    const effect = normVar(em[2]);
                    for (const c of rawCauses) {
                        if (c && effect && c !== effect) {
                            this.addCausalEdge(c, effect, 0.9, 0.25);
                        }
                    }
                }
            }
            const doVarRaw = normVar(explicitDoM[1]);
            const doVal = /^(?:0|off|false)$/i.test(explicitDoM[2]) ? 0 : 1;
            const allVars = [...this.nodes.keys()].sort((a, b) => b.length - a.length);
            const matchedDoVar = allVars.find((v) => v === doVarRaw || doVarRaw.includes(v) || v.includes(doVarRaw)) || doVarRaw;
            this.ensureNode(matchedDoVar, 0.25);
            const obs = {};
            const afterObsM = /\b(?:after\s+observing|given(?:\s+that)?|having\s+observed)\s+([a-zA-Z0-9_\s-]{2,36})$/i.exec(s);
            if (afterObsM) {
                const obsRaw = normVar(afterObsM[1]);
                const matchedObs = allVars.find((v) => v === obsRaw || obsRaw.includes(v) || v.includes(obsRaw));
                if (matchedObs)
                    obs[matchedObs] = 1;
            }
            // Pick the deepest downstream sink (or explicit `what happens to <Y>`) as target outcome
            const explicitTargetM = /\bwhat\s+happens\s+to\s+([a-zA-Z][a-zA-Z0-9_\s-]{1,28}?)\s+if\b/i.exec(s);
            const sinkCandidates = [...this.nodes.keys()].filter((v) => v !== matchedDoVar && ![...this.nodes.values()].some((other) => other.parents.some((p) => p.parent === v)));
            const targetVar = (explicitTargetM ? allVars.find((v) => normVar(explicitTargetM[1]).includes(v) || v.includes(normVar(explicitTargetM[1]))) : null) ||
                sinkCandidates[sinkCandidates.length - 1] ||
                allVars.find((v) => v !== matchedDoVar) ||
                matchedDoVar;
            const cf = this.counterfactual(targetVar, obs, { [matchedDoVar]: doVal });
            const obsKeys = Object.keys(obs);
            const explainingAwayNote = obsKeys.length > 0
                ? `\n• **Abduction vs. Conditioning:** Observing \`${obsKeys[0]}=1\` updates posterior belief over exogenous alternative causes (e.g. **explaining away** onto sibling causes of \`${obsKeys[0]}\`), whereas \`do(${matchedDoVar}=${doVal})\` performs **graph surgery** (cutting incoming arrows into \`${matchedDoVar}\`) before propagating forward to **${targetVar}**.`
                : "";
            return {
                handled: true,
                answer: `${cf.explanation}${explainingAwayNote}`,
            };
        }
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
        // Pattern 1b: Compositional Multi-Clause Natural Counterfactual Binder over active SCM nodes!
        // e.g. "if it rained and the sprinkler was off, and the pavement is wet, would the pavement still be wet if it hadn't rained?"
        if (this.nodes.size >= 2 && /\bwould\b/i.test(s) && /\bif\b/i.test(s)) {
            const nodeNames = [...this.nodes.keys()];
            const STATE_ANTONYMS = {
                wet: ["dry", "dried"],
                dry: ["wet", "soaked"],
                slippery: ["traction", "grippy", "safe", "dry"],
                hot: ["cold", "cool", "chilled"],
                cold: ["hot", "warm"],
                on: ["off", "disabled"],
                open: ["closed", "shut"],
            };
            const matchesNode = (clause, nodeName) => {
                const cl = clause.toLowerCase();
                if (cl.includes(nodeName))
                    return { hit: true, antonymNegated: false };
                const toks = nodeName.split(/\s+/).filter((w) => w.length >= 3);
                if (toks.length === 1) {
                    const stem = toks[0].slice(0, Math.max(3, toks[0].length - 1));
                    return { hit: new RegExp(`\\b${stem}[a-z]{0,4}\\b`, "i").test(cl), antonymNegated: false };
                }
                if (toks.every((t) => new RegExp(`\\b${t}[a-z]{0,3}\\b`, "i").test(cl))) {
                    return { hit: true, antonymNegated: false };
                }
                // Check `[state_adj, head_noun]` matched via head_noun + antonym (e.g. node="wet grass", clause="keep the grass dry" -> do(wet grass = 0)!)
                const head = toks[toks.length - 1];
                const mod = toks[0];
                const ants = STATE_ANTONYMS[mod] || [];
                if (new RegExp(`\\b${head}[a-z]{0,3}\\b`, "i").test(cl) &&
                    ants.some((a) => new RegExp(`\\b${a}\\b`, "i").test(cl))) {
                    return { hit: true, antonymNegated: true };
                }
                return { hit: false, antonymNegated: false };
            };
            const isNegatedClause = (clause) => /\b(?:[a-z]+n't|not|off|false|0|no|never|without|stopped|prevent(?:ed)?|block(?:ed)?|absent)\b/i.test(clause);
            // Split into antecedent observation (before "would") and counterfactual question ("would <query> if <cf_intervention>")
            const wouldIdx = s.toLowerCase().indexOf("would ");
            if (wouldIdx >= 0) {
                const obsPart = s.slice(0, wouldIdx).trim();
                const cfPart = s.slice(wouldIdx).trim();
                const cfSplit = /^would\s+(.+?)\s+if\s+(.+)$/i.exec(cfPart);
                if (cfSplit) {
                    const queryClause = cfSplit[1];
                    const interventionClause = cfSplit[2];
                    // Prefer multi-word effect nodes first when matching queryClause
                    const sortedNodes = [...nodeNames].sort((a, b) => b.length - a.length);
                    const queryVar = sortedNodes.find((n) => matchesNode(queryClause, n).hit);
                    const intMatchVar = sortedNodes.find((n) => n !== queryVar && matchesNode(interventionClause, n).hit);
                    if (queryVar && intMatchVar) {
                        const intInfo = matchesNode(interventionClause, intMatchVar);
                        const intVal = isNegatedClause(interventionClause) || intInfo.antonymNegated ? 0 : 1;
                        const observed = {};
                        if (obsPart) {
                            const obsClauses = obsPart
                                .replace(/^if\s+/i, "")
                                .split(/\s*,\s*(?:and\s+)?|\s+and\s+/i)
                                .map((c) => c.trim())
                                .filter(Boolean);
                            for (const oc of obsClauses) {
                                const hitNode = sortedNodes.find((n) => matchesNode(oc, n).hit);
                                if (hitNode) {
                                    const oi = matchesNode(oc, hitNode);
                                    observed[hitNode] = isNegatedClause(oc) || oi.antonymNegated ? 0 : 1;
                                }
                            }
                        }
                        const intVar = intMatchVar;
                        const res = this.counterfactual(queryVar, observed, { [intVar]: intVal });
                        const verdictWord = res.probCounterfactual <= 0.15
                            ? `**No** — under counterfactual \`do(${intVar}=${intVal})\`, **${queryVar}** drops to \`P = ${res.probCounterfactual.toFixed(2)}\` (since alternative causes were not active in the observed world).`
                            : res.probCounterfactual >= 0.80
                                ? `**Yes** — under counterfactual \`do(${intVar}=${intVal})\`, **${queryVar}** still holds with \`P = ${res.probCounterfactual.toFixed(2)}\`.`
                                : `**Uncertain (\`P = ${res.probCounterfactual.toFixed(2)}\`)** — counterfactual probability depends on unobserved alternative causes.`;
                        return {
                            handled: true,
                            answer: `${verdictWord}\n\n${res.explanation}`,
                        };
                    }
                }
            }
        }
        // Pattern 2: "what happens if <X> happens?" OR "what happens if we prevent/stop/eliminate <X>?" -> transitive multi-hop do(X=1|0) propagation!
        const preventM = /^what\s+(?:happens|would\s+happen)\s+(?:if\s+(?:we\s+)?(?:prevent|stop|block|eliminate|remove|avoid|suppress)\s+|without\s+)([a-z0-9\s-]{2,40})$/i.exec(s) ||
            /^what\s+(?:happens|would\s+happen)\s+if\s+([a-z0-9\s-]{2,40}?)\s+(?:does\s+not|doesn't|did\s+not|didn't|never)\s+(?:happen|occur)$/i.exec(s);
        const effM = preventM
            ? null
            : /^what\s+(?:happens|does\s+it\s+cause|would\s+happen)\s+if\s+(?:there\s+is\s+|(?:we\s+)?(?:trigger|induce|cause|have)\s+)?([a-z0-9\s-]{2,40}?)(?:\s+happens|\s+occurs)?$/i.exec(s);
        if (preventM || effM) {
            const x = (preventM ? preventM[1] : effM[1]).trim().toLowerCase();
            const xVal = preventM ? 0 : 1;
            // Breadth-first transitive reachability over active SCM DAG
            const descendants = [];
            if (this.nodes.has(x)) {
                const visited = new Set([x]);
                const queue = [{ cur: x, depth: 0, chain: [x] }];
                while (queue.length > 0) {
                    const item = queue.shift();
                    for (const node of this.nodes.values()) {
                        if (!visited.has(node.name) && node.parents.some((p) => p.parent === item.cur)) {
                            visited.add(node.name);
                            const nextChain = [...item.chain, node.name];
                            descendants.push({ name: node.name, depth: item.depth + 1, pathStr: nextChain.join(" → ") });
                            queue.push({ cur: node.name, depth: item.depth + 1, chain: nextChain });
                        }
                    }
                }
            }
            const effects = [];
            for (const d of descendants) {
                const pDo = this.queryProbability(d.name, {}, { [x]: xVal });
                const pAlt = this.queryProbability(d.name, {}, { [x]: xVal === 1 ? 0 : 1 });
                effects.push(`**${d.name}** *(hop ${d.depth}: \`${d.pathStr}\`)*: \`P(${d.name} | do(${x}=${xVal})) = ${pDo.toFixed(2)}\` (vs \`${pAlt.toFixed(2)}\` when \`do(${x}=${xVal === 1 ? 0 : 1})\`)`);
            }
            if (xVal === 1 && kg) {
                for (const e of kg.queryTriples(x, "Causes", undefined, 5)) {
                    if (!effects.some((ef) => ef.includes(e.dst))) {
                        effects.push(`**${e.dst}** *(KG \`Causes\`)*`);
                    }
                }
            }
            if (effects.length > 0) {
                return {
                    handled: true,
                    answer: `Under structural intervention \`do(${x}=${xVal})\` (${xVal === 0 ? `preventing **${x}**` : `triggering **${x}**`}), downstream causal propagation across ${effects.length} reachable node(s):\n` +
                        effects.map((e) => `• ${e}`).join("\n"),
                };
            }
        }
        return null;
    }
}
//# sourceMappingURL=causal.js.map