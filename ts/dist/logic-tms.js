/**
 * Probabilistic Computational Logic, Defeasible Non-Monotonic Reasoning & Truth Maintenance System (TMS)
 *
 * Unifies:
 *   - Robinson Resolution / Backward Horn-Clause Chaining
 *   - De Raedt ProbLog Noisy-OR Probabilistic Proof Aggregation
 *   - Reiter Default Logic / McCarthy Non-Monotonic Exception Override (subclass exceptions beat superclass defaults!)
 *   - Doyle Truth Maintenance System (TMS): provenance justifications + dependency-directed contradiction resolution
 *
 * Operates seamlessly over BOTH live conversational beliefs AND any large external KnowledgeGraphAdapter
 * (such as our 900k-triple multi-sense SQLite KG v2 + AMIE mined Horn rules).
 */
const NEG_REL_MAP = {
    CapableOf: "NotCapableOf",
    HasA: "NotHasA",
    IsA: "NotIsA",
    HasProperty: "NotHasProperty",
    Desires: "NotDesires",
};
const DUAL_REL_MAP = {
    HasA: "PartOf",
    PartOf: "HasA",
};
function singularize(word) {
    const w = word.trim().toLowerCase().replace(/^(?:a|an|the)\s+/, "").trim();
    const irregular = {
        mice: "mouse", geese: "goose", teeth: "tooth", feet: "foot", people: "person",
        children: "child", men: "man", women: "woman", wolves: "wolf", leaves: "leaf",
        knives: "knife", fish: "fish", sheep: "sheep", deer: "deer", species: "species",
        tusks: "tusks",
    };
    if (w in irregular)
        return irregular[w];
    if (w.endsWith("ies") && w.length > 4)
        return `${w.slice(0, -3)}y`;
    if (w.endsWith("es") && /(ch|sh|x|z|s)es$/.test(w))
        return w.slice(0, -2);
    if (w.endsWith("s") && !w.endsWith("ss") && !w.endsWith("us") && w.length > 3)
        return w.slice(0, -1);
    return w;
}
function weightToProb(weight) {
    // Smooth monotonic map from ConceptNet/WordNet weight (1.0 .. 5.0+) to calibrated probability (0.72 .. 0.98)
    return Math.min(0.98, 1 - Math.exp(-0.9 * Math.max(0.5, weight)));
}
function noisyOr(probs) {
    let prod = 1.0;
    for (const p of probs)
        prod *= 1 - Math.max(0, Math.min(0.999, p));
    return Number((1 - prod).toFixed(4));
}
export class ProbabilisticLogicTMS {
    beliefs = new Map();
    keyOf(subj, rel, obj, negated) {
        return `${negated ? "!" : ""}${subj.toLowerCase()}|${rel}|${obj.toLowerCase()}`;
    }
    getActiveBeliefs() {
        return [...this.beliefs.values()].filter((b) => b.active);
    }
    exportBeliefs() {
        return [...this.beliefs.values()];
    }
    loadBeliefs(list) {
        if (!Array.isArray(list))
            return;
        for (const b of list) {
            if (b?.id)
                this.beliefs.set(b.id, { ...b });
        }
    }
    /**
     * Assert a belief into the Truth Maintenance System (TMS), perform forward taxonomic
     * propagation (defeasible defaults), detect contradictions, and execute dependency-directed
     * belief revision (retracting invalidated defaults and their downstream consequences!).
     */
    assertBelief(rawSubj, rel, rawObj, options = {}) {
        const subj = singularize(rawSubj);
        const obj = singularize(rawObj);
        const negated = Boolean(options.negated);
        const prob = options.probability ?? 0.95;
        const defeasible = Boolean(options.defeasible);
        const source = options.source ?? "user";
        const id = this.keyOf(subj, rel, obj, negated);
        const belief = {
            id,
            subj,
            rel,
            obj,
            negated,
            probability: prob,
            defeasible,
            active: true,
            source,
            justifications: [{ kind: source === "user" ? "user" : "kg", premiseIds: [] }],
        };
        this.beliefs.set(id, belief);
        const retracted = [];
        const derived = [];
        // 1. Direct contradiction check: retract opposite polarity belief + any beliefs depending on it!
        const oppId = this.keyOf(subj, rel, obj, !negated);
        const opp = this.beliefs.get(oppId);
        if (opp && opp.active) {
            this.retractCascade(opp, `contradicted by direct assertion ${negated ? "¬" : ""}${rel}(${subj}, ${obj})`, retracted);
        }
        // 2. If user asserted `IsA(subj, cls)`, derive defeasible properties from `cls` AND check exceptions!
        if (rel === "IsA" && !negated && options.kg) {
            const kg = options.kg;
            // Check explicit negative exceptions of `cls` (e.g. penguin -> NotCapableOf(penguin, fly))!
            for (const [posRel, negRel] of Object.entries(NEG_REL_MAP)) {
                const exceptions = kg.queryTriples(obj, negRel, undefined, 10);
                for (const ex of exceptions) {
                    // Retract any active defeasible positive belief on `subj` contradicted by this more specific subclass exception!
                    const posId = this.keyOf(subj, posRel, ex.dst, false);
                    const existingPos = this.beliefs.get(posId);
                    if (existingPos && existingPos.active && existingPos.defeasible) {
                        this.retractCascade(existingPos, `overridden by more specific subclass exception ${negRel}(${obj}, ${ex.dst}) via IsA(${subj}, ${obj})`, retracted);
                    }
                    // Record the specific negative belief for `subj`
                    const negId = this.keyOf(subj, posRel, ex.dst, true);
                    const negB = {
                        id: negId,
                        subj,
                        rel: posRel,
                        obj: ex.dst,
                        negated: true,
                        probability: weightToProb(ex.weight),
                        defeasible: false,
                        active: true,
                        source: `tms-exception:${obj}`,
                        justifications: [{ kind: "derived_isa", premiseIds: [id], rule: `IsA(${subj}, ${obj}) ∧ ${negRel}(${obj}, ${ex.dst})` }],
                    };
                    this.beliefs.set(negId, negB);
                    derived.push(negB);
                }
            }
            // Derive defeasible defaults from `cls` (e.g. bird -> CapableOf(bird, fly)) ONLY if not blocked by an active negation!
            for (const posRel of ["CapableOf", "HasA", "AtLocation", "IsA"]) {
                const props = kg.queryTriples(obj, posRel, undefined, 6);
                for (const pr of props) {
                    const blockedNeg = this.beliefs.get(this.keyOf(subj, posRel, pr.dst, true));
                    if (blockedNeg && blockedNeg.active)
                        continue;
                    const dId = this.keyOf(subj, posRel, pr.dst, false);
                    if (this.beliefs.get(dId)?.active)
                        continue;
                    const dB = {
                        id: dId,
                        subj,
                        rel: posRel,
                        obj: pr.dst,
                        negated: false,
                        probability: Number((weightToProb(pr.weight) * 0.9).toFixed(4)),
                        defeasible: true,
                        active: true,
                        source: `tms-default:${obj}`,
                        justifications: [{ kind: "derived_isa", premiseIds: [id], rule: `IsA(${subj}, ${obj}) ∧ ${posRel}(${obj}, ${pr.dst})` }],
                    };
                    this.beliefs.set(dId, dB);
                    derived.push(dB);
                }
            }
        }
        const parts = [`Recorded belief **${negated ? "¬" : ""}${rel}(${subj}, ${obj})** (p=${prob.toFixed(2)}).`];
        if (retracted.length > 0) {
            parts.push(`**TMS Belief Revision (contradiction resolved):** retracted ${retracted
                .map((r) => `\`${r.negated ? "¬" : ""}${r.rel}(${r.subj}, ${r.obj})\` (${r.retractedReason})`)
                .join("; ")}.`);
        }
        if (derived.length > 0) {
            parts.push(`**Inferred:** ${derived
                .slice(0, 4)
                .map((d) => `\`${d.negated ? "¬" : ""}${d.rel}(${d.subj}, ${d.obj})\``)
                .join(", ")}.`);
        }
        return { asserted: belief, derived, retracted, summary: parts.join(" ") };
    }
    retractCascade(target, reason, acc) {
        if (!target.active)
            return;
        target.active = false;
        target.retractedReason = reason;
        acc.push(target);
        // Dependency-directed backtracking: retract any active belief whose ONLY justifications relied on `target.id`
        for (const b of this.beliefs.values()) {
            if (!b.active)
                continue;
            const stillSupported = b.justifications.some((j) => j.premiseIds.length === 0 || j.premiseIds.every((pid) => pid !== target.id && this.beliefs.get(pid)?.active !== false));
            if (!stillSupported) {
                this.retractCascade(b, `premise ${target.id} retracted`, acc);
            }
        }
    }
    /**
     * Probabilistic + Defeasible Multi-Hop Backward Chainer over TMS Beliefs + External KG + AMIE Horn Rules.
     */
    prove(rawSubj, rel, rawObj, kg) {
        const subj = singularize(rawSubj);
        const obj = singularize(rawObj);
        const objRaw = rawObj.trim().toLowerCase().replace(/^(?:a|an|the)\s+/, "");
        const objVariants = [...new Set([obj, objRaw])];
        const posProofs = [];
        const negProofs = [];
        // 1. Check live TMS beliefs FIRST (specificity 4 = user/TMS direct or exception!)
        for (const ov of objVariants) {
            const bPos = this.beliefs.get(this.keyOf(subj, rel, ov, false));
            if (bPos?.active) {
                posProofs.push({
                    truth: true,
                    probability: bPos.probability,
                    steps: [`TMS(${bPos.source}): ${rel}(${subj}, ${ov})`],
                    specificity: bPos.defeasible ? 2 : 4,
                });
            }
            const bNeg = this.beliefs.get(this.keyOf(subj, rel, ov, true));
            if (bNeg?.active) {
                negProofs.push({
                    truth: false,
                    probability: bNeg.probability,
                    steps: [`TMS(${bNeg.source}): ¬${rel}(${subj}, ${ov})`],
                    isExceptionOverride: true,
                    specificity: 4,
                });
            }
        }
        if (kg) {
            const negRel = NEG_REL_MAP[rel];
            // 2. Direct positive & negative KG edges (specificity 3 for positive, 4 for direct negative exception!)
            for (const ov of objVariants) {
                for (const e of kg.queryTriples(subj, rel, ov, 5)) {
                    posProofs.push({
                        truth: true,
                        probability: weightToProb(e.weight),
                        steps: [`${e.rel}(${e.src}, ${e.dst}) [${e.source}]`],
                        specificity: 3,
                    });
                }
                // Dual edge: HasA(elephant, trunk) <-> PartOf(trunk, elephant)
                const dual = DUAL_REL_MAP[rel];
                if (dual) {
                    for (const e of kg.queryTriples(ov, dual, subj, 5)) {
                        posProofs.push({
                            truth: true,
                            probability: weightToProb(e.weight),
                            steps: [`${e.rel}(${e.src}, ${e.dst}) ⇒ ${rel}(${subj}, ${ov}) [${e.source}]`],
                            specificity: 3,
                        });
                    }
                }
                // Direct negative exception in KG: NotCapableOf(penguin, fly), NotIsA(whale, fish)
                // Specificity 3 (same level as direct positive on same subject, strictly higher than inherited 2!)
                if (negRel) {
                    for (const e of kg.queryTriples(subj, negRel, ov, 5)) {
                        negProofs.push({
                            truth: false,
                            probability: weightToProb(e.weight),
                            steps: [`${e.rel}(${e.src}, ${e.dst}) [${e.source}]`],
                            isExceptionOverride: true,
                            specificity: 3,
                        });
                    }
                }
                // Direct Antonym / DistinctFrom contradiction for IsA
                if (rel === "IsA") {
                    for (const e of kg.queryTriples(subj, "DistinctFrom", ov, 3)) {
                        negProofs.push({
                            truth: false,
                            probability: weightToProb(e.weight),
                            steps: [`DistinctFrom(${e.src}, ${e.dst}) [${e.source}]`],
                            isExceptionOverride: true,
                            specificity: 3,
                        });
                    }
                }
            }
        }
        // 3. Taxonomic 1-hop & 2-hop inheritance via IsA(subj, parent) across BOTH live TMS beliefs and external KG!
        const activeBeliefs = this.getActiveBeliefs();
        const isaTargets = new Set();
        for (const b of activeBeliefs) {
            if (b.subj === subj && b.rel === "IsA" && !b.negated)
                isaTargets.add(b.obj);
        }
        if (kg) {
            for (const e of kg.queryTriples(subj, "IsA", undefined, 12)) {
                isaTargets.add(e.dst);
            }
        }
        const negRel = NEG_REL_MAP[rel];
        for (const parent of isaTargets) {
            if (rel === "IsA" && objVariants.includes(parent)) {
                posProofs.push({
                    truth: true,
                    probability: 0.94,
                    steps: [`IsA(${subj}, ${parent})`],
                    specificity: 3,
                });
            }
            for (const ov of objVariants) {
                // Live TMS beliefs on parent (e.g. "all glorpions can teleport" + "blargs are glorpions")
                const parentTmsNeg = this.beliefs.get(this.keyOf(parent, rel, ov, true));
                if (parentTmsNeg?.active) {
                    negProofs.push({
                        truth: false,
                        probability: Number((0.95 * parentTmsNeg.probability).toFixed(4)),
                        steps: [`IsA(${subj}, ${parent}) ∧ TMS(${parentTmsNeg.source}): ¬${rel}(${parent}, ${ov})`],
                        isExceptionOverride: true,
                        specificity: 3,
                    });
                }
                const parentTmsPos = this.beliefs.get(this.keyOf(parent, rel, ov, false));
                if (parentTmsPos?.active) {
                    posProofs.push({
                        truth: true,
                        probability: Number((0.92 * parentTmsPos.probability).toFixed(4)),
                        steps: [`IsA(${subj}, ${parent}) ∧ TMS(${parentTmsPos.source}): ${rel}(${parent}, ${ov}) ⇒ ${rel}(${subj}, ${ov}) [defeasible inheritance]`],
                        specificity: 2,
                    });
                }
                if (kg) {
                    if (negRel) {
                        for (const ex of kg.queryTriples(parent, negRel, ov, 3)) {
                            negProofs.push({
                                truth: false,
                                probability: Number((0.95 * weightToProb(ex.weight)).toFixed(4)),
                                steps: [`IsA(${subj}, ${parent}) ∧ ${negRel}(${parent}, ${ov}) [${ex.source}]`],
                                isExceptionOverride: true,
                                specificity: 3,
                            });
                        }
                    }
                    for (const pe of kg.queryTriples(parent, rel, ov, 3)) {
                        posProofs.push({
                            truth: true,
                            probability: Number((0.88 * weightToProb(pe.weight)).toFixed(4)),
                            steps: [`IsA(${subj}, ${parent}) ∧ ${rel}(${parent}, ${ov}) ⇒ ${rel}(${subj}, ${ov}) [defeasible inheritance]`],
                            specificity: 2,
                        });
                    }
                }
            }
            // Check 2-hop taxonomy across both live TMS and KG (e.g. IsA(poodle, dog) ∧ IsA(dog, mammal) ⇒ IsA(poodle, mammal))
            if (rel === "IsA") {
                for (const b of activeBeliefs) {
                    if (b.subj === parent && b.rel === "IsA" && !b.negated && objVariants.includes(b.obj)) {
                        posProofs.push({
                            truth: true,
                            probability: 0.89,
                            steps: [`IsA(${subj}, ${parent}) ∧ IsA(${parent}, ${b.obj}) ⇒ IsA(${subj}, ${b.obj})`],
                            specificity: 2,
                        });
                    }
                }
                if (kg) {
                    for (const gp of kg.queryTriples(parent, "IsA", undefined, 8)) {
                        if (objVariants.includes(gp.dst)) {
                            posProofs.push({
                                truth: true,
                                probability: 0.86,
                                steps: [`IsA(${subj}, ${parent}) ∧ IsA(${parent}, ${gp.dst}) ⇒ IsA(${subj}, ${gp.dst})`],
                                specificity: 2,
                            });
                        }
                    }
                }
            }
        }
        if (kg) {
            // 4. Mined AMIE 2-hop Horn rules
            if (kg.queryRules) {
                for (const rule of kg.queryRules(rel, 5)) {
                    const hop1 = kg.queryTriples(subj, rule.r1, undefined, 10);
                    for (const h1 of hop1) {
                        for (const ov of objVariants) {
                            const hop2 = kg.queryTriples(h1.dst, rule.r2, ov, 3);
                            for (const h2 of hop2) {
                                posProofs.push({
                                    truth: true,
                                    probability: Number((rule.pca_conf * weightToProb(h1.weight) * weightToProb(h2.weight)).toFixed(4)),
                                    steps: [`${rule.r1}(${subj}, ${h1.dst}) ∧ ${rule.r2}(${h1.dst}, ${ov}) ⇒ ${rel}(${subj}, ${ov}) [AMIE conf=${rule.pca_conf.toFixed(2)}]`],
                                    specificity: 1,
                                });
                            }
                        }
                    }
                }
            }
        }
        // 5. Defeasible Non-Monotonic Resolution:
        //    - Strictly higher specificity ALWAYS wins (subclass exception spec=3 beats superclass default spec=2!).
        //    - At equal specificity (e.g. noisy crowdsourced ConceptNet edges on same subject), calibrated probability decides!
        const maxNegSpec = negProofs.reduce((m, p) => Math.max(m, p.specificity), 0);
        const maxPosSpec = posProofs.reduce((m, p) => Math.max(m, p.specificity), 0);
        const pNegAll = negProofs.length > 0 ? noisyOr(negProofs.map((p) => p.probability)) : 0;
        const pPosAll = posProofs.length > 0 ? noisyOr(posProofs.map((p) => p.probability)) : 0;
        if (negProofs.length > 0 &&
            (maxNegSpec > maxPosSpec || (maxNegSpec === maxPosSpec && pNegAll >= pPosAll))) {
            const pNeg = pNegAll;
            const overridden = posProofs.filter((p) => p.specificity < maxNegSpec);
            const bestNeg = negProofs.sort((a, b) => b.specificity - a.specificity || b.probability - a.probability)[0];
            const overrideNote = overridden.length > 0
                ? `\n• *Non-monotonic exception override:* supersedes inherited default \`${overridden[0].steps[0]}\`.`
                : "";
            return {
                subj,
                rel,
                obj,
                verdict: "no",
                probability: pNeg,
                proofs: negProofs,
                overriddenDefaults: overridden,
                explanation: `**No** *(p=${pNeg.toFixed(2)}, probabilistic defeasible logic)* — **${subj}** does not satisfy \`${rel}(${subj}, ${obj})\`.\n` +
                    `• Proof: \`${bestNeg.steps[0]}\`${overrideNote}`,
            };
        }
        if (posProofs.length > 0) {
            const pPos = pPosAll;
            const sorted = posProofs.sort((a, b) => b.specificity - a.specificity || b.probability - a.probability);
            return {
                subj,
                rel,
                obj,
                verdict: "yes",
                probability: pPos,
                proofs: sorted,
                overriddenDefaults: [],
                explanation: `**Yes** *(p=${pPos.toFixed(2)}, ${sorted.length} proof path${sorted.length > 1 ? "s" : ""})* — **${subj}** satisfies \`${rel}(${subj}, ${obj})\`.\n` +
                    sorted
                        .slice(0, 3)
                        .map((p) => `• \`${p.steps[0]}\``)
                        .join("\n"),
            };
        }
        return {
            subj,
            rel,
            obj,
            verdict: "unknown",
            probability: 0,
            proofs: [],
            overriddenDefaults: [],
            explanation: "",
        };
    }
}
/**
 * Parse natural English polar ("do elephants have trunks?", "can penguins fly?", "are whales fish?")
 * and open relational questions ("what do elephants have?") into formal logic queries.
 */
export function parsePolarOrRelationalQuery(text) {
    const s = text
        .trim()
        .replace(/[?!.]+$/, "")
        .replace(/,\s*(?:given(?:\s+that)?|assuming(?:\s+that)?|knowing(?:\s+that)?|since|whereas)\s+[\s\S]+$/i, "")
        .trim();
    // 1. "do/does <subj> have <obj>?" -> HasA(subj, obj)
    const hasM = /^(?:do|does)\s+(?:a\s+|an\s+|the\s+)?([a-z0-9\s-]{2,32}?)\s+have\s+(?:a\s+|an\s+|the\s+)?([a-z0-9\s-]{2,32})$/i.exec(s);
    if (hasM)
        return { kind: "polar", subj: singularize(hasM[1]), rel: "HasA", obj: singularize(hasM[2]) };
    // 2. "can <subj> <verb/obj>?" -> CapableOf(subj, obj)
    const canM = /^can\s+(?:a\s+|an\s+|the\s+)?([a-z0-9\s-]{2,32}?)\s+([a-z][a-z\s-]{1,28})$/i.exec(s);
    if (canM && !/^(you|i|we|they)\b/i.test(canM[1].trim())) {
        return { kind: "polar", subj: singularize(canM[1]), rel: "CapableOf", obj: canM[2].trim().toLowerCase() };
    }
    // 3. "is/are <subj> part of <obj>?" -> PartOf(subj, obj)
    const partM = /^(?:is|are)\s+(?:a\s+|an\s+|the\s+)?([a-z0-9\s-]{2,32}?)\s+(?:a\s+)?part\s+of\s+(?:a\s+|an\s+|the\s+)?([a-z0-9\s-]{2,32})$/i.exec(s);
    if (partM)
        return { kind: "polar", subj: singularize(partM[1]), rel: "PartOf", obj: singularize(partM[2]) };
    // 4. "is/are <subj> [a/an] <obj>?" -> IsA (with HasProperty fallback when no article, e.g. "is fire hot?", "is ice cold?")
    const isaM = /^(?:is|are)\s+(?:a\s+|an\s+|the\s+)?([a-z0-9\s-]{2,32}?)\s+(a\s+|an\s+)?([a-z0-9\s-]{2,32})$/i.exec(s);
    if (isaM && !/\b(prime|even|odd|bigger|larger|smaller|older|younger|equal)\b/i.test(isaM[3])) {
        const hasArticle = Boolean(isaM[2]);
        return {
            kind: "polar",
            subj: singularize(isaM[1]),
            rel: hasArticle ? "IsA" : "HasProperty",
            altRel: hasArticle ? "HasProperty" : "IsA",
            obj: singularize(isaM[3]),
        };
    }
    // 5. "does/do <subj> cause <obj>?" -> Causes(subj, obj)
    const causeM = /^(?:do|does)\s+(?:a\s+|an\s+|the\s+)?([a-z0-9\s-]{2,32}?)\s+cause\s+(?:a\s+|an\s+|the\s+)?([a-z0-9\s-]{2,32})$/i.exec(s);
    if (causeM)
        return { kind: "polar", subj: singularize(causeM[1]), rel: "Causes", obj: causeM[2].trim().toLowerCase() };
    // 5b. "do/does <subj> <verb>?" -> CapableOf(subj, verb) (e.g. "do dogs bark?", "do birds fly?")
    const doVerbM = /^(?:do|does)\s+(?:a\s+|an\s+|the\s+)?([a-z0-9\s-]{2,28}?)\s+([a-z]{3,22})$/i.exec(s);
    if (doVerbM &&
        !/^(you|i|we|they|it|this|that)\b/i.test(doVerbM[1].trim()) &&
        !/^(know|have|mean|stand|work|exist|cost)$/i.test(doVerbM[2].trim())) {
        return { kind: "polar", subj: singularize(doVerbM[1]), rel: "CapableOf", obj: doVerbM[2].trim().toLowerCase() };
    }
    // 6. "what do/does <subj> have?" -> open HasA
    const whatHaveM = /^what\s+(?:do|does)\s+(?:a\s+|an\s+|the\s+)?([a-z0-9\s-]{2,32}?)\s+have$/i.exec(s);
    if (whatHaveM)
        return { kind: "open_obj", subj: singularize(whatHaveM[1]), rel: "HasA" };
    return null;
}
const NON_TAXONOMIC_SUBJECTS = new Set([
    "i", "you", "we", "they", "he", "she", "it", "this", "that", "these", "those",
    "there", "here", "what", "who", "which", "someone", "anyone", "everyone", "nobody",
    "something", "anything", "nothing", "everything", "people", "things", "one", "none",
]);
const CONVERSATIONAL_MODAL_VERBS = new Set([
    "help", "tell", "show", "explain", "make", "build", "write", "create", "run",
    "do", "see", "check", "fix", "use", "try", "give", "find", "list", "read",
]);
/**
 * Parse natural user belief assertions into TMS triples:
 *   "remember that Tweety is a bird" / "actually Tweety is a penguin" /
 *   "all birds can fly" / "penguins are birds" / "penguins cannot fly"
 */
export function parseBeliefAssertion(text) {
    const s = text.trim().replace(/[.!]+$/, "").trim();
    if (s.endsWith("?") || /^(what|who|where|when|why|how|do|does|is|are|can|could|would|should)\b/i.test(s))
        return null;
    // 1. Explicit prefixed or universal/plural taxonomic assertions:
    //    "remember that Tweety is a bird", "all whales are mammals", "penguins are birds", "every penguin is a bird"
    const prefixedOrQuantifiedIsa = /^(?:(?:remember\s+(?:that\s+)?|actually,?\s+|suppose\s+(?:that\s+)?|assume\s+(?:that\s+)?)(?:all\s+|every\s+)?|(?:all|every)\s+)([A-Za-z][A-Za-z0-9_-]{1,28})\s+(?:is|are)\s+(not\s+)?(?:a\s+|an\s+)?([A-Za-z][A-Za-z0-9\s-]{1,28})$/i.exec(s);
    if (prefixedOrQuantifiedIsa) {
        const rawSubj = prefixedOrQuantifiedIsa[1].trim();
        const rawObj = prefixedOrQuantifiedIsa[3].trim();
        if (!NON_TAXONOMIC_SUBJECTS.has(rawSubj.toLowerCase()) && !NON_TAXONOMIC_SUBJECTS.has(rawObj.toLowerCase())) {
            return {
                subj: singularize(rawSubj),
                rel: "IsA",
                obj: singularize(rawObj),
                negated: Boolean(prefixedOrQuantifiedIsa[2]),
            };
        }
    }
    // Bare plural taxonomic assertion: "penguins are birds", "blargs are glorpions", "whales are not fish"
    const barePluralIsa = /^([A-Za-z][A-Za-z0-9_-]{2,28}s)\s+are\s+(not\s+)?([A-Za-z][A-Za-z0-9_-]{2,28}s)$/i.exec(s);
    if (barePluralIsa) {
        const rawSubj = barePluralIsa[1].trim();
        const rawObj = barePluralIsa[3].trim();
        if (!NON_TAXONOMIC_SUBJECTS.has(rawSubj.toLowerCase()) && !NON_TAXONOMIC_SUBJECTS.has(rawObj.toLowerCase())) {
            return {
                subj: singularize(rawSubj),
                rel: "IsA",
                obj: singularize(rawObj),
                negated: Boolean(barePluralIsa[2]),
            };
        }
    }
    // 2. Capability / defeasible rule assertions:
    //    "remember that penguins cannot fly", "all birds can fly", "penguins cannot fly", "actually Tweety can't fly"
    const canAssert = /^(?:remember\s+(?:that\s+)?|actually,?\s+|suppose\s+(?:that\s+)?|assume\s+(?:that\s+)?)?(?:all\s+|every\s+)?([A-Za-z][A-Za-z0-9_-]{1,28})\s+(can|cannot|can't)\s+([a-z][a-z\s-]{1,24})$/i.exec(s);
    if (canAssert) {
        const rawSubj = canAssert[1].trim();
        const rawCap = canAssert[3].trim().toLowerCase();
        const firstVerb = rawCap.split(/\s+/)[0];
        if (!NON_TAXONOMIC_SUBJECTS.has(rawSubj.toLowerCase()) &&
            !CONVERSATIONAL_MODAL_VERBS.has(firstVerb) &&
            rawCap.split(/\s+/).length <= 3) {
            return {
                subj: singularize(rawSubj),
                rel: "CapableOf",
                obj: rawCap,
                negated: canAssert[2].toLowerCase() !== "can",
            };
        }
    }
    return null;
}
/**
 * Parse multi-sentence / conditional inline syllogisms & defeasible-logic puzzles in a single turn:
 *   e.g. "Normally birds fly, but penguins are birds that do not fly. If Opus is a penguin, does Opus fly?"
 */
export function parseInlineLogicPremisesAndQuery(text) {
    const trimmed = text.trim();
    if (!trimmed.endsWith("?"))
        return null;
    const sents = trimmed
        .split(/(?<=[.!])\s+/)
        .map((s) => s.trim())
        .filter(Boolean);
    if (sents.length < 1)
        return null;
    const lastSent = sents[sents.length - 1];
    let condPremiseStr = null;
    let questionStr = lastSent;
    const ifSplitM = /^if\s+([^,?]{3,64}),\s*(.+\?)$/i.exec(lastSent);
    if (ifSplitM) {
        condPremiseStr = ifSplitM[1].trim();
        questionStr = ifSplitM[2].trim();
    }
    else if (sents.length === 1) {
        return null;
    }
    const query = parsePolarOrRelationalQuery(questionStr);
    if (!query || query.kind !== "polar" || !query.obj)
        return null;
    const rawClauses = [];
    for (const ps of sents.slice(0, -1)) {
        for (const cl of ps.replace(/[.!]+$/, "").split(/\s*,\s*(?:but|and|while|whereas)\s+|\s+but\s+/i)) {
            if (cl.trim())
                rawClauses.push(cl.trim());
        }
    }
    if (condPremiseStr)
        rawClauses.push(condPremiseStr);
    const premises = [];
    for (const cl of rawClauses) {
        const relThatM = /^(?:all\s+|every\s+)?([A-Za-z][A-Za-z0-9_-]{1,28})\s+(?:is|are)\s+(?:a\s+|an\s+)?([A-Za-z][A-Za-z0-9_-]{1,28})\s+(?:that|which)\s+(do\s+not|don't|cannot|can't|can)?\s*([a-z][a-z\s-]{1,24})$/i.exec(cl);
        if (relThatM) {
            const sub = singularize(relThatM[1]);
            const sup = singularize(relThatM[2]);
            const negMod = (relThatM[3] || "").toLowerCase();
            const verb = relThatM[4].trim().toLowerCase();
            premises.push({ subj: sub, rel: "IsA", obj: sup, negated: false, probability: 0.99 });
            premises.push({
                subj: sub,
                rel: "CapableOf",
                obj: verb,
                negated: negMod.includes("not") || negMod.includes("n't"),
                probability: 0.98,
            });
            continue;
        }
        const defVerbM = /^(?:(normally|typically|usually|by\s+default|most),?\s+|(?:all|every)\s+)?([A-Za-z][A-Za-z0-9_-]{2,28})\s+(?:(do\s+not|does\s+not|don't|doesn't|cannot|can't|can)\s+)?([a-z][a-z-]{1,20})$/i.exec(cl);
        if (defVerbM &&
            !/^(?:is|are|was|were|has|have)$/.test(defVerbM[4].toLowerCase()) &&
            !NON_TAXONOMIC_SUBJECTS.has(defVerbM[2].toLowerCase())) {
            const isDefeasible = Boolean(defVerbM[1]);
            const negTok = (defVerbM[3] || "").toLowerCase();
            premises.push({
                subj: singularize(defVerbM[2]),
                rel: "CapableOf",
                obj: defVerbM[4].toLowerCase(),
                negated: negTok.includes("not") || negTok.includes("n't"),
                probability: isDefeasible ? 0.9 : 0.98,
            });
            continue;
        }
        const singIsaM = /^([A-Za-z][A-Za-z0-9_-]{1,28})\s+is\s+(not\s+)?(?:a\s+|an\s+)?([A-Za-z][A-Za-z0-9\s-]{1,28})$/i.exec(cl);
        if (singIsaM && !NON_TAXONOMIC_SUBJECTS.has(singIsaM[1].toLowerCase())) {
            premises.push({
                subj: singularize(singIsaM[1]),
                rel: "IsA",
                obj: singularize(singIsaM[3]),
                negated: Boolean(singIsaM[2]),
                probability: 0.99,
            });
            continue;
        }
        const std = parseBeliefAssertion(cl);
        if (std) {
            premises.push({ ...std, probability: 0.98 });
        }
    }
    if (premises.length === 0)
        return null;
    return { premises, query };
}
//# sourceMappingURL=logic-tms.js.map