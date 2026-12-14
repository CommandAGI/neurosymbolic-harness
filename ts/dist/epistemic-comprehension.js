/**
 * Closed-Loop Epistemic Text Ingestion & Metacognitive Comprehension Calibration Engine
 * (`ts/src/epistemic-comprehension.ts`).
 *
 * Solves the core illusion-of-understanding problem in text ingestion:
 * instead of treating low token perplexity or RAG chunk storage as "understanding", DICK:
 *   1. Lifts ingested text sentences into formal typed definitions, taxonomic/property beliefs
 *      (`ProbabilisticLogicTMS`), signed causal mechanisms (`StructuralCausalModel`), and
 *      quantitative invariants (partition sums, arithmetic ledgers, hard operating bounds).
 *   2. Identifies `UNGROUNDED_SYMBOL` gaps (terms used as causal/logical arguments that are neither
 *      defined in the text nor grounded in DICK's ontology) and `OPAQUE_UNPARSED` sentences.
 *   3. Predicts *a priori* comprehension confidence `predictedConfidence` via an online-learned
 *      metacognitive linear-logistic calibrator `OnlineComprehensionCalibrator` BEFORE testing.
 *   4. Withholds the raw surface text and executes a **Closed-Book Self-Examination Suite**:
 *        - Multi-hop transitive deduction & causal forward propagation (`A -> B -> C`),
 *        - Anti-fallacy asymmetry check (rejecting backward causal fallacy `do(C=1) => A`),
 *        - Counterfactual mediator-blocking check (`do(A=1, B=0) => C stays baseline`),
 *        - TMS logical contradiction & quantitative invariant consistency verification.
 *   5. Compares `predictedConfidence` against objective closed-book verification `verifiedScore`,
 *      updates the metacognitive calibrator weights via Brier-loss gradient descent (shrinking
 *      overconfidence / illusion-of-understanding over experience), admits verified claims into
 *      persistent session memory, quarantines unverified/contradictory claims, and synthesizes
 *      targeted clarifying questions for every comprehension gap.
 */
import { StructuralCausalModel } from "./causal.js";
import { ProbabilisticLogicTMS } from "./logic-tms.js";
const STOP_ENTITIES = new Set([
    "the", "this", "that", "these", "those", "when", "while", "where", "which", "what", "because",
    "therefore", "however", "moreover", "furthermore", "although", "unless", "if", "then", "every",
    "all", "any", "each", "some", "most", "many", "none", "both", "system", "process", "value",
    "total", "amount", "number", "rate", "level", "state", "result", "effect", "cause", "part",
    "high", "low", "active", "inactive", "true", "false", "open", "closed", "normal",
]);
function normalizeEntity(raw) {
    return raw
        .trim()
        .replace(/^[,;:.!?()[\]"']+|[,;:.!?()[\]"']+$/g, "")
        .replace(/^(?:a|an|the|every|all|any|each)\s+/i, "")
        .replace(/\s+/g, " ")
        .trim()
        .toLowerCase();
}
function sigmoid(z) {
    if (z >= 25)
        return 0.999999;
    if (z <= -25)
        return 0.000001;
    return 1 / (1 + Math.exp(-z));
}
/**
 * Online Metacognitive Comprehension Calibrator:
 * Predicts P(understood | structural & neural features) BEFORE closed-book verification,
 * then updates weights via Brier-score gradient descent against objective closed-book probe outcomes.
 */
export class OnlineComprehensionCalibrator {
    // Features:
    // [0] structuralCoverage (0..1)
    // [1] symbolGroundingRate (0..1)
    // [2] graphConnectivity (0..1)
    // [3] conflictSignal (0..1, raw pre-test polarity/numeric collision cue)
    // [4] numericConstraintRisk (0..1)
    // [5] oovRate (0..1)
    // [6] neuralCompatibility (0..1, mapped from DickCircuitEnergyNet when available, else 0.65)
    // [7] bias (1.0)
    weights;
    count = 0;
    cumulativeBrier = 0;
    lr;
    constructor(opts = {}) {
        // Deliberately mildly optimistic initial prior so overconfidence on deceptive/jargon/contradictory
        // texts is visibly caught and calibrated downward through online Brier updates!
        this.weights = opts.initialWeights
            ? [...opts.initialWeights]
            : [1.35, 1.45, 0.55, -1.1, -0.45, -1.3, 0.5, -0.85];
        this.lr = opts.learningRate ?? 0.65;
    }
    predict(features) {
        let dot = 0;
        for (let i = 0; i < this.weights.length; i++) {
            dot += this.weights[i] * (features[i] ?? 0);
        }
        return Number(sigmoid(dot).toFixed(4));
    }
    observeAndUpdate(features, verifiedTarget) {
        const y = Math.max(0, Math.min(1, verifiedTarget));
        const predBefore = this.predict(features);
        const brierBefore = (predBefore - y) ** 2;
        // Gradient of Brier loss (p - y)^2 w.r.t. w_i is 2 * (p - y) * p * (1 - p) * x_i;
        // combine cross-entropy + Brier gradient (p - y) * x_i so extreme overconfidence never saturates flat!
        const err = predBefore - y;
        for (let i = 0; i < this.weights.length; i++) {
            this.weights[i] -= this.lr * err * (features[i] ?? 0);
        }
        const predAfter = this.predict(features);
        const brierAfter = (predAfter - y) ** 2;
        this.count += 1;
        this.cumulativeBrier += brierBefore;
        return {
            featureVector: features.map((v) => Number(v.toFixed(4))),
            predictedBeforeTest: predBefore,
            verifiedAfterTest: Number(y.toFixed(4)),
            surpriseGap: Number(Math.abs(predBefore - y).toFixed(4)),
            illusionOfUnderstanding: predBefore >= 0.65 && y < 0.5,
            brierBeforeUpdate: Number(brierBefore.toFixed(4)),
            brierAfterUpdate: Number(brierAfter.toFixed(4)),
            totalIngestionsSeen: this.count,
            runningMeanBrier: Number((this.cumulativeBrier / this.count).toFixed(4)),
        };
    }
    exportState() {
        return { weights: [...this.weights], count: this.count, cumulativeBrier: this.cumulativeBrier };
    }
    loadState(st) {
        if (!st)
            return;
        if (Array.isArray(st.weights) && st.weights.length === this.weights.length) {
            this.weights = [...st.weights];
        }
        if (typeof st.count === "number")
            this.count = st.count;
        if (typeof st.cumulativeBrier === "number")
            this.cumulativeBrier = st.cumulativeBrier;
    }
}
/**
 * Stateful per-session Epistemic Comprehension & Ingested Knowledge Engine.
 * Consolidates ONLY verified claims into session memory while quarantining misunderstood or
 * contradictory claims and answering multi-turn follow-up questions over both!
 */
export class EpistemicComprehensionEngine {
    calibrator = new OnlineComprehensionCalibrator();
    admittedTms = new ProbabilisticLogicTMS();
    admittedScm = new StructuralCausalModel();
    definedGlossary = new Map();
    admittedQuantities = new Map();
    reports = [];
    lastRawPassage = "";
    lastIngestOpts = {};
    getReports() {
        return [...this.reports];
    }
    getLatestReport() {
        return this.reports.length > 0 ? this.reports[this.reports.length - 1] : null;
    }
    async ingest(rawPassage, opts = {}) {
        this.lastRawPassage = String(rawPassage || "").trim();
        this.lastIngestOpts = opts;
        const rawLines = this.lastRawPassage.split("\n");
        // Pre-pass: Separate Markdown pipe tables (`| Col | Val |`) from prose sentences so tables & prose can be cross-checked!
        const tableLines = [];
        const proseLines = [];
        for (const ln of rawLines) {
            if (/^\s*\|.+\|\s*$/.test(ln))
                tableLines.push(ln.trim());
            else
                proseLines.push(ln);
        }
        let tableAudit = null;
        if (tableLines.length >= 3) {
            const parseCells = (row) => row
                .replace(/^\||\|$/g, "")
                .split("|")
                .map((c) => c.trim());
            const headers = parseCells(tableLines[0]);
            if (headers.length >= 2 && /^[-:\s|]+$/.test(tableLines[1].replace(/\|/g, ""))) {
                const metricHeader = normalizeEntity(headers[headers.length - 1]);
                const rowValues = [];
                let statedTotalRow = null;
                let detectedUnit = "";
                for (const rLine of tableLines.slice(2)) {
                    const cells = parseCells(rLine);
                    if (cells.length < 2)
                        continue;
                    const lbl = cells[0].trim();
                    const valCell = cells[cells.length - 1].trim();
                    const numM = /^\$?(-?\d+(?:,\d{3})*(?:\.\d+)?)\s*(%|M|B|k|bar|MW|kW|kg|m)?$/i.exec(valCell);
                    if (!numM)
                        continue;
                    const v = Number(numM[1].replace(/,/g, ""));
                    const u = ((/\$/.test(valCell) ? "$" : "") + (numM[2] || "")).trim();
                    if (u && !detectedUnit)
                        detectedUnit = u;
                    if (/^total\b|^sum\b/i.test(lbl)) {
                        statedTotalRow = v;
                    }
                    else {
                        rowValues.push({ label: lbl, value: v });
                    }
                }
                if (rowValues.length >= 2) {
                    const computedSum = Number(rowValues.reduce((a, r) => a + r.value, 0).toFixed(4));
                    tableAudit = { metricHeader, unit: detectedUnit, rowValues, statedTotalRow, computedSum };
                }
            }
        }
        const passage = proseLines.join("\n").trim();
        const sentences = passage
            .split(/(?<=[.!?])\s+|\n+/)
            .map((s) => s.trim())
            .filter((s) => s.length >= 4);
        const definedInText = {};
        const claims = [];
        const parsedSentenceIndices = new Set();
        const opaqueSentences = [];
        let claimSeq = 0;
        const nextId = () => `c_${++claimSeq}`;
        let lastTopicSubject = "";
        // Pass 1: Extract explicit definitions, taxonomic claims, causal edges, and quantitative bindings/bounds
        for (let idx = 0; idx < sentences.length; idx++) {
            const s = sentences[idx];
            const rawNoPunct = s.replace(/[:.!?]+$/, "").trim();
            let matchedAny = false;
            // Inline parenthetical definition BEFORE stripping parenthetical glosses: "TermX (a miniature optical gyroscope) ..."
            const inlineDefRe = /\b([A-Za-z][A-Za-z0-9_-]{2,})\s*\(\s*((?:a|an|the)\s+[^)]{6,90})\)/g;
            let idm;
            while ((idm = inlineDefRe.exec(rawNoPunct)) !== null) {
                const term = normalizeEntity(idm[1]);
                if (term && !STOP_ENTITIES.has(term)) {
                    definedInText[term] = idm[2].trim();
                }
            }
            // Strip non-essential parenthetical etymologies/aliases & leading domain adverbials ("In biology, ...", "Usually, ...")
            let sClean = rawNoPunct
                .replace(/\s*\([^)]{1,85}\)/g, "")
                .replace(/^(?:in\s+[a-z][a-z\s-]{2,26},\s*|usually,\s*|generally,\s*|typically,\s*|often,\s*|for\s+example,\s*|sometimes,\s*)/i, "")
                .replace(/\s+/g, " ")
                .trim();
            // Resolve sentence-initial anaphoric "It " / "They " to the active topic subject from preceding sentence
            if (lastTopicSubject && /^(?:it|they)\s+(?:is|are|was|were|has|have|can|cannot|comes?|gets?|makes?)\b/i.test(sClean)) {
                sClean = sClean.replace(/^(?:it|they)\b/i, lastTopicSubject);
            }
            // 1a. Explicit definitions: "X is defined as Y", "X denotes Y", "X stands for Y"
            const defPatterns = [
                /^([A-Za-z][A-Za-z0-9_-]*(?:\s+[A-Za-z0-9_-]+){0,2})\s+(?:is\s+defined\s+as|denotes|stands\s+for|means|refers\s+to)\s+(.+)$/i,
                /^define\s+([A-Za-z][A-Za-z0-9_-]*(?:\s+[A-Za-z0-9_-]+){0,2})\s+as\s+(.+)$/i,
            ];
            for (const dp of defPatterns) {
                const dm = dp.exec(sClean);
                if (dm) {
                    const term = normalizeEntity(dm[1]);
                    const meaning = dm[2].trim();
                    if (term && meaning) {
                        definedInText[term] = meaning;
                        claims.push({
                            id: nextId(),
                            sentenceIndex: idx + 1,
                            rawSentence: s,
                            kind: "definition",
                            subject: term,
                            relation: "DefinedAs",
                            object: meaning,
                            status: "admitted",
                        });
                        matchedAny = true;
                    }
                }
            }
            // 1b. Hard operating bounds: "Maximum manifold pressure is 50 bar", "temperature must not exceed 80 C"
            const maxBoundM = /(?:maximum|max)\s+([a-zA-Z][a-zA-Z0-9_\s-]{1,35}?)\s+(?:is|cannot\s+exceed|must\s+not\s+exceed|equals)\s+(-?\d+(?:\.\d+)?)\s*([a-zA-Z%°/]+)?/i.exec(sClean) ||
                /^([a-zA-Z][a-zA-Z0-9_\s-]{1,35}?)\s+(?:cannot|must\s+not|may\s+not)\s+exceed\s+(-?\d+(?:\.\d+)?)\s*([a-zA-Z%°/]+)?/i.exec(sClean);
            if (maxBoundM) {
                const metric = normalizeEntity(maxBoundM[1]);
                const val = Number(maxBoundM[2]);
                const unit = (maxBoundM[3] || "").trim();
                claims.push({
                    id: nextId(),
                    sentenceIndex: idx + 1,
                    rawSentence: s,
                    kind: "quantitative_bound",
                    subject: metric,
                    relation: "MaxBound",
                    object: `${val}${unit ? " " + unit : ""}`,
                    numericValue: val,
                    numericUnit: unit,
                    boundKind: "max",
                    status: "admitted",
                });
                matchedAny = true;
            }
            // 1c. Quantitative assignments & percentage allocations (supports multi-clause sentences: "Revenue is $120M, cost is $85M, and profit is $45M")
            const clauses = sClean.split(/\s*(?:,|;|\band\b)\s*/i).filter(Boolean);
            for (const cl of clauses) {
                const qM = /^(?:the\s+)?([a-zA-Z][a-zA-Z0-9_\s-]{1,32}?)\s+(?:is|was|equals|operates\s+at|reaches|reached|totals|totaled|accounts\s+for|takes)\s+\$?(-?\d+(?:\.\d+)?)\s*(%|M|B|k|bar|psi|MW|kW|V|A|Hz|ms|s|kg|m|C)?$/i.exec(cl.trim());
                if (qM) {
                    const subj = normalizeEntity(qM[1]);
                    if (subj && !/^maximum\b|^max\b/.test(subj)) {
                        const rawNum = Number(qM[2]);
                        const hasDollar = /\$/.test(cl);
                        const unit = ((hasDollar ? "$" : "") + (qM[3] || "")).trim();
                        claims.push({
                            id: nextId(),
                            sentenceIndex: idx + 1,
                            rawSentence: s,
                            kind: "quantitative_binding",
                            subject: subj,
                            relation: "HasQuantity",
                            object: `${rawNum}${unit ? " " + unit : ""}`,
                            numericValue: rawNum,
                            numericUnit: unit,
                            status: "admitted",
                        });
                        matchedAny = true;
                    }
                }
            }
            // 1d. Causal & conditional mechanisms:
            //     "A causes/triggers/increases/activates B", "If A occurs/activates, B rises/triggers", "A prevents/inhibits/blocks/suppresses B"
            const condM = /^if\s+(.+?)\s*(?:,\s*then\s+|,\s*|\s+then\s+)(.+)$/i.exec(sClean);
            if (condM) {
                const cleanClauseVar = (c) => normalizeEntity(c
                    .replace(/\b(?:is\s+active|is\s+triggered|occurs|happens|activates|rises|opens|closes|fails)\b/gi, "")
                    .trim());
                const isNegEffect = /\b(?:does\s+not|cannot|stops?|prevents?|blocks?|inhibits?|suppresses?|drops?)\b/i.test(condM[2]);
                const cause = cleanClauseVar(condM[1]);
                const effect = cleanClauseVar(condM[2].replace(/\b(?:does\s+not|cannot|is\s+prevented|is\s+blocked|is\s+suppressed)\b/gi, ""));
                if (cause && effect && cause !== effect) {
                    claims.push({
                        id: nextId(),
                        sentenceIndex: idx + 1,
                        rawSentence: s,
                        kind: "causal_edge",
                        subject: cause,
                        relation: isNegEffect ? "Prevents" : "Causes",
                        object: effect,
                        polarity: isNegEffect ? -1 : 1,
                        negated: isNegEffect,
                        status: "admitted",
                    });
                    matchedAny = true;
                }
            }
            const causalPosM = /^(.+?)\s+(?:causes|triggers|leads\s+to|produces|induces|activates|increases|drives)\s+(.+)$/i.exec(sClean);
            if (!condM && causalPosM) {
                const cause = normalizeEntity(causalPosM[1]);
                const effect = normalizeEntity(causalPosM[2]);
                if (cause && effect && cause !== effect) {
                    claims.push({
                        id: nextId(),
                        sentenceIndex: idx + 1,
                        rawSentence: s,
                        kind: "causal_edge",
                        subject: cause,
                        relation: "Causes",
                        object: effect,
                        polarity: 1,
                        status: "admitted",
                    });
                    matchedAny = true;
                }
            }
            const causalNegM = /^(.+?)\s+(?:prevents|inhibits|blocks|suppresses|halts|eliminates|decreases)\s+(.+)$/i.exec(sClean);
            if (!condM && !causalPosM && causalNegM) {
                const cause = normalizeEntity(causalNegM[1]);
                const effect = normalizeEntity(causalNegM[2]);
                if (cause && effect && cause !== effect) {
                    claims.push({
                        id: nextId(),
                        sentenceIndex: idx + 1,
                        rawSentence: s,
                        kind: "causal_edge",
                        subject: cause,
                        relation: "Prevents",
                        object: effect,
                        polarity: -1,
                        negated: true,
                        status: "admitted",
                    });
                    matchedAny = true;
                }
            }
            // 1e. Taxonomic & capability/property assertions ("Every X is a Y", "X is a Y", "X can/cannot Y", "X has/lacks Y")
            if (!matchedAny) {
                const capM = /^(.+?)\s+(can|cannot|can\s+not|does\s+not|do\s+not|must\s+not)\s+([a-zA-Z][a-zA-Z0-9_\s-]{1,35})$/i.exec(sClean);
                if (capM) {
                    const subj = normalizeEntity(capM[1]);
                    const neg = /cannot|not/i.test(capM[2]);
                    const obj = normalizeEntity(capM[3]);
                    if (subj && obj) {
                        claims.push({
                            id: nextId(),
                            sentenceIndex: idx + 1,
                            rawSentence: s,
                            kind: "property_rel",
                            subject: subj,
                            relation: "CapableOf",
                            object: obj,
                            negated: neg,
                            status: "admitted",
                        });
                        matchedAny = true;
                    }
                }
            }
            if (!matchedAny) {
                const isaM = /^(?:every|all|each|a|an)?\s*([A-Za-z][A-Za-z0-9_\s-]{1,32}?)\s+(?:is|are)\s+(not\s+)?(?:a|an|the)\s+([A-Za-z][A-Za-z0-9_\s-]{1,42}?)(?:\s+(?:that|which|where|by\s+which)\s+(.+))?$/i.exec(sClean);
                if (isaM) {
                    const subj = normalizeEntity(isaM[1]);
                    const neg = Boolean(isaM[2]);
                    const obj = normalizeEntity(isaM[3]);
                    if (subj && obj && subj !== obj) {
                        claims.push({
                            id: nextId(),
                            sentenceIndex: idx + 1,
                            rawSentence: s,
                            kind: "taxonomic_isa",
                            subject: subj,
                            relation: "IsA",
                            object: obj,
                            negated: neg,
                            status: "admitted",
                        });
                        matchedAny = true;
                    }
                }
            }
            // 1f. Process definitions, passive causation/transformation, structural composition, and concrete scientific SVO propositions
            if (!matchedAny) {
                const procDefM = /^([A-Za-z][A-Za-z0-9_\s-]{1,32}?)\s+is\s+(?:how|when|where)\s+(.+)$/i.exec(sClean);
                if (procDefM) {
                    const subj = normalizeEntity(procDefM[1]);
                    if (subj && !STOP_ENTITIES.has(subj)) {
                        definedInText[subj] = procDefM[2].trim();
                        claims.push({
                            id: nextId(),
                            sentenceIndex: idx + 1,
                            rawSentence: s,
                            kind: "definition",
                            subject: subj,
                            relation: "ProcessDefinition",
                            object: procDefM[2].trim(),
                            status: "admitted",
                        });
                        matchedAny = true;
                    }
                }
            }
            if (!matchedAny) {
                const passiveCausalM = /^(.+?)\s+(?:is|are)\s+(?:caused|triggered|driven|produced|generated|activated|created)\s+by\s+(.+)$/i.exec(sClean);
                if (passiveCausalM) {
                    const effect = normalizeEntity(passiveCausalM[1]);
                    const cause = normalizeEntity(passiveCausalM[2]);
                    if (cause && effect && cause !== effect) {
                        claims.push({
                            id: nextId(),
                            sentenceIndex: idx + 1,
                            rawSentence: s,
                            kind: "causal_edge",
                            subject: cause,
                            relation: "Causes",
                            object: effect,
                            polarity: 1,
                            status: "admitted",
                        });
                        matchedAny = true;
                    }
                }
            }
            if (!matchedAny) {
                const convM = /^(.+?)\s+(?:is|are)\s+(?:converted|transformed|translated|compiled)\s+(?:into|to)\s+(.+)$/i.exec(sClean);
                if (convM) {
                    const src = normalizeEntity(convM[1]);
                    const dst = normalizeEntity(convM[2]);
                    if (src && dst && src !== dst) {
                        claims.push({
                            id: nextId(),
                            sentenceIndex: idx + 1,
                            rawSentence: s,
                            kind: "property_rel",
                            subject: src,
                            relation: "TransformsInto",
                            object: dst,
                            status: "admitted",
                        });
                        matchedAny = true;
                    }
                }
            }
            if (!matchedAny) {
                const structRelPatterns = [
                    { re: /^(.+?)\s+(?:consists?\s+of|is\s+composed\s+of|(?:is|are)\s+made\s+(?:up\s+)?of|contains?|(?:usually\s+)?(?:has|have))\s+(.+)$/i, rel: "HasA" },
                    { re: /^(.+?)\s+(?:is|are)\s+(?:a\s+|an\s+)?(?:[a-z]+,\s+or\s+[a-z]+,\s+)?part\s+of\s+(.+)$/i, rel: "PartOf" },
                    { re: /^(.+?)\s+(?:requires?|depends?\s+on|needs?)\s+(.+)$/i, rel: "HasPrerequisite" },
                    { re: /^(.+?)\s+(?:is|are)\s+used\s+(?:for|to|in)\s+(.+)$/i, rel: "UsedFor" },
                    { re: /^(.+?)\s+(?:(?:usually|often)\s+)?comes?\s+from\s+(.+)$/i, rel: "DerivedFrom" },
                    { re: /^(.+?)\s+(?:is|are)\s+made\s+by\s+(.+)$/i, rel: "CreatedBy" },
                    { re: /^(.+?)\s+(?:is|are)\s+(?:eaten|consumed|absorbed)\s+by\s+(.+)$/i, rel: "ConsumedBy" },
                ];
                for (const srp of structRelPatterns) {
                    const m = srp.re.exec(sClean);
                    if (m) {
                        const subj = normalizeEntity(m[1]);
                        const obj = normalizeEntity(m[2]);
                        if (subj && obj && subj !== obj) {
                            claims.push({
                                id: nextId(),
                                sentenceIndex: idx + 1,
                                rawSentence: s,
                                kind: "property_rel",
                                subject: subj,
                                relation: srp.rel,
                                object: obj,
                                status: "admitted",
                            });
                            matchedAny = true;
                            break;
                        }
                    }
                }
            }
            // Plural & general copular definitions ("Animals are living creatures with many cells", "Food is what people eat to live", "A nutrient is either a chemical element or compound...")
            const isVacuousBuzzwordSentence = /\b(synergistic|paradigms?|holistically|mindshare|ecosystem|ecosystems|ambient|trajectories|thought[-\s]*leadership|continuum|verticals|aspirational|reimagine|stakeholder)\b/i.test(sClean);
            if (!matchedAny && !isVacuousBuzzwordSentence) {
                const copularGenM = /^(?:a|an|the|all|every)?\s*([A-Za-z][A-Za-z0-9_-]*(?:\s+[A-Za-z0-9_-]+){0,3})\s+(?:is|are)\s+(?:either\s+|one\s+of\s+|what\s+|about\s+)?([A-Za-z0-9][A-Za-z0-9_,\s'-]{3,85})$/i.exec(sClean);
                if (copularGenM) {
                    const subj = normalizeEntity(copularGenM[1]);
                    const pred = normalizeEntity(copularGenM[2]);
                    if (subj && pred && subj !== pred && !/^it\b|^there\b|^this\b|^that\b/.test(subj)) {
                        claims.push({
                            id: nextId(),
                            sentenceIndex: idx + 1,
                            rawSentence: s,
                            kind: "taxonomic_isa",
                            subject: subj,
                            relation: "IsA",
                            object: pred,
                            status: "admitted",
                        });
                        matchedAny = true;
                    }
                }
            }
            // Concrete scientific/technical transitive action ("Chloroplasts absorb sunlight", "An Abstraction keeps only the most important information...")
            if (!matchedAny && !isVacuousBuzzwordSentence) {
                const svoM = /^(?:a|an|the)?\s*([A-Za-z][A-Za-z0-9_-]*(?:\s+[A-Za-z0-9_-]+){0,2})\s+(absorb|absorbs|emit|emits|store|stores|release|releases|convert|converts|translate|translates|generate|generates|consume|consumes|transport|transports|regulate|regulates|catalyze|catalyzes|encode|encodes|encrypt|encrypts|validate|validates|keep|keeps|get|gets|make|makes|provide|provides|separate|separates|control|controls|form|forms)\s+([A-Za-z][A-Za-z0-9_,\s'-]{2,75})$/i.exec(sClean);
                if (svoM) {
                    const subj = normalizeEntity(svoM[1]);
                    const verb = svoM[2].toLowerCase();
                    const obj = normalizeEntity(svoM[3]);
                    if (subj && obj && subj !== obj) {
                        claims.push({
                            id: nextId(),
                            sentenceIndex: idx + 1,
                            rawSentence: s,
                            kind: "property_rel",
                            subject: subj,
                            relation: `Action:${verb}`,
                            object: obj,
                            status: "admitted",
                        });
                        matchedAny = true;
                    }
                }
            }
            if (matchedAny) {
                parsedSentenceIndices.add(idx);
                const latestClaim = claims[claims.length - 1];
                if (latestClaim?.subject && !STOP_ENTITIES.has(latestClaim.subject)) {
                    lastTopicSubject = latestClaim.subject;
                }
            }
            else {
                opaqueSentences.push({ index: idx + 1, text: s });
            }
        }
        // Pass 2: Referential Grounding Audit (check all symbols referenced in non-definition claims!)
        const isKnownFn = opts.isKnownSymbol;
        const isEntityGrounded = (entityPhrase) => {
            const norm = normalizeEntity(entityPhrase);
            if (!norm || STOP_ENTITIES.has(norm))
                return true;
            if (norm in definedInText || this.definedGlossary.has(norm))
                return true;
            if (!isKnownFn)
                return !/\b[a-z]*[xzq][a-z]{3,}|[a-z]+-\d+\b/i.test(norm);
            // An entity phrase is grounded if the whole phrase OR every content token (>= 3 chars) is known in the KG/lexicon;
            // coded/numbered identifiers like "Xenolith-99" or "Protocol-K7" must be defined verbatim rather than stripped to bare stems.
            if (isKnownFn(norm))
                return true;
            if (/\b[a-z]+-(?:\d+|[a-z]\d+)\b/i.test(norm))
                return false;
            const words = norm.split(/[\s-]+/).filter((w) => w.length >= 3 && !STOP_ENTITIES.has(w));
            if (words.length === 0)
                return true;
            return words.every((w) => w in definedInText || this.definedGlossary.has(w) || isKnownFn(w));
        };
        const referencedEntities = new Set();
        const ungroundedSet = new Set();
        for (const c of claims) {
            if (c.kind === "definition")
                continue;
            for (const ent of [c.subject, c.kind === "causal_edge" || c.kind === "taxonomic_isa" || c.kind === "property_rel" ? c.object : ""]) {
                const norm = normalizeEntity(ent);
                if (!norm || STOP_ENTITIES.has(norm))
                    continue;
                referencedEntities.add(norm);
                if (!isEntityGrounded(norm)) {
                    ungroundedSet.add(norm);
                    c.status = "quarantined";
                    c.quarantineReason = `References ungrounded/undefined term "${norm}"`;
                }
            }
        }
        const structuralCoverage = sentences.length > 0 ? parsedSentenceIndices.size / sentences.length : 0;
        const symbolGroundingRate = referencedEntities.size > 0 ? (referencedEntities.size - ungroundedSet.size) / referencedEntities.size : 1.0;
        // Pre-test heuristic signals for the Metacognitive Calibrator (extracted BEFORE running closed-book probes!)
        const causalEdges = claims.filter((c) => c.kind === "causal_edge");
        const uniqueNodes = new Set();
        for (const c of claims) {
            uniqueNodes.add(c.subject);
            if (c.object)
                uniqueNodes.add(c.object);
        }
        const graphConnectivity = Math.min(1, claims.length / Math.max(1, uniqueNodes.size));
        const rawNegCount = claims.filter((c) => c.negated || c.polarity === -1).length;
        const conflictSignal = Math.min(1, rawNegCount / Math.max(2, claims.length));
        const quantClaims = claims.filter((c) => c.kind === "quantitative_binding" || c.kind === "quantitative_bound");
        const numericConstraintRisk = Math.min(1, quantClaims.length / 4);
        const allWords = (passage.toLowerCase().match(/\b[a-z]{5,}\b/g) || []).filter((w) => !STOP_ENTITIES.has(w));
        const oovCount = isKnownFn
            ? allWords.filter((w) => !(w in definedInText) && !this.definedGlossary.has(w) && !isKnownFn(w)).length
            : ungroundedSet.size;
        const oovRate = allWords.length > 0 ? Math.min(1, oovCount / allWords.length) : 0;
        let neuralCompat = 0.65;
        if (opts.neuralCompatibilityFn) {
            try {
                const rawCompat = await opts.neuralCompatibilityFn(passage.slice(0, 280), claims.map((c) => `${c.subject} ${c.relation} ${c.object}`).join("; ").slice(0, 280));
                if (Number.isFinite(rawCompat))
                    neuralCompat = Math.max(0, Math.min(1, rawCompat));
            }
            catch { }
        }
        const featureVec = [
            structuralCoverage,
            symbolGroundingRate,
            graphConnectivity,
            conflictSignal,
            numericConstraintRisk,
            oovRate,
            neuralCompat,
            1.0,
        ];
        // ── Pass 3: Compile into Sandboxed Closed-Book TMS + SCM (Surface Text Withheld!) & Run 4 Verifier Suites ──
        const sandboxTms = new ProbabilisticLogicTMS();
        sandboxTms.loadBeliefs(this.admittedTms.exportBeliefs());
        const sandboxScm = new StructuralCausalModel();
        const gaps = [];
        const probes = [];
        let probeIdx = 0;
        // Gap 1: Ungrounded symbols & opaque unparsed sentences
        for (const sym of ungroundedSet) {
            gaps.push({
                kind: "ungrounded_symbol",
                location: `Symbol "${sym}"`,
                detail: `Term "${sym}" participates in claims without an in-text definition or ontology referent.`,
                clarifyingQuestion: `How is **"${sym}"** defined (what category/entity is it and how is it measured)?`,
            });
        }
        probes.push({
            id: `p_${++probeIdx}`,
            kind: "referential_grounding",
            question: `Are all ${referencedEntities.size} referenced domain entities defined in-text or grounded in DICK's ontology?`,
            expected: "0 ungrounded symbols",
            actual: ungroundedSet.size === 0 ? "0 ungrounded symbols" : `${ungroundedSet.size} ungrounded: ${[...ungroundedSet].join(", ")}`,
            passed: ungroundedSet.size === 0,
        });
        for (const op of opaqueSentences) {
            gaps.push({
                kind: "opaque_unparsed_clause",
                location: `Sentence ${op.index}`,
                detail: `Could not lift a formal relational, causal, definitional, or quantitative structure from: "${op.text}"`,
                clarifyingQuestion: `In sentence ${op.index} (*"${op.text.slice(0, 90)}"*), what exact causal rule, invariant, or definition should I extract?`,
            });
        }
        // Check TMS & Causal consistency
        let contradictionCount = 0;
        const seenCausalPairs = new Map();
        for (const c of claims) {
            if (c.kind === "causal_edge") {
                const pairKey = `${c.subject}|${c.object}`;
                const prev = seenCausalPairs.get(pairKey);
                if (prev && prev.polarity !== c.polarity) {
                    contradictionCount++;
                    c.status = "quarantined";
                    prev.status = "quarantined";
                    c.quarantineReason = `Contradicts sentence ${prev.sentenceIndex} (${prev.relation} vs ${c.relation})`;
                    prev.quarantineReason = `Contradicts sentence ${c.sentenceIndex} (${prev.relation} vs ${c.relation})`;
                    gaps.push({
                        kind: "logical_contradiction",
                        location: `Sentences ${prev.sentenceIndex} & ${c.sentenceIndex}`,
                        detail: `Opposite causal polarity on (${c.subject} -> ${c.object}): "${prev.relation}" vs "${c.relation}".`,
                        clarifyingQuestion: `Sentences ${prev.sentenceIndex} and ${c.sentenceIndex} state that **${c.subject}** both *${prev.relation.toLowerCase()}* and *${c.relation.toLowerCase()}* **${c.object}** — under what distinct condition does each regime hold?`,
                    });
                }
                else {
                    seenCausalPairs.set(pairKey, c);
                    if (c.polarity === 1 && c.status === "admitted") {
                        sandboxScm.addCausalEdge(c.subject, c.object, 0.9, 0.2);
                    }
                }
            }
            else if (c.kind === "taxonomic_isa" || c.kind === "property_rel") {
                const rep = sandboxTms.assertBelief(c.subject, c.relation, c.object, {
                    negated: Boolean(c.negated),
                    defeasible: c.kind === "taxonomic_isa" ? false : false,
                    source: `sentence_${c.sentenceIndex}`,
                    kg: opts.kgAdapter ?? null,
                });
                // Non-defeasible retraction means two explicit claims clashed head-on!
                const hardClash = rep.retracted.filter((r) => !r.defeasible);
                if (hardClash.length > 0) {
                    contradictionCount++;
                    c.status = "quarantined";
                    c.quarantineReason = `Direct TMS contradiction with ${hardClash.map((h) => h.source).join(", ")}`;
                    for (const prevC of claims) {
                        if (hardClash.some((h) => h.source === `sentence_${prevC.sentenceIndex}`)) {
                            prevC.status = "quarantined";
                            prevC.quarantineReason = `Contradicted by sentence ${c.sentenceIndex}`;
                        }
                    }
                    gaps.push({
                        kind: "logical_contradiction",
                        location: `Sentence ${c.sentenceIndex}`,
                        detail: `Direct belief clash on ${c.relation}(${c.subject}, ${c.object}): ${rep.summary}`,
                        clarifyingQuestion: `Your text asserts conflicting truth values for **${c.subject} → ${c.relation} → ${c.object}** — is one a general default and the other a specific subclass exception?`,
                    });
                }
            }
        }
        // Check transitive taxonomic contradiction in sandboxTms: e.g. X IsA Y, Y NotCapableOf Z, yet X CapableOf Z asserted as non-exception fact!
        const isaClaims = claims.filter((c) => c.kind === "taxonomic_isa" && !c.negated);
        const propClaims = claims.filter((c) => c.kind === "property_rel");
        for (const ic of isaClaims) {
            for (const parentProp of propClaims) {
                if (parentProp.subject === ic.object) {
                    const childClash = propClaims.find((cp) => cp.subject === ic.subject &&
                        cp.relation === parentProp.relation &&
                        cp.object === parentProp.object &&
                        Boolean(cp.negated) !== Boolean(parentProp.negated));
                    if (childClash) {
                        contradictionCount++;
                        childClash.status = "quarantined";
                        childClash.quarantineReason = `Conflicts with inherited universal property from "${ic.object}" (sentence ${parentProp.sentenceIndex}) without an explicit exception qualifier`;
                        gaps.push({
                            kind: "logical_contradiction",
                            location: `Sentences ${ic.sentenceIndex}, ${parentProp.sentenceIndex} & ${childClash.sentenceIndex}`,
                            detail: `"${ic.subject}" is a "${ic.object}" (S${ic.sentenceIndex}), "${ic.object}" has ${parentProp.negated ? "¬" : ""}${parentProp.relation}(${parentProp.object}) (S${parentProp.sentenceIndex}), yet S${childClash.sentenceIndex} asserts the opposite for "${ic.subject}".`,
                            clarifyingQuestion: `Does **${ic.subject}** override the rule on **${ic.object}** (*${parentProp.rawSentence}*) as a defeasible subclass exception, or is one of those statements an error?`,
                        });
                    }
                }
            }
        }
        probes.push({
            id: `p_${++probeIdx}`,
            kind: "tms_logical_consistency",
            question: "Are all extracted taxonomic, property, and causal assertions mutually consistent in ProbabilisticLogicTMS?",
            expected: "0 contradictions",
            actual: `${contradictionCount} contradiction(s)`,
            passed: contradictionCount === 0,
        });
        // Check Quantitative Invariants:
        //   (a) Operating value vs stated MaxBound on the same metric
        //   (b) Revenue - Cost == Profit ledger check
        //   (c) Percentage share sum <= 100% when >= 2 percentage shares are stated
        let quantErrors = 0;
        const boundsByMetric = new Map();
        for (const c of claims) {
            if (c.kind === "quantitative_bound" && c.boundKind === "max" && typeof c.numericValue === "number") {
                boundsByMetric.set(c.subject, c);
            }
        }
        for (const c of claims) {
            if (c.kind === "quantitative_binding" && typeof c.numericValue === "number") {
                const b = boundsByMetric.get(c.subject);
                if (b && typeof b.numericValue === "number" && c.numericValue > b.numericValue) {
                    quantErrors++;
                    c.status = "quarantined";
                    c.quarantineReason = `Value ${c.numericValue} exceeds stated maximum bound ${b.numericValue} (sentence ${b.sentenceIndex})`;
                    gaps.push({
                        kind: "quantitative_inconsistency",
                        location: `Sentences ${b.sentenceIndex} & ${c.sentenceIndex}`,
                        detail: `"${c.subject}" is stated as ${c.object} (S${c.sentenceIndex}), violating max bound ${b.object} (S${b.sentenceIndex}).`,
                        clarifyingQuestion: `Sentence ${c.sentenceIndex} states **${c.subject} = ${c.object}**, which exceeds the maximum bound **${b.object}** from sentence ${b.sentenceIndex} — is that describing a fault state or a typo in the numbers?`,
                    });
                }
            }
        }
        // Revenue - Cost = Profit reconciliation
        const findQuant = (re) => claims.find((c) => c.kind === "quantitative_binding" && typeof c.numericValue === "number" && re.test(c.subject));
        const revC = findQuant(/\brevenue\b|\bsales\b|\bincome\b/);
        const costC = findQuant(/\bcosts?\b|\bexpenses?\b|\bspend\b/);
        const profC = findQuant(/\b(?:net\s+|operating\s+)?profit\b|\bnet\s+income\b|\margin\b/);
        if (revC && costC && profC && revC.numericUnit === costC.numericUnit && costC.numericUnit === profC.numericUnit) {
            const expectedProfit = Number((revC.numericValue - costC.numericValue).toFixed(4));
            if (Math.abs(expectedProfit - profC.numericValue) > 1e-3) {
                quantErrors++;
                profC.status = "quarantined";
                profC.quarantineReason = `Arithmetic mismatch: ${revC.numericValue} - ${costC.numericValue} = ${expectedProfit}, not ${profC.numericValue}`;
                gaps.push({
                    kind: "quantitative_inconsistency",
                    location: `Sentence ${profC.sentenceIndex}`,
                    detail: `Stated ${profC.subject} (${profC.object}) != ${revC.subject} (${revC.object}) - ${costC.subject} (${costC.object}) = ${expectedProfit} ${profC.numericUnit}.`,
                    clarifyingQuestion: `Revenue (${revC.object}) minus cost (${costC.object}) equals **${expectedProfit} ${profC.numericUnit || ""}**, not **${profC.object}** — are there omitted tax/other items, or should profit be ${expectedProfit}?`,
                });
            }
        }
        // Percentage partition check (> 100.01% across mutually exclusive share claims)
        const pctClaims = claims.filter((c) => c.kind === "quantitative_binding" &&
            c.numericUnit === "%" &&
            typeof c.numericValue === "number" &&
            /accounts\s+for|share|portion|split|allocated/i.test(c.rawSentence));
        if (pctClaims.length >= 2) {
            const pctSum = pctClaims.reduce((acc, c) => acc + (c.numericValue || 0), 0);
            if (pctSum > 100.01) {
                quantErrors++;
                for (const pc of pctClaims) {
                    pc.status = "quarantined";
                    pc.quarantineReason = `Partition percentages sum to ${pctSum.toFixed(1)}% (> 100%)`;
                }
                gaps.push({
                    kind: "quantitative_inconsistency",
                    location: `Sentences ${pctClaims.map((p) => p.sentenceIndex).join(", ")}`,
                    detail: `Component percentage shares sum to ${pctSum.toFixed(1)}%, exceeding 100%.`,
                    clarifyingQuestion: `The stated percentage shares sum to **${pctSum.toFixed(1)}%** (> 100%) — do those categories overlap, or is one percentage misstated?`,
                });
            }
        }
        // Markdown Table Internal Sum & Table-vs-Prose Total Cross-Check!
        if (tableAudit) {
            if (tableAudit.statedTotalRow !== null && Math.abs(tableAudit.statedTotalRow - tableAudit.computedSum) > 1e-3) {
                quantErrors++;
                gaps.push({
                    kind: "quantitative_inconsistency",
                    location: `Markdown Table ("${tableAudit.metricHeader}")`,
                    detail: `Table rows (${tableAudit.rowValues.map((r) => `${r.label}=${r.value}`).join(" + ")}) sum to ${tableAudit.computedSum} ${tableAudit.unit}, disagreeing with table's own Total row (${tableAudit.statedTotalRow} ${tableAudit.unit}).`,
                    clarifyingQuestion: `In your Markdown table, the row items sum to **${tableAudit.computedSum} ${tableAudit.unit}**, whereas the \`Total\` row says **${tableAudit.statedTotalRow} ${tableAudit.unit}** — which figure is authoritative?`,
                });
            }
            const proseTotalClaim = claims.find((c) => c.kind === "quantitative_binding" &&
                typeof c.numericValue === "number" &&
                (/\btotal\b/.test(c.subject) || (tableAudit.metricHeader && c.subject.includes(tableAudit.metricHeader))));
            if (proseTotalClaim && Math.abs(proseTotalClaim.numericValue - tableAudit.computedSum) > 1e-3) {
                quantErrors++;
                proseTotalClaim.status = "quarantined";
                proseTotalClaim.quarantineReason = `Disagrees with Markdown table row sum (${tableAudit.computedSum} ${tableAudit.unit})`;
                gaps.push({
                    kind: "quantitative_inconsistency",
                    location: `Markdown Table vs. Sentence ${proseTotalClaim.sentenceIndex}`,
                    detail: `Prose states "${proseTotalClaim.subject}" is ${proseTotalClaim.object}, whereas the Markdown table rows sum to ${tableAudit.computedSum} ${tableAudit.unit}.`,
                    clarifyingQuestion: `Your Markdown table rows sum to **${tableAudit.computedSum} ${tableAudit.unit}**, but sentence ${proseTotalClaim.sentenceIndex} states **${proseTotalClaim.object}** — should I reconcile the prose total to **${tableAudit.computedSum} ${tableAudit.unit}**?`,
                });
            }
        }
        if (quantClaims.length > 0 || tableAudit !== null) {
            probes.push({
                id: `p_${++probeIdx}`,
                kind: "quantitative_invariant",
                question: `Do all extracted quantitative bindings${tableAudit ? " and Markdown table totals" : ""} satisfy stated bounds, accounting identities, and partition sums?`,
                expected: "0 quantitative violations",
                actual: `${quantErrors} quantitative violation(s)`,
                passed: quantErrors === 0,
            });
        }
        // Closed-Book Multi-Hop Causal & Counterfactual Probes on 2-hop chains A -> B -> C!
        const posAdmittedCausal = causalEdges.filter((c) => c.polarity === 1 && c.status === "admitted");
        for (const e1 of posAdmittedCausal) {
            for (const e2 of posAdmittedCausal) {
                if (e1.object === e2.subject && e1.subject !== e2.object) {
                    const A = e1.subject;
                    const B = e1.object;
                    const C = e2.object;
                    const pForward = sandboxScm.queryProbability(C, {}, { [A]: 1 });
                    const pBase = sandboxScm.queryProbability(C, {}, { [A]: 0 });
                    const forwardOk = pForward - pBase > 0.3;
                    probes.push({
                        id: `p_${++probeIdx}`,
                        kind: "multihop_causal_entailment",
                        question: `Closed-book 2-hop entailment: If we intervene do(${A} = 1), does ${C} rise via mediator ${B}?`,
                        expected: `P(${C}=1 | do(${A}=1)) >> P(${C}=1 | do(${A}=0))`,
                        actual: `P=${pForward.toFixed(3)} vs baseline ${pBase.toFixed(3)}`,
                        passed: forwardOk,
                    });
                    // Counterfactual / Mediator-severance probe: do(A=1, B=0) MUST block effect on C (unless direct A->C edge exists!)
                    const hasDirectAC = posAdmittedCausal.some((d) => d.subject === A && d.object === C);
                    if (!hasDirectAC) {
                        const pBlocked = sandboxScm.queryProbability(C, {}, { [A]: 1, [B]: 0 });
                        const mediationOk = pForward - pBlocked > 0.3;
                        probes.push({
                            id: `p_${++probeIdx}`,
                            kind: "causal_mediation_counterfactual",
                            question: `Closed-book counterfactual mediation: If ${A} occurs but mediator ${B} is clamped off do(${B}=0), is ${C} prevented?`,
                            expected: `P(${C}=1 | do(${A}=1, ${B}=0)) drops back to baseline (~${pBase.toFixed(2)})`,
                            actual: `P=${pBlocked.toFixed(3)}`,
                            passed: mediationOk,
                        });
                    }
                    // Anti-fallacy asymmetry probe: intervening on effect do(C=1) must NOT causally change root cause A!
                    const pBackward = sandboxScm.queryProbability(A, {}, { [C]: 1 });
                    const pAPrior = sandboxScm.queryProbability(A, {}, { [C]: 0 });
                    const antiFallacyOk = Math.abs(pBackward - pAPrior) < 0.02;
                    probes.push({
                        id: `p_${++probeIdx}`,
                        kind: "anti_fallacy_asymmetry",
                        question: `Closed-book causal asymmetry guard: Does forcing downstream effect do(${C}=1) falsely cause upstream ${A}?`,
                        expected: `ΔP(${A}) ≈ 0 (no backward causation)`,
                        actual: `P(${A} | do(${C}=1))=${pBackward.toFixed(3)} vs ${pAPrior.toFixed(3)}`,
                        passed: antiFallacyOk,
                    });
                }
            }
        }
        // Compute objective post-test verified comprehension score y in [0, 1]
        const passedProbes = probes.filter((p) => p.passed).length;
        const probePassRatio = probes.length > 0 ? passedProbes / probes.length : 0;
        const hardPenalty = (contradictionCount > 0 ? 0.45 : 0) +
            (quantErrors > 0 ? 0.45 : 0) +
            (ungroundedSet.size > 0 ? Math.min(0.45, 0.25 * ungroundedSet.size) : 0);
        const verifiedScore = claims.length === 0
            ? 0.0
            : Math.max(0, Math.min(1, 0.45 * structuralCoverage + 0.55 * probePassRatio - hardPenalty));
        const verdict = verifiedScore >= 0.78 && contradictionCount === 0 && quantErrors === 0 && ungroundedSet.size === 0 && opaqueSentences.length === 0
            ? "UNDERSTOOD"
            : verifiedScore >= 0.4 && claims.some((c) => c.status === "admitted")
                ? "PARTIALLY_UNDERSTOOD"
                : "NOT_UNDERSTOOD";
        // Update the Online Metacognitive Calibrator on (featureVec, verifiedScore)!
        const calibration = this.calibrator.observeAndUpdate(featureVec, verifiedScore);
        // Consolidate ONLY `admitted` claims into persistent session memory!
        const admittedClaims = claims.filter((c) => c.status === "admitted");
        const quarantinedClaims = claims.filter((c) => c.status === "quarantined");
        for (const [k, v] of Object.entries(definedInText)) {
            this.definedGlossary.set(k, v);
        }
        for (const c of admittedClaims) {
            if (c.kind === "causal_edge" && c.polarity === 1) {
                this.admittedScm.addCausalEdge(c.subject, c.object, 0.9, 0.2);
            }
            else if (c.kind === "taxonomic_isa" || c.kind === "property_rel") {
                this.admittedTms.assertBelief(c.subject, c.relation, c.object, {
                    negated: Boolean(c.negated),
                    defeasible: false,
                    source: `ingested:${c.id}`,
                    kg: opts.kgAdapter ?? null,
                });
            }
            else if (c.kind === "quantitative_binding" && typeof c.numericValue === "number") {
                this.admittedQuantities.set(c.subject, {
                    value: c.numericValue,
                    unit: c.numericUnit || "",
                    sentence: c.rawSentence,
                });
            }
        }
        const clarifyingQuestions = [...new Set(gaps.map((g) => g.clarifyingQuestion))].slice(0, 4);
        const ingestionId = `ing_${this.reports.length + 1}`;
        const markdownSummary = formatIngestionMarkdown({
            ingestionId,
            verdict,
            sentenceCount: sentences.length,
            parsedSentenceCount: parsedSentenceIndices.size,
            structuralCoverage,
            symbolGroundingRate,
            admittedClaims,
            quarantinedClaims,
            probes,
            gaps,
            clarifyingQuestions,
            calibration,
        });
        const report = {
            ingestionId,
            verdict,
            sentenceCount: sentences.length,
            parsedSentenceCount: parsedSentenceIndices.size,
            structuralCoverage: Number(structuralCoverage.toFixed(4)),
            symbolGroundingRate: Number(symbolGroundingRate.toFixed(4)),
            definedInText,
            ungroundedSymbols: [...ungroundedSet],
            opaqueSentences,
            claims,
            admittedClaims,
            quarantinedClaims,
            probes,
            gaps,
            clarifyingQuestions,
            calibration,
            markdownSummary,
        };
        this.reports.push(report);
        return report;
    }
    /**
     * Multi-Turn Interactive Clarification & Quarantine-Promotion Loop:
     * When the latest ingested text had quarantined gaps (`ungrounded_symbol`, `quantitative_inconsistency`)
     * and the user supplies the missing definition(s) and/or numeric correction(s) on the next turn,
     * patch the passage, re-run closed-book self-verification, and promote unlocked claims into session memory!
     */
    async tryResolveClarificationAsync(rawPrompt) {
        const latest = this.getLatestReport();
        if (!latest || latest.gaps.length === 0 || !this.lastRawPassage)
            return null;
        const prompt = String(rawPrompt || "").trim();
        if (/[?]\s*$/.test(prompt))
            return null;
        const addedDefs = [];
        for (const sym of latest.ungroundedSymbols) {
            const esc = sym.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
            const defRe = new RegExp(`${esc}\\s+(?:is\\s+defined\\s+as|means|stands\\s+for|denotes|refers\\s+to|is\\s+(?:a|an|the))\\s+([^.,;\\n]+)`, "i");
            const m = defRe.exec(prompt);
            if (m) {
                addedDefs.push({ sym, def: m[1].trim() });
            }
        }
        const numericPatches = [];
        for (const qClaim of latest.quarantinedClaims) {
            if (qClaim.kind === "quantitative_binding") {
                const escSubj = qClaim.subject.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
                const corrRe = new RegExp(`(?:${escSubj})\\s+(?:is|equals|operates\\s+at|should\\s+be|was\\s+actually)\\s+(\\$?-?\\d+(?:\\.\\d+)?\\s*(?:%|M|B|k|bar|psi|MW|kW|V|A|Hz|ms|s|kg|m|C)?)`, "i");
                const cm = corrRe.exec(prompt);
                if (cm) {
                    const newValStr = cm[1].trim();
                    numericPatches.push({
                        oldSentence: qClaim.rawSentence,
                        newSentence: `The ${qClaim.subject} operates at ${newValStr}.`,
                        metric: qClaim.subject,
                        newValStr,
                    });
                }
            }
        }
        if (addedDefs.length === 0 && numericPatches.length === 0) {
            return null;
        }
        for (const d of addedDefs) {
            this.definedGlossary.set(d.sym, d.def);
        }
        let patchedPassage = this.lastRawPassage;
        for (const np of numericPatches) {
            patchedPassage = patchedPassage.replace(np.oldSentence, np.newSentence);
        }
        const prependedDefs = addedDefs.map((d) => `${d.sym} is defined as ${d.def}.`).join(" ");
        if (prependedDefs) {
            patchedPassage = `${prependedDefs} ${patchedPassage}`;
        }
        const prevQuarantinedCount = latest.quarantinedClaims.length;
        const prevVerdict = latest.verdict;
        const updatedRep = await this.ingest(patchedPassage, this.lastIngestOpts);
        const fixBullets = [];
        for (const d of addedDefs) {
            fixBullets.push(`- Grounded symbol **\`${d.sym}\`** $\\to$ *${d.def}*`);
        }
        for (const np of numericPatches) {
            fixBullets.push(`- Reconciled **${np.metric}** $\\to$ **${np.newValStr}**`);
        }
        const passedProbes = updatedRep.probes.filter((p) => p.passed).length;
        return {
            handled: true,
            route: "comprehension:quarantine_resolved",
            report: updatedRep,
            answer: `### Quarantine Resolved & Re-Verified (\`${updatedRep.ingestionId}\`: **\`${prevVerdict}\` $\\to$ \`${updatedRep.verdict}\`**)\n` +
                `${fixBullets.join("\n")}\n\n` +
                `- **Closed-Book Re-Verification:** \`${passedProbes}/${updatedRep.probes.length}\` probes passed · **Admitted claims:** \`${updatedRep.admittedClaims.length}\` (was quarantined: \`${prevQuarantinedCount}\` $\\to$ now \`${updatedRep.quarantinedClaims.length}\`)\n` +
                (updatedRep.quarantinedClaims.length === 0
                    ? `- All previously quarantined mechanisms are now **consolidated into active causal/logical memory** and ready for multi-hop or counterfactual queries.`
                    : `- **Remaining gaps (${updatedRep.gaps.length}):** ${updatedRep.gaps.map((g) => g.detail).join("; ")}`),
        };
    }
    /**
     * Answer multi-turn follow-up questions about what DICK did/didn't understand,
     * calibration progress, quarantined contradictions, or closed-book causal/quantitative
     * inferences over admitted claims!
     */
    tryAnswerFollowUp(rawPrompt) {
        const latest = this.getLatestReport();
        if (!latest)
            return null;
        const prompt = String(rawPrompt || "").trim();
        const lo = prompt.toLowerCase();
        // 1. Metacognitive introspection: "what didn't you understand?", "did you understand everything?", "any contradictions or gaps?", "how calibrated are you?"
        if (/\b(what\s+(?:(?:parts?|pieces?|sections?|things?)\s+)?(?:didn'?t|did\s+not)\s+you\s+understand|what\s+parts?\s+(?:were|are)\s+(?:unclear|unverified|quarantined|confusing)|did\s+you\s+understand\s+(?:that|it|everything)|any\s+(?:contradictions?|inconsistenc(?:y|ies)|gaps?)|how\s+(?:well\s+)?calibrated|comprehension\s+(?:score|audit|report))\b/i.test(lo)) {
            if (latest.gaps.length === 0) {
                return {
                    handled: true,
                    route: "comprehension:introspect_understood",
                    answer: `Yes — I verified **100% comprehension** on \`${latest.ingestionId}\` (**${latest.admittedClaims.length} admitted claims**, **${latest.probes.filter((p) => p.passed).length}/${latest.probes.length} closed-book probes passed**, **0 contradictions**, **0 ungrounded symbols**).\n\n` +
                        `- **Metacognitive calibration:** Pre-test predicted confidence \`${(latest.calibration.predictedBeforeTest * 100).toFixed(1)}%\` vs post-test verified score \`${(latest.calibration.verifiedAfterTest * 100).toFixed(1)}%\` (running Brier score = \`${latest.calibration.runningMeanBrier}\` across ${latest.calibration.totalIngestionsSeen} ingested passage${latest.calibration.totalIngestionsSeen === 1 ? "" : "s"}).`,
                };
            }
            return {
                handled: true,
                route: "comprehension:introspect_gaps",
                answer: `On \`${latest.ingestionId}\`, my verified verdict is **\`${latest.verdict}\`** (pre-test confidence \`${(latest.calibration.predictedBeforeTest * 100).toFixed(1)}%\` $\\to$ post-test verified \`${(latest.calibration.verifiedAfterTest * 100).toFixed(1)}%\`${latest.calibration.illusionOfUnderstanding ? " — **overconfidence caught & calibrated downward!**" : ""}).\n\n` +
                    `**Exact parts I did NOT understand or refused to admit (${latest.gaps.length} gap${latest.gaps.length === 1 ? "" : "s"}, ${latest.quarantinedClaims.length} quarantined claim${latest.quarantinedClaims.length === 1 ? "" : "s"}):**\n` +
                    latest.gaps.map((g, i) => `${i + 1}. **[${g.kind}]** (${g.location}): ${g.detail}`).join("\n") +
                    (latest.clarifyingQuestions.length > 0
                        ? `\n\n**Clarifying questions to resolve them:**\n` + latest.clarifyingQuestions.map((q) => `- ${q}`).join("\n")
                        : ""),
            };
        }
        // 2. Causal / counterfactual follow-up over admitted SCM variables ("based on that text, what happens to C if A happens / if B is blocked?")
        const scmVars = this.admittedScm.getVariables().filter((v) => !["rain", "sprinkler", "wet grass", "slippery ground"].includes(v));
        if (scmVars.length >= 2 && /\b(what\s+happens|if|suppose|when|blocked|prevented|clamped|intervene)\b/i.test(lo)) {
            const mentioned = scmVars.filter((v) => lo.includes(v));
            if (mentioned.length >= 1) {
                const intervention = {};
                for (const v of mentioned) {
                    const nearNeg = new RegExp(`${v.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}\\s+(?:is\\s+)?(?:not|off|closed|blocked|prevented|disabled|0)|(?:block|prevent|disable|clamp\\s+off)\\s+${v.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}`, "i").test(lo);
                    if (/\b(?:if|when|suppose|given)\b[\s\S]*/i.test(lo)) {
                        const condPart = lo.split(/\bwhat\s+happens|\bthen\b|\bdoes\b/)[0] || lo;
                        if (condPart.includes(v)) {
                            intervention[v] = nearNeg ? 0 : 1;
                        }
                    }
                }
                const targets = scmVars.filter((v) => !(v in intervention));
                if (Object.keys(intervention).length > 0 && targets.length > 0) {
                    const effects = targets.map((t) => {
                        const p1 = this.admittedScm.queryProbability(t, {}, intervention);
                        const p0 = this.admittedScm.queryProbability(t, {}, Object.fromEntries(Object.keys(intervention).map((k) => [k, 0])));
                        return { target: t, p1, p0, delta: p1 - p0 };
                    });
                    const intDesc = Object.entries(intervention)
                        .map(([k, val]) => `do(${k} = ${val})`)
                        .join(", ");
                    return {
                        handled: true,
                        route: "comprehension:admitted_causal_inference",
                        answer: `Evaluating intervention **\`${intDesc}\`** over the admitted causal model from \`${latest.ingestionId}\`:\n\n` +
                            effects
                                .map((e) => `- **${e.target}:** $P(\\text{active} \\mid ${intDesc}) = \\mathbf{${(e.p1 * 100).toFixed(1)}\\%}$ *(baseline ${(e.p0 * 100).toFixed(1)}%, $\\Delta = ${e.delta >= 0 ? "+" : ""}${(e.delta * 100).toFixed(1)}\\%$)*`)
                                .join("\n"),
                    };
                }
            }
        }
        return null;
    }
}
function formatIngestionMarkdown(args) {
    const { ingestionId, verdict, sentenceCount, parsedSentenceCount, structuralCoverage, symbolGroundingRate, admittedClaims, quarantinedClaims, probes, gaps, clarifyingQuestions, calibration, } = args;
    const passedProbes = probes.filter((p) => p.passed).length;
    const lines = [];
    lines.push(`### Epistemic Text Ingestion & Comprehension Audit (\`${ingestionId}\` — **\`${verdict}\`**)`);
    lines.push(`- **Structural Lifting:** \`${parsedSentenceCount}/${sentenceCount}\` sentences lifted (${(structuralCoverage * 100).toFixed(0)}% coverage) · **Referential Grounding:** ${(symbolGroundingRate * 100).toFixed(0)}% · **Closed-Book Self-Exams:** \`${passedProbes}/${probes.length}\` passed`);
    lines.push(`- **Metacognitive Calibration:** Predicted \`${(calibration.predictedBeforeTest * 100).toFixed(1)}%\` *before* testing vs. \`${(calibration.verifiedAfterTest * 100).toFixed(1)}%\` *verified* after closed-book probes (surprise = \`${(calibration.surpriseGap * 100).toFixed(1)}%\`, Brier \`${calibration.brierBeforeUpdate} → ${calibration.brierAfterUpdate}\`, running mean Brier = \`${calibration.runningMeanBrier}\`)${calibration.illusionOfUnderstanding ? " — **caught overconfidence & updated calibrator!**" : ""}`);
    if (admittedClaims.length > 0) {
        lines.push(`\n**Admitted & Consolidated into Memory (${admittedClaims.length}):**\n` +
            admittedClaims
                .slice(0, 6)
                .map((c) => `- \`[S${c.sentenceIndex}]\` **${c.subject}** — \`${c.relation}\` → **${c.object}**`)
                .join("\n"));
    }
    if (quarantinedClaims.length > 0 || gaps.length > 0) {
        lines.push(`\n**What I Did NOT Understand / Refused to Admit (${gaps.length} gap${gaps.length === 1 ? "" : "s"}, ${quarantinedClaims.length} quarantined):**\n` +
            gaps.map((g) => `- **[${g.kind}]** (${g.location}): ${g.detail}`).join("\n"));
    }
    if (probes.length > 0) {
        lines.push(`\n**Closed-Book Self-Verification Probes (${passedProbes}/${probes.length} passed):**\n` +
            probes
                .slice(0, 5)
                .map((p) => `- ${p.passed ? "PASS" : "FAIL"} \`[${p.kind}]\` ${p.question} → *${p.actual}*`)
                .join("\n"));
    }
    if (clarifyingQuestions.length > 0) {
        lines.push(`\n**Targeted Clarifying Questions:**\n` + clarifyingQuestions.map((q, idx) => `${idx + 1}. ${q}`).join("\n"));
    }
    return lines.join("\n");
}
//# sourceMappingURL=epistemic-comprehension.js.map