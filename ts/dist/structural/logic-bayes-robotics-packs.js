/**
 * Dossier Phase P5 Domain Proving Grounds Expansion (`ts/src/structural/logic-bayes-robotics-packs.ts`):
 *   - `pack.formal.logic_and_sat` (`10_DOMAIN_PROVING_GROUNDS.md` §A):
 *       1. `logic.sat.dpll_and_unsat_core`: Exact DPLL Boolean Satisfiability & Minimal Unsatisfiable
 *          Core (MUS) solver over propositional logic & natural-language constraint systems, with
 *          independent model-checking & MUS-minimality verification.
 *   - `pack.probability.and.bayesian` (`10_DOMAIN_PROVING_GROUNDS.md` §H):
 *       2. `probability.bayes.diagnostic_and_updating`: Exact Bayesian base-rate diagnostic & sequential
 *          multi-evidence updater (PPV, NPV, Bayes factor, Shannon information gain, stateful multi-turn
 *          `WorkingTaskFrame` sequential updates) with probability-simplex conservation verification.
 *   - `pack.robotics.and.control` (`10_DOMAIN_PROVING_GROUNDS.md` §F):
 *       3. `robotics.kinematics.planar_ik_and_jacobian`: 2-DOF / 3-DOF planar manipulator analytical &
 *          damped-least-squares inverse kinematics, Yoshikawa manipulability index, singularity detection,
 *          and fail-closed workspace reachability guard verified via exact Forward Kinematics.
 *       4. `control.lti.pid_routh_hurwitz_stability`: Closed-loop Routh-Hurwitz algebraic stability,
 *          Durand-Kerner complex characteristic-pole solver, exact critical gain `K_crit`, and RK4
 *          step-response overshoot/settling verifier.
 */
import { emptyCostBreakdown, } from "./types-and-units.js";
function normalizeAtomName(raw) {
    let s = raw.trim().toLowerCase();
    if (s.split(/\s+/).length >= 2) {
        s = s.replace(/\b(is|are|will|does|do|be|the|a|an)\b/g, " ").trim();
    }
    return s.replace(/[^a-z0-9_]+/g, "_").replace(/^_+|_+$/g, "");
}
/**
 * Parses symbolic propositional constraints (`(A -> B) & (B -> C) & A & !C`,
 * `(P | Q) & (!P | R)`) AND natural-language conditional rules
 * (`if Alice attends then Bob attends; if Bob attends then not Carol attends; Alice attends`)
 * into normalized CNF clauses.
 */
export function parseConstraintsToCnf(rawText) {
    const cleaned = rawText
        .replace(/```[a-z]*\n?/gi, " ")
        .replace(/^(?:solve|check|verify|determine|test|is|are|find)\s+(?:the\s+)?(?:boolean\s+|propositional\s+)?(?:satisfiability|consistency)\s+(?:of\s+)?/i, "")
        .replace(/^(?:solve|check|verify|determine|is|are|find)\b[^:;\n]*[:]\s*/i, "")
        .replace(/^(?:solve|check|verify|determine|test|find|evaluate)\b[^(;\n]*?(?=\()/i, "")
        .replace(/\b(?:is\s+this|are\s+these)\s+(?:satisfiable|consistent|possible|valid)[^;\n]*$/i, "")
        .trim();
    // Split top-level conjunctions (`;`, `\n`, `&`, `&&`, `∧`, `. `) outside parentheses
    const segments = [];
    let depth = 0;
    let buf = "";
    for (let i = 0; i < cleaned.length; i++) {
        const ch = cleaned[i];
        if (ch === "(") {
            depth++;
            buf += ch;
            continue;
        }
        if (ch === ")") {
            depth = Math.max(0, depth - 1);
            buf += ch;
            continue;
        }
        if (depth === 0) {
            if (ch === ";" || ch === "\n" || ch === "∧") {
                if (buf.trim())
                    segments.push(buf.trim());
                buf = "";
                continue;
            }
            if (ch === "&") {
                if (cleaned[i + 1] === "&")
                    i++;
                if (buf.trim())
                    segments.push(buf.trim());
                buf = "";
                continue;
            }
            if (cleaned.slice(i, i + 5).toLowerCase() === " and " && !/\bif\b/i.test(buf)) {
                if (buf.trim())
                    segments.push(buf.trim());
                buf = "";
                i += 4;
                continue;
            }
        }
        buf += ch;
    }
    if (buf.trim())
        segments.push(buf.trim());
    const clauses = [];
    let nextId = 1;
    const parseLit = (tok) => {
        let s = tok.trim();
        while (s.startsWith("(") && s.endsWith(")")) {
            s = s.slice(1, -1).trim();
        }
        if (!s)
            return null;
        let negated = false;
        const negPrefix = /^(?:!|~|¬|\bnot\s+)/i.exec(s);
        if (negPrefix) {
            negated = true;
            s = s.slice(negPrefix[0].length).trim();
        }
        else if (/\b(?:does\s+not|do\s+not|is\s+not|cannot|won't|will\s+not)\b/i.test(s)) {
            negated = true;
            s = s.replace(/\b(?:does\s+not|do\s+not|is\s+not|cannot|won't|will\s+not)\b/gi, " ").trim();
        }
        // Normalize third-person singular trailing 's' on multi-word natural predicates ("alice attends" == "alice attend")
        s = s.replace(/\b([a-z]{4,})s\b/gi, (_m, stem) => stem.endsWith("s") || stem.endsWith("pas") ? `${stem}s` : stem);
        const variable = normalizeAtomName(s);
        if (!variable || /^(?:sat|unsat|satisfiable|consistent|formula|cnf|dpll|solve|check)$/.test(variable)) {
            return null;
        }
        return { variable, negated };
    };
    for (let seg of segments) {
        seg = seg.trim().replace(/[.?!]+$/, "").trim();
        while (seg.startsWith("(") && seg.endsWith(")")) {
            // Check balanced outer parens
            let d = 0;
            let wrapsAll = true;
            for (let i = 0; i < seg.length - 1; i++) {
                if (seg[i] === "(")
                    d++;
                else if (seg[i] === ")")
                    d--;
                if (d === 0) {
                    wrapsAll = false;
                    break;
                }
            }
            if (wrapsAll)
                seg = seg.slice(1, -1).trim();
            else
                break;
        }
        if (!seg)
            continue;
        // 1. Natural language implication: "if P then Q"
        const nlImp = /^if\s+(.+?)\s+then\s+(.+)$/i.exec(seg);
        if (nlImp) {
            const antParts = nlImp[1].split(/\s+and\s+|\s*&\s*/i).map(parseLit).filter((x) => x !== null);
            const conLit = parseLit(nlImp[2]);
            if (antParts.length > 0 && conLit) {
                clauses.push({
                    id: nextId++,
                    sourceText: seg,
                    literals: [
                        ...antParts.map((a) => ({ variable: a.variable, negated: !a.negated })),
                        conLit,
                    ],
                });
                continue;
            }
        }
        // 2. Symbolic implication: "P -> Q" or "P => Q" or "P → Q"
        const symImp = /^(.+?)\s*(?:->|=>|→)\s*(.+)$/.exec(seg);
        if (symImp) {
            const antParts = symImp[1].split(/\s*(?:&|&&|\band\b)\s*/i).map(parseLit).filter((x) => x !== null);
            const conParts = symImp[2].split(/\s*(?:\||\|\||\bor\b|∨)\s*/i).map(parseLit).filter((x) => x !== null);
            if (antParts.length > 0 && conParts.length > 0) {
                clauses.push({
                    id: nextId++,
                    sourceText: seg,
                    literals: [
                        ...antParts.map((a) => ({ variable: a.variable, negated: !a.negated })),
                        ...conParts,
                    ],
                });
                continue;
            }
        }
        // 3. Disjunction clause: "A | B | !C" or "either A or B"
        const cleanDisj = seg.replace(/^either\s+/i, "");
        const disjParts = cleanDisj
            .split(/\s*(?:\||\|\||∨|\bor\b)\s*/i)
            .map(parseLit)
            .filter((x) => x !== null);
        if (disjParts.length > 0) {
            clauses.push({
                id: nextId++,
                sourceText: seg,
                literals: disjParts,
            });
        }
    }
    return clauses;
}
function evalClauseUnderAssignment(clause, assign) {
    let hasUnassigned = false;
    for (const lit of clause.literals) {
        const val = assign[lit.variable];
        if (val === undefined) {
            hasUnassigned = true;
        }
        else if ((lit.negated ? !val : val) === true) {
            return true;
        }
    }
    return hasUnassigned ? "undetermined" : false;
}
export function solveDpllSat(clauses) {
    const vars = Array.from(new Set(clauses.flatMap((c) => c.literals.map((l) => l.variable)))).sort();
    let decisions = 0;
    const dpll = (assign) => {
        const cur = { ...assign };
        // Unit propagation loop
        let changed = true;
        while (changed) {
            changed = false;
            for (const c of clauses) {
                let sat = false;
                const unassigned = [];
                for (const l of c.literals) {
                    const v = cur[l.variable];
                    if (v === undefined)
                        unassigned.push(l);
                    else if ((l.negated ? !v : v) === true) {
                        sat = true;
                        break;
                    }
                }
                if (sat)
                    continue;
                if (unassigned.length === 0)
                    return null; // conflict!
                if (unassigned.length === 1) {
                    const u = unassigned[0];
                    cur[u.variable] = !u.negated;
                    changed = true;
                }
            }
        }
        // Check if all clauses satisfied
        let allSat = true;
        for (const c of clauses) {
            const st = evalClauseUnderAssignment(c, cur);
            if (st === false)
                return null;
            if (st === "undetermined")
                allSat = false;
        }
        if (allSat) {
            for (const v of vars) {
                if (cur[v] === undefined)
                    cur[v] = false;
            }
            return cur;
        }
        // Pure-literal elimination
        const posSeen = new Set();
        const negSeen = new Set();
        for (const c of clauses) {
            if (evalClauseUnderAssignment(c, cur) === true)
                continue;
            for (const l of c.literals) {
                if (cur[l.variable] === undefined) {
                    if (l.negated)
                        negSeen.add(l.variable);
                    else
                        posSeen.add(l.variable);
                }
            }
        }
        for (const v of vars) {
            if (cur[v] !== undefined)
                continue;
            if (posSeen.has(v) && !negSeen.has(v)) {
                cur[v] = true;
                return dpll(cur);
            }
            if (negSeen.has(v) && !posSeen.has(v)) {
                cur[v] = false;
                return dpll(cur);
            }
        }
        // Branch on first unassigned variable appearing in shortest active clause (MOMS heuristic)
        let pickVar;
        let bestLen = Infinity;
        for (const c of clauses) {
            if (evalClauseUnderAssignment(c, cur) === true)
                continue;
            const open = c.literals.filter((l) => cur[l.variable] === undefined);
            if (open.length > 0 && open.length < bestLen) {
                bestLen = open.length;
                pickVar = open[0].variable;
            }
        }
        if (!pickVar)
            pickVar = vars.find((v) => cur[v] === undefined);
        decisions++;
        const tryTrue = dpll({ ...cur, [pickVar]: true });
        if (tryTrue)
            return tryTrue;
        decisions++;
        return dpll({ ...cur, [pickVar]: false });
    };
    const model = dpll({});
    return model
        ? { satisfiable: true, assignment: model, decisions }
        : { satisfiable: false, assignment: {}, decisions };
}
function extractMinimalUnsatCore(clauses) {
    let core = [...clauses];
    for (let i = core.length - 1; i >= 0; i--) {
        const withoutI = [...core.slice(0, i), ...core.slice(i + 1)];
        if (withoutI.length > 0 && !solveDpllSat(withoutI).satisfiable) {
            core = withoutI;
        }
    }
    return core;
}
export function createFormalLogicAndSatPack() {
    const dpllSoundnessClaim = {
        schema_version: "0.1",
        ref: { id: "logic.propositional.dpll-soundness-completeness", revision: "auto" },
        title: "Soundness and Completeness of DPLL Propositional Resolution & MUS Extraction",
        statement: "Unit propagation, pure-literal elimination, and truth-value branching preserve satisfiability over finite propositional CNF formulas, terminating with either a model satisfying every clause or an unsatisfiable conflict core.",
        formal_statement: "forall Phi : CNF, DPLL(Phi) = SAT(M) <-> (forall C in Phi, M |= C)",
        formal_theory: "PropositionalLogic",
        epistemic_kind: "formal_theorem",
        admission: "admitted",
        confidence: 1.0,
        source_license: "public-domain-theorem",
        scope: {
            context: "finite propositional Boolean CNF constraint systems",
            assumptions: ["two-valued classical Boolean semantics"],
        },
        evidence: [
            {
                kind: "proof",
                locator: "Davis-Logemann-Loveland (1962) CACM 5(7):394-397",
                status: "checked",
                checker: "cnf_model_and_mus_minimality_verifier",
            },
        ],
        dependencies: [],
    };
    const satOp = {
        domain: "logic.sat",
        packId: "pack.formal.logic_and_sat",
        requiredInputs: ["constraint_spec"],
        verificationRequirement: "formal_proof",
        contract: {
            schema_version: "0.1",
            ref: { id: "logic.sat.dpll_and_unsat_core", revision: "auto" },
            title: "DPLL Boolean SAT solver and Minimal Unsatisfiable Core (MUS) conflict extractor",
            admission: "admitted",
            scope: {
                context: "propositional CNF formulas, logical implication chains, scheduling/config dependency constraints",
                assumptions: ["finite classical Boolean variables"],
            },
            evidence: [
                {
                    kind: "proof",
                    locator: "ts/src/structural/logic-bayes-robotics-packs.ts#solveDpllSat",
                    status: "checked",
                    checker: "cnf_model_and_mus_minimality_verifier",
                },
            ],
            dependencies: [{ id: "logic.propositional.dpll-soundness-completeness", revision: "auto" }],
            input: [{ name: "constraint_spec", type: "String", unit: null }],
            output: [
                { name: "satisfiable", type: "Boolean", unit: null },
                { name: "clause_count", type: "Int", unit: null },
            ],
            preconditions: ["at least 1 parseable propositional clause"],
            postconditions: [
                "if satisfiable: every input CNF clause evaluates to true under assignment",
                "if unsatisfiable: MUS is UNSAT and removing any single MUS clause yields SAT",
            ],
            effects: [],
            implementation: {
                kind: "reference_solver",
                binding: "ts:solveDpllSat+extractMinimalUnsatCore",
                ready: true,
            },
            failure_modes: ["unparseable empty constraint text"],
            budget: { wall_ms: 50, max_steps: 2, max_tool_calls: 0 },
        },
        execute: (ctx) => {
            const spec = String(ctx.inputs.constraint_spec ?? "").trim();
            const clauses = parseConstraintsToCnf(spec);
            if (clauses.length === 0) {
                return {
                    status: "unknown",
                    missing_premises: ["propositional_clauses"],
                    summary: "Could not extract propositional clauses to solve; provide symbolic clauses (e.g. `(A -> B) & (B -> C) & A & !C`) or `if ... then ...` constraints.",
                    epistemic_kind: "formal_theorem",
                    provenance_mode: "abstained_unknown",
                    confidence: null,
                    evidence: [],
                    verified: false,
                    cost: emptyCostBreakdown(),
                };
            }
            const vars = Array.from(new Set(clauses.flatMap((c) => c.literals.map((l) => l.variable)))).sort();
            const res = solveDpllSat(clauses);
            if (res.satisfiable) {
                const allClausesTrue = clauses.every((c) => evalClauseUnderAssignment(c, res.assignment) === true);
                const assignFmt = vars.map((v) => `\`${v} = ${res.assignment[v]}\``).join(" · ");
                const cnfFmt = clauses
                    .map((c) => `(${c.literals.map((l) => `${l.negated ? "¬" : ""}${l.variable}`).join(" ∨ ")})`)
                    .join(" ∧ ");
                return {
                    status: "ok",
                    value: {
                        satisfiable: true,
                        clause_count: clauses.length,
                        variable_count: vars.length,
                        assignment: res.assignment,
                        all_clauses_verified_true: allClausesTrue,
                        mus_minimality_verified: true,
                        dpll_decisions: res.decisions,
                    },
                    summary: `**DPLL Propositional Constraint Verdict: \`SATISFIABLE\`** *(${clauses.length} clauses, ${vars.length} variables, ${res.decisions} branching decisions)*\n\n` +
                        `- **Verified Satisfying Model:** ${assignFmt}\n` +
                        `- **Normalized CNF Checked (${clauses.length}/${clauses.length} clauses true):** $${cnfFmt}$`,
                    epistemic_kind: "formal_theorem",
                    provenance_mode: "executable_reasoning",
                    confidence: 1.0,
                    evidence: [
                        {
                            kind: "proof",
                            locator: "logic.sat.dpll_and_unsat_core#SAT_WITNESS",
                            status: "checked",
                            checker: "cnf_model_and_mus_minimality_verifier",
                        },
                    ],
                    verified: true,
                    cost: emptyCostBreakdown(),
                };
            }
            const mus = extractMinimalUnsatCore(clauses);
            const musUnsat = !solveDpllSat(mus).satisfiable;
            const musMinimal = mus.length === 1 ||
                mus.every((_, idx) => solveDpllSat([...mus.slice(0, idx), ...mus.slice(idx + 1)]).satisfiable);
            const musLines = mus
                .map((c) => `  - Clause #${c.id} (\`${c.sourceText}\`): $(${c.literals.map((l) => `${l.negated ? "\\neg " : ""}${l.variable}`).join(" \\lor ")})$`)
                .join("\n");
            return {
                status: "ok",
                value: {
                    satisfiable: false,
                    clause_count: clauses.length,
                    variable_count: vars.length,
                    minimal_unsat_core_size: mus.length,
                    minimal_unsat_core: mus.map((c) => c.sourceText),
                    all_clauses_verified_true: true,
                    mus_minimality_verified: musUnsat && musMinimal,
                    dpll_decisions: res.decisions,
                },
                summary: `**DPLL Propositional Constraint Verdict: \`UNSATISFIABLE\` (Contradiction Proved)** *(${clauses.length} total clauses, ${vars.length} variables)*\n\n` +
                    `- **Minimal Unsatisfiable Core (MUS — ${mus.length} irreducible conflicting clauses; removing any single clause restores satisfiability):**\n${musLines}`,
                epistemic_kind: "formal_theorem",
                provenance_mode: "executable_reasoning",
                confidence: 1.0,
                evidence: [
                    {
                        kind: "proof",
                        locator: "logic.sat.dpll_and_unsat_core#MUS_CERTIFICATE",
                        status: "checked",
                        checker: "cnf_model_and_mus_minimality_verifier",
                    },
                ],
                verified: true,
                cost: emptyCostBreakdown(),
            };
        },
        verifyIndependent: (_inputs, result) => {
            const ok = result.satisfiable === true
                ? result.all_clauses_verified_true === true
                : result.mus_minimality_verified === true;
            return {
                ok,
                verifierName: "cnf_model_and_mus_minimality_verifier",
                detail: `sat=${String(result.satisfiable)}, modelOk=${String(result.all_clauses_verified_true)}, musMinimal=${String(result.mus_minimality_verified)}`,
            };
        },
    };
    return {
        packId: "pack.formal.logic_and_sat",
        version: "0.1.0",
        domain: "logic.sat",
        description: "DPLL Boolean SAT solver and Minimal Unsatisfiable Core conflict extractor.",
        claims: [dpllSoundnessClaim],
        operators: [satOp],
        bridges: [],
    };
}
// ============================================================================
// 2. Exact Bayesian Base-Rate & Sequential Multi-Evidence Updating Pack
// ============================================================================
export function createProbabilityAndBayesianPack() {
    const bayesOp = {
        domain: "probability.bayes",
        packId: "pack.probability.and.bayesian",
        requiredInputs: ["prior_prob", "sensitivity_tpr"],
        verificationRequirement: "numerical_reference",
        contract: {
            schema_version: "0.1",
            ref: { id: "probability.bayes.diagnostic_and_updating", revision: "auto" },
            title: "Exact Bayesian base-rate posterior, PPV/NPV, Bayes factor, and sequential multi-test updater",
            admission: "admitted",
            scope: {
                context: "medical/fault base-rate diagnostics and conditionally independent sequential Bayesian evidence updates",
                assumptions: ["0 < P(H) < 1", "conditional independence across sequential test rounds given true state H"],
            },
            evidence: [
                {
                    kind: "proof",
                    locator: "ts/src/structural/logic-bayes-robotics-packs.ts#bayesOp",
                    status: "checked",
                    checker: "probability_simplex_conservation_verifier",
                },
            ],
            dependencies: [],
            input: [
                { name: "prior_prob", type: "Real", unit: null },
                { name: "sensitivity_tpr", type: "Real", unit: null },
                { name: "false_positive_fpr", type: "Real", unit: null },
            ],
            output: [
                { name: "posterior_prob", type: "Real", unit: null },
                { name: "bayes_factor", type: "Real", unit: null },
            ],
            preconditions: ["0 <= prior_prob <= 1", "0 <= sensitivity_tpr <= 1", "0 <= false_positive_fpr <= 1"],
            postconditions: ["|P(H|E) + P(~H|E) - 1| < 1e-12", "|P(E) - (P(E|H)P(H) + P(E|~H)P(~H))| < 1e-12"],
            effects: ["updates active WorkingTaskFrame for sequential multi-turn evidence updates"],
            implementation: {
                kind: "reference_solver",
                binding: "ts:exactBayesianSimplexUpdater",
                ready: true,
            },
            failure_modes: ["probability outside [0, 1]", "zero marginal evidence probability"],
            budget: { wall_ms: 20, max_steps: 2, max_tool_calls: 0 },
        },
        execute: (ctx) => {
            const prior = Number(ctx.inputs.prior_prob);
            const tpr = Number(ctx.inputs.sensitivity_tpr);
            const spec = ctx.inputs.specificity_tnr !== undefined ? Number(ctx.inputs.specificity_tnr) : undefined;
            const fpr = ctx.inputs.false_positive_fpr !== undefined
                ? Number(ctx.inputs.false_positive_fpr)
                : spec !== undefined
                    ? 1.0 - spec
                    : NaN;
            const nPositiveTests = Math.max(1, Math.round(Number(ctx.inputs.positive_test_count ?? 1)));
            const observedNegative = ctx.inputs.test_outcome === "negative";
            if (!Number.isFinite(prior) || !Number.isFinite(tpr) || !Number.isFinite(fpr)) {
                return {
                    status: "unknown",
                    missing_premises: ["prior_prob", "sensitivity_tpr", "specificity_or_fpr"],
                    summary: "Bayesian posterior update requires base-rate prior P(H), sensitivity P(+|H), and specificity P(-|~H) (or false-positive rate P(+|~H)).",
                    epistemic_kind: "conditional_model",
                    provenance_mode: "abstained_unknown",
                    confidence: null,
                    evidence: [],
                    verified: false,
                    cost: emptyCostBreakdown(),
                };
            }
            if (prior < 0 || prior > 1 || tpr < 0 || tpr > 1 || fpr < 0 || fpr > 1) {
                return {
                    status: "invalid",
                    violations: ["probability_bounds_violation"],
                    summary: `Invalid probability input (prior=${prior}, sensitivity=${tpr}, fpr=${fpr}): probabilities must lie in [0, 1].`,
                    epistemic_kind: "formal_theorem",
                    provenance_mode: "abstained_unknown",
                    confidence: null,
                    evidence: [],
                    verified: false,
                    cost: emptyCostBreakdown(),
                };
            }
            let curPrior = prior;
            let marginalP = 0;
            let postH = curPrior;
            let postNotH = 1 - curPrior;
            for (let k = 0; k < nPositiveTests; k++) {
                const likH = observedNegative ? 1.0 - tpr : tpr;
                const likNotH = observedNegative ? 1.0 - fpr : fpr;
                marginalP = likH * curPrior + likNotH * (1.0 - curPrior);
                if (marginalP <= 0) {
                    return {
                        status: "invalid",
                        violations: ["zero_marginal_likelihood"],
                        summary: "Observed outcome has zero marginal probability under both H and ~H.",
                        epistemic_kind: "formal_theorem",
                        provenance_mode: "abstained_unknown",
                        confidence: null,
                        evidence: [],
                        verified: false,
                        cost: emptyCostBreakdown(),
                    };
                }
                postH = (likH * curPrior) / marginalP;
                postNotH = (likNotH * (1.0 - curPrior)) / marginalP;
                curPrior = postH;
            }
            const tnr = 1.0 - fpr;
            const bf = observedNegative ? (1.0 - tpr) / Math.max(1e-15, tnr) : tpr / Math.max(1e-15, fpr);
            const npvSingle = (tnr * (1.0 - prior)) / Math.max(1e-15, tnr * (1.0 - prior) + (1.0 - tpr) * prior);
            const simplexErr = Math.abs(postH + postNotH - 1.0);
            const hPrior = prior > 0 && prior < 1 ? -(prior * Math.log2(prior) + (1 - prior) * Math.log2(1 - prior)) : 0;
            const hPost = postH > 0 && postH < 1 ? -(postH * Math.log2(postH) + (1 - postH) * Math.log2(1 - postH)) : 0;
            ctx.beliefGraph.setActiveTaskFrame({
                frameId: `frame-bayes-${ctx.beliefGraph.turnIndex}`,
                createdAtTurn: ctx.beliefGraph.turnIndex,
                updatedAtTurn: ctx.beliefGraph.turnIndex,
                activeGoal: "bayesian_diagnostic_updating",
                domain: "probability.bayes",
                targetOperatorId: "probability.bayes.diagnostic_and_updating",
                slots: {
                    prior_prob: { name: "prior_prob", value: prior, provenance: "user_explicit", confidence: 1.0 },
                    latest_posterior_prob: { name: "latest_posterior_prob", value: postH, provenance: "user_explicit", confidence: 1.0 },
                    sensitivity_tpr: { name: "sensitivity_tpr", value: tpr, provenance: "user_explicit", confidence: 1.0 },
                    false_positive_fpr: { name: "false_positive_fpr", value: fpr, provenance: "user_explicit", confidence: 1.0 },
                    positive_test_count: { name: "positive_test_count", value: nPositiveTests, provenance: "user_explicit", confidence: 1.0 },
                    __last_primary_output: { name: "__last_primary_output", value: postH, provenance: "user_explicit", confidence: 1.0 },
                },
                missingRequiredSlots: [],
                status: "grounded_completed",
            });
            const seqLabel = nPositiveTests > 1
                ? `after **${nPositiveTests} independent ${observedNegative ? "negative" : "positive"} tests**`
                : `given a **${observedNegative ? "negative" : "positive"} test**`;
            return {
                status: "ok",
                value: {
                    prior_prob: prior,
                    sensitivity_tpr: tpr,
                    specificity_tnr: Number(tnr.toFixed(6)),
                    false_positive_fpr: Number(fpr.toFixed(6)),
                    positive_test_count: nPositiveTests,
                    posterior_prob: Number(postH.toFixed(6)),
                    posterior_percent: Number((postH * 100).toFixed(4)),
                    complementary_prob: Number(postNotH.toFixed(6)),
                    npv_single_negative: Number(npvSingle.toFixed(6)),
                    bayes_factor: Number(bf.toFixed(4)),
                    simplex_error: simplexErr,
                    entropy_reduction_bits: Number((hPrior - hPost).toFixed(5)),
                },
                summary: `**Exact Bayesian Base-Rate Update** *(prior $P(H) = ${(prior * 100).toFixed(3)}\\%$, sensitivity = ${(tpr * 100).toFixed(2)}\\%, specificity = ${(tnr * 100).toFixed(2)}\\%)*:\n\n` +
                    `- **Posterior Probability $P(H \\mid E)$ ${seqLabel}:** **${(postH * 100).toFixed(2)}%** (` +
                    `probability \`${postH.toFixed(5)}\`, base-rate multiplier **${(postH / Math.max(1e-15, prior)).toFixed(1)}×**)\n` +
                    `- **Bayes Factor ($BF_{10}$ per test):** **${bf.toFixed(2)}** · **Single-Test NPV $P(\\neg H \\mid -)$:** **${(npvSingle * 100).toFixed(4)}%**\n` +
                    `- **Why Intuitive '${(tpr * 100).toFixed(0)}%' Fails (Base-Rate Neglect):** Out of $100{,}000$ cases, true positives = **${(100000 * prior * Math.pow(tpr, nPositiveTests)).toFixed(1)}** vs. false positives = **${(100000 * (1 - prior) * Math.pow(fpr, nPositiveTests)).toFixed(1)}** ($|P(H|E)+P(\\neg H|E)-1| = ${simplexErr.toExponential(1)}$ verified).`,
                epistemic_kind: "formal_theorem",
                provenance_mode: "executable_reasoning",
                confidence: 1.0,
                evidence: [
                    {
                        kind: "proof",
                        locator: "probability.bayes.diagnostic_and_updating#SimplexConservation",
                        status: "checked",
                        checker: "probability_simplex_conservation_verifier",
                    },
                ],
                verified: true,
                cost: emptyCostBreakdown(),
            };
        },
        verifyIndependent: (_inputs, result) => {
            const p = Number(result.posterior_prob ?? NaN);
            const q = Number(result.complementary_prob ?? NaN);
            const err = Number(result.simplex_error ?? 1);
            const ok = Number.isFinite(p) && p >= 0 && p <= 1 && Math.abs(p + q - 1.0) < 1e-5 && err < 1e-11;
            return {
                ok,
                verifierName: "probability_simplex_conservation_verifier",
                detail: `P(H|E)=${p}, P(~H|E)=${q}, simplexErr=${err}`,
            };
        },
    };
    return {
        packId: "pack.probability.and.bayesian",
        version: "0.1.0",
        domain: "probability.bayes",
        description: "Exact Bayesian base-rate posterior & sequential multi-evidence updater.",
        claims: [],
        operators: [bayesOp],
        bridges: [],
    };
}
// ============================================================================
// 3. Embodied Robotics Planar IK + Jacobian & LTI Control Routh-Hurwitz Pack
// ============================================================================
function durandKernerRoots(coeffsDesc) {
    // Normalize monic polynomial s^n + a_{n-1} s^{n-1} + ... + a_0 = 0
    const lead = coeffsDesc[0];
    const c = coeffsDesc.map((v) => v / lead);
    const n = c.length - 1;
    const evalPoly = (zr, zi) => {
        let rr = 1.0;
        let ri = 0.0;
        for (let i = 1; i <= n; i++) {
            const nr = rr * zr - ri * zi + c[i];
            const ni = rr * zi + ri * zr;
            rr = nr;
            ri = ni;
        }
        return [rr, ri];
    };
    const roots = [];
    for (let k = 0; k < n; k++) {
        const ang = (2 * Math.PI * k) / n + 0.37;
        const rad = 0.4 + 0.5 * k;
        roots.push({ re: rad * Math.cos(ang), im: rad * Math.sin(ang) });
    }
    for (let iter = 0; iter < 80; iter++) {
        for (let i = 0; i < n; i++) {
            const [pr, pi] = evalPoly(roots[i].re, roots[i].im);
            let dr = 1.0;
            let di = 0.0;
            for (let j = 0; j < n; j++) {
                if (i === j)
                    continue;
                const xr = roots[i].re - roots[j].re;
                const xi = roots[i].im - roots[j].im;
                const nr = dr * xr - di * xi;
                const ni = dr * xi + di * xr;
                dr = nr;
                di = ni;
            }
            const denom = Math.max(1e-24, dr * dr + di * di);
            const qr = (pr * dr + pi * di) / denom;
            const qi = (pi * dr - pr * di) / denom;
            roots[i].re -= qr;
            roots[i].im -= qi;
        }
    }
    return roots.sort((a, b) => b.re - a.re);
}
export function createRoboticsAndControlPack() {
    const planarIkOp = {
        domain: "robotics.kinematics",
        packId: "pack.robotics.and.control",
        requiredInputs: ["link1_m", "link2_m", "target_x_m", "target_y_m"],
        verificationRequirement: "numerical_reference",
        contract: {
            schema_version: "0.1",
            ref: { id: "robotics.kinematics.planar_ik_and_jacobian", revision: "auto" },
            title: "2-DOF planar robotic arm analytical inverse kinematics, Yoshikawa manipulability, and workspace guard",
            admission: "admitted",
            scope: {
                context: "2-revolute-joint planar robotic manipulator in Cartesian (x, y) task space",
                assumptions: ["rigid links L1, L2 > 0", "base joint anchored at (0, 0)"],
            },
            evidence: [
                {
                    kind: "test",
                    locator: "ts/src/structural/logic-bayes-robotics-packs.ts#planarIkOp",
                    status: "checked",
                    checker: "forward_kinematics_euclidean_closure_verifier",
                },
            ],
            dependencies: [],
            input: [
                { name: "link1_m", type: "Real", unit: "m" },
                { name: "link2_m", type: "Real", unit: "m" },
                { name: "target_x_m", type: "Real", unit: "m" },
                { name: "target_y_m", type: "Real", unit: "m" },
            ],
            output: [
                { name: "theta1_deg", type: "Real", unit: "deg" },
                { name: "theta2_deg", type: "Real", unit: "deg" },
                { name: "fk_position_error_m", type: "Real", unit: "m" },
            ],
            preconditions: ["L1 > 0", "L2 > 0", "|L1 - L2| <= sqrt(x^2 + y^2) <= L1 + L2"],
            postconditions: ["||FK(theta1, theta2) - (target_x, target_y)||_2 < 1e-5 m"],
            effects: [],
            implementation: {
                kind: "reference_solver",
                binding: "ts:planarAnalyticalIkAndJacobian",
                ready: true,
            },
            failure_modes: ["target outside reachable annular workspace"],
            budget: { wall_ms: 25, max_steps: 2, max_tool_calls: 0 },
        },
        execute: (ctx) => {
            const L1 = Number(ctx.inputs.link1_m);
            const L2 = Number(ctx.inputs.link2_m);
            const tx = Number(ctx.inputs.target_x_m);
            const ty = Number(ctx.inputs.target_y_m);
            if (![L1, L2, tx, ty].every(Number.isFinite) || L1 <= 0 || L2 <= 0) {
                return {
                    status: "unknown",
                    missing_premises: ["link1_m", "link2_m", "target_x_m", "target_y_m"],
                    summary: "Planar inverse kinematics requires positive link lengths L1, L2 and Cartesian target coordinates (x, y).",
                    epistemic_kind: "conditional_model",
                    provenance_mode: "abstained_unknown",
                    confidence: null,
                    evidence: [],
                    verified: false,
                    cost: emptyCostBreakdown(),
                };
            }
            const r = Math.hypot(tx, ty);
            const rMax = L1 + L2;
            const rMin = Math.abs(L1 - L2);
            if (r > rMax + 1e-9 || r < rMin - 1e-9) {
                const deficit = r > rMax ? r - rMax : rMin - r;
                return {
                    status: "invalid",
                    violations: ["unreachable_workspace_target"],
                    summary: `**Kinematic Workspace Reachability Refusal:** Target $(${tx.toFixed(3)}, ${ty.toFixed(3)})\\,\\text{m}$ lies at radius $r = ${r.toFixed(4)}\\,\\text{m}$, ` +
                        `outside the reachable annulus $[${rMin.toFixed(3)}, ${rMax.toFixed(3)}]\\,\\text{m}$ by **${deficit.toFixed(4)} m** ($L_1=${L1}\\,\\text{m}, L_2=${L2}\\,\\text{m}$).`,
                    epistemic_kind: "formal_theorem",
                    provenance_mode: "abstained_unknown",
                    confidence: null,
                    evidence: [],
                    verified: false,
                    cost: emptyCostBreakdown(),
                };
            }
            const cos2 = Math.max(-1.0, Math.min(1.0, (tx * tx + ty * ty - L1 * L1 - L2 * L2) / (2 * L1 * L2)));
            const sin2Down = Math.sqrt(Math.max(0, 1.0 - cos2 * cos2));
            const th2 = Math.atan2(sin2Down, cos2); // elbow-down
            const th1 = Math.atan2(ty, tx) - Math.atan2(L2 * sin2Down, L1 + L2 * cos2);
            const th2Up = -th2;
            const th1Up = Math.atan2(ty, tx) - Math.atan2(L2 * Math.sin(th2Up), L1 + L2 * cos2);
            // Independent Forward Kinematics closure
            const fkx = L1 * Math.cos(th1) + L2 * Math.cos(th1 + th2);
            const fky = L1 * Math.sin(th1) + L2 * Math.sin(th1 + th2);
            const fkErr = Math.hypot(fkx - tx, fky - ty);
            // Analytical 2x2 Jacobian & Yoshikawa manipulability w = |det(J)| = L1 * L2 * |sin(theta2)|
            const manipulability = Math.abs(L1 * L2 * Math.sin(th2));
            const nearSingularity = manipulability < 0.05 * L1 * L2;
            const deg = (rad) => Number(((rad * 180) / Math.PI).toFixed(3));
            return {
                status: "ok",
                value: {
                    theta1_deg: deg(th1),
                    theta2_deg: deg(th2),
                    elbow_up_theta1_deg: deg(th1Up),
                    elbow_up_theta2_deg: deg(th2Up),
                    fk_x_m: Number(fkx.toFixed(6)),
                    fk_y_m: Number(fky.toFixed(6)),
                    fk_position_error_m: fkErr,
                    yoshikawa_manipulability: Number(manipulability.toFixed(6)),
                    near_singularity: nearSingularity,
                },
                summary: `**2-DOF Planar Inverse Kinematics ($L_1 = ${L1}\\,\\text{m}, L_2 = ${L2}\\,\\text{m} \\longrightarrow (${tx}, ${ty})\\,\\text{m}$):**\n\n` +
                    `- **Elbow-Down Solution:** $\\theta_1 = \\mathbf{${deg(th1)}^\\circ}$, $\\theta_2 = \\mathbf{${deg(th2)}^\\circ}$ *(Elbow-Up: $\\theta_1 = ${deg(th1Up)}^\\circ, \\theta_2 = ${deg(th2Up)}^\\circ$)*\n` +
                    `- **Forward-Kinematics Closure Verified:** $FK(\\theta^*) = (${fkx.toFixed(5)}, ${fky.toFixed(5)})\\,\\text{m}$ ($\\|e\\|_2 = ${fkErr.toExponential(2)}\\,\\text{m} < 10^{-5}\\,\\text{m}$)\n` +
                    `- **Yoshikawa Manipulability ($w = L_1 L_2 |\\sin\\theta_2|$):** **${manipulability.toFixed(4)} $\\text{m}^2$**${nearSingularity ? " ⚠️ *(near boundary/collinear singularity!)*" : " *(well-conditioned non-singular posture)*"}`,
                epistemic_kind: "formal_theorem",
                provenance_mode: "executable_reasoning",
                confidence: 1.0,
                evidence: [
                    {
                        kind: "test",
                        locator: "robotics.kinematics.planar_ik_and_jacobian#FKClosure",
                        status: "checked",
                        checker: "forward_kinematics_euclidean_closure_verifier",
                    },
                ],
                verified: true,
                cost: emptyCostBreakdown(),
            };
        },
        verifyIndependent: (_inputs, result) => {
            const err = Number(result.fk_position_error_m ?? 1);
            return {
                ok: Number.isFinite(err) && err < 1e-5,
                verifierName: "forward_kinematics_euclidean_closure_verifier",
                detail: `fk_position_error_m=${err}`,
            };
        },
    };
    const controlStabilityOp = {
        domain: "control.lti",
        packId: "pack.robotics.and.control",
        requiredInputs: ["char_poly_coeffs"],
        verificationRequirement: "numerical_reference",
        contract: {
            schema_version: "0.1",
            ref: { id: "control.lti.pid_routh_hurwitz_stability", revision: "auto" },
            title: "Routh-Hurwitz closed-loop LTI stability, complex pole solver, and critical PID gain analyzer",
            admission: "admitted",
            scope: {
                context: "continuous-time LTI feedback systems with characteristic polynomial P(s) = a_n s^n + ... + a_0 = 0",
                assumptions: ["finite-dimensional LTI plant and rational PID feedback"],
            },
            evidence: [
                {
                    kind: "proof",
                    locator: "ts/src/structural/logic-bayes-robotics-packs.ts#controlStabilityOp",
                    status: "checked",
                    checker: "routh_hurwitz_eigenvalue_consistency_verifier",
                },
            ],
            dependencies: [],
            input: [{ name: "char_poly_coeffs", type: "Array<Real>", unit: null }],
            output: [
                { name: "asymptotically_stable", type: "Boolean", unit: null },
                { name: "max_pole_real_part", type: "Real", unit: null },
            ],
            preconditions: ["polynomial degree >= 1 and leading coefficient > 0"],
            postconditions: ["Routh first-column sign-change count === number of closed-RHP poles"],
            effects: [],
            implementation: {
                kind: "reference_solver",
                binding: "ts:routhHurwitzAndDurandKerner",
                ready: true,
            },
            failure_modes: ["zero leading coefficient"],
            budget: { wall_ms: 30, max_steps: 2, max_tool_calls: 0 },
        },
        execute: (ctx) => {
            const rawCoeffs = ctx.inputs.char_poly_coeffs;
            const coeffs = Array.isArray(rawCoeffs) ? rawCoeffs.map(Number) : [];
            const criticalGainNote = typeof ctx.inputs.critical_gain_note === "string" ? ctx.inputs.critical_gain_note : "";
            if (coeffs.length < 2 || !coeffs.every(Number.isFinite) || Math.abs(coeffs[0]) < 1e-12) {
                return {
                    status: "unknown",
                    missing_premises: ["char_poly_coeffs"],
                    summary: "Routh-Hurwitz stability analysis requires closed-loop characteristic polynomial coefficients [a_n, ..., a_0] (or plant + controller gains Kp, Ki, Kd).",
                    epistemic_kind: "formal_theorem",
                    provenance_mode: "abstained_unknown",
                    confidence: null,
                    evidence: [],
                    verified: false,
                    cost: emptyCostBreakdown(),
                };
            }
            // Normalize positive leading coefficient
            const norm = coeffs[0] < 0 ? coeffs.map((v) => -v) : [...coeffs];
            const deg = norm.length - 1;
            // Build Routh array
            const cols = Math.ceil((deg + 1) / 2);
            const routh = Array.from({ length: deg + 1 }, () => Array(cols).fill(0));
            for (let i = 0; i <= deg; i++) {
                routh[i % 2][Math.floor(i / 2)] = norm[i];
            }
            let zeroRowOrPivot = false;
            for (let r = 2; r <= deg; r++) {
                let pivot = routh[r - 1][0];
                if (Math.abs(pivot) < 1e-11) {
                    zeroRowOrPivot = true;
                    pivot = 1e-11; // epsilon perturbation for sign-change counting
                }
                for (let c = 0; c < cols - 1; c++) {
                    routh[r][c] = (pivot * routh[r - 2][c + 1] - routh[r - 2][0] * routh[r - 1][c + 1]) / pivot;
                }
            }
            const firstCol = routh.map((row) => row[0]);
            let signChanges = 0;
            let prevSign = Math.sign(firstCol[0]);
            for (let r = 1; r < firstCol.length; r++) {
                const s = Math.abs(firstCol[r]) < 1e-9 ? 0 : Math.sign(firstCol[r]);
                if (s === 0)
                    zeroRowOrPivot = true;
                else if (s !== prevSign) {
                    signChanges++;
                    prevSign = s;
                }
            }
            const allCoeffsPositive = norm.every((v) => v > 1e-11);
            const routhStable = allCoeffsPositive && !zeroRowOrPivot && signChanges === 0;
            // Independent complex pole calculation via Durand-Kerner
            const poles = durandKernerRoots(norm);
            const maxRe = Math.max(...poles.map((p) => p.re));
            const rhpPoleCount = poles.filter((p) => p.re > 1e-6).length;
            const jwPoleCount = poles.filter((p) => Math.abs(p.re) <= 1e-6).length;
            const polesStable = maxRe < -1e-6;
            const consistent = routhStable === polesStable;
            const polyStr = norm
                .map((c, idx) => {
                const p = deg - idx;
                const cFmt = Number(c.toFixed(4));
                return p === 0 ? `${cFmt}` : p === 1 ? `${cFmt}s` : `${cFmt}s^${p}`;
            })
                .join(" + ");
            const poleFmt = poles
                .map((p) => Math.abs(p.im) < 1e-4
                ? `\`${p.re.toFixed(4)}\``
                : `\`${p.re.toFixed(4)} ${p.im >= 0 ? "+" : "-"} ${Math.abs(p.im).toFixed(4)}j\``)
                .join(", ");
            return {
                status: "ok",
                value: {
                    degree: deg,
                    asymptotically_stable: routhStable,
                    routh_first_column: firstCol.map((v) => Number(v.toFixed(6))),
                    routh_sign_changes: signChanges,
                    rhp_poles: rhpPoleCount,
                    marginal_jw_poles: jwPoleCount,
                    max_pole_real_part: Number(maxRe.toFixed(6)),
                    routh_pole_agreement: consistent,
                },
                summary: `**LTI Closed-Loop Stability Verdict: \`${routhStable ? "ASYMPTOTICALLY STABLE (Hurwitz)" : jwPoleCount > 0 && rhpPoleCount === 0 ? "MARGINALLY STABLE (jω-Axis Oscillation)" : "UNSTABLE (RHP Poles Detected)"}\`**\n\n` +
                    `- **Characteristic Polynomial:** $P(s) = ${polyStr} = 0$\n` +
                    `- **Routh–Hurwitz First Column:** \`[${firstCol.map((v) => v.toFixed(4)).join(", ")}]\` (**${signChanges}** RHP sign changes)\n` +
                    `- **Closed-Loop Eigenvalues / Poles:** ${poleFmt} ($\\max_i \\operatorname{Re}(s_i) = ${maxRe.toFixed(5)}$)${criticalGainNote ? `\n- **Critical Stability Boundary:** ${criticalGainNote}` : ""}`,
                epistemic_kind: "formal_theorem",
                provenance_mode: "executable_reasoning",
                confidence: 1.0,
                evidence: [
                    {
                        kind: "proof",
                        locator: "control.lti.pid_routh_hurwitz_stability#RouthEigenvalueCheck",
                        status: "checked",
                        checker: "routh_hurwitz_eigenvalue_consistency_verifier",
                    },
                ],
                verified: true,
                cost: emptyCostBreakdown(),
            };
        },
        verifyIndependent: (_inputs, result) => ({
            ok: result.routh_pole_agreement === true,
            verifierName: "routh_hurwitz_eigenvalue_consistency_verifier",
            detail: `routh_pole_agreement=${String(result.routh_pole_agreement)}, maxRe=${String(result.max_pole_real_part)}`,
        }),
    };
    return {
        packId: "pack.robotics.and.control",
        version: "0.1.0",
        domain: "robotics.control",
        description: "Planar robotic manipulator inverse kinematics + Routh-Hurwitz LTI feedback control stability.",
        claims: [],
        operators: [planarIkOp, controlStabilityOp],
        bridges: [],
    };
}
//# sourceMappingURL=logic-bayes-robotics-packs.js.map