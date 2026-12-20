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
export interface KgTripleEdge {
    src: string;
    rel: string;
    dst: string;
    weight: number;
    source: string;
}
export interface KgRuleRow {
    head_rel: string;
    r1: string;
    r2: string;
    pca_conf: number;
    human_readable?: string;
}
export interface KnowledgeGraphAdapter {
    queryTriples(src: string, rel?: string, dst?: string, limit?: number): KgTripleEdge[];
    queryRules?(headRel: string, limit?: number): KgRuleRow[];
}
export interface BeliefJustification {
    kind: "user" | "kg" | "derived_isa" | "derived_rule";
    premiseIds: string[];
    rule?: string;
}
export interface Belief {
    id: string;
    subj: string;
    rel: string;
    obj: string;
    negated: boolean;
    probability: number;
    defeasible: boolean;
    active: boolean;
    source: string;
    justifications: BeliefJustification[];
    retractedReason?: string;
}
export interface ProofPath {
    truth: boolean;
    probability: number;
    steps: string[];
    isExceptionOverride?: boolean;
    specificity: number;
}
export interface ProofResult {
    subj: string;
    rel: string;
    obj: string;
    verdict: "yes" | "no" | "unknown";
    probability: number;
    proofs: ProofPath[];
    overriddenDefaults: ProofPath[];
    explanation: string;
}
export interface BeliefRevisionReport {
    asserted: Belief;
    derived: Belief[];
    retracted: Belief[];
    summary: string;
}
export interface ParsedRelationalQuery {
    kind: "polar" | "open_obj";
    subj: string;
    rel: string;
    altRel?: string;
    obj?: string;
}
export declare class ProbabilisticLogicTMS {
    private readonly beliefs;
    private keyOf;
    getActiveBeliefs(): Belief[];
    exportBeliefs(): Belief[];
    loadBeliefs(list: Belief[] | undefined | null): void;
    /**
     * Assert a belief into the Truth Maintenance System (TMS), perform forward taxonomic
     * propagation (defeasible defaults), detect contradictions, and execute dependency-directed
     * belief revision (retracting invalidated defaults and their downstream consequences!).
     */
    assertBelief(rawSubj: string, rel: string, rawObj: string, options?: {
        negated?: boolean;
        probability?: number;
        defeasible?: boolean;
        source?: string;
        kg?: KnowledgeGraphAdapter | null;
    }): BeliefRevisionReport;
    private retractCascade;
    /**
     * Probabilistic + Defeasible Multi-Hop Backward Chainer over TMS Beliefs + External KG + AMIE Horn Rules.
     */
    prove(rawSubj: string, rel: string, rawObj: string, kg?: KnowledgeGraphAdapter | null): ProofResult;
}
/**
 * Parse natural English polar ("do elephants have trunks?", "can penguins fly?", "are whales fish?")
 * and open relational questions ("what do elephants have?") into formal logic queries.
 */
export declare function parsePolarOrRelationalQuery(text: string): ParsedRelationalQuery | null;
/**
 * Parse natural user belief assertions into TMS triples:
 *   "remember that Tweety is a bird" / "actually Tweety is a penguin" /
 *   "all birds can fly" / "penguins are birds" / "penguins cannot fly"
 */
export declare function parseBeliefAssertion(text: string): {
    subj: string;
    rel: string;
    obj: string;
    negated: boolean;
} | null;
export interface InlineLogicPremiseAndQuery {
    premises: Array<{
        subj: string;
        rel: string;
        obj: string;
        negated: boolean;
        probability: number;
    }>;
    query: NonNullable<ReturnType<typeof parsePolarOrRelationalQuery>>;
}
/**
 * Parse multi-sentence / conditional inline syllogisms & defeasible-logic puzzles in a single turn:
 *   e.g. "Normally birds fly, but penguins are birds that do not fly. If Opus is a penguin, does Opus fly?"
 */
export declare function parseInlineLogicPremisesAndQuery(text: string): InlineLogicPremiseAndQuery | null;
//# sourceMappingURL=logic-tms.d.ts.map