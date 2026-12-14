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
import type { KnowledgePack } from "./four-graphs.js";
interface CnfLiteral {
    variable: string;
    negated: boolean;
}
interface CnfClause {
    id: number;
    sourceText: string;
    literals: CnfLiteral[];
}
/**
 * Parses symbolic propositional constraints (`(A -> B) & (B -> C) & A & !C`,
 * `(P | Q) & (!P | R)`) AND natural-language conditional rules
 * (`if Alice attends then Bob attends; if Bob attends then not Carol attends; Alice attends`)
 * into normalized CNF clauses.
 */
export declare function parseConstraintsToCnf(rawText: string): CnfClause[];
export declare function solveDpllSat(clauses: CnfClause[]): {
    satisfiable: boolean;
    assignment: Record<string, boolean>;
    decisions: number;
};
export declare function createFormalLogicAndSatPack(): KnowledgePack;
export declare function createProbabilityAndBayesianPack(): KnowledgePack;
export declare function createRoboticsAndControlPack(): KnowledgePack;
export {};
//# sourceMappingURL=logic-bayes-robotics-packs.d.ts.map