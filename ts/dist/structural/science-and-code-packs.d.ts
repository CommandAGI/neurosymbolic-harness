/**
 * Dossier Phase P5 Domain Proving Grounds (`ts/src/structural/science-and-code-packs.ts`):
 *   - `pack.chemistry.and.biology` (`10_DOMAIN_PROVING_GROUNDS.md` §C):
 *       1. `chemistry.reaction.balance_and_conservation`: Exact rational nullspace stoichiometric
 *          matrix solver + IUPAC molar-mass & atom/charge conservation verifier (fail-closed on
 *          impossible transmutations or missing reactant elements).
 *       2. `biology.kinetics.enzyme_and_compartment_dynamics`: Exact Michaelis-Menten / competitive &
 *          noncompetitive inhibition + RK4 substrate conservation AND SIR compartment ODE integrator
 *          with step-by-step population conservation verification.
 *   - `pack.software.ast_and_patch` (`10_DOMAIN_PROVING_GROUNDS.md` §E):
 *       3. `software.patch.synthesize_and_verify`: Differential Python bug-to-fix patch synthesizer
 *          verified inside an isolated `python3 -I` subprocess against independent hidden edge-case
 *          tests (proving the original snippet fails and the repaired snippet passes 100%).
 *   - `pack.scientific.discovery` (`10_DOMAIN_PROVING_GROUNDS.md` §H):
 *       4. `science.experiment.discriminating_design`: Bayesian / Lindley Expected Information Gain
 *          (Shannon/KL bits) discriminating experiment selector across Markov-equivalent causal graphs,
 *          competing physical scaling laws, and biochemical inhibition mechanisms.
 */
import type { KnowledgePack } from "./four-graphs.js";
export interface ParsedSpecies {
    raw: string;
    formula: string;
    atoms: Record<string, number>;
    charge: number;
    molarMassGPerMol: number;
}
export declare function parseChemicalSpecies(rawInput: string): ParsedSpecies | null;
export declare function solveStoichiometricNullspace(reactants: ParsedSpecies[], products: ParsedSpecies[]): {
    ok: boolean;
    reason?: string;
    reactantCoeffs?: number[];
    productCoeffs?: number[];
    elements?: string[];
};
export declare function extractReactionEquationFromPrompt(prompt: string): string | null;
export declare function createChemistryAndBiologyPack(): KnowledgePack;
export declare function createSoftwareAstAndPatchPack(): KnowledgePack;
export declare function createScientificDiscoveryPack(): KnowledgePack;
//# sourceMappingURL=science-and-code-packs.d.ts.map