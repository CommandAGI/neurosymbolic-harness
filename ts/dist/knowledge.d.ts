/**
 * Foundational Symbolic Knowledge Base, Compositional Code Synthesizer,
 * Number/String/Logic Primitives, and Syllogism Deduction Engine.
 *
 * 100% local, deterministic, zero external LLM calls — designed so DICK-small/medium/large
 * can answer everyday basic knowledge, synthesize clean code across languages, perform
 * text/number/encoding transformations, and run forward-chaining logical deduction.
 */
import type { ConceptNode, SymbolicResult } from "./cognition.js";
export declare const EXTENDED_CONCEPTS: Array<Omit<ConceptNode, "origin" | "vec">>;
export declare function tryGenerateCode(rawInput: string): SymbolicResult | null;
export declare function tryBasicKnowledgeAndTools(rawInput: string, lookupConcept: (key: string) => ConceptNode | null): SymbolicResult | null;
//# sourceMappingURL=knowledge.d.ts.map