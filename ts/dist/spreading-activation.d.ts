/**
 * ACT-R / Collins-Loftus Bidirectional Spreading-Activation Working Memory
 * & Contextual Word-Sense Disambiguation (WSD).
 *
 * Couples symbolic semantic-network spreading activation over the multi-sense KG
 * (`senses` + `triples`) with neural semantic vector resonance (`LearnedTokenEmbeddings`),
 * so ambiguous terms automatically resolve to the contextually active sense:
 *   - After "what is an elephant" -> "what's a trunk" resolves to:
 *       `proboscis / trunk` ("a long flexible snout as of an elephant")
 *   - After "what is a tree"      -> "what's a trunk" resolves to:
 *       `tree trunk / bole` ("the main stem of a tree; usually covered with bark")
 *   - After "what is a car"       -> "what's a trunk" resolves to:
 *       `automobile trunk` ("compartment in an automobile that carries luggage")
 */
import type { LearnedTokenEmbeddings } from "./learned-embeddings.js";
import type { KnowledgeGraphAdapter } from "./logic-tms.js";
export interface WordSenseCandidate {
    synsetId: string;
    lemma: string;
    pos: string;
    gloss: string;
    hypernyms: string;
    holonyms: string;
    contextBag: string;
    senseRank: number;
}
export interface DisambiguatedSenseResult {
    chosen: WordSenseCandidate;
    alternatives: WordSenseCandidate[];
    score: number;
    contextBoost: number;
    activeContextTerms: string[];
    usedContext: boolean;
}
export declare class SpreadingActivationMemory {
    private readonly activations;
    private readonly decay;
    private readonly maxNodes;
    constructor(decay?: number, maxNodes?: number);
    clear(): void;
    exportState(): Array<[string, number]>;
    loadState(entries: Array<[string, number]> | undefined | null): void;
    topActive(k?: number): Array<{
        term: string;
        activation: number;
    }>;
    /**
     * Inject activation from a newly discussed concept/utterance and spread it 1 hop
     * across typed KG relations (`HasA`, `PartOf`, `IsA`, `CapableOf`, `AtLocation`, `UsedFor`).
     */
    activate(terms: string[], kg?: KnowledgeGraphAdapter | null, boost?: number): void;
    /**
     * Contextual Word-Sense Disambiguation (WSD):
     * Ranks ALL candidate WordNet senses for `lemma` by combining:
     *   1. Symbolic Spreading-Activation overlap with active conversational working memory
     *   2. Neural cosine resonance between sense gloss and active context embedding
     *   3. Sense frequency prior (WordNet sense_rank) when no context strongly differentiates
     */
    disambiguate(lemma: string, candidates: WordSenseCandidate[], embeddings?: LearnedTokenEmbeddings | null): DisambiguatedSenseResult | null;
}
//# sourceMappingURL=spreading-activation.d.ts.map