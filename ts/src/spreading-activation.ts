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

const STOP = new Set([
  "the", "a", "an", "of", "in", "on", "at", "to", "for", "with", "by", "from",
  "as", "is", "are", "was", "were", "be", "been", "that", "this", "it", "and",
  "or", "but", "which", "who", "what", "when", "where", "how", "have", "has",
  "any", "some", "such", "usually", "used", "one", "two", "very", "also",
]);

function contentTokens(text: string): string[] {
  return (text.toLowerCase().match(/[a-z0-9]{2,}/g) ?? []).filter((w) => !STOP.has(w));
}

export class SpreadingActivationMemory {
  private readonly activations = new Map<string, number>();
  private readonly decay: number;
  private readonly maxNodes: number;

  constructor(decay = 0.68, maxNodes = 80) {
    this.decay = decay;
    this.maxNodes = maxNodes;
  }

  clear(): void {
    this.activations.clear();
  }

  exportState(): Array<[string, number]> {
    return [...this.activations.entries()].sort((a, b) => b[1] - a[1]).slice(0, this.maxNodes);
  }

  loadState(entries: Array<[string, number]> | undefined | null): void {
    this.activations.clear();
    if (!Array.isArray(entries)) return;
    for (const [k, v] of entries) {
      if (typeof k === "string" && Number.isFinite(v) && v > 0.02) {
        this.activations.set(k.toLowerCase(), v);
      }
    }
  }

  topActive(k = 12): Array<{ term: string; activation: number }> {
    return [...this.activations.entries()]
      .sort((a, b) => b[1] - a[1])
      .slice(0, k)
      .map(([term, activation]) => ({ term, activation: Number(activation.toFixed(3)) }));
  }

  /**
   * Inject activation from a newly discussed concept/utterance and spread it 1 hop
   * across typed KG relations (`HasA`, `PartOf`, `IsA`, `CapableOf`, `AtLocation`, `UsedFor`).
   */
  activate(terms: string[], kg?: KnowledgeGraphAdapter | null, boost = 1.0): void {
    // Decay existing activations
    for (const [k, v] of [...this.activations.entries()]) {
      const nv = v * this.decay;
      if (nv < 0.04) this.activations.delete(k);
      else this.activations.set(k, nv);
    }

    const cleanSeeds = [...new Set(terms.map((t) => t.trim().toLowerCase()).filter((t) => t.length >= 2 && !STOP.has(t)))];
    for (const seed of cleanSeeds) {
      this.activations.set(seed, Math.min(2.0, (this.activations.get(seed) ?? 0) + boost));
      if (kg) {
        const neighbors = kg.queryTriples(seed, undefined, undefined, 16);
        for (const e of neighbors) {
          if (e.rel === "Antonym" || e.rel.startsWith("Not")) continue;
          const spread = boost * 0.42 * Math.min(1.0, (e.weight || 1.0) / 3.0);
          const cur = this.activations.get(e.dst) ?? 0;
          this.activations.set(e.dst, Math.min(1.5, cur + spread));
        }
      }
    }

    // Prune to top maxNodes
    if (this.activations.size > this.maxNodes) {
      const keep = [...this.activations.entries()].sort((a, b) => b[1] - a[1]).slice(0, this.maxNodes);
      this.activations.clear();
      for (const [k, v] of keep) this.activations.set(k, v);
    }
  }

  /**
   * Contextual Word-Sense Disambiguation (WSD):
   * Ranks ALL candidate WordNet senses for `lemma` by combining:
   *   1. Symbolic Spreading-Activation overlap with active conversational working memory
   *   2. Neural cosine resonance between sense gloss and active context embedding
   *   3. Sense frequency prior (WordNet sense_rank) when no context strongly differentiates
   */
  disambiguate(
    lemma: string,
    candidates: WordSenseCandidate[],
    embeddings?: LearnedTokenEmbeddings | null,
  ): DisambiguatedSenseResult | null {
    if (!candidates.length) return null;
    const cleanLemma = lemma.trim().toLowerCase();
    // Active context excluding the ambiguous target word itself!
    const ctxEntries = [...this.activations.entries()]
      .filter(([k, v]) => k !== cleanLemma && v >= 0.12)
      .sort((a, b) => b[1] - a[1])
      .slice(0, 20);
    const activeContextTerms = ctxEntries.map(([k]) => k);
    const ctxText = activeContextTerms.slice(0, 12).join(" ");

    const scored = candidates.map((s) => {
      const senseBag = new Set(contentTokens(`${s.gloss} ${s.hypernyms} ${s.holonyms} ${s.contextBag}`));
      senseBag.delete(cleanLemma);

      // 1. Symbolic Spreading-Activation Match (checks exact token match + substring stem match in gloss/holonyms)
      let symAct = 0;
      const glossLo = `${s.gloss} ${s.hypernyms} ${s.holonyms} ${s.contextBag}`.toLowerCase();
      for (const [ctxTerm, actVal] of ctxEntries) {
        if (senseBag.has(ctxTerm)) {
          symAct += actVal * 1.4;
        } else if (ctxTerm.length >= 4 && glossLo.includes(ctxTerm)) {
          symAct += actVal * 1.1;
        }
      }
      const symScore = Math.min(1.5, symAct);

      // 2. Neural Embedding Resonance between sense gloss & active context
      let neuScore = 0;
      if (embeddings && ctxText) {
        neuScore = Math.max(0, embeddings.similarity(ctxText, `${s.gloss} ${s.hypernyms} ${s.holonyms}`));
      }

      // 3. Mild noun preference & WordNet sense-rank prior
      const posBonus = s.pos === "n" ? 0.12 : 0.0;
      const rankPrior = 0.22 / Math.sqrt(Math.max(1, s.senseRank));

      const contextBoost = 0.65 * symScore + 0.35 * neuScore;
      const total = contextBoost + posBonus + rankPrior;
      return { sense: s, total, contextBoost };
    });

    scored.sort((a, b) => b.total - a.total);
    const best = scored[0];
    return {
      chosen: best.sense,
      alternatives: scored.slice(1, 4).map((x) => x.sense),
      score: Number(best.total.toFixed(4)),
      contextBoost: Number(best.contextBoost.toFixed(4)),
      activeContextTerms: activeContextTerms.slice(0, 6),
      usedContext: best.contextBoost >= 0.35,
    };
  }
}
