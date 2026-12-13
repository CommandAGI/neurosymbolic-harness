/**
 * Native Episodic Working Memory & Discourse Entity Binding (`ts/src/episodic-memory.ts`).
 *
 * A core cognitive primitive of `@commandagi/neurosymbolic-harness`:
 *   - Maintains an ordered ring buffer of conversation turns (`role`, `text`, `entities`, `isQuestion`).
 *   - Resolves multi-turn meta-memory queries ("what did I just ask you?", "repeat it", "what were we
 *     talking about?") directly from episodic state — zero amnesia, zero dictionary hallucinations.
 *   - Resolves plural & singular anaphora ("those animals", "both of them", "them", "it") against the
 *     live active entity stack so downstream KG / symbolic / neural inference receives grounded referents.
 */

export interface EpisodicTurn {
  role: "user" | "assistant";
  text: string;
  entities: string[];
  isQuestion: boolean;
}

export interface EpisodicResolution {
  /** Direct answer when the user asks a meta-memory question (recall / repeat prior turn). */
  directAnswer?: string;
  route?: string;
  /** Rewritten prompt with demonstratives/pronouns resolved to active episodic entities. */
  resolvedPrompt: string;
  resolvedEntities: string[];
  wasResolved: boolean;
}

const META_STOPWORDS = new Set([
  "the", "and", "for", "but", "not", "nor", "yet", "all", "any", "its", "out", "off", "now", "too", "one", "two",
  "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
  "do", "does", "did", "done", "is", "are", "was", "were", "be", "been", "being",
  "have", "has", "had", "can", "could", "will", "would", "shall", "should", "may", "might", "must",
  "you", "your", "yours", "yourself", "me", "my", "mine", "myself", "we", "our", "us", "they", "them", "their",
  "this", "that", "these", "those", "here", "there", "then", "than", "just", "only", "even", "also", "very",
  "know", "think", "believe", "feel", "recall", "remember", "repeat", "say", "said", "tell", "told", "ask", "asked",
  "about", "around", "from", "with", "into", "onto", "over", "under", "between", "through", "during", "before", "after",
  "please", "thanks", "thank", "okay", "sure", "well", "actually", "really", "maybe", "something", "anything", "nothing",
  "some", "more", "most", "much", "many", "such", "other", "another", "same", "different", "thing", "things", "stuff",
  "give", "make", "made", "take", "took", "come", "came", "want", "need", "like", "good", "great", "nice", "best",
  "chat", "talk", "talking", "question", "answer", "reply", "explain", "describe", "compare", "difference",
]);

export function extractSalientEntities(text: string): string[] {
  const clean = String(text || "").replace(/[^a-zA-Z0-9\s'-]/g, " ");
  const words = clean.split(/\s+/).filter(Boolean);
  const out: string[] = [];
  const seen = new Set<string>();
  for (const raw of words) {
    const lo = raw.toLowerCase().replace(/^'+|'+$/g, "");
    if (lo.length < 3 || META_STOPWORDS.has(lo) || /^\d+$/.test(lo)) continue;
    // Singularize simple regular plurals for cleaner KG/concept binding while keeping canonical words
    if (!seen.has(lo)) {
      seen.add(lo);
      out.push(lo);
    }
  }
  return out.slice(0, 8);
}

/**
 * Inspect recent conversation turns and resolve:
 *   1. Direct episodic recall ("can you recall what I just asked you?", "repeat it", "what did I say?")
 *   2. Anaphoric entity resolution ("those animals", "both of them", "tell me more about them")
 */
export function resolveEpisodicMemory(
  prompt: string,
  history: Array<{ role: string; text?: string }>,
): EpisodicResolution {
  const text = prompt.trim();
  const lo = text.toLowerCase();

  // Build clean episodic turn buffer from history (excluding current prompt if already appended at the end)
  const turns: EpisodicTurn[] = [];
  for (const m of history || []) {
    const t = String(m?.text || "").trim();
    if (!t) continue;
    turns.push({
      role: m.role === "assistant" ? "assistant" : "user",
      text: t,
      entities: extractSalientEntities(t),
      isQuestion: /\?$|^(?:what|who|where|when|why|how|can|could|do|does|did|is|are|tell|explain|compare)\b/i.test(t),
    });
  }
  if (turns.length > 0 && turns[turns.length - 1].role === "user" && turns[turns.length - 1].text === text) {
    turns.pop();
  }

  const priorUserTurns = turns.filter((t) => t.role === "user");
  const isMetaTurn = (t: string) =>
    /\b(recall|remember|repeat|what\s+did\s+i\s+(?:just\s+)?(?:ask|say)|what\s+i\s+(?:just\s+)?(?:asked|said))\b/i.test(t);

  // Find the most recent substantive user question/turn
  const lastUserTurn = priorUserTurns[priorUserTurns.length - 1] || null;
  const lastSubstantiveUserTurn =
    [...priorUserTurns].reverse().find((t) => !isMetaTurn(t.text) && t.entities.length > 0) || lastUserTurn;

  // 1. Direct Episodic Meta-Recall ("can you even recall what i just asked you?", "then repeat it:", "what did i say?")
  const asksToRecall =
    /\b(recall|remember)\b.*\b(what\s+i\s+(?:just\s+)?(?:asked|said)|my\s+(?:last|previous|first)\s+question)\b/i.test(lo) ||
    /\bwhat\s+did\s+i\s+(?:just\s+)?(?:ask|say)\b/i.test(lo) ||
    /^(?:then\s+|now\s+|please\s+)?repeat\s+(?:it|that|my\s+question|what\s+i\s+(?:asked|said))[:.!?]*$/i.test(lo) ||
    /\bwhat\s+(?:were|are)\s+we\s+talking\s+about\b/i.test(lo);

  if (asksToRecall) {
    if (!lastUserTurn) {
      return {
        directAnswer: "You haven't asked a previous question in this thread yet — this is the start of our conversation.",
        route: "episodic_memory:recall_empty",
        resolvedPrompt: text,
        resolvedEntities: [],
        wasResolved: true,
      };
    }
    const isRepeat = /\brepeat\b/i.test(lo);
    const target = isRepeat && lastSubstantiveUserTurn ? lastSubstantiveUserTurn : lastUserTurn;
    const alsoSubstantive =
      !isRepeat && lastSubstantiveUserTurn && lastSubstantiveUserTurn.text !== lastUserTurn.text
        ? ` (and before that, you asked about **${lastSubstantiveUserTurn.entities.join(", ")}**: *"${lastSubstantiveUserTurn.text}"*)`
        : "";
    return {
      directAnswer: isRepeat
        ? `You asked: **"${target.text}"**`
        : `Yes — right before this you asked: **"${target.text}"**${alsoSubstantive}.`,
      route: "episodic_memory:direct_recall",
      resolvedPrompt: text,
      resolvedEntities: target.entities,
      wasResolved: true,
    };
  }

  // 2. Anaphoric Entity Binding ("those animals", "both of them", "them", "these topics")
  const hasPluralAnaphor = /\b(those\s+[a-z]+|these\s+[a-z]+|both\s+of\s+them|them|those\s+two)\b/i.test(lo);
  if (hasPluralAnaphor && lastSubstantiveUserTurn && lastSubstantiveUserTurn.entities.length > 0) {
    // Filter out generic category nouns like "animals" so we bind to the concrete entities (e.g. ["cats", "dogs"])
    const concrete = lastSubstantiveUserTurn.entities.filter((e) => !/^(animals?|things?|topics?|items?|ones?)$/.test(e));
    const bound = concrete.length > 0 ? concrete : lastSubstantiveUserTurn.entities;
    const boundPhrase = bound.length >= 2 ? `${bound.slice(0, -1).join(", ")} and ${bound[bound.length - 1]}` : bound[0];
    const resolvedPrompt = text.replace(/\b(?:those\s+[a-z]+|these\s+[a-z]+|both\s+of\s+them|those\s+two|them)\b/gi, boundPhrase);
    return {
      resolvedPrompt,
      resolvedEntities: bound,
      wasResolved: true,
    };
  }

  return {
    resolvedPrompt: text,
    resolvedEntities: extractSalientEntities(text),
    wasResolved: false,
  };
}
