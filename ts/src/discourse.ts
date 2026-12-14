/**
 * Conversational Discourse, Live Fact/Alias Learning & Question Normalizer
 * for `@commandagi/neurosymbolic-harness` / DICK.
 *
 * Solves three fundamental natural-dialogue gaps:
 *   1. Live user teaching in natural prose (NOT just "remember that X is Y"):
 *        - "NN means neural network"
 *        - "CNN stands for convolutional neural network"
 *        - "by TF I mean TensorFlow"
 *        - "X is short for Y" / "define X as Y" / "X refers to Y"
 *      Immediately binds `alias(X) -> Y` in persistent memory AND expands `X -> Y`
 *      on subsequent turns (e.g. "can you make a NN in tensorflow?" -> "can you make a neural network in tensorflow?").
 *   2. Universal indirect & embedded question normalization:
 *        - "do you know what a NN is?" / "do you know what a NN is now?"
 *        - "what does NN stand for?" / "what does NN mean?"
 *        - "can you tell me what X is?" / "how does X work?"
 *   3. Compositional concept comparison parsing:
 *        - "what is the difference between PyTorch and TensorFlow?"
 *        - "compare TCP vs UDP"
 */

export interface LearnedAliasEntry {
  term: string; // normalized lowercase key, e.g. "nn"
  displayTerm: string; // original casing, e.g. "NN"
  expansion: string; // e.g. "neural network"
  definition?: string;
  source: "user-taught" | "mined-acronym";
  learnedAt: string;
}

export interface AcronymRecord {
  acronym: string;
  expansion: string;
  category: string;
  definition: string;
  support?: number;
  source?: string;
}

export interface DiscourseTeachingResult {
  taught: true;
  entry: LearnedAliasEntry;
  reply: string;
}

export interface ParsedQuestion {
  kind: "definition" | "acronym_meaning" | "comparison" | "how_works" | "none";
  topic?: string;
  topicA?: string;
  topicB?: string;
  isConfirmationCheck?: boolean; // e.g. "do you know what a NN is now?"
}

export class DiscourseMemory {
  private readonly userAliases = new Map<string, LearnedAliasEntry>();
  private readonly globalAcronyms = new Map<string, AcronymRecord>();

  constructor(acronyms?: Record<string, AcronymRecord>) {
    if (acronyms) {
      for (const [k, rec] of Object.entries(acronyms)) {
        this.globalAcronyms.set(k.toLowerCase(), rec);
      }
    }
  }

  get acronymCount(): number {
    return this.globalAcronyms.size;
  }

  get userAliasCount(): number {
    return this.userAliases.size;
  }

  loadUserAliases(entries: LearnedAliasEntry[] | Record<string, LearnedAliasEntry> | undefined | null): void {
    if (!entries) return;
    if (Array.isArray(entries)) {
      for (const e of entries) {
        if (e?.term && e?.expansion) this.userAliases.set(e.term.toLowerCase(), e);
      }
    } else if (typeof entries === "object") {
      for (const [k, e] of Object.entries(entries)) {
        if (e?.expansion) {
          this.userAliases.set(k.toLowerCase(), { ...e, term: k.toLowerCase() });
        }
      }
    }
  }

  exportUserAliases(): LearnedAliasEntry[] {
    return [...this.userAliases.values()];
  }

  /** Look up a term in user-taught aliases first (highest priority), then mined global acronyms. */
  lookupAlias(term: string): { displayTerm: string; expansion: string; definition?: string; source: string } | null {
    const k = term.trim().toLowerCase().replace(/^[`"']|[`"']$/g, "");
    if (!k) return null;
    const u = this.userAliases.get(k);
    if (u) {
      return {
        displayTerm: u.displayTerm,
        expansion: u.expansion,
        definition: u.definition,
        source: "user-taught",
      };
    }
    const g = this.globalAcronyms.get(k);
    if (g) {
      return {
        displayTerm: g.acronym,
        expansion: g.expansion,
        definition: g.definition,
        source: g.source || "acronym-kg",
      };
    }
    return null;
  }

  /**
   * Detect natural conversational alias/definition teaching:
   *   "NN means neural network"
   *   "CNN stands for convolutional neural network"
   *   "by TF I mean TensorFlow"
   *   "X is short for Y" / "define X as Y" / "X refers to Y"
   */
  tryLearnFromUtterance(text: string): DiscourseTeachingResult | null {
    const s = text.trim();
    // Never hijack questions ("what does NN mean?", "does X mean Y?")
    if (s.endsWith("?") || /^(what|who|where|when|why|how|does|do|is|are|can|could|would|should)\b/i.test(s)) {
      return null;
    }

    const patterns: Array<{ re: RegExp; termIdx: number; expIdx: number }> = [
      { re: /^([A-Za-z][A-Za-z0-9_+#.-]{0,24})\s+(?:means|stands\s+for|is\s+short\s+for|refers\s+to|is\s+an?\s+(?:acronym|abbreviation)\s+for)\s+(.{2,180})$/i, termIdx: 1, expIdx: 2 },
      { re: /^(?:by|for)\s+([A-Za-z][A-Za-z0-9_+#.-]{0,24}),?\s+i\s+mean\s+(.{2,180})$/i, termIdx: 1, expIdx: 2 },
      { re: /^(?:define|call|set|alias|map)\s+([A-Za-z][A-Za-z0-9_+#.-]{0,24})\s+(?:as|to|=)\s+(.{2,180})$/i, termIdx: 1, expIdx: 2 },
      { re: /^remember\s+(?:that\s+)?([A-Za-z][A-Za-z0-9_+#.-]{0,24})\s+(?:means|stands\s+for|is)\s+(.{2,180})$/i, termIdx: 1, expIdx: 2 },
    ];

    for (const p of patterns) {
      const m = p.re.exec(s);
      if (!m) continue;
      const displayTerm = m[p.termIdx].trim().replace(/^[`"']|[`"']$/g, "");
      const expansion = m[p.expIdx].trim().replace(/[.!]+$/, "").replace(/^[`"']|[`"']$/g, "");
      const key = displayTerm.toLowerCase();
      // Guard against accidental English words ("it means...", "that means...", "this means...")
      if (["it", "that", "this", "which", "what", "he", "she", "they", "life", "love"].includes(key)) {
        continue;
      }
      if (!expansion || expansion.toLowerCase() === key) continue;

      const entry: LearnedAliasEntry = {
        term: key,
        displayTerm,
        expansion,
        source: "user-taught",
        learnedAt: new Date().toISOString(),
      };
      this.userAliases.set(key, entry);
      return {
        taught: true,
        entry,
        reply: `Got it — I've learned that **${displayTerm}** means **${expansion}**. I'll remember and resolve **${displayTerm}** automatically from now on.`,
      };
    }
    return null;
  }

  /**
   * Expand known user-taught aliases and unambiguous ML/CS acronyms inside a prompt so downstream
   * coding RLVR policies and KG lookups understand shorthand naturally!
   * Example: "can you make a NN in tf?" -> "can you make a neural network in tensorflow?"
   */
  expandAliasesInPrompt(text: string): { expanded: string; substitutions: Array<{ from: string; to: string }> } {
    const substitutions: Array<{ from: string; to: string }> = [];
    // Expand user-taught aliases first (case-insensitive whole word)
    let out = text;
    for (const entry of this.userAliases.values()) {
      const esc = entry.term.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
      const re = new RegExp(`(?<![A-Za-z0-9_])${esc}(?![A-Za-z0-9_])`, "gi");
      if (re.test(out) && !out.toLowerCase().includes(entry.expansion.toLowerCase())) {
        out = out.replace(re, entry.expansion);
        substitutions.push({ from: entry.displayTerm, to: entry.expansion });
      }
    }

    // Expand high-confidence ML/CS shorthand when written in ALL-CAPS or clear ML/coding context
    const safeTechnicalShorthands: Array<[RegExp, string, string]> = [
      [/(?<![A-Za-z0-9_])NN(?![A-Za-z0-9_])/g, "NN", "neural network"],
      [/(?<![A-Za-z0-9_])MLP(?![A-Za-z0-9_])/g, "MLP", "multilayer perceptron neural network"],
      [/(?<![A-Za-z0-9_])CNN(?![A-Za-z0-9_])/g, "CNN", "convolutional neural network"],
      [/(?<![A-Za-z0-9_])RNN(?![A-Za-z0-9_])/g, "RNN", "recurrent neural network"],
      [/(?<![A-Za-z0-9_])GNN(?![A-Za-z0-9_])/g, "GNN", "graph neural network"],
      [/(?<![A-Za-z0-9_])TF(?![A-Za-z0-9_])/g, "TF", "tensorflow"],
    ];
    for (const [re, from, to] of safeTechnicalShorthands) {
      if (re.test(out) && !out.toLowerCase().includes(to.toLowerCase())) {
        out = out.replace(re, to);
        substitutions.push({ from, to });
      }
    }
    // Also expand casual lowercase "neural net" -> "neural network" and "in tf" -> "in tensorflow"
    if (/\bneural\s+nets?\b/i.test(out) && !/\bneural\s+networks?\b/i.test(out)) {
      out = out.replace(/\bneural\s+nets?\b/gi, "neural network");
      substitutions.push({ from: "neural net", to: "neural network" });
    }
    if (/\b(in|using|with)\s+tf\b/i.test(out) && !/\btensorflow\b/i.test(out)) {
      out = out.replace(/\b(in|using|with)\s+tf\b/gi, "$1 tensorflow");
      substitutions.push({ from: "tf", to: "tensorflow" });
    }

    return { expanded: out, substitutions };
  }
}

/**
 * Parse natural English questions into clean canonical targets, handling indirect/conversational
 * wrappers like "do you know what a NN is now?", "what does CNN stand for?", and "compare X vs Y".
 */
export function parseNaturalQuestion(text: string): ParsedQuestion {
  const s = text.trim().replace(/[?!.]+$/, "").trim();
  const lo = s.toLowerCase();

  // 1. Comparison: "what is the difference between X and Y", "explain the difference between X and Y", "how does X differ from Y", "compare X and Y", "X vs Y"
  const cmpPatterns = [
    /^(?:(?:can\s+you\s+|could\s+you\s+|please\s+)?(?:explain|describe|tell\s+me|give\s+me)|what(?:'s|\s+is|\s+are))\s+(?:the\s+)?(?:main\s+|key\s+)?differences?\s+between\s+(.+?)\s+(?:and|vs\.?|versus)\s+(.+)$/i,
    /^how\s+(?:does|do)\s+(.+?)\s+differ\s+from\s+(.+)$/i,
    /^(?:(?:can\s+you\s+|please\s+)?(?:compare|contrast)(?:\s+and\s+contrast)?)\s+(.+?)\s+(?:and|with|to|vs\.?|versus)\s+(.+)$/i,
    /^([a-z0-9_+.# -]{2,32})\s+(?:vs\.?|versus)\s+([a-z0-9_+.# -]{2,32})$/i,
  ];
  for (const re of cmpPatterns) {
    const m = re.exec(s);
    if (m) {
      return {
        kind: "comparison",
        topicA: m[1].trim().replace(/^(?:a|an|the)\s+/i, ""),
        topicB: m[2].trim().replace(/^(?:a|an|the)\s+/i, ""),
      };
    }
  }

  // 2. Explicit acronym / meaning question: "what does NN stand for?", "what does NN mean?"
  const meaningM = /^(?:do\s+you\s+know\s+)?what\s+does\s+(?:a\s+|an\s+|the\s+)?(.+?)\s+(?:mean|stand\s+for)(?:\s+now)?$/i.exec(s);
  if (meaningM) {
    return {
      kind: "acronym_meaning",
      topic: meaningM[1].trim(),
      isConfirmationCheck: /\bnow\b/i.test(lo) || /^do\s+you\s+know\b/i.test(lo),
    };
  }

  // 3. Indirect / embedded definition question:
  //    "do you know what a NN is?", "do you know what a NN is now?",
  //    "can you tell me what tensorflow is?", "explain what a neural network is"
  const indirectM =
    /^(?:do\s+you\s+know|can\s+you\s+(?:tell\s+me|explain)|could\s+you\s+(?:tell\s+me|explain)|tell\s+me|explain)\s+(?:what|who)\s+(?:a\s+|an\s+|the\s+)?(.+?)\s+(?:is|are|was|were|means)(?:\s+now)?$/i.exec(
      s,
    );
  if (indirectM) {
    return {
      kind: "definition",
      topic: indirectM[1].trim(),
      isConfirmationCheck: /^do\s+you\s+know\b/i.test(lo) || /\bnow\b/i.test(lo),
    };
  }

  // 4. "do you know about X" / "have you heard of X"
  const knowAboutM = /^(?:do\s+you\s+know\s+(?:about\s+)?|have\s+you\s+heard\s+of\s+)(?:a\s+|an\s+|the\s+)?(.+?)(?:\s+now)?$/i.exec(s);
  if (knowAboutM && !/\bhow\s+to\b/i.test(knowAboutM[1])) {
    return {
      kind: "definition",
      topic: knowAboutM[1].trim(),
      isConfirmationCheck: true,
    };
  }

  // 5. "how does X work" / "explain how X works"
  const howWorksM = /^(?:(?:can\s+you\s+)?(?:explain|describe|tell\s+me)\s+)?how\s+(?:(?:does|do)\s+)?(?:a\s+|an\s+|the\s+)?(.+?)\s+works?$/i.exec(s);
  if (howWorksM) {
    return {
      kind: "how_works",
      topic: howWorksM[1].trim(),
    };
  }

  // 6. Direct definition: "what is X", "define X", "explain X", "tell me about X"
  const directM = /^(?:what\s+is|what's|whats|who\s+is|who\s+was|define|explain|describe|tell\s+me\s+about)\s+(?:a\s+|an\s+|the\s+)?(.+)$/i.exec(s);
  if (directM && directM[1].trim().split(/\s+/).length <= 6) {
    return {
      kind: "definition",
      topic: directM[1].trim(),
    };
  }

  return { kind: "none" };
}

/**
 * Resolve conversational coreference ("it", "that") against the chat's active topic when
 * the user follows up on a previous question (e.g. Turn 1: "what is tensorflow" ->
 * Turn 2: "how does it compare to pytorch?" or "can you make a neural network in it?").
 *
 * Intentionally does NOT rewrite "make it offer..." when a coding project state is already active
 * and the user is mutating that project rather than naming a framework!
 */
export function resolveTopicCoreference(
  text: string,
  activeTopic: string | null | undefined,
  hasActiveProject = false,
): { resolved: string; replaced: boolean } {
  const topic = String(activeTopic || "").trim();
  if (!topic) return { resolved: text, replaced: false };
  const s = text.trim();

  // 1. "how does it compare to Y?" / "compare it to Y" / "compare it with Y"
  const cmpIt = /^(?:how\s+does\s+|can\s+you\s+)?(?:compare\s+it\s+(?:to|with|against|vs\.?)|it\s+compare\s+(?:to|with))\s+(.+?)\??$/i.exec(s);
  if (cmpIt) {
    return { resolved: `compare ${topic} vs ${cmpIt[1].trim()}`, replaced: true };
  }
  const howCmp = /^how\s+does\s+it\s+compare\s+(?:to|with)\s+(.+?)\??$/i.exec(s);
  if (howCmp) {
    return { resolved: `compare ${topic} vs ${howCmp[1].trim()}`, replaced: true };
  }

  // 2. "how does it work?" / "explain how it works"
  if (/^(?:explain\s+)?how\s+does\s+it\s+work\??$/i.test(s) || /^explain\s+how\s+it\s+works\??$/i.test(s)) {
    return { resolved: `how does ${topic} work`, replaced: true };
  }

  // 3. "can you make/build/write a <X> in it?" / "using it" (when topic is a framework/language like TensorFlow/PyTorch/Rust!)
  if (!hasActiveProject && /\b(in|using|with)\s+it\b/i.test(s)) {
    return { resolved: s.replace(/\b(in|using|with)\s+it\b/gi, `$1 ${topic}`), replaced: true };
  }

  return { resolved: text, replaced: false };
}
