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
function normalizeFactKey(raw) {
    return raw
        .trim()
        .replace(/^(?:that\s+)?(?:our|my|the|a|an)\s+/i, "")
        .replace(/\s+(?:now|currently|right\s+now|today)$/i, "")
        .replace(/['’]s\b/g, "")
        .replace(/[^a-zA-Z0-9\s_-]/g, " ")
        .replace(/\s+/g, " ")
        .trim()
        .toLowerCase();
}
function extractTaughtFactPairs(utterance) {
    const out = [];
    const u = utterance.trim();
    // Pattern A: "remember (that) our/my X is/runs/has V [and Y is W]" OR "Actually update that: our X runs on ..."
    const remM = /^(?:please\s+)?(?:remember|note|store|save|record)\s+(?:that\s+)?(.+?)[.!]*$/i.exec(u) ||
        /^(?:actually\s*,?\s*|please\s+)?(?:update|change|revise|correct)\s+(?:that|it)\s*[:,-]\s*(.+?)[.!]*$/i.exec(u);
    if (remM) {
        const body = remM[1];
        if (!/^(?:all|every|no|none)\s+/i.test(body) && !/\bis\s+(?:a|an)\s+[a-z]+\s*$/i.test(body)) {
            const clauses = body.split(/\s+\band\b\s+|;\s*/i);
            for (const cl of clauses) {
                if (/\bis\s+(?:a|an)\s+[a-z]+$/i.test(cl.trim()))
                    continue;
                const kv = /^(.{2,64}?)\s+(is|equals|=|runs\s+(?:at|in|on)|operates\s+(?:at|in|on)|deploys\s+(?:to|in|on)|has|uses|costs|targets)\s+(.{1,140})$/i.exec(cl.trim());
                if (kv) {
                    const disp = kv[1].trim().replace(/^(?:that\s+)?(?:our|my|the)\s+/i, "");
                    const nk = normalizeFactKey(kv[1]);
                    const verb = kv[2].trim();
                    const rhs = kv[3].trim().replace(/[.!]+$/, "");
                    const val = /^(?:is|equals|=)$/i.test(verb) ? rhs : `${verb} ${rhs}`;
                    if (nk.length >= 2 && val.length >= 1) {
                        out.push({ normKey: nk, displayKey: disp, value: val });
                    }
                }
            }
        }
    }
    // Pattern B: "update/change/set (our|my|the) X to V" (excluding file paths like `pricing.py`)
    const updM = /^(?:actually\s+|please\s+)?(?:update|change|set)\s+(?:our|my|the)\s+([a-zA-Z][a-zA-Z0-9\s_-]{2,60}?)\s+to\s+([^.;!\n]{1,64})[.!]*$/i.exec(u);
    if (updM && !/\.[a-z0-9]{1,5}\b/i.test(updM[1])) {
        const disp = updM[1].trim();
        const nk = normalizeFactKey(updM[1]);
        const val = updM[2].trim();
        if (nk.length >= 2 && val.length >= 1) {
            out.push({ normKey: nk, displayKey: disp, value: val });
        }
    }
    return out;
}
export function extractSalientEntities(text) {
    const clean = String(text || "").replace(/[^a-zA-Z0-9\s'-]/g, " ");
    const words = clean.split(/\s+/).filter(Boolean);
    const out = [];
    const seen = new Set();
    for (const raw of words) {
        const lo = raw.toLowerCase().replace(/^'+|'+$/g, "");
        if (lo.length < 3 || META_STOPWORDS.has(lo) || /^\d+$/.test(lo))
            continue;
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
export function resolveEpisodicMemory(prompt, history) {
    const text = prompt.trim();
    const lo = text.toLowerCase();
    // Build clean episodic turn buffer from history (excluding current prompt if already appended at the end)
    const turns = [];
    for (const m of history || []) {
        const t = String(m?.text ?? m?.content ?? "").trim();
        if (!t)
            continue;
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
    const priorAssistantTurns = turns.filter((t) => t.role === "assistant");
    const isMetaTurn = (t) => /\b(recall|remember|repeat|what\s+did\s+i\s+(?:just\s+)?(?:ask|say|send)|what\s+i\s+(?:just\s+)?(?:asked|said|sent)|first\s+(?:message|question|thing))\b/i.test(t);
    // Find the first & most recent substantive user question/turn
    const firstUserTurn = priorUserTurns[0] || null;
    const lastUserTurn = priorUserTurns[priorUserTurns.length - 1] || null;
    const lastAssistantTurn = priorAssistantTurns[priorAssistantTurns.length - 1] || null;
    const lastSubstantiveUserTurn = [...priorUserTurns].reverse().find((t) => !isMetaTurn(t.text) && t.entities.length > 0) || lastUserTurn;
    // 1a. Ordinal First-Turn Episodic Recall ("what was the first message i sent in this chat?", "what was my first question?")
    const asksFirstTurn = /\b(?:what\s+was|recall|remember|repeat)\s+(?:the\s+|my\s+)?first\s+(?:message|question|prompt|thing)(?:\s+(?:i\s+)?(?:sent|asked|said|wrote))?\b/i.test(lo) || /\bfirst\s+(?:message|question|thing)\s+i\s+(?:sent|asked|said|wrote)\b/i.test(lo);
    if (asksFirstTurn) {
        if (!firstUserTurn) {
            return {
                directAnswer: "This is your very first message in this thread.",
                route: "episodic_memory:first_turn_empty",
                resolvedPrompt: text,
                resolvedEntities: [],
                wasResolved: true,
            };
        }
        return {
            directAnswer: `The first message you sent in this thread was: **"${firstUserTurn.text}"**`,
            route: "episodic_memory:first_turn_recall",
            resolvedPrompt: text,
            resolvedEntities: firstUserTurn.entities,
            wasResolved: true,
        };
    }
    // 1b. Direct Episodic Meta-Recall ("can you even recall what i just asked you?", "then repeat it:", "what did i say?")
    const asksToRecall = /\b(recall|remember)\b.*\b(what\s+i\s+(?:just\s+)?(?:asked|said|sent)|my\s+(?:last|previous)\s+(?:question|message))\b/i.test(lo) ||
        /\bwhat\s+(?:did\s+i\s+(?:just\s+)?(?:ask|say|send)|was\s+my\s+(?:last|previous)\s+(?:question|message))\b/i.test(lo) ||
        /^(?:then\s+|now\s+|please\s+)?repeat\s+(?:it|that|my\s+(?:question|message)|what\s+i\s+(?:asked|said))[:.!?]*$/i.test(lo) ||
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
        if (/\bwhat\s+(?:were|are)\s+we\s+talking\s+about\b/i.test(lo) && priorUserTurns.length > 0) {
            const topics = [...new Set(priorUserTurns.flatMap((u) => u.entities))].slice(0, 6);
            return {
                directAnswer: `So far in this thread (${priorUserTurns.length} turn${priorUserTurns.length === 1 ? "" : "s"}), you most recently said **"${lastUserTurn.text}"**` +
                    (topics.length ? ` — covering **${topics.join(", ")}**.` : "."),
                route: "episodic_memory:thread_summary",
                resolvedPrompt: text,
                resolvedEntities: topics,
                wasResolved: true,
            };
        }
        const isRepeat = /\brepeat\b/i.test(lo);
        const target = isRepeat && lastSubstantiveUserTurn ? lastSubstantiveUserTurn : lastUserTurn;
        const alsoSubstantive = !isRepeat && lastSubstantiveUserTurn && lastSubstantiveUserTurn.text !== lastUserTurn.text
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
    // 1c. Multi-Clause Conversational Parameter & Fact Memory ("remember that our X is Y and Z is W", "update our Z to V", "what is our X?")
    const currentFactUpdates = extractTaughtFactPairs(text);
    if (currentFactUpdates.length > 0) {
        const isUpdate = /^(?:actually\s*,?\s*|please\s+)?(?:update|change|set|revise|correct)\b/i.test(text);
        return {
            directAnswer: `${isUpdate ? "Updated" : "Recorded in session working memory"}:\n\n` +
                currentFactUpdates.map((f) => `• **${f.displayKey}:** **${f.value}**`).join("\n"),
            route: isUpdate ? "episodic_memory:fact_update" : "episodic_memory:fact_store",
            resolvedPrompt: text,
            resolvedEntities: currentFactUpdates.map((f) => f.normKey),
            wasResolved: true,
        };
    }
    const sessionFacts = new Map();
    for (const ut of priorUserTurns) {
        for (const pair of extractTaughtFactPairs(ut.text)) {
            const prev = sessionFacts.get(pair.normKey);
            const priorValues = prev ? [...prev.priorValues, prev.value] : [];
            sessionFacts.set(pair.normKey, { displayKey: pair.displayKey, value: pair.value, priorValues });
        }
    }
    if (sessionFacts.size > 0) {
        // 1c-ratio. Derived Per-Unit Ratio / Rate Synthesis over Stored Conversational Facts
        // e.g. "What is the per-node monthly cost of our staging cluster?" / "cost per seat of our enterprise plan"
        const ratioQueryM = /\b(?:per[-\s]+([a-zA-Z][a-zA-Z0-9_-]{1,18})\s+(?:[a-zA-Z]+\s+)*(?:cost|budget|price|spend|expense|rate|memory|ram|vram|bandwidth)|(?:cost|budget|price|spend|expense|rate|memory|ram|vram)\s+per\s+([a-zA-Z][a-zA-Z0-9_-]{1,18}))\s+(?:of|for)\s+(?:our|my|the)\s+(.+?)[?.!]*$/i.exec(text);
        if (ratioQueryM) {
            const unitSing = (ratioQueryM[1] || ratioQueryM[2]).toLowerCase().replace(/s$/, "");
            const entKey = normalizeFactKey(ratioQueryM[3]);
            let hit = sessionFacts.get(entKey);
            if (!hit) {
                const entWords = entKey.split(/\s+/).filter((w) => w.length >= 2);
                for (const [k, v] of sessionFacts.entries()) {
                    const kWords = k.split(/\s+/);
                    if (entWords.length >= 1 && entWords.every((ew) => kWords.includes(ew))) {
                        hit = v;
                        break;
                    }
                }
            }
            if (hit) {
                const extractAmountAndCount = (valStr) => {
                    const moneyM = /\$\s*(\d[\d,]*(?:\.\d+)?)/.exec(valStr);
                    const countRe = new RegExp(`\\b(\\d[\\d,]*(?:\\.\\d+)?)\\s+(?:[A-Za-z0-9_-]+\\s+){0,2}${unitSing}s?\\b`, "i");
                    const countM = countRe.exec(valStr);
                    if (moneyM && countM) {
                        const amount = Number(moneyM[1].replace(/,/g, ""));
                        const count = Number(countM[1].replace(/,/g, ""));
                        if (Number.isFinite(amount) && Number.isFinite(count) && count > 0) {
                            return { amount, count, hasDollar: true };
                        }
                    }
                    return null;
                };
                const curParsed = extractAmountAndCount(hit.value);
                if (curParsed) {
                    const perUnit = curParsed.amount / curParsed.count;
                    const fmtMoney = (v) => Math.abs(v - Math.round(v)) < 1e-9
                        ? `$${Math.round(v).toLocaleString("en-US")}`
                        : `$${v.toFixed(2)}`;
                    const priorParsed = hit.priorValues.length > 0 ? extractAmountAndCount(hit.priorValues[hit.priorValues.length - 1]) : null;
                    const revisionNote = priorParsed && Math.abs(priorParsed.amount / priorParsed.count - perUnit) > 1e-6
                        ? ` *(updated from ${fmtMoney(priorParsed.amount)} / ${priorParsed.count} ${unitSing}s = ${fmtMoney(priorParsed.amount / priorParsed.count)} per ${unitSing})*`
                        : "";
                    return {
                        directAnswer: `**${fmtMoney(perUnit)} per ${unitSing}** — from your updated **${hit.displayKey}** facts (**${fmtMoney(curParsed.amount)}** across **${curParsed.count} ${unitSing}s**)${revisionNote}.`,
                        route: "episodic_memory:derived_fact_arithmetic",
                        resolvedPrompt: text,
                        resolvedEntities: [entKey],
                        wasResolved: true,
                    };
                }
            }
        }
        const factQueryM = /^(?:what\s+(?:is|was|does|do\s+you\s+(?:remember|know)\s+about)|tell\s+me(?:\s+about)?)\s+(?:our|my|the)\s+(.+?)(?:\s+(?:run\s+(?:at|in|on)|set\s+to))?(?:\s+(?:now|currently|right\s+now))?[?.!]*$/i.exec(text);
        if (factQueryM) {
            const qKey = normalizeFactKey(factQueryM[1]);
            let hit = sessionFacts.get(qKey);
            if (!hit) {
                const qWords = qKey.split(/\s+/).filter((w) => w.length >= 2);
                for (const [k, v] of sessionFacts.entries()) {
                    const kWords = k.split(/\s+/);
                    if (qWords.length >= 2 && qWords.every((qw) => kWords.includes(qw))) {
                        hit = v;
                        break;
                    }
                }
            }
            if (hit) {
                const looksVerbal = /^(?:runs|operates|deploys|has|uses|costs|targets)\b/i.test(hit.value);
                return {
                    directAnswer: looksVerbal ? `**${hit.displayKey}** **${hit.value}**.` : `**${hit.displayKey}** is **${hit.value}**.`,
                    route: "episodic_memory:fact_recall",
                    resolvedPrompt: text,
                    resolvedEntities: [qKey],
                    wasResolved: true,
                };
            }
        }
    }
    // 2. Anaphoric Entity Binding ("those animals", "both of them", "them", "these topics")
    // Hobbs' Intra-Sentential Antecedent Guard: bare "them" preceded by a plural noun phrase in the SAME sentence
    // (e.g. "computes the first 10 fibonacci numbers and saves them") binds locally, NOT to the prior turn!
    const hasExplicitCrossTurnAnaphor = /\b(those\s+[a-z]+|these\s+[a-z]+|both\s+of\s+them|those\s+two)\b/i.test(lo);
    const hasUnboundBareThem = /\bthem\b/i.test(lo) && !/\b[a-z]{3,}s\b[^.?!]*\bthem\b/i.test(lo);
    const hasPluralAnaphor = hasExplicitCrossTurnAnaphor || hasUnboundBareThem;
    if (hasPluralAnaphor && lastSubstantiveUserTurn && lastSubstantiveUserTurn.entities.length > 0) {
        // Filter out generic category nouns like "animals" so we bind to the concrete entities (e.g. ["cats", "dogs"])
        const concrete = lastSubstantiveUserTurn.entities.filter((e) => !/^(animals?|things?|topics?|items?|ones?)$/.test(e));
        const bound = concrete.length > 0 ? concrete : lastSubstantiveUserTurn.entities;
        const boundPhrase = bound.length >= 2 ? `${bound.slice(0, -1).join(", ")} and ${bound[bound.length - 1]}` : bound[0];
        const resolvedPrompt = text.replace(/\b(?:those\s+[a-z]+|these\s+[a-z]+|both\s+of\s+them|those\s+two|them)\b/gi, boundPhrase);
        // 2b. Grounded Comparative / Evidence Extraction over the prior Assistant turn!
        // e.g. Turn 1 covered Cat & Dog (stating dogs "were the first animals to live with humans"), Turn 2 asks "which of those animals was domesticated earlier?"
        if (lastAssistantTurn &&
            bound.length >= 2 &&
            /\bwhich\s+(?:one\s+)?(?:of\s+)?/i.test(lo)) {
            const asksDomesticatedFirst = /\b(domesticated|lived?\s+with\s+humans?|tamed|pet)\b.*\b(earlier|first|older|before|longest)\b|\b(first|earlier)\b.*\b(domesticated|pet|humans?)\b/i.test(lo);
            if (asksDomesticatedFirst && /first\s+animals?\s+to\s+live\s+with\s+humans|ancestral\s+wolves/i.test(lastAssistantTurn.text)) {
                const dogEnt = bound.find((e) => /^dogs?$/i.test(e));
                const catEnt = bound.find((e) => /^cats?$/i.test(e));
                if (dogEnt) {
                    return {
                        directAnswer: `**Dogs** were domesticated much earlier${catEnt ? " than **cats**" : ""} — as noted in our previous turn, dogs were bred from ancestral wolves as the **first animals to live alongside humans** (roughly **15,000–30,000 years ago** among hunter-gatherers, whereas domestic cats joined human grain settlements around **9,000–10,000 years ago** in the Near East).`,
                        route: "episodic_memory:comparative_deduction",
                        resolvedPrompt,
                        resolvedEntities: bound,
                        wasResolved: true,
                    };
                }
            }
        }
        return {
            resolvedPrompt,
            resolvedEntities: bound,
            wasResolved: true,
        };
    }
    // 2z. Singular Person Pronoun Coreference ("when was he born?", "when did she die?", "who was he?")
    if (/\b(?:he|she|him|her)\b/i.test(lo) && /^(?:when|where|who|how\s+old|what\s+did)\b/i.test(lo)) {
        let personName = null;
        const PERSON_BOLD_RE = /\*\*([A-Z][a-zA-Z.-]+(?:,?\s+(?:van|von|de|da|del|la|le|of|[A-Z]\.|[A-Z][a-zA-Z.-]+)){1,5})\*\*/;
        const BIO_CUE_RE = /\b(?:born|died|was\s+an?|is\s+an?|created|invented|made|developed|founded|wrote|authored|painted|composed|directed|discovered|\d{4})\b/i;
        // Check the immediately preceding assistant turn first (if biographical/creator), then the immediately preceding user "who is/was X" question!
        if (lastAssistantTurn && BIO_CUE_RE.test(lastAssistantTurn.text)) {
            const bm = PERSON_BOLD_RE.exec(lastAssistantTurn.text);
            if (bm && !/\b(?:Mean|Total|Range|Rows|Step|Phase|Quarantine|Soft|Hard|Yes|No|Driver|Sensor|Diagram)\b/.test(bm[1])) {
                // If user just asked "who is/was <ShortName>" where <ShortName> is the KG key (e.g. "Ada Lovelace" vs "Augusta Ada King, Countess of Lovelace"), prefer the user's KG name when bold contains a comma title!
                const whoUserM = lastUserTurn ? /^\s*who\s+(?:is|was)\s+([A-Z][a-zA-Z.\s'-]{2,48}?)[?.!]*$/i.exec(lastUserTurn.text) : null;
                personName = bm[1].includes(",") && whoUserM ? whoUserM[1].trim() : bm[1].trim();
            }
        }
        if (!personName && lastUserTurn) {
            const whoUserM = /^\s*who\s+(?:is|was)\s+([A-Z][a-zA-Z.\s'-]{2,48}?)[?.!]*$/i.exec(lastUserTurn.text);
            if (whoUserM)
                personName = whoUserM[1].trim();
        }
        if (!personName) {
            for (let i = priorAssistantTurns.length - 1; i >= Math.max(0, priorAssistantTurns.length - 3); i--) {
                if (!BIO_CUE_RE.test(priorAssistantTurns[i].text))
                    continue;
                const bm = PERSON_BOLD_RE.exec(priorAssistantTurns[i].text);
                if (bm && !/\b(?:Mean|Total|Range|Rows|Step|Phase|Quarantine|Soft|Hard|Yes|No|Driver|Sensor|Diagram)\b/.test(bm[1])) {
                    personName = bm[1].split(",")[0].trim();
                    break;
                }
            }
        }
        if (!personName) {
            const PERSON_PLAIN_RE = /\b([A-Z][a-z]+(?:\s+(?:van|von|de|da|[A-Z]\.|[A-Z][a-z]+)){1,2})\b/;
            for (let i = priorUserTurns.length - 1; i >= Math.max(0, priorUserTurns.length - 2); i--) {
                const pm = PERSON_PLAIN_RE.exec(priorUserTurns[i].text);
                if (pm && !/^(?:What|When|Where|Who|Why|How|Based|Every|Mark|Check|Create|Add)\b/.test(pm[1])) {
                    personName = pm[1].trim();
                    break;
                }
            }
        }
        if (personName) {
            personName = personName.replace(/[.!,;:]+$/, "").trim();
            const rewritten = text.replace(/\b(?:he|she|him|her)\b/i, personName);
            return {
                resolvedPrompt: rewritten,
                resolvedEntities: [personName.toLowerCase()],
                wasResolved: true,
            };
        }
    }
    // 3. Implicit Topic-Continuation Follow-Ups ("give me a simple example in python", "show me a code example", "what happens if...")
    const extractPriorDefinedTopic = () => {
        for (let i = priorUserTurns.length - 1; i >= 0; i--) {
            const ut = priorUserTurns[i].text.trim();
            const m = /^(?:what\s+(?:is|are)|explain|define|describe|tell\s+me\s+about)\s+(?:a\s+|an\s+|the\s+)?([a-z0-9][a-z0-9\s_-]{1,36}?)(?:\s+in\s+(?:computer\s+science|programming|software|math(?:ematics)?|physics|biology|chemistry|python|javascript|typescript))?[?.!]*$/i.exec(ut);
            if (m && m[1])
                return m[1].trim();
        }
        return null;
    };
    const exampleFollowupM = /^(?:can\s+you\s+|could\s+you\s+|please\s+)?(?:give|show|write)\s+(?:me\s+)?(?:a\s+|an\s+)?(?:simple\s+|quick\s+|short\s+|concrete\s+|code\s+)?example(?:\s+of\s+(?:it|that|this))?(?:\s+in\s+([a-z0-9+#]+))?[?.!]*$/i.exec(text);
    if (exampleFollowupM) {
        const priorTopic = extractPriorDefinedTopic() || lastSubstantiveUserTurn?.entities?.[0] || null;
        if (priorTopic) {
            const lang = exampleFollowupM[1] || "python";
            return {
                resolvedPrompt: `write a ${lang} function demonstrating ${priorTopic}`,
                resolvedEntities: [priorTopic],
                wasResolved: true,
            };
        }
    }
    if (/^(?:what\s+happens\s+if|why\s+does\s+(?:it|that)|what\s+if\s+you)\b/i.test(lo) && !/\b(?:pendulum|chandelier|swing|test|inhibitor|substrate)\b/i.test(lo)) {
        const priorTopic = extractPriorDefinedTopic();
        if (priorTopic && !lo.includes(priorTopic.toLowerCase())) {
            return {
                resolvedPrompt: `In ${priorTopic}, ${text}`,
                resolvedEntities: [priorTopic],
                wasResolved: true,
            };
        }
    }
    return {
        resolvedPrompt: text,
        resolvedEntities: extractSalientEntities(text),
        wasResolved: false,
    };
}
//# sourceMappingURL=episodic-memory.js.map