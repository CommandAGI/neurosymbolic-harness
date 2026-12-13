/**
 * Zero-Dependency Byte-Level BPE Tokenizer for `DICK-NS-LM` (`dick_nslm_tokenizer.json`).
 *
 * Loads the HuggingFace `tokenizers` JSON format exported by `training/train_dick_nslm_gb10.py`
 * and performs exact Byte-Level BPE encoding & decoding directly in TypeScript / Node.
 */
function buildBytesToUnicode() {
    const bs = [];
    for (let i = 33; i <= 126; i++)
        bs.push(i);
    for (let i = 161; i <= 172; i++)
        bs.push(i);
    for (let i = 174; i <= 255; i++)
        bs.push(i);
    const cs = [...bs];
    let n = 0;
    for (let b = 0; b < 256; b++) {
        if (!bs.includes(b)) {
            bs.push(b);
            cs.push(256 + n);
            n++;
        }
    }
    const b2u = new Map();
    const u2b = new Map();
    for (let i = 0; i < bs.length; i++) {
        const ch = String.fromCharCode(cs[i]);
        b2u.set(bs[i], ch);
        u2b.set(ch, bs[i]);
    }
    return { b2u, u2b };
}
const { b2u: BYTE_TO_UNI, u2b: UNI_TO_BYTE } = buildBytesToUnicode();
const PRETOK_RE = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;
export class BpeTokenizer {
    vocab;
    idToToken;
    specialTokens;
    bpeRanks = new Map();
    constructor(json) {
        this.vocab = new Map(Object.entries(json.model.vocab));
        this.idToToken = [];
        for (const [tok, id] of this.vocab.entries()) {
            this.idToToken[id] = tok;
        }
        this.specialTokens = (json.added_tokens ?? [])
            .filter((t) => t.special)
            .map((t) => ({ content: t.content, id: t.id }))
            .sort((a, b) => b.content.length - a.content.length);
        for (const sp of this.specialTokens) {
            this.vocab.set(sp.content, sp.id);
            this.idToToken[sp.id] = sp.content;
        }
        const merges = json.model.merges || [];
        for (let i = 0; i < merges.length; i++) {
            const m = merges[i];
            const key = Array.isArray(m) ? `${m[0]}\u0000${m[1]}` : m.replace(" ", "\u0000");
            this.bpeRanks.set(key, i);
        }
    }
    tokenToId(tok) {
        return this.vocab.get(tok) ?? 0;
    }
    bpe(token) {
        let word = [...token];
        if (word.length <= 1)
            return word;
        while (true) {
            let bestRank = Infinity;
            let bestPair = null;
            for (let i = 0; i < word.length - 1; i++) {
                const rank = this.bpeRanks.get(`${word[i]}\u0000${word[i + 1]}`);
                if (rank !== undefined && rank < bestRank) {
                    bestRank = rank;
                    bestPair = [word[i], word[i + 1]];
                }
            }
            if (!bestPair)
                break;
            const [first, second] = bestPair;
            const merged = [];
            let i = 0;
            while (i < word.length) {
                if (i < word.length - 1 && word[i] === first && word[i + 1] === second) {
                    merged.push(first + second);
                    i += 2;
                }
                else {
                    merged.push(word[i]);
                    i += 1;
                }
            }
            word = merged;
            if (word.length === 1)
                break;
        }
        return word;
    }
    encode(text) {
        const out = [];
        const encoder = new TextEncoder();
        let idx = 0;
        while (idx < text.length) {
            let matchedSpecial = null;
            for (const sp of this.specialTokens) {
                if (text.startsWith(sp.content, idx)) {
                    matchedSpecial = sp;
                    break;
                }
            }
            if (matchedSpecial) {
                out.push(matchedSpecial.id);
                idx += matchedSpecial.content.length;
                continue;
            }
            // Find next special token boundary
            let nextSpecial = text.length;
            for (const sp of this.specialTokens) {
                const pos = text.indexOf(sp.content, idx);
                if (pos >= 0 && pos < nextSpecial)
                    nextSpecial = pos;
            }
            const chunk = text.slice(idx, nextSpecial);
            idx = nextSpecial;
            const pieces = chunk.match(PRETOK_RE) ?? [chunk];
            for (const piece of pieces) {
                const bytes = encoder.encode(piece);
                let uni = "";
                for (let b = 0; b < bytes.length; b++)
                    uni += BYTE_TO_UNI.get(bytes[b]) ?? "";
                for (const sub of this.bpe(uni)) {
                    const tid = this.vocab.get(sub);
                    if (tid !== undefined)
                        out.push(tid);
                }
            }
        }
        return out;
    }
    decode(ids) {
        const specialSet = new Set(this.specialTokens.map((s) => s.id));
        let raw = "";
        for (const id of ids) {
            if (specialSet.has(id))
                continue;
            raw += this.idToToken[id] ?? "";
        }
        const bytes = [];
        for (const ch of raw) {
            const b = UNI_TO_BYTE.get(ch);
            if (b !== undefined)
                bytes.push(b);
        }
        return new TextDecoder("utf-8", { fatal: false }).decode(Uint8Array.from(bytes));
    }
}
//# sourceMappingURL=bpe-tokenizer.js.map