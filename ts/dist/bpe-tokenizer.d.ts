/**
 * Zero-Dependency Byte-Level BPE Tokenizer for `DICK-NS-LM` (`dick_nslm_tokenizer.json`).
 *
 * Loads the HuggingFace `tokenizers` JSON format exported by `training/train_dick_nslm_gb10.py`
 * and performs exact Byte-Level BPE encoding & decoding directly in TypeScript / Node.
 */
export interface SerializedBpeTokenizer {
    added_tokens?: Array<{
        id: number;
        content: string;
        special?: boolean;
    }>;
    model: {
        vocab: Record<string, number>;
        merges: Array<string | [string, string]>;
    };
}
export declare class BpeTokenizer {
    readonly vocab: Map<string, number>;
    readonly idToToken: string[];
    private readonly specialTokens;
    private readonly bpeRanks;
    constructor(json: SerializedBpeTokenizer);
    tokenToId(tok: string): number;
    private bpe;
    encode(text: string): number[];
    decode(ids: number[]): string;
}
//# sourceMappingURL=bpe-tokenizer.d.ts.map