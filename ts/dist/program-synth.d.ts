/**
 * Fuzzy Symbol-Grounded Compositional Program IR Synthesizer & Wake-Sleep Metacognition.
 *
 * Fixes two critical flaws of closed-set template classifiers:
 *   1. Damerau-Levenshtein Fuzzy Symbol Grounding:
 *        "write a electorn app for notetaking" -> corrects "electorn" => "electron" (transposition dist=1)
 *        and "notetaking" => entity="note", ops=["crud_api", "frontend_ui", "local_persistence"]!
 *   2. Explicit Out-of-Scope Honesty Gate:
 *        NEVER silently force an unknown framework ("brainfuck", "malbolge", "unreal engine", "swiftui")
 *        into a Next.js Hello World! Returns `{ unknownFramework }` so the CognitiveKernel can route
 *        to our trained Neural-Symbolic Generative Decoder or abstain honestly.
 *   3. Real Electron Desktop App IR Compiler (`package.json`, `main.js`, `preload.js`, `renderer/index.html` IPC).
 *   4. Wake-Sleep Metacognitive Strategy Tracker (calibrates strategy success/latency & records verified skills).
 */
export interface FuzzyGroundResult {
    correctedPrompt: string;
    corrections: Array<{
        from: string;
        to: string;
        distance: number;
    }>;
    detectedKnownTarget: string | null;
    detectedUnknownTarget: string | null;
}
/** Optimal String Alignment / Damerau-Levenshtein distance (handles transpositions like electorn <-> electron = 1!). */
export declare function damerauLevenshtein(a: string, b: string): number;
/**
 * Ground misspelled framework/domain tokens ("electorn" -> "electron", "pytroch" -> "pytorch",
 * "notetaking" -> "note taking") and detect unsupported frameworks honestly.
 */
export declare function fuzzyGroundCodingPrompt(prompt: string): FuzzyGroundResult;
/**
 * Compile a complete, genuinely runnable Electron desktop application from a compositional Program IR
 * (`electron` × arbitrary entity × CRUD + local JSON file persistence + search + IPC bridge!).
 */
export declare function synthesizeElectronDesktopApp(prompt: string): {
    entity: string;
    plural: string;
    files: Record<string, string>;
    markdownAnswer: string;
};
export interface StrategyStats {
    calls: number;
    successes: number;
    meanLatencyMs: number;
    lastUsedAt: string;
}
/**
 * Wake-Sleep Metacognitive Strategy Tracker:
 * Records empirical performance across every cognitive subsystem (`logic_tms`, `causal_scm`,
 * `spreading_wsd`, `program_ir`, `rlvr_policy`, `neural_lm`, `cegis_motif`, `kg_lookup`)
 * so the architecture monitors its own reliability and consolidates verified discoveries.
 */
export declare class MetacognitiveTracker {
    private readonly stats;
    record(strategy: string, ok: boolean, latencyMs: number): void;
    snapshot(): Record<string, StrategyStats & {
        successRate: number;
    }>;
}
//# sourceMappingURL=program-synth.d.ts.map