/**
 * Universal Grounded Uploaded-File & Workspace-Document Analytics & QA Engine
 * (`ts/src/uploaded-file-intelligence.ts`).
 *
 * Pure browser- & Node-compatible TypeScript module (zero external LLMs, zero `node:fs`).
 * Provides deterministic, 100% file-grounded answers when a user uploads or queries:
 *   1. Tabular `.csv` / `.tsv` files (exact column sums, means, extrema, argmax/argmin row queries)
 *   2. Application `.log` files & Python/JS/Rust/Go stack traces (exception, faulting frame, line, fix)
 *   3. Arbitrary `.json` data payloads (schema, record counts, numeric aggregates, key lookup)
 *   4. Reference `.md` / `.txt` / source-code documents (TF-IDF + exact-term passage QA & summarization)
 */
export interface TextFileInput {
    path: string;
    content: string;
}
export interface FileIntelligenceResult {
    handled: boolean;
    route: string;
    answer: string;
    targetFile: string;
}
export declare function analyzeWorkspaceOrUploadedFiles(params: {
    prompt: string;
    newlyUploadedFiles: TextFileInput[];
    workspaceTextFiles?: TextFileInput[];
}): FileIntelligenceResult | null;
//# sourceMappingURL=uploaded-file-intelligence.d.ts.map