/**
 * Typed Symbolic Expression Engine & Slot Template Interpolator.
 *
 * Used for motif guards (e.g., `and(eq(target.attrs.enabled, true), gt(patch.attrs.salience, 0.3))`)
 * and structured output slot filling (`{target.spatial.x}`, `{verb.label}`, `{arg.attrs.text}`).
 * Pure, total, zero-eval, safe inside Cloudflare Workers and untrusted sandboxes.
 */
export type ExprAst = {
    kind: "lit";
    value: unknown;
} | {
    kind: "ref";
    path: string[];
} | {
    kind: "call";
    op: string;
    args: ExprAst[];
} | {
    kind: "list";
    items: ExprAst[];
};
export declare function parseExpr(src: string): ExprAst;
export declare function resolvePath(path: string[], env: Record<string, unknown>): unknown;
export declare function evaluateExpr(astOrSrc: ExprAst | string, env: Record<string, unknown>): unknown;
/**
 * Recursively interpolate `{slot.path}` placeholders inside any output template object/string/array.
 * A string consisting solely of `{path}` preserves the native typed value (number, boolean, object, array).
 */
export declare function fillTemplate(value: unknown, env: Record<string, unknown>): unknown;
//# sourceMappingURL=expr.d.ts.map