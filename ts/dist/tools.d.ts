/**
 * Unified Resource Tool Registry for `@commandagi/neurosymbolic-harness`.
 *
 * Treats every external resource — ComputaCo VMs/computers, CommandAGI CAD files,
 * simulations, simulated robots, and simulated companies — as uniform, inspectable
 * tool calls that DICK invokes through one ontology rather than bespoke UI chrome.
 */
export type ToolCategory = "compute" | "cad" | "simulation" | "world" | "robotics" | "company" | "audio" | "video" | "studio" | "custom";
export interface ToolDefinition {
    name: string;
    category: ToolCategory;
    description: string;
    parameters: Record<string, {
        type: string;
        description: string;
        required?: boolean;
    }>;
    execute: (args: Record<string, unknown>) => Promise<ToolExecutionResult>;
}
export interface ToolExecutionResult {
    ok: boolean;
    tool: string;
    args: Record<string, unknown>;
    data?: unknown;
    /** Optional base64 PNG screenshot or image returned by the tool (e.g. live VM screen). */
    imageBase64?: string;
    imageMimeType?: string;
    error?: string;
    durationMs: number;
}
export declare class ToolRegistry {
    private readonly _tools;
    register(tool: ToolDefinition): this;
    get(name: string): ToolDefinition | undefined;
    list(): Array<Omit<ToolDefinition, "execute">>;
    call(name: string, args?: Record<string, unknown>): Promise<ToolExecutionResult>;
}
/**
 * Default CommandAGI + ComputaCo resource tool descriptors so DICK exposes one
 * coherent tool ontology across compute VMs, CAD files, simulations, robots, and companies.
 */
export declare function registerCommandAgiResourceStubs(registry: ToolRegistry): ToolRegistry;
//# sourceMappingURL=tools.d.ts.map