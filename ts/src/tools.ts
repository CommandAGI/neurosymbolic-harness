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
  parameters: Record<string, { type: string; description: string; required?: boolean }>;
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

export class ToolRegistry {
  private readonly _tools = new Map<string, ToolDefinition>();

  register(tool: ToolDefinition): this {
    this._tools.set(tool.name, tool);
    return this;
  }

  get(name: string): ToolDefinition | undefined {
    return this._tools.get(name);
  }

  list(): Array<Omit<ToolDefinition, "execute">> {
    return [...this._tools.values()].map(({ execute: _ignored, ...meta }) => meta);
  }

  async call(name: string, args: Record<string, unknown> = {}): Promise<ToolExecutionResult> {
    const t0 = performance.now();
    const tool = this._tools.get(name);
    if (!tool) {
      return {
        ok: false,
        tool: name,
        args,
        error: `Unknown tool "${name}". Available: ${[...this._tools.keys()].join(", ")}`,
        durationMs: Number((performance.now() - t0).toFixed(2)),
      };
    }
    try {
      const res = await tool.execute(args);
      return {
        ...res,
        tool: name,
        args,
        durationMs: Number((performance.now() - t0).toFixed(2)),
      };
    } catch (err) {
      return {
        ok: false,
        tool: name,
        args,
        error: err instanceof Error ? err.message : String(err),
        durationMs: Number((performance.now() - t0).toFixed(2)),
      };
    }
  }
}

/**
 * Default CommandAGI + ComputaCo resource tool descriptors so DICK exposes one
 * coherent tool ontology across compute VMs, CAD files, simulations, robots, and companies.
 */
export function registerCommandAgiResourceStubs(registry: ToolRegistry): ToolRegistry {
  const unconfigured = (tool: string, resource: string) => async (args: Record<string, unknown>): Promise<ToolExecutionResult> => ({
    ok: false,
    tool,
    args,
    error: `${resource} backend is not attached to this runtime yet. Attach a CommandAGI host adapter to execute \`${tool}\`.`,
    durationMs: 0,
  });

  const defs: Array<Omit<ToolDefinition, "execute"> & { resource: string }> = [
    {
      name: "create_cad_file",
      category: "cad",
      resource: "CommandAGI CAD kernel",
      description: "Create or edit a parametric 3D CAD document (.3d.tsx) in the active CommandAGI workspace.",
      parameters: {
        path: { type: "string", description: "Target .3d.tsx path", required: true },
        spec: { type: "string", description: "Parametric geometry specification", required: true },
      },
    },
    {
      name: "create_simulation",
      category: "simulation",
      resource: "CommandAGI simulation engine",
      description: "Create a physics or multi-agent simulation world.",
      parameters: {
        name: { type: "string", description: "Simulation name", required: true },
        template: { type: "string", description: "Base world template" },
      },
    },
    {
      name: "spawn_sim_robot",
      category: "simulation",
      resource: "CommandAGI simulation engine",
      description: "Spawn an articulated robot embodiment into a running simulation.",
      parameters: {
        simulationId: { type: "string", description: "Target simulation ID", required: true },
        model: { type: "string", description: "Robot embodiment/module name", required: true },
      },
    },
    {
      name: "create_sim_company",
      category: "world",
      resource: "CommandAGI company substrate",
      description: "Create a simulated company/organization with roles and operating home inside a world.",
      parameters: {
        name: { type: "string", description: "Company name", required: true },
        charter: { type: "string", description: "Company operating charter" },
      },
    },
  ];

  for (const d of defs) {
    if (!registry.get(d.name)) {
      registry.register({
        name: d.name,
        category: d.category,
        description: d.description,
        parameters: d.parameters,
        execute: unconfigured(d.name, d.resource),
      });
    }
  }
  return registry;
}
