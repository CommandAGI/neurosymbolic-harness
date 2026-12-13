/**
 * First-Class ComputaCo VM & Environment Client for `@commandagi/neurosymbolic-harness`.
 *
 * Allows DICK / NeurosymbolicHarness to spin up real ComputaCo virtual machines &
 * environments on demand (Lightning Durable Objects or Heavy Containers), observe
 * live UX scenes, run neurosymbolic decisions directly over the live VM's UX graph,
 * step pointer/keyboard actions, render live PNG screenshots, and tear down VMs.
 *
 * API Reference: `https://computaco.ai/v1` (CORS `*`, `Authorization: Bearer <key>`).
 */

import type { UxNodeInput } from "./encoders.js";
import type { NeurosymbolicDecision, NeurosymbolicHarness } from "./harness.js";

export interface ComputaCoClientOptions {
  /** Base API URL (default `"https://computaco.ai"`). */
  baseUrl?: string;
  /** Account API key (`cw_...`). Optional when calling public routes or signing in. */
  apiKey?: string;
  /** Optional custom fetch implementation (defaults to globalThis.fetch). */
  fetchImpl?: typeof fetch;
}

export interface ComputaCoVmSession {
  environmentId: string;
  name: string;
  template: string;
  place: string;
  bootMs?: number;
  agentId: string;
  actorToken: string;
  width: number;
  height: number;
}

export interface ComputaCoSceneElement {
  interaction?: string;
  role?: string;
  label?: string;
  name?: string;
  text?: string;
  value?: string;
  center?: [number, number];
  bounds?: { x: number; y: number; width?: number; height?: number; w?: number; h?: number };
  box?: [number, number, number, number];
  enabled?: boolean;
  focused?: boolean;
}

export interface ComputaCoVmActionResult {
  decision: NeurosymbolicDecision;
  executedActions: Array<Record<string, unknown>>;
  outcomes: Array<Record<string, unknown>>;
  screenshotPng: Uint8Array | null;
  sceneElementCount: number;
}

export class ComputaCoClient {
  readonly baseUrl: string;
  apiKey: string | null;
  private readonly _fetch: typeof fetch;

  constructor(opts: ComputaCoClientOptions = {}) {
    this.baseUrl = (opts.baseUrl ?? "https://computaco.ai").replace(/\/$/, "");
    this.apiKey = opts.apiKey ?? null;
    this._fetch = opts.fetchImpl ?? globalThis.fetch.bind(globalThis);
  }

  private async requestJson<T = any>(
    method: string,
    route: string,
    opts: { token?: string; body?: unknown } = {},
  ): Promise<T> {
    const token = opts.token ?? this.apiKey;
    const headers: Record<string, string> = {};
    if (token) headers.authorization = `Bearer ${token}`;
    if (opts.body !== undefined) headers["content-type"] = "application/json";
    const res = await this._fetch(`${this.baseUrl}/v1${route}`, {
      method,
      headers,
      body: opts.body === undefined ? undefined : JSON.stringify(opts.body),
    });
    if (res.status === 204) return null as T;
    const text = await res.text();
    let parsed: any = null;
    try {
      parsed = text ? JSON.parse(text) : null;
    } catch {
      parsed = { raw: text };
    }
    if (!res.ok) {
      const msg = parsed?.error?.message || parsed?.message || `${method} ${route} failed (${res.status})`;
      throw new Error(msg);
    }
    return parsed as T;
  }

  /** Check API health (public, no auth required). */
  async health(): Promise<{ ok?: boolean; engine?: { build?: string; version?: string } }> {
    return this.requestJson("GET", "/health");
  }

  /** List available ComputaCo VM templates (`GET /v1/templates`). */
  async listTemplates(): Promise<Array<{ id: string; name?: string; description?: string }>> {
    const res = await this.requestJson<{ templates?: Array<{ id: string; name?: string; description?: string }> }>(
      "GET",
      "/templates",
    );
    return res?.templates ?? [];
  }

  /** List running environments for this account (`GET /v1/environments`). */
  async listEnvironments(): Promise<Array<{ id: string; name: string; place?: { id?: string; kind?: string } }>> {
    const res = await this.requestJson<{ environments?: Array<{ id: string; name: string; place?: { id?: string; kind?: string } }> }>(
      "GET",
      "/environments",
    );
    return res?.environments ?? [];
  }

  /**
   * Spin up a live ComputaCo VM/environment on demand and attach an agent with an actor token.
   */
  async spinUpVm(opts: {
    template?: string;
    name?: string;
    seed?: number;
    place?: string;
    width?: number;
    height?: number;
  } = {}): Promise<ComputaCoVmSession> {
    if (!this.apiKey) {
      throw new Error("ComputaCo API key is required to boot a VM. Connect your ComputaCo API key first.");
    }
    const template = opts.template ?? "agent-desktop";
    const name = opts.name ?? `dick-${Date.now().toString(36)}`;
    const bootBody: Record<string, unknown> = { template, seed: opts.seed ?? 1, name };
    if (opts.place) bootBody.place = opts.place;

    const boot = await this.requestJson<any>("POST", "/environments", { body: bootBody });
    const envId = boot.id;
    const agent = await this.requestJson<any>("POST", `/environments/${encodeURIComponent(envId)}/agents`, {
      body: { label: "dick" },
    });

    return {
      environmentId: envId,
      name,
      template,
      place: boot.place?.kind ?? boot.place?.id ?? "lightning",
      bootMs: boot.boot_ms,
      agentId: agent.id,
      actorToken: agent.token,
      width: opts.width ?? 1280,
      height: opts.height ?? 800,
    };
  }

  /** Observe the live VM's UX scene (`GET /scene?elements=1`). */
  async observeScene(vm: ComputaCoVmSession): Promise<{ elements: ComputaCoSceneElement[]; raw: any }> {
    const data = await this.requestJson<any>(
      "GET",
      `/environments/${encodeURIComponent(vm.environmentId)}/agents/${encodeURIComponent(vm.agentId)}/scene?width=${vm.width}&height=${vm.height}&elements=1`,
      { token: vm.actorToken },
    );
    const elements: ComputaCoSceneElement[] = Array.isArray(data?.elements)
      ? data.elements
      : Array.isArray(data?.nodes)
        ? data.nodes
        : [];
    return { elements, raw: data };
  }

  /** Render the live VM screen as PNG bytes (`GET /render`). */
  async renderScreen(vm: ComputaCoVmSession): Promise<Uint8Array> {
    const res = await this._fetch(
      `${this.baseUrl}/v1/environments/${encodeURIComponent(vm.environmentId)}/agents/${encodeURIComponent(vm.agentId)}/render?width=${vm.width}&height=${vm.height}`,
      { headers: { authorization: `Bearer ${vm.actorToken}` } },
    );
    if (!res.ok) throw new Error(`Render failed (${res.status})`);
    return new Uint8Array(await res.arrayBuffer());
  }

  /** Execute concrete pointer/keyboard actions on the live VM (`POST /step`). */
  async stepActions(
    vm: ComputaCoVmSession,
    actions: Array<Record<string, unknown>>,
  ): Promise<{ outcomes: Array<Record<string, unknown>> }> {
    const res = await this.requestJson<any>(
      "POST",
      `/environments/${encodeURIComponent(vm.environmentId)}/agents/${encodeURIComponent(vm.agentId)}/step`,
      { token: vm.actorToken, body: { actions } },
    );
    return { outcomes: Array.isArray(res?.outcomes) ? res.outcomes : [] };
  }

  /** Tear down a running ComputaCo VM (`DELETE /v1/environments/{id}`). */
  async destroyVm(vm: ComputaCoVmSession | string): Promise<void> {
    const id = typeof vm === "string" ? vm : vm.environmentId;
    await this.requestJson("DELETE", `/environments/${encodeURIComponent(id)}`);
  }

  /**
   * Closed-loop neurosymbolic VM execution:
   *   1. Observe live ComputaCo VM scene -> lift into `UxNodeInput[]`
   *   2. Run `harness.decide({ sentence, ux })`
   *   3. Translate neurosymbolic output (`click`, `type`, `key`) into ComputaCo `pointer.v1` / `keyboard.v1` actions
   *   4. Step the live VM and render its updated PNG frame!
   */
  async actWithHarness(
    vm: ComputaCoVmSession,
    harness: NeurosymbolicHarness,
    instruction: string,
  ): Promise<ComputaCoVmActionResult> {
    const scene = await this.observeScene(vm);
    const uxNodes: UxNodeInput[] = scene.elements.map((el, idx) => {
      const cx = el.center ? el.center[0] : el.bounds ? el.bounds.x + (el.bounds.width ?? el.bounds.w ?? 0) / 2 : 0;
      const cy = el.center ? el.center[1] : el.bounds ? el.bounds.y + (el.bounds.height ?? el.bounds.h ?? 0) / 2 : 0;
      const w = el.bounds ? (el.bounds.width ?? el.bounds.w ?? 40) : 40;
      const h = el.bounds ? (el.bounds.height ?? el.bounds.h ?? 24) : 24;
      const rawLabel = el.label ?? el.name ?? el.text ?? el.interaction ?? `el_${idx}`;
      // Enrich launcher labels (e.g. `shell:launch:editor` -> `Text Editor shell:launch:editor`) for clean grounding
      const humanLabel = String(rawLabel)
        .replace(/^shell:launch:editor$/i, "Text Editor")
        .replace(/^shell:launch:terminal$/i, "Terminal")
        .replace(/^shell:launch:browser$/i, "Browser")
        .replace(/^shell:launch:files$/i, "Files")
        .replace(/^shell:launch:/i, "");
      return {
        id: el.interaction ?? `el_${idx}`,
        interaction: el.interaction ?? `el_${idx}`,
        role: el.role ?? (String(el.interaction ?? "").includes("launch") ? "button" : "element"),
        label: humanLabel,
        value: el.value,
        enabled: el.enabled,
        focused: el.focused,
        bounds: { x: cx - w / 2, y: cy - h / 2, width: w, height: h },
      };
    });

    const decision = await harness.decide({
      sentence: instruction,
      ux: { app: vm.template, nodes: uxNodes },
    });

    const executedActions: Array<Record<string, unknown>> = [];
    const out = decision.output;
    if (out?.kind === "action") {
      const p = out.payload as Record<string, any>;
      if (p.kind === "click" && typeof p.x === "number" && typeof p.y === "number") {
        executedActions.push({
          family: "pointer.v1",
          op: "click",
          payload: { x: Math.round(p.x), y: Math.round(p.y), width: vm.width, height: vm.height },
        });
      } else if (p.kind === "type") {
        if (typeof p.x === "number" && typeof p.y === "number") {
          executedActions.push({
            family: "pointer.v1",
            op: "click",
            payload: { x: Math.round(p.x), y: Math.round(p.y), width: vm.width, height: vm.height },
          });
        }
        executedActions.push({
          family: "keyboard.v1",
          op: "type",
          payload: { text: String(p.text ?? "") },
        });
      }
    } else if (/^(?:type|write|enter)\s+["'](.+)["']/i.test(instruction)) {
      const m = /^(?:type|write|enter)\s+["'](.+)["']/i.exec(instruction)!;
      executedActions.push({
        family: "keyboard.v1",
        op: "type",
        payload: { text: m[1] },
      });
    }

    let outcomes: Array<Record<string, unknown>> = [];
    if (executedActions.length > 0) {
      const stepped = await this.stepActions(vm, executedActions);
      outcomes = stepped.outcomes;
    }

    let screenshotPng: Uint8Array | null = null;
    try {
      screenshotPng = await this.renderScreen(vm);
    } catch {
      screenshotPng = null;
    }

    return {
      decision,
      executedActions,
      outcomes,
      screenshotPng,
      sceneElementCount: uxNodes.length,
    };
  }
}
