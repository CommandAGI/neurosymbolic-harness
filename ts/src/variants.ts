/**
 * Architectural Model-Family Variants (`small` / `medium` / `large`).
 *
 * All three variants share ONE runtime, ONE serialization schema, ONE evaluation suite,
 * and ONE provenance-aware architectural introspection system — making the progression
 * from pure symbolic software to recurrent neurosymbolic world models strictly measurable:
 *
 *   - `small`  (`DICK-small`):  Pure symbolic — deterministic graph matching, compiled guards,
 *                               zero trained neural parameters (`neuralWeight = 0`).
 *   - `medium` (`DICK-medium`): Neurosymbolic — low-rank neural associations, learned prototypes,
 *                               autonomous causal motif induction, continuous readout heads.
 *   - `large`  (`DICK-large`):  Recurrent world-model — persistent multimodal world graph,
 *                               counterfactual dynamics F_theta(G_t, a_t), multi-step beam
 *                               planning, and continual skill consolidation.
 */

import { NeurosymbolicHarness, type NeurosymbolicHarnessOptions } from "./harness.js";

export type HarnessVariantName = "small" | "medium" | "large";

export const VARIANT_SPECS: Record<
  HarnessVariantName,
  {
    id: string;
    name: string;
    tier: string;
    description: string;
    options: NeurosymbolicHarnessOptions;
  }
> = {
  small: {
    id: "dick-small-1.0",
    name: "DICK-small (Symbolic)",
    tier: "symbolic",
    description:
      "Predominantly symbolic architecture: deterministic graph matching, compiled conditional guards, explicit preconditions/effects, zero trained neural weights.",
    options: {
      id: "dick-small-1.0",
      name: "DICK-small (Symbolic)",
      neural: { dim: 32, rank: 4, hops: 0, neuralWeight: 0, assocThreshold: 0.45 },
      confidenceThreshold: 0.45,
      persistentWorld: false,
      defaultHorizon: 1,
      autoInduce: false,
    },
  },
  medium: {
    id: "dick-medium-1.0",
    name: "DICK-medium (Neurosymbolic)",
    tier: "neurosymbolic",
    description:
      "Low-rank neural subsymbolic association over sparse typed graphs + learnable motif prototypes + autonomous causal subgraph induction + continuous readout heads.",
    options: {
      id: "dick-medium-1.0",
      name: "DICK-medium (Neurosymbolic)",
      neural: { dim: 32, rank: 8, hops: 2, neuralWeight: 1.0, assocThreshold: 0.35 },
      confidenceThreshold: 0.45,
      persistentWorld: false,
      defaultHorizon: 1,
      autoInduce: true,
    },
  },
  large: {
    id: "dick-large-1.0",
    name: "DICK-large (Recurrent World-Model)",
    tier: "recurrent-world-model",
    description:
      "Persistent recurrent multimodal world graph + world dynamics F_theta(G_t, a_t) + counterfactual multi-step beam planning + continual causal motif consolidation.",
    options: {
      id: "dick-large-1.0",
      name: "DICK-large (Recurrent World-Model)",
      neural: { dim: 48, rank: 12, hops: 2, neuralWeight: 1.0, assocThreshold: 0.35 },
      confidenceThreshold: 0.45,
      persistentWorld: true,
      defaultHorizon: 4,
      beamWidth: 4,
      autoInduce: true,
    },
  },
};

export function createVariant(
  variant: HarnessVariantName,
  overrides: Partial<NeurosymbolicHarnessOptions> = {},
): NeurosymbolicHarness {
  const spec = VARIANT_SPECS[variant];
  return new NeurosymbolicHarness({
    ...spec.options,
    ...overrides,
    neural: { ...(spec.options.neural ?? {}), ...(overrides.neural ?? {}) },
  });
}
