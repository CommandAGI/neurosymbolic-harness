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
export declare const VARIANT_SPECS: Record<HarnessVariantName, {
    id: string;
    name: string;
    tier: string;
    description: string;
    options: NeurosymbolicHarnessOptions;
}>;
export declare function createVariant(variant: HarnessVariantName, overrides?: Partial<NeurosymbolicHarnessOptions>): NeurosymbolicHarness;
//# sourceMappingURL=variants.d.ts.map