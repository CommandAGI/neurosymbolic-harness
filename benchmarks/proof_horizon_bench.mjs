#!/usr/bin/env node
/**
 * Reproducible Benchmark:
 *   1. Undiscounted Soft–Hard Proof Planning vs Discounted Q-Learning (gamma=0.90) across horizons H = 9, 18, 36, 72.
 *   2. UnifiedWorkspaceWorld (Slack + GitHub + Cursor) measured p50/p99 step & snapshot/fork latency in microseconds!
 */
import { SoftHardProofPlanner, UnifiedWorkspaceWorld } from "../ts/dist/index.js";

const planner = new SoftHardProofPlanner();
const rows = [];
for (const mult of [1, 2, 4, 8]) {
  const rep = planner.proveWorkflowGoal("Resolve #42 across Cursor, GitHub, and Slack", new UnifiedWorkspaceWorld(), {
    modality: "gui",
    gamma: 0.9,
    horizonMultiplier: mult,
  });
  rows.push({
    horizonSteps: rep.effectiveHorizonSteps,
    compressedLemmas: rep.compressedLemmaSteps,
    discountedQSignal_g09: rep.discountedQSignalAtHorizon,
    proofConfidence: rep.proofUndiscountedConfidence,
    verdict: rep.verdict,
    latencyMs: rep.latencyMs,
  });
}

console.log("=== 1. Undiscounted Proof Planning vs Discounted Q-Learning (gamma=0.90) ===");
console.table(rows);

// 2. Micro-benchmark UnifiedWorkspaceWorld step & snapshot/fork latency (1,000 iterations)
const w = new UnifiedWorkspaceWorld();
const stepUs = [];
const snapUs = [];
for (let i = 0; i < 1000; i++) {
  const t0 = performance.now();
  w.act({ app: "slack", modality: i % 3 === 0 ? "gui" : i % 3 === 1 ? "api" : "mcp", op: "select_channel", args: { channel: "#engineering" } });
  stepUs.push((performance.now() - t0) * 1000);

  const s0 = performance.now();
  w.snapshot();
  snapUs.push((performance.now() - s0) * 1000);
}
stepUs.sort((a, b) => a - b);
snapUs.sort((a, b) => a - b);
const p = (arr, q) => Number(arr[Math.min(arr.length - 1, Math.floor(arr.length * q))].toFixed(2));
const stepsPerSec = Math.round(1e6 / Math.max(0.1, p(stepUs, 0.5)));

console.log("\n=== 2. UnifiedWorkspaceWorld (Slack + GitHub + Cursor) Throughput vs Target ===");
console.log({
  stepP50_us: p(stepUs, 0.5),
  stepP99_us: p(stepUs, 0.99),
  snapshotP50_us: p(snapUs, 0.5),
  snapshotP99_us: p(snapUs, 0.99),
  singleCoreStepsPerSec: stepsPerSec,
  targetStepP50: "<100 us",
  targetSnapshotP50: "<100 us",
  fidelityTier: w.getFidelityMetadata().fidelityTier,
});
