#!/usr/bin/env node
/**
 * DICK Controlled Multi-Architecture, Multi-Scale, Matched-Compute & Continual-Learning
 * Pareto Benchmark Matrix (`benchmarks/pareto_matrix.mjs`).
 *
 * Evaluates all native from-scratch DICK architectural hypotheses (`training/dick_arch_zoo.py`)
 * against `transformer` (dense Llama-3 GQA+RoPE+SwiGLU control) with ZERO external LLMs and
 * ZERO handcrafted heuristics across:
 *   1. Matched-Token, Matched-Parameter, Matched-Training-PFLOP, and Matched-Wall-Clock Perplexity
 *   2. Out-of-Distribution Generalization (`PPL_OOD` on held-out GSM8K/OASST1)
 *   3. Compositional & Algorithmic OOD Extrapolation (`3-hop`, `4-hop`, `4-step var`, `long retention`)
 *   4. Online Continual Learning vs Catastrophic Forgetting (`CL_New %` vs `Forget ΔPPL`)
 *   5. Inference State/KV-Cache Footprint (`State@512 KB`), `FLOPs/tok`, and Latency (`fwd256Ms`)
 *   6. Test-Time Compute Loop Scaling (`k = 1, 2, 3, 4, 6` without retraining)
 *   7. Empirical Power-Law Scaling Exponents (`L(N) ~ N^-alpha`, `L(C) ~ C^-beta`)
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { SoftHardProofPlanner, UnifiedWorkspaceWorld } from "../ts/dist/index.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const artDir = path.resolve(__dirname, "../demo/artifacts");

function readJson(p) {
  return fs.existsSync(p) ? JSON.parse(fs.readFileSync(p, "utf8")) : null;
}

// Interpolate log-perplexity (cross-entropy) along xKey (`trainPetaFlops` or `wallSec`)
function interpPplAt(curve, xKey, targetX) {
  if (!Array.isArray(curve) || curve.length === 0) return null;
  const pts = curve.filter((p) => Number.isFinite(p[xKey]) && Number.isFinite(p.pplId) && p.pplId > 1);
  if (pts.length === 0) return null;
  if (targetX <= pts[0][xKey]) return pts[0].pplId;
  if (targetX >= pts[pts.length - 1][xKey]) return pts[pts.length - 1].pplId;
  for (let i = 0; i < pts.length - 1; i++) {
    const a = pts[i], b = pts[i + 1];
    if (targetX >= a[xKey] && targetX <= b[xKey]) {
      const lxA = Math.log(Math.max(1e-6, a[xKey]));
      const lxB = Math.log(Math.max(1e-6, b[xKey]));
      const lyA = Math.log(Math.log(a.pplId));
      const lyB = Math.log(Math.log(b.pplId));
      const t = lxB > lxA ? (Math.log(targetX) - lxA) / (lxB - lxA) : 0;
      const ce = Math.exp(lyA + t * (lyB - lyA));
      return Number(Math.exp(ce).toFixed(2));
    }
  }
  return pts[pts.length - 1].pplId;
}

// Fit power-law exponent beta in CE(x) = A * x^(-beta) -> log(CE) = log(A) - beta * log(x)
function fitPowerLawExponent(xs, ces) {
  if (xs.length < 2) return null;
  const lxs = xs.map((x) => Math.log(x));
  const lys = ces.map((c) => Math.log(c));
  const mx = lxs.reduce((a, b) => a + b, 0) / lxs.length;
  const my = lys.reduce((a, b) => a + b, 0) / lys.length;
  let num = 0, den = 0;
  for (let i = 0; i < lxs.length; i++) {
    num += (lxs[i] - mx) * (lys[i] - my);
    den += (lxs[i] - mx) ** 2;
  }
  return den > 1e-12 ? Number((-num / den).toFixed(4)) : null;
}

// Collect all sweep results across shards ordered chronologically by `updatedAt`
// (while preserving invalidated `dick_synth` v1 as `dick_synth_v1_neg` for transparent ablation comparison!)
const byKey = new Map();
if (fs.existsSync(artDir)) {
  const loaded = fs
    .readdirSync(artDir)
    .filter((f) => f.startsWith("arch_sweep_") && f.endsWith(".json"))
    .map((fn) => ({ fn, data: readJson(path.join(artDir, fn)) }))
    .filter((x) => x.data && Array.isArray(x.data.results))
    .sort((a, b) => String(a.data.updatedAt || a.fn).localeCompare(String(b.data.updatedAt || b.fn)));

  for (const { fn, data } of loaded) {
    const isNegV1 = fn.includes("negative");
    for (const r of data.results) {
      if (isNegV1 && r.arch !== "dick_synth") continue;
      const archName = isNegV1 ? "dick_synth_v1_neg" : r.arch;
      byKey.set(`${archName}:${r.scale}`, { ...r, arch: archName });
    }
  }
}

const planner = new SoftHardProofPlanner();
const t0 = performance.now();
const mathProof = planner.proveMathGoal("prove there are infinitely many primes");
const osProof = planner.proveWorkflowGoal("resolve incident #42 across cursor, github, and slack", new UnifiedWorkspaceWorld());
const symbolicMs = Number(((performance.now() - t0) / 2).toFixed(3));

console.log("\n=========================================================================================");
console.log("  DICK NATIVE ARCHITECTURE DISCOVERY & MECHANISTIC ABLATION MATRIX (ZERO EXTERNAL LLMs)");
console.log("=========================================================================================\n");
console.log(`Symbolic / Proof Floor (DICK-small / DICK-Proof): 0 neural params · math=${mathProof.verdict} · os=${osProof.verdict} · ${symbolicMs} ms\n`);

const scales = ["tiny", "small", "medium"];
const allResults = [...byKey.values()];

if (allResults.length === 0) {
  const llama = readJson(path.join(artDir, "exp_llama_v1_report.json"));
  if (llama) {
    console.log("Found exp_llama_v1_report.json baseline (awaiting arch_sweep_*.json sync from GB10):");
    console.table([{
      arch: "VanillaLlama (12L dense)",
      paramsM: (llama.params.total / 1e6).toFixed(2),
      valPpl: llama.final.valPpl,
      unseenReason: llama.final.unseenMemoryReasoningPassed,
      tokPerSec: llama.final.tokPerSec,
      fwd256Ms: llama.final.fwd256Ms,
    }]);
  }
  process.exit(0);
}

for (const scale of scales) {
  const group = allResults.filter((r) => r.scale === scale);
  if (group.length === 0) continue;
  const base = byKey.get(`transformer:${scale}`) || group[0];
  const refPflops = base.trainPetaFlops;
  const refWall = base.learningCurve?.[base.learningCurve.length - 1]?.wallSec || 60;

  console.log(`─── SCALE: ${scale.toUpperCase()} (Matched Ref Compute = ${refPflops} PFLOPs | Ref Wall = ${refWall}s) ───`);
  const tableRows = group
    .sort((a, b) => a.finalPplId - b.finalPplId)
    .map((r) => {
      const eff = r.efficiency || {};
      const cl = r.continualLearning || {};
      const rs = r.reasoning || {};
      const pplAtRefFlops = interpPplAt(r.learningCurve, "trainPetaFlops", refPflops);
      const pplAtRefWall = interpPplAt(r.learningCurve, "wallSec", refWall);
      const computeBeta = fitPowerLawExponent(
        (r.learningCurve || []).map((p) => p.trainPetaFlops),
        (r.learningCurve || []).map((p) => Math.log(p.pplId)),
      );
      return {
        arch: r.arch,
        paramsM: Number((eff.totalParams / 1e6).toFixed(2)),
        flopsTokM: Number((eff.flopsPerToken / 1e6).toFixed(1)),
        stateKB: eff.stateCacheKB_T512,
        pplID: r.finalPplId,
        pplAtEqFLOPs: pplAtRefFlops,
        pplAtEqWall: pplAtRefWall,
        pplOOD: r.finalPplOod,
        idReasonPct: Number(((rs.id_mean || 0) * 100).toFixed(1)),
        oodExtrapPct: Number(((rs.ood_mean || 0) * 100).toFixed(1)),
        clNewPct: Number(((cl.newFactAcc || 0) * 100).toFixed(1)),
        forgetPpl: cl.forgettingDeltaPpl,
        tokPerSec: r.trainTokPerSec,
        fwd256Ms: r.fwd256Ms,
        betaC: computeBeta,
      };
    });
  console.table(tableRows);

  // Detailed OOD Compositional Extrapolation Sub-Breakdown
  console.log(`  [ID vs OOD Compositional & Memory Sub-Tasks — ${scale.toUpperCase()}]`);
  console.table(
    group.sort((a, b) => (b.reasoning?.ood_mean || 0) - (a.reasoning?.ood_mean || 0)).map((r) => ({
      arch: r.arch,
      id_hop2: `${((r.reasoning?.id_hop2 || 0) * 100).toFixed(1)}%`,
      ood_hop3: `${((r.reasoning?.ood_hop3 || 0) * 100).toFixed(1)}%`,
      ood_hop4: `${((r.reasoning?.ood_hop4 || 0) * 100).toFixed(1)}%`,
      id_var2: `${((r.reasoning?.id_var2 || 0) * 100).toFixed(1)}%`,
      ood_var4: `${((r.reasoning?.ood_var4 || 0) * 100).toFixed(1)}%`,
      id_mem_short: `${((r.reasoning?.id_mem_short || 0) * 100).toFixed(1)}%`,
      ood_mem_long: `${((r.reasoning?.ood_mem_long || 0) * 100).toFixed(1)}%`,
      ood_mean: `${((r.reasoning?.ood_mean || 0) * 100).toFixed(1)}%`,
    })),
  );
}

// Cross-Scale Parameter Scaling Exponents L(N | D=9.22M iso-tokens) ~ N^(-alpha)
const archSet = [...new Set(allResults.map((r) => r.arch))];
const scalingRows = [];
for (const arch of archSet) {
  const pts = scales.map((sc) => byKey.get(`${arch}:${sc}`)).filter(Boolean);
  if (pts.length >= 2) {
    const isoId = pts.map((p) => (p.learningCurve || []).find((c) => c.step === 1000)?.pplId ?? p.finalPplId);
    const isoOod = pts.map((p) => (p.learningCurve || []).find((c) => c.step === 1000)?.pplOod ?? p.finalPplOod);
    const alphaId = fitPowerLawExponent(
      pts.map((p) => p.efficiency.totalParams),
      isoId.map((v) => Math.log(v)),
    );
    const alphaOod = fitPowerLawExponent(
      pts.map((p) => p.efficiency.totalParams),
      isoOod.map((v) => Math.log(v)),
    );
    scalingRows.push({
      arch,
      scalesMeasured: pts.map((p) => p.scale).join(" -> "),
      paramsRange: `${(pts[0].efficiency.totalParams / 1e6).toFixed(1)}M -> ${(pts[pts.length - 1].efficiency.totalParams / 1e6).toFixed(1)}M`,
      isoTok9M_PplId: isoId.join(" -> "),
      isoTok9M_PplOod: isoOod.join(" -> "),
      oodExtrapTrajectory: pts.map((p) => `${((p.reasoning?.ood_mean || 0) * 100).toFixed(1)}%`).join(" -> "),
      alphaParamId: alphaId,
      alphaParamOod: alphaOod,
    });
  }
}
if (scalingRows.length > 0) {
  console.log("─── ISO-TOKEN (9.22M) CROSS-SCALE PARAMETER SCALING LAWS: CE(N) ~ N^(-alpha) ───");
  console.table(scalingRows.sort((a, b) => (b.alphaParamOod || 0) - (a.alphaParamOod || 0)));
}

// Test-Time Recurrent Loop Scaling
const recurrentRuns = allResults.filter((r) => r.testTimeLoopScaling && Object.keys(r.testTimeLoopScaling).length > 0);
if (recurrentRuns.length > 0) {
  console.log("─── TEST-TIME RECURRENT DEPTH SCALING (ZERO RETRAINING, VARYING LOOPS k) ───");
  const loopRows = [];
  for (const r of recurrentRuns) {
    for (const [k, v] of Object.entries(r.testTimeLoopScaling)) {
      loopRows.push({
        model: `${r.arch}:${r.scale}`,
        trainedDefaultLoops: r.efficiency?.effectiveLayers ? `effL=${r.efficiency.effectiveLayers}` : "",
        loops: k,
        pplId: v.pplId,
        idReasonPct: `${((v.idMean || 0) * 100).toFixed(1)}%`,
        oodExtrapPct: `${((v.oodMean || 0) * 100).toFixed(1)}%`,
        oodHop3Pct: `${((v.oodHop3 || 0) * 100).toFixed(1)}%`,
        fwd256Ms: v.fwd256Ms,
      });
    }
  }
  console.table(loopRows);
}
