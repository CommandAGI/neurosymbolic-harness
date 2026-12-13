/**
 * Honest Compute, Spectral Effective Rank, FLOPs, Memory & Latency Benchmark.
 * Reports distinct, apples-to-apples quantities:
 *   - Roy-Vetterli spectral effective rank (fine vs coarse)
 *   - Graph node compression ratio (|V_fine| / |V_coarse|)
 *   - Exact counted FLOPs vs dense self-attention reference (2 * |V|^2 * d)
 *   - ANN candidates evaluated vs exhaustive pairs
 *   - Measured memory & end-to-end latency breakdown
 */
import { createVariant, fromImageTensor } from "../ts/dist/index.js";

async function runBench() {
  const h = createVariant("medium", { neural: { dim: 32, rank: 8, hops: 2 } });

  // 1. 16x16 image tensor wall (341 nodes w/ 3-level quadtree)
  const H = 16, W = 16, C = 3;
  const img = new Float32Array(H * W * C).fill(0.08);
  const hot = (11 * W + 13) * C;
  img[hot] = 0.96; img[hot + 1] = 0.15; img[hot + 2] = 0.05;
  const imgG = fromImageTensor({ height: H, width: W, channels: C, data: img, pyramidLevels: 3 });
  const qVec = imgG.getNode("p_13_11").vec;
  const imgDec = await h.decide({ image: { height: H, width: W, channels: C, data: img, pyramidLevels: 3 }, queryEmbedding: qVec });

  // 2. Parsed sentence + 160-node UX graph (triggers multi-probe LSH ANN pruning)
  const uxNodes = Array.from({ length: 160 }, (_, i) => ({
    id: `el_${i}`,
    role: i === 127 ? "button" : i % 3 === 0 ? "textbox" : "button",
    label: i === 127 ? "Deploy Production" : `Control ${i}`,
    bounds: { x: (i % 10) * 120, y: Math.floor(i / 10) * 50, width: 100, height: 36 },
  }));
  const guiDec = await h.decide({ sentence: "Click the Deploy Production button", ux: { nodes: uxNodes } });

  console.log("=== @commandagi/neurosymbolic-harness Honest Compute & Spectral Rank Report ===");
  console.table([
    {
      scenario: "16x16 Image Wall + Query",
      fineNodes: imgDec.telemetry.coarse.fineNodes,
      coarseNodes: imgDec.telemetry.coarse.coarseNodes,
      nodeCompression: `${imgDec.telemetry.coarse.graphNodeCompressionRatio}x`,
      fineSpectralRank: imgDec.telemetry.coarse.fineSpectralEffectiveRank,
      coarseSpectralRank: imgDec.telemetry.coarse.coarseSpectralEffectiveRank,
      totalFlops: imgDec.telemetry.flops.totalFlops,
      denseRefFlops: imgDec.telemetry.flops.denseAttentionReferenceFlops,
      annVsExh: `${imgDec.telemetry.flops.annCandidatesEvaluated}/${imgDec.telemetry.flops.exhaustivePairsWouldBe}`,
      memKB: Number((imgDec.telemetry.fine.estimatedMemoryBytes / 1024).toFixed(1)),
      latencyMs: imgDec.latencyMs,
    },
    {
      scenario: "Sentence + 160-Node UX (ANN)",
      fineNodes: guiDec.telemetry.coarse.fineNodes,
      coarseNodes: guiDec.telemetry.coarse.coarseNodes,
      nodeCompression: `${guiDec.telemetry.coarse.graphNodeCompressionRatio}x`,
      fineSpectralRank: guiDec.telemetry.coarse.fineSpectralEffectiveRank,
      coarseSpectralRank: guiDec.telemetry.coarse.coarseSpectralEffectiveRank,
      totalFlops: guiDec.telemetry.flops.totalFlops,
      denseRefFlops: guiDec.telemetry.flops.denseAttentionReferenceFlops,
      annVsExh: `${guiDec.telemetry.flops.annCandidatesEvaluated}/${guiDec.telemetry.flops.exhaustivePairsWouldBe}`,
      memKB: Number((guiDec.telemetry.fine.estimatedMemoryBytes / 1024).toFixed(1)),
      latencyMs: guiDec.latencyMs,
    },
  ]);
}

runBench();
