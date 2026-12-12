/**
 * Effective-Rank Compression & Latency Benchmark for @commandagi/neurosymbolic-harness.
 * Demonstrates how sparse typed graphs + motif coarsening reduce O(N^2) dense attention
 * to sub-millisecond low-rank inference across image walls, saccade graphs, tokens, and parse trees.
 */
import { NeurosymbolicHarness, fromImageTensor } from "../ts/dist/index.js";

async function runBench() {
  const h = new NeurosymbolicHarness({ neural: { dim: 32, rank: 8, hops: 2 } });

  // 1. 16x16 image tensor wall (256 fine patches + quadtree pyramid = 341 nodes -> N^2 = 116,281 dense pairs!)
  const H = 16, W = 16, C = 3;
  const img = new Float32Array(H * W * C).fill(0.08);
  const hot = (11 * W + 13) * C;
  img[hot] = 0.96; img[hot + 1] = 0.15; img[hot + 2] = 0.05;
  const imgG = fromImageTensor({ height: H, width: W, channels: C, data: img, pyramidLevels: 3 });
  const qVec = imgG.getNode("p_13_11").vec;

  const t0 = performance.now();
  const imgDec = await h.decide({ image: { height: H, width: W, channels: C, data: img, pyramidLevels: 3 }, queryEmbedding: qVec });
  const t1 = performance.now();

  // 2. Formally parsed sentence + 40-node GUI UX graph
  const uxNodes = Array.from({ length: 40 }, (_, i) => ({
    id: `el_${i}`,
    role: i === 27 ? "button" : i % 3 === 0 ? "textbox" : "button",
    label: i === 27 ? "Deploy Production" : `Control ${i}`,
    bounds: { x: (i % 8) * 140, y: Math.floor(i / 8) * 60, width: 120, height: 40 },
  }));
  const t2 = performance.now();
  const guiDec = await h.decide({ sentence: "Click the Deploy Production button", ux: { nodes: uxNodes } });
  const t3 = performance.now();

  console.log("=== @commandagi/neurosymbolic-harness Rank & Latency Benchmark ===");
  console.table([
    {
      scenario: "16x16 Image Tensor Wall + Query",
      fineNodes: imgDec.telemetry.fine.nodeCount,
      densePairs_N2: imgDec.telemetry.fine.densePairs,
      sparseEdges: imgDec.telemetry.fine.edgeCount,
      coarseSupernodes: imgDec.telemetry.coarse.coarseNodes,
      effectiveRankReduction: `${imgDec.telemetry.coarse.effectiveRankReduction}x`,
      latencyMs: Number((t1 - t0).toFixed(2)),
      output: `${imgDec.output?.kind}:${imgDec.output?.payload?.kind ?? ""}`,
    },
    {
      scenario: "Parsed Sentence + 40-Node UX Graph",
      fineNodes: guiDec.telemetry.fine.nodeCount,
      densePairs_N2: guiDec.telemetry.fine.densePairs,
      sparseEdges: guiDec.telemetry.fine.edgeCount,
      coarseSupernodes: guiDec.telemetry.coarse.coarseNodes,
      effectiveRankReduction: `${guiDec.telemetry.coarse.effectiveRankReduction}x`,
      latencyMs: Number((t3 - t2).toFixed(2)),
      output: `${guiDec.output?.kind}:${guiDec.output?.payload?.kind ?? ""}`,
    },
  ]);
}

runBench();
