import { describe, it } from "node:test";
import assert from "node:assert/strict";
import {
  NeurosymbolicHarness,
  OmniGraph,
  createVariant,
  fromImageTensor,
  fromParseTree,
  fromSaccadeGraph,
  fromTokenString,
  fromUxGraph,
  inspectArchitecture,
  materializeToPython,
  materializeToTypeScript,
  parseSentenceToTree,
  WorkingMemory,
  ConceptGraph,
  analyzeUploadedFiles,
  ComputaCoClient,
} from "../dist/index.js";

describe("Unified Omni-Modal NeurosymbolicHarness (TypeScript)", () => {
  it("handles a solid wall of image tensors: active-vision saccade AND query localization", async () => {
    // 8x8 RGB wall with a bright target square at (6, 2)
    const H = 8;
    const W = 8;
    const C = 3;
    const pixels = new Float32Array(H * W * C).fill(0.05);
    const targetIdx = (2 * W + 6) * C;
    pixels[targetIdx] = 0.95;
    pixels[targetIdx + 1] = 0.2;
    pixels[targetIdx + 2] = 0.1;

    const imgGraph = fromImageTensor({ height: H, width: W, channels: C, data: pixels, patchSize: 1, pyramidLevels: 2 });
    const stats = imgGraph.effectiveRankStats();
    assert.ok(stats.nodeCount > 64, "includes quadtree pyramid super-regions");
    assert.ok(stats.sparseEdgeReduction > 10, `expected >10x sparse edge reduction, got ${stats.sparseEdgeReduction}`);
    assert.ok(stats.spectralEffectiveRank >= 1, `expected valid spectral effective rank, got ${stats.spectralEffectiveRank}`);

    // 1. Pure vision input with no query -> active-vision saccade toward most salient patch
    const h = new NeurosymbolicHarness();
    const sacDec = await h.decide({ image: { height: H, width: W, channels: C, data: pixels, pyramidLevels: 1 } });
    assert.equal(sacDec.source, "neurosymbolic");
    assert.equal(sacDec.output?.kind, "saccade");
    assert.ok(sacDec.telemetry.coarse.graphNodeCompressionRatio > 1);
    assert.ok(sacDec.telemetry.flops.totalFlops > 0);
    assert.ok(sacDec.telemetry.flops.totalFlops < sacDec.telemetry.flops.denseAttentionReferenceFlops);

    // 2. Query embedding matching the red target patch vector -> direct localized click action
    const targetNode = imgGraph.getNode("p_6_2");
    assert.ok(targetNode?.vec);
    const locDec = await h.decide({
      image: { height: H, width: W, channels: C, data: pixels, pyramidLevels: 1 },
      queryEmbedding: targetNode.vec,
      queryLabel: "red target",
    });
    assert.equal(locDec.output?.kind, "action");
    assert.equal(locDec.output?.payload.kind, "click");
    assert.equal(locDec.output?.payload.x, 6.5);
    assert.equal(locDec.output?.payload.y, 2.5);
  });

  it("handles a foveated saccade graph of image embeddings with zero UX tree", async () => {
    const dim = 32;
    const targetEmb = new Float32Array(dim);
    targetEmb[3] = 1;
    targetEmb[7] = 0.8;
    const bgEmb = new Float32Array(dim);
    bgEmb[12] = 1;

    const sacGraph = fromSaccadeGraph({
      fixations: [
        { id: "f0", x: 100, y: 120, scale: 1, t: 0, embedding: bgEmb, label: "header" },
        { id: "f1", x: 420, y: 310, scale: 2, t: 1, embedding: targetEmb, label: "checkout icon" },
        { id: "f2", x: 110, y: 125, scale: 1, t: 2, embedding: bgEmb, label: "header return" },
      ],
    });
    assert.ok(sacGraph.edges().some((e) => e.type === "saccade_next"));
    assert.ok(sacGraph.edges().some((e) => e.type === "return_fixation"));

    const h = new NeurosymbolicHarness({ neural: { dim } });
    const dec = await h.decide({
      saccades: [
        { id: "f0", x: 100, y: 120, scale: 1, t: 0, embedding: bgEmb, label: "header" },
        { id: "f1", x: 420, y: 310, scale: 2, t: 1, embedding: targetEmb, label: "checkout icon" },
      ],
      queryEmbedding: targetEmb,
      queryLabel: "checkout",
    });
    assert.equal(dec.source, "neurosymbolic");
    assert.equal(dec.output?.kind, "action");
    assert.equal(dec.output?.payload.x, 420);
    assert.equal(dec.output?.payload.y, 310);
  });

  it("handles a 1D string graph of token embeddings with dilated skip edges", async () => {
    const tg = fromTokenString(["open", "settings", "and", "enable", "dark", "mode"]);
    assert.equal(tg.nodeCount, 6);
    assert.ok(tg.edges().some((e) => e.type === "skip_2"));
    assert.ok(tg.edges().some((e) => e.type === "skip_4"));

    const h = new NeurosymbolicHarness();
    const dec = await h.decide({ tokens: "open settings now" });
    assert.equal(dec.output?.kind, "tokens");
    assert.equal(dec.output?.payload.text, "open settings");
  });

  it("handles a formally parsed sentence tree fused with a GUI UX graph (click & type)", async () => {
    const tree = parseSentenceToTree('Type "hello world" into the Search field');
    const ptGraph = fromParseTree(tree);
    assert.ok(ptGraph.nodesByType("parse_v").some((n) => n.label === "type"));
    assert.ok(ptGraph.nodesByType("parse_lit").some((n) => n.label === "hello world"));

    const ux = {
      nodes: [
        { id: "inp_search", role: "textbox", label: "Search field", bounds: { x: 200, y: 80, width: 300, height: 36 } },
        { id: "btn_submit", role: "button", label: "Submit", bounds: { x: 520, y: 80, width: 100, height: 36 } },
      ],
    };
    const h = new NeurosymbolicHarness();

    const typeDec = await h.decide({ sentence: 'Type "hello world" into the Search field', ux });
    assert.equal(typeDec.output?.kind, "action");
    assert.equal(typeDec.output?.payload.kind, "type");
    assert.equal(typeDec.output?.payload.text, "hello world");
    assert.equal(typeDec.output?.payload.x, 350);
    assert.equal(typeDec.output?.payload.y, 98);

    const clickDec = await h.decide({ sentence: "Click the Submit button", ux });
    assert.equal(clickDec.output?.kind, "action");
    assert.equal(clickDec.output?.payload.kind, "click");
    assert.equal(clickDec.output?.payload.x, 570);
    assert.equal(clickDec.output?.payload.y, 98);
  });

  it("supports omni-modal outputs: world tool call, continuous motor tensor, and graph rewrite", async () => {
    const h = new NeurosymbolicHarness();

    // 1. World tool invocation
    const toolDec = await h.decide({
      sentence: "Run deploy_service",
      world: {
        tools: [
          { id: "t_deploy", name: "deploy_service", description: "Deploy cloud worker" },
          { id: "t_lint", name: "run_linter", description: "Lint codebase" },
        ],
      },
    });
    assert.equal(toolDec.output?.kind, "tool");
    assert.equal(toolDec.output?.payload.tool, "deploy_service");

    // 2. Continuous motor/control tensor readout
    const g = new OmniGraph({ id: "robot" });
    g.addNode({ id: "arm_state", type: "joint_state", modality: "motor", vec: [0.3, -0.5, 0.8, 0.1] });
    const tensorDec = await h.decide(g, { outputModes: ["tensor"] });
    assert.equal(tensorDec.output?.kind, "tensor");
    assert.equal(tensorDec.output?.payload.values.length, 8);

    // 3. Graph-to-graph grounding rewrite
    const rwDec = await h.decide(
      {
        sentence: "Click Submit",
        ux: { nodes: [{ id: "btn1", role: "button", label: "Submit", bounds: { x: 10, y: 10, width: 60, height: 30 } }] },
      },
      { outputModes: ["graph"] },
    );
    assert.equal(rwDec.output?.kind, "graph");
    assert.ok(Array.isArray(rwDec.output?.payload.addEdges));
    assert.equal(rwDec.output?.payload.addEdges[0].type, "grounded_in");
  });

  it("learns online: updates neural associator, induces a brand-new parameterized motif, and restores snapshot", async () => {
    const h = new NeurosymbolicHarness();
    const initialCount = h.library.size;

    // Demonstrate a custom robotics pick-and-place subgraph motif
    const demoGraph = new OmniGraph({ id: "pick_demo" });
    demoGraph.addNode({ id: "obj_cup", type: "graspable_object", modality: "world", label: "red cup", spatial: { x: 0.42, y: 0.18 } });
    demoGraph.addNode({ id: "bin_left", type: "drop_zone", modality: "world", label: "left bin", spatial: { x: -0.3, y: 0.5 } });
    demoGraph.addEdge({ src: "obj_cup", dst: "bin_left", type: "move_to", weight: 1.0 });

    const { motif, merged } = await h.induceFromDemonstration({
      input: demoGraph,
      activeNodeIds: ["obj_cup", "bin_left"],
      name: "Grasp and place object in drop zone",
      domain: "robotics",
      output: {
        kind: "tool",
        template: { tool: "arm_pick_place", object: "red cup", fromX: 0.42, toX: -0.3 },
      },
    });
    assert.equal(merged, false);
    assert.equal(h.library.size, initialCount + 1);
    // Concrete values were parameterized into slot references!
    assert.match(String(motif.output.template.object), /^\{n\d+\.label\}$/);

    // Now test generalization on a brand-new unseen object ("blue bottle") and drop zone!
    const testGraph = new OmniGraph({ id: "pick_unseen" });
    testGraph.addNode({ id: "obj_bottle", type: "graspable_object", modality: "world", label: "blue bottle", spatial: { x: 0.77, y: 0.12 }, vec: demoGraph.getNode("obj_cup")?.vec });
    testGraph.addNode({ id: "bin_right", type: "drop_zone", modality: "world", label: "right bin", spatial: { x: 0.91, y: 0.4 }, vec: demoGraph.getNode("bin_left")?.vec });
    testGraph.addEdge({ src: "obj_bottle", dst: "bin_right", type: "move_to", weight: 1.0 });

    const snap = h.snapshot();
    const restored = NeurosymbolicHarness.restore(snap);
    const dec = await restored.decide(testGraph);
    assert.equal(dec.output?.kind, "tool");
    assert.equal(dec.output?.payload.tool, "arm_pick_place");
    assert.equal(dec.output?.payload.object, "blue bottle");
    assert.equal(dec.output?.payload.fromX, 0.77);
    assert.equal(dec.output?.payload.toX, 0.91);

    // Online reward feedback updates utility
    const beforeUtility = restored.library.get(motif.id)?.stats.utility ?? 0;
    restored.learn(dec.trace, { success: true, reward: 1.0 });
    const afterUtility = restored.library.get(motif.id)?.stats.utility ?? 0;
    assert.ok(afterUtility >= beforeUtility);

    // Repeated failures allow drift pruning
    for (let i = 0; i < 8; i++) {
      restored.library.recordOutcome(motif.id, { success: false, reward: -1.0 });
    }
    const pruned = restored.library.prune({ minUtility: 0.3, minTrials: 5 });
    assert.ok(pruned.includes(motif.id));
  });

  it("materializes the process graph + embedded constants into readable TS & Python code with architectural telemetry", async () => {
    const h = new NeurosymbolicHarness();
    const report = inspectArchitecture(h);
    assert.equal(report.motifsTotal, 14);
    assert.ok(report.handAuthoredConstants > 0);
    assert.ok(report.initializedUntrainedParameters > 0);
    assert.equal(report.empiricallyTrainedParameters, 0, "untrained model must report 0 empirically trained params");
    assert.ok(report.guardExpressionsTotal > 0);

    const tsOut = await materializeToTypeScript(h, {
      moduleTitle: "TensorCode Process Graph",
      semanticNamer: (m) => ({ fnName: `proc_${m.id}` }),
    });
    assert.ok(tsOut.code.includes("export function checkProcGuiClickTarget("), "emits compiled native if-else guard checker");
    assert.ok(tsOut.code.includes("export function procGuiClickTarget()"));
    assert.ok(tsOut.code.includes("export const EMBEDDED_ASSOCIATOR ="));
    assert.equal(tsOut.functions.length, 14);

    const pyOut = await materializeToPython(h);
    assert.ok(pyOut.code.includes("def check_click_associated_gui_control(bindings: dict) -> bool:"));
    assert.ok(pyOut.code.includes("def click_associated_gui_control() -> dict:"));
    assert.ok(pyOut.code.includes("def create_materialized_harness() -> NeurosymbolicHarness:"));
  });

  it("solves multi-step compositional workflows via WorldDynamicsModel counterfactual beam search", async () => {
    const large = createVariant("large");
    // Unfilled form: submit button cannot fire until Search/Email field hasValue=true!
    const ux = {
      nodes: [
        { id: "inp_email", role: "textbox", label: "Email field", value: "", bounds: { x: 100, y: 100, width: 220, height: 32 } },
        { id: "btn_submit", role: "button", label: "Submit", bounds: { x: 180, y: 150, width: 100, height: 32 } },
      ],
    };
    const plan = await large.plan(
      { sentence: 'Type "alice@example.com" into the Email field', ux },
      (g) => Boolean(g.getNode("ux:btn_submit")?.attrs.submitted === true),
      { horizon: 4, beamWidth: 4 },
    );
    assert.equal(plan.goalSatisfied, true);
    assert.equal(plan.steps.length, 2);
    assert.equal(plan.steps[0].payload.kind, "type");
    assert.equal(plan.steps[0].payload.text, "alice@example.com");
    assert.equal(plan.steps[1].payload.kind, "click");
    assert.equal(plan.steps[1].payload.target.label, "Submit");
  });

  it("fixes backstop credit assignment, performs autonomous causal induction, and tracks parameter provenance across variants", async () => {
    // 1. Provenance check: small has 0 neural params; medium starts with 0 empirically trained params
    const smallRep = inspectArchitecture(createVariant("small"));
    assert.equal(smallRep.initializedUntrainedParameters, 0);
    assert.equal(smallRep.empiricallyTrainedParameters, 0);

    // 2. Backstop step must NOT credit topMatch; instead it autonomously induces a reusable motif!
    let backstopCalls = 0;
    const medium = createVariant("medium", {
      confidenceThreshold: 0.99, // force escalation to backstop on novel domain
      backstop: () => {
        backstopCalls++;
        return {
          kind: "tool",
          payload: { tool: "calibrate_lidar", target: { label: "lidar_front", interaction: "dev_lidar" } },
          motifId: "backstop",
          motifName: "External Oracle",
          score: 0.95,
          symbolicScore: 0,
          neuralScore: 0.95,
          uncertainty: 0.1,
          boundNodes: {},
          readoutFlops: 0,
        };
      },
    });
    const beforeMotifs = medium.library.size;
    const dec = await medium.decide({
      sentence: "Calibrate lidar_front",
      world: { devices: [{ id: "dev_lidar", name: "lidar_front", type: "sensor_device", description: "Front lidar" }] },
    });
    assert.equal(dec.source, "backstop");
    assert.equal(backstopCalls, 1);

    // Autonomous causal induction (ZERO manual activeNodeIds supplied!)
    const afterGraph = dec.trace.graph.clone();
    afterGraph.applyDelta({ upsertNodes: [{ id: "wld:dev_lidar", attrs: { calibrated: true } }] });
    const learned = medium.learn(dec.trace, { success: true, reward: 1.0, graphAfter: afterGraph });
    assert.equal(learned.creditedSource, "backstop");
    assert.equal(learned.updatedMotif, null, "must NOT miscredit an unexecuted library motif on backstop steps");
    assert.ok(learned.inducedMotif, "must autonomously extract causal subgraph & induce new motif");
    assert.equal(medium.library.size, beforeMotifs + 1);
    assert.ok((learned.inducedMotif.motif.effects?.length ?? 0) >= 1, "autonomously inferred state effect calibrated=true");

    // Provenance now reflects empirical updates!
    const afterRep = inspectArchitecture(medium);
    assert.ok(afterRep.empiricallyTrainedParameters > 0);
    assert.equal(afterRep.motifsInduced, 1);
    assert.ok(afterRep.inducedSymbolicStructures > 0);

    // 3. Sub-quadratic ANN retrieval prunes candidates when target graph > 48 nodes
    const manyUx = Array.from({ length: 160 }, (_, i) => ({
      id: `el_${i}`,
      role: "button",
      label: i === 123 ? "Confirm Order" : `Distractor ${i}`,
      bounds: { x: (i % 10) * 100, y: Math.floor(i / 10) * 40, width: 80, height: 30 },
    }));
    const annDec = await createVariant("medium").decide({ sentence: "Click Confirm Order", ux: { nodes: manyUx } });
    assert.equal(annDec.output?.payload.target.label, "Confirm Order");
    assert.ok(
      annDec.telemetry.flops.annCandidatesEvaluated < annDec.telemetry.flops.exhaustivePairsWouldBe,
      `expected ANN pruning (${annDec.telemetry.flops.annCandidatesEvaluated} < ${annDec.telemetry.flops.exhaustivePairsWouldBe})`,
    );
  });

  it("handles text completion, multi-turn conversation, robot kinematic control, and vision next-frame prediction", async () => {
    const h = new NeurosymbolicHarness();

    // 1. Text completion over a 1D token string graph
    const comp = await h.decide({ tokens: "the quick brown fox" });
    assert.equal(comp.output?.kind, "tokens");
    assert.equal(comp.output?.payload.mode, "completion");
    assert.ok(Array.isArray(comp.output?.payload.continuationEmbedding));

    // 2. Multi-turn conversation
    const dlg = await h.decide({
      conversation: [
        { role: "user", text: "Hello there" },
        { role: "assistant", text: "Hi! How can I help?" },
        { role: "user", text: "What is the reactor temperature?" },
      ],
    });
    assert.equal(dlg.output?.kind, "dialogue");
    assert.equal(dlg.output?.payload.role, "assistant");
    assert.equal(dlg.output?.payload.isQuestion, true);

    // 3. Robot kinematic control (symbolic PD error + low-rank neural residual)
    const rob = await h.decide({
      robot: {
        controlMode: "velocity",
        joints: [
          { id: "shoulder", position: 0.2, target: 0.9, velocity: 0.05 },
          { id: "elbow", parent: "shoulder", position: 0.4, target: 0.6, velocity: 0.01 },
        ],
        goalPose: [0.5, 0.2, 0.8],
        endEffectorPose: [0.1, 0.2, 0.4],
      },
    });
    assert.equal(rob.output?.kind, "tensor");
    assert.equal(rob.output?.payload.controlMode, "velocity");
    assert.equal(rob.output?.payload.values.length, 8);

    // 4. Vision next-frame prediction across consecutive image tensor walls
    const f0 = new Float32Array(4 * 4 * 1).fill(0.2);
    const f1 = new Float32Array(4 * 4 * 1).fill(0.45);
    const vid = await h.decide({
      video: [
        { height: 4, width: 4, channels: 1, data: f0 },
        { height: 4, width: 4, channels: 1, data: f1 },
      ],
    });
    assert.equal(vid.output?.kind, "frame");
    assert.ok(vid.output?.payload.velocity > 0.2);
    assert.ok(vid.output?.payload.predictedLuma > 0.6);
  });

  it("solves working-memory algebra (C=1, B=3, B/C=?), concept graph queries (what is blue), file analysis, and ComputaCo VM closed-loop actions", async () => {
    const wm = new WorkingMemory();
    const r1 = wm.trySolve("C=1, B=3, B/C=?");
    assert.ok(r1?.handled);
    assert.equal(r1.value, 3);
    assert.equal(wm.trySolve("B * 10 + C")?.value, 31);
    assert.equal(wm.trySolve("solve 2x + 5 = 17")?.value, 6);
    assert.ok(Math.abs(Number(wm.trySolve("100 km to miles")?.value) - 62.1371) < 0.01);
    assert.equal(wm.trySolve("mean of 4, 8, 15, 16, 23, 42")?.value, 18);

    const cg = new ConceptGraph();
    const blue = cg.tryAnswer("what is blue");
    assert.ok(blue?.handled);
    assert.match(blue.answer, /450.*495 nm/i);
    assert.ok(cg.tryAnswer("is blue a color?")?.answer.startsWith("Yes"));
    assert.ok(cg.tryLearnFact("remember that blorptron is a quantum toaster")?.handled);
    assert.match(cg.tryAnswer("what is blorptron")?.answer ?? "", /quantum toaster/i);

    // Basic knowledge, code generation, number theory, color mixing, capitals, syllogisms
    const hw = cg.tryAnswer("write a hello world program");
    assert.ok(hw?.handled);
    assert.match(hw.answer, /Hello, World!/);
    const rustFib = cg.tryAnswer("write fibonacci in rust");
    assert.ok(rustFib?.handled);
    assert.match(rustFib.answer, /fn fibonacci/);
    assert.match(cg.tryAnswer("capital of france")?.answer ?? "", /Paris/);
    assert.match(cg.tryAnswer("what do red and blue make?")?.answer ?? "", /purple/i);
    assert.equal(cg.tryAnswer("is 97 prime?")?.value, true);
    assert.match(cg.tryAnswer("factors of 360")?.answer ?? "", /2 × 2 × 2 × 3 × 3 × 5/);
    assert.equal(cg.tryAnswer("All humans are mortal. Socrates is a human. Is Socrates mortal?")?.value, true);
    assert.match(cg.tryAnswer("compare python and typescript")?.answer ?? "", /TypeScript/);

    const fRes = analyzeUploadedFiles(
      [
        { name: "metrics.csv", mimeType: "text/csv", size: 64, text: "item,cost\na,10\nb,20\nc,30" },
        {
          name: "sky.png",
          mimeType: "image/png",
          size: 4096,
          image: { width: 800, height: 600, dominantColorName: "blue", dominantRgb: [30, 120, 230], meanBrightness: 0.55 },
        },
      ],
      "analyze these files",
    );
    assert.ok(fRes?.handled);
    assert.match(fRes.answer, /sum=60/);
    assert.match(fRes.answer, /Dominant color: \*\*blue\*\*/);

    const mockFetch = async (url, init) => {
      const u = String(url);
      if (u.endsWith("/v1/environments") && init?.method === "POST") {
        return new Response(JSON.stringify({ id: "env_123", place: { kind: "lightning" }, boot_ms: 42 }), { status: 201 });
      }
      if (u.includes("/agents") && init?.method === "POST" && !u.endsWith("/step")) {
        return new Response(JSON.stringify({ id: "ag_1", token: "cwa_test_tok" }), { status: 201 });
      }
      if (u.includes("/scene")) {
        return new Response(JSON.stringify({ elements: [{ interaction: "shell:launch:editor", role: "button", center: [120, 740] }] }), { status: 200 });
      }
      if (u.endsWith("/step")) {
        return new Response(JSON.stringify({ outcomes: [{ success: true, value: { window: "editor" } }] }), { status: 200 });
      }
      if (u.includes("/render")) {
        return new Response(new Uint8Array([0x89, 0x50, 0x4e, 0x47]), { status: 200 });
      }
      return new Response("{}", { status: 200 });
    };
    const cc = new ComputaCoClient({ apiKey: "cw_test", fetchImpl: mockFetch });
    const vm = await cc.spinUpVm({ template: "agent-desktop" });
    assert.equal(vm.environmentId, "env_123");
    const actRes = await cc.actWithHarness(vm, createVariant("large"), "Click Text Editor");
    assert.equal(actRes.executedActions.length, 1);
    assert.equal(actRes.executedActions[0].op, "click");
    assert.equal(actRes.screenshotPng?.[0], 0x89);
  });
});
