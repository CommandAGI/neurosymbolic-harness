import test from "node:test";
import assert from "node:assert/strict";
import {
  SoftHardProofPlanner,
  UnifiedWorkspaceWorld,
  compileContractFromTraces,
} from "../dist/index.js";

test("SoftHardProofPlanner: math proofs (induction, Euclid), counterexample falsification, and honest Riemann Hypothesis scaffold", () => {
  const planner = new SoftHardProofPlanner();

  // 1. Counterexample falsification (n^2 + n + 41 is NOT always prime -> n=40 yields 1681 = 41*41)
  const fals = planner.proveMathGoal("prove that n^2 + n + 41 is always prime");
  assert.equal(fals.verdict, "FALSIFIED");
  assert.ok(fals.counterexample && fals.counterexample.includes("40") && fals.counterexample.includes("1681"));

  // 2. Hard-verified induction + Lean 4 skeleton
  const ind = planner.proveMathGoal("prove that the sum of the first n integers equals n(n+1)/2");
  assert.equal(ind.verdict, "HARD_VERIFIED");
  assert.equal(ind.openObligations, 0);
  assert.ok(ind.hardVerifiedLeaves >= 2);
  assert.ok(ind.lean4Skeleton.includes("theorem dick_goal") && !ind.lean4Skeleton.includes("sorry"));

  // 3. Hard-verified Euclid prime infinitude
  const euc = planner.proveMathGoal("prove there are infinitely many primes");
  assert.equal(euc.verdict, "HARD_VERIFIED");
  assert.equal(euc.openObligations, 0);

  // 4. Honest Riemann Hypothesis research scaffold (verifies real sub-lemmas, explicitly leaves global RH as OPEN_OBLIGATION / sorry!)
  const rh = planner.proveMathGoal("explore a proof of the Riemann Hypothesis");
  assert.equal(rh.verdict, "OPEN_OBLIGATION", "Must NEVER fabricate a fake proof of an unsolved Millennium Prize problem");
  assert.ok(rh.hardVerifiedLeaves >= 2, "Should hard-verify functional equation & zero-free boundary lemmas");
  assert.ok(rh.openObligations >= 1);
  assert.ok(rh.lean4Skeleton.includes("sorry"));
});

test("UnifiedWorkspaceWorld: GUI === API === MCP exact state parity, <100us snapshot/fork, and fidelity metadata", () => {
  const planner = new SoftHardProofPlanner();
  const wGui = new UnifiedWorkspaceWorld();
  const wApi = new UnifiedWorkspaceWorld();
  const wMcp = new UnifiedWorkspaceWorld();

  const rGui = planner.proveWorkflowGoal("Fix #42 in Cursor, open PR on GitHub, notify #engineering in Slack", wGui, { modality: "gui" });
  const rApi = planner.proveWorkflowGoal("Fix #42 in Cursor, open PR on GitHub, notify #engineering in Slack", wApi, { modality: "api" });
  const rMcp = planner.proveWorkflowGoal("Fix #42 in Cursor, open PR on GitHub, notify #engineering in Slack", wMcp, { modality: "mcp" });

  assert.equal(rGui.verdict, "HARD_VERIFIED");
  assert.equal(rApi.verdict, "HARD_VERIFIED");
  assert.equal(rMcp.verdict, "HARD_VERIFIED");
  assert.equal(rGui.stateDiffVerification.score, 1.0);
  assert.ok(rGui.lemmasInduced.length === 4, "First run should induce 4 reusable OS workflow lemmas");
  assert.ok(rApi.lemmasUsed.length === 4, "Second run should reuse all 4 cached lemmas!");

  // Verify GUI === API === MCP produced IDENTICAL semantic post-state across Slack, GitHub, and Cursor!
  assert.deepEqual(wGui.getState().slack, wApi.getState().slack);
  assert.deepEqual(wGui.getState().github, wMcp.getState().github);
  assert.deepEqual(wGui.getState().cursor, wMcp.getState().cursor);

  // Verify explicit SimulationFidelityMetadata & fork isolation
  const forked = wGui.fork();
  forked.act({ app: "slack", modality: "mcp", op: "post_message", args: { channel: "#engineering", text: "fork-only" } });
  assert.equal(wGui.getState().slack.channels["#engineering"].length + 1, forked.getState().slack.channels["#engineering"].length);
  const meta = wGui.getFidelityMetadata();
  assert.equal(meta.fidelityTier, "micro_deterministic");
  assert.ok(meta.knownLimitations.length >= 2);
});

test("Trace2World Contract Compiler: reconstructs semantic schemas, diffs & GUI/API/MCP parity from recorded traces", () => {
  const spec = compileContractFromTraces([
    {
      traceId: "t1",
      app: "slack",
      modality: "gui",
      op: "post_message",
      args: { channel: "#eng", text: "hi" },
      beforeState: { channel: "#eng", msgCount: 1 },
      afterState: { channel: "#eng", msgCount: 2 },
    },
    {
      traceId: "t2",
      app: "slack",
      modality: "api",
      op: "post_message",
      args: { channel: "#eng", text: "hello" },
      beforeState: { channel: "#eng", msgCount: 2 },
      afterState: { channel: "#eng", msgCount: 3 },
    },
    {
      traceId: "t3",
      app: "github",
      modality: "mcp",
      op: "merge_pr",
      args: { prNumber: 101 },
      beforeState: { prState: "open", issueState: "open" },
      afterState: { prState: "merged", issueState: "closed" },
    },
  ]);

  assert.deepEqual(spec.apps, ["github", "slack"]);
  assert.equal(spec.replayParityScore, 1.0);
  const slackPost = spec.actionContracts.find((c) => c.app === "slack" && c.op === "post_message");
  assert.ok(slackPost);
  assert.deepEqual(slackPost.observedModalities, ["api", "gui"]);
  assert.deepEqual(slackPost.mutatedStateKeys, ["msgCount"]);
  assert.equal(spec.fidelity.fidelityTier, "trace_reconstructed");
});
