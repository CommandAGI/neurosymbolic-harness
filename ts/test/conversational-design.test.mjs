import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import {
  inferDesignDialogueFrame,
  runDesignDialogueTurn,
  tryGeneralCognition,
} from "../dist/index.js";
import {
  ChatWorkspaceManager,
  parse3dTsx,
  runWorkspaceAgentTurn,
} from "../dist/node.js";

test("Multi-turn collaborative robot -> architecture -> elliptical 'hand' -> 2D blueprint -> 3D CAD co-edit -> coding flow", async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "dick-design-flow-"));
  try {
    const ws = new ChatWorkspaceManager(tmp);
    const chatId = "robot-collab-test";
    const history = [];

    // Turn 1: "lets design a robot"
    const t1 = runDesignDialogueTurn({ prompt: "lets design a robot", history });
    assert.ok(t1?.handled);
    assert.equal(t1.route, "design:project_kickoff");
    assert.equal(t1.frame.projectSubject, "robot");
    history.push({ role: "user", text: "lets design a robot" }, { role: "assistant", text: t1.answer });

    // Turn 2: "plan the architecture" (no noun repeated — must bind "robot" from history!)
    const t2 = runDesignDialogueTurn({ prompt: "plan the architecture", history });
    assert.ok(t2?.handled);
    assert.equal(t2.route, "design:architecture_spec");
    assert.equal(t2.focusedFile, "robot-architecture.md");
    assert.ok(t2.workspaceMutations?.[0]?.content.includes("Robot System Architecture"));
    ws.writeFile(chatId, t2.workspaceMutations[0].path, t2.workspaceMutations[0].content, "DICK");
    history.push({ role: "user", text: "plan the architecture" }, { role: "assistant", text: t2.answer });

    // Turn 3: Elliptical 1-word answer "hand" -> must compose "robotic hand", NOT fall into stateless encyclopedia lookup!
    const t3 = runDesignDialogueTurn({ prompt: "hand", history });
    assert.ok(t3?.handled);
    assert.equal(t3.route, "design:subsystem_focus");
    assert.equal(t3.frame.effectiveSubject, "robotic hand");
    assert.equal(t3.focusedFile, "robotic-hand-architecture.md");
    assert.match(t3.answer, /16-DOF|opposable thumb|CAN-FD/i);
    ws.writeFile(chatId, t3.workspaceMutations[0].path, t3.workspaceMutations[0].content, "DICK");
    history.push({ role: "user", text: "hand" }, { role: "assistant", text: t3.answer });

    // Turn 4: "ok but can you draw it? like sketch it?" -> must synthesize 2D vector SVG blueprint!
    const t4 = runDesignDialogueTurn({ prompt: "ok but can you draw it? like sketch it?", history });
    assert.ok(t4?.handled);
    assert.equal(t4.route, "design:vector_blueprint_svg");
    assert.equal(t4.focusedFile, "robotic-hand-blueprint.svg");
    const svgContent = t4.workspaceMutations?.[0]?.content || "";
    assert.ok(svgContent.includes("<svg") && svgContent.includes("THUMB (4-DOF)") && svgContent.includes("PALM FOC MCU"));
    ws.writeFile(chatId, t4.workspaceMutations[0].path, svgContent, "DICK");
    history.push({ role: "user", text: "ok but can you draw it? like sketch it?" }, { role: "assistant", text: t4.answer });

    // Turn 5: "can you make a 3d file and we can add tuff together?" -> must create 14-part articulated robotic-hand.3d.tsx!
    const frame5 = inferDesignDialogueFrame(
      "can you make a 3d file and we can add tuff together?",
      history,
      ws.listFiles(chatId).map((f) => f.path)
    );
    assert.equal(frame5.effectiveSubject, "robotic hand");
    const ws5 = await runWorkspaceAgentTurn({
      workspaces: ws,
      chatId,
      prompt: "can you make a 3d file and we can add tuff together?",
      contextSubject: frame5.effectiveSubject,
    });
    assert.equal(ws5.handled, true);
    assert.equal(ws5.focusedFile, "robotic-hand.3d.tsx");
    const parsed5 = parse3dTsx(ws.readFile(chatId, "robotic-hand.3d.tsx").content);
    assert.equal(parsed5.parts.length, 14);
    assert.ok(parsed5.parts.some((p) => /Palm Chassis/i.test(p.name)));
    assert.ok(parsed5.parts.some((p) => /Thumb Distal/i.test(p.name)));

    // Turn 6: Co-editing delta onto existing 3D assembly ("add tactile fingertip pads and a wrist servo")
    const ws6 = await runWorkspaceAgentTurn({
      workspaces: ws,
      chatId,
      prompt: "add tactile fingertip pads and a wrist servo",
      activeFile: "robotic-hand.3d.tsx",
      contextSubject: frame5.effectiveSubject,
    });
    assert.equal(ws6.handled, true);
    const parsed6 = parse3dTsx(ws.readFile(chatId, "robotic-hand.3d.tsx").content);
    assert.equal(parsed6.parts.length, 20); // 14 + 5 fingertip pads + 1 wrist pitch servo
    assert.ok(parsed6.parts.some((p) => /Tactile Pad/i.test(p.name)));
    assert.ok(parsed6.parts.some((p) => /Wrist Pitch Servo/i.test(p.name)));

    // Turn 7: "uhh ok. what about coding? can you code?" -> natural coding capability answer grounded in active context
    const gen7 = tryGeneralCognition("uhh ok. what about coding? can you code?", {
      contextSubject: frame5.effectiveSubject,
    });
    assert.equal(gen7?.handled, true);
    assert.equal(gen7.route, "general:capability_coding");
    assert.match(gen7.answer, /robotic hand/i);
    assert.match(gen7.answer, /hand_kinematics\.py/i);

    // Turn 8: Execute real verified Python kinematics & Jacobian torque solver in workspace
    const ws8 = await runWorkspaceAgentTurn({
      workspaces: ws,
      chatId,
      prompt: "Write a Python script hand_kinematics.py for finger forward kinematics & joint torques and run it",
      contextSubject: frame5.effectiveSubject,
    });
    assert.equal(ws8.handled, true);
    assert.ok(ws8.steps.some((s) => s.tool === "run_shell" && s.ok));
    assert.match(ws8.answer, /Dexterous Finger Kinematics & 18N Pinch Torque Sweep/);
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test("Generalizes across aerospace & software design domains while never hijacking extrinsic factual questions", () => {
  const hist = [];
  const d1 = runDesignDialogueTurn({ prompt: "let's build an autonomous quadcopter", history: hist });
  assert.equal(d1?.handled, true);
  assert.equal(d1.frame.domainKind, "aerospace_vehicle");
  hist.push({ role: "user", text: "let's build an autonomous quadcopter" }, { role: "assistant", text: d1.answer });

  // Extrinsic factual query while design project is active MUST NOT be hijacked as an elliptical subsystem!
  const factCheck = runDesignDialogueTurn({ prompt: "who won the 1974 World Cup?", history: hist });
  assert.equal(factCheck, null);

  // Elliptical subsystem "flight controller" resolves cleanly
  const d2 = runDesignDialogueTurn({ prompt: "flight controller", history: hist });
  assert.equal(d2?.handled, true);
  assert.equal(d2.frame.effectiveSubject, "autonomous quadcopter flight controller");
});
