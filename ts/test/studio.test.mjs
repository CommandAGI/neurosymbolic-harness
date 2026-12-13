import assert from "node:assert/strict";
import test from "node:test";
import { StudioDocumentStore, renderCadToTsx } from "../dist/index.js";

test("StudioDocumentStore creates all 6 collaborative document kinds and persists cleanly", () => {
  const store = new StudioDocumentStore();
  const cad = store.create({ kind: "3d-cad", title: "Planetary Gearbox", spec: "gearbox" });
  const sim = store.create({ kind: "robot-sim", title: "6-DOF Pick-and-Place Arm" });
  const mus = store.create({ kind: "music", title: "Synthwave Studio", spec: "132 bpm" });
  const vid = store.create({ kind: "video", title: "DICK Launch Video" });
  const w3d = store.create({ kind: "3d-world", title: "Autonomous Factory" });
  const osw = store.create({ kind: "os-workspace", title: "Engineering Workspace" });

  assert.equal(store.list().length, 6);
  assert.equal(cad.kind, "3d-cad");
  assert.ok(cad.data.parts.length >= 2);
  assert.ok(cad.data.sourceTsx.includes("@commandagi/cad"));
  assert.equal(mus.data.bpm, 132);
  assert.equal(sim.data.jointsDeg.length, 3);
  assert.ok(vid.data.clips.length >= 4);
  assert.ok(w3d.data.entities.length >= 3);
  assert.equal(osw.data.fidelity.fidelityTier, "micro_deterministic");

  // Persistence round-trip
  const reloaded = new StudioDocumentStore(store.exportAll());
  assert.equal(reloaded.list().length, 6);
  assert.equal(reloaded.get(cad.id)?.title, "Planetary Gearbox");
});

test("StudioDocumentStore supports natural-language collaborative edits + version history + deletion", () => {
  const store = new StudioDocumentStore();

  // 1. 3D CAD edits
  const cad = store.create({ kind: "3d-cad", title: "Robotic Gripper", spec: "gripper" });
  const beforeParts = cad.data.parts.length;
  const r1 = store.applyNaturalEdit(cad.id, "add a cyan gear");
  assert.equal(r1.ok, true);
  assert.equal(r1.doc.data.parts.length, beforeParts + 1);
  assert.equal(r1.doc.version, 2);
  assert.ok(r1.doc.data.sourceTsx.includes("<Gear "));

  const r2 = store.applyNaturalEdit(cad.id, "scale 2x");
  assert.equal(r2.ok, true);
  assert.equal(r2.doc.version, 3);

  // 2. Music DAW edits
  const mus = store.create({ kind: "music", title: "Beat" });
  const r3 = store.applyNaturalEdit(mus.id, "set tempo to 144 bpm");
  assert.equal(r3.ok, true);
  assert.equal(r3.doc.data.bpm, 144);

  // 3. Video timeline edits
  const vid = store.create({ kind: "video", title: "Promo" });
  const prevDur = vid.data.durationSec;
  const r4 = store.applyNaturalEdit(vid.id, 'add clip saying "Zero Cloud APIs"');
  assert.equal(r4.ok, true);
  assert.equal(r4.doc.data.durationSec, prevDur + 3);

  // 4. Robot sim edits
  const sim = store.create({ kind: "robot-sim", title: "Arm" });
  const r5 = store.applyNaturalEdit(sim.id, "grasp the object");
  assert.equal(r5.ok, true);
  assert.equal(r5.doc.data.grasped, true);

  // 5. 3D World edits
  const w3d = store.create({ kind: "3d-world", title: "Campus" });
  const prevEnts = w3d.data.entities.length;
  const r6 = store.applyNaturalEdit(w3d.id, "spawn a robot");
  assert.equal(r6.ok, true);
  assert.equal(r6.doc.data.entities.length, prevEnts + 1);

  // 6. Delete document
  assert.equal(store.delete(cad.id), true);
  assert.equal(store.get(cad.id), null);

  // 7. Direct .3d.tsx codegen check
  const tsx = renderCadToTsx("Demo", [{ id: "p1", name: "Base", shape: "box", pos: [0, 0, 0], size: [10, 10, 10], color: "#fff" }]);
  assert.ok(tsx.includes('export default function Design()'));
  assert.ok(tsx.includes('<Assembly name="Demo"'));
});
