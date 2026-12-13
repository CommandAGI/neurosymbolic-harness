import assert from "node:assert/strict";
import test from "node:test";
import { tryGeneralCognition } from "../dist/index.js";

test("GeneralCognition solves financial runway, summarization, emails, spreadsheets, cooking, science, debugging, and life/mission chat", () => {
  const r1 = tryGeneralCognition("if i have $50,000 saved and spend $4,200 per month, how many months of runway do i have?");
  assert.equal(r1?.handled, true);
  assert.ok(r1.answer.includes("11.90 months"));

  const r2 = tryGeneralCognition("summarize this: Our Q3 revenue rose 18% to $2.4M driven by enterprise renewals, though cloud GPU costs grew 32% and delayed our robotics pilot by six weeks.");
  assert.equal(r2?.handled, true);
  assert.ok(r2.answer.includes("$2.4M") && r2.answer.includes("18%") && r2.answer.includes("32%"));

  const r3 = tryGeneralCognition("can you draft a short polite email to an investor asking for a 15-minute intro call?");
  assert.equal(r3?.handled, true);
  assert.ok(r3.answer.includes("Subject:") && r3.answer.includes("15-minute intro call"));

  const r4 = tryGeneralCognition("make a budget spreadsheet for my startup");
  assert.equal(r4?.handled, true);
  assert.equal(r4.workspaceFile?.path, "startup-budget.csv");
  assert.ok(r4.workspaceFile?.content.includes("=SUM(B2:B8)"));

  const r5 = tryGeneralCognition("what's a good dinner idea if i only have eggs, spinach, garlic, and rice?");
  assert.equal(r5?.handled, true);
  assert.ok(/fried rice/i.test(r5.answer));

  const r6 = tryGeneralCognition("what is the average temperature of a warm cup of coffee?");
  assert.equal(r6?.handled, true);
  assert.ok(r6.answer.includes("130–155 °F") || r6.answer.includes("155–175 °F"));

  const r7 = tryGeneralCognition("why is the sky blue?");
  assert.equal(r7?.handled, true);
  assert.ok(/Rayleigh scattering/i.test(r7.answer));

  const r8 = tryGeneralCognition("what happens if you drop a feather and a hammer on the moon?");
  assert.equal(r8?.handled, true);
  assert.ok(/same time/i.test(r8.answer));

  const r9 = tryGeneralCognition("compare lithium-ion batteries vs solid-state batteries");
  assert.equal(r9?.handled, true);
  assert.ok(/electrolyte/i.test(r9.answer));

  const r10 = tryGeneralCognition("why is my async javascript function returning Promise { <pending> }?");
  assert.equal(r10?.handled, true);
  assert.ok(r10.answer.includes("await"));

  const r11 = tryGeneralCognition("explain how a PID controller works simply");
  assert.equal(r11?.handled, true);
  assert.ok(r11.answer.includes("Proportional") && r11.answer.includes("Integral") && r11.answer.includes("Derivative"));

  const r12 = tryGeneralCognition("how about we have a chat");
  assert.equal(r12?.handled, true);
  assert.ok(/What's on your mind/i.test(r12.answer));

  const r13 = tryGeneralCognition("i've been feeling stuck in my job and thinking about starting a small robotics hardware business");
  assert.equal(r13?.handled, true);
  assert.ok(/background agents/i.test(r13.answer));

  const r14 = tryGeneralCognition("can you help me start a business and spin up background agents to plan it?");
  assert.equal(r14?.handled, true);
  assert.ok(Boolean(r14.launchSubagentMission));
});
