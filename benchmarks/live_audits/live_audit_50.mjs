// Live Audit #50 (HISTORIC 50TH LIVE AUDIT MILESTONE!!):
// Unscripted multi-surface workspace (*.checklist.md + .csv),
// Exact Weighted Interval Scheduling DP, Exact Levenshtein Edit Distance + Replay-Verified Edit Script,
// Exact Minimum Directed Feedback Vertex Set + Kahn DAG Certificate, 556th-Family Neuber Audit, & unkernel-linux VM
const SERVER = process.env.DICK_URL || "http://127.0.0.1:4199";

class LiveSession {
  constructor(id) {
    this.chatId = `${id}_${Date.now().toString(36)}`;
    this.history = [];
    this.activeFile = null;
    this.files = [];
  }
  async ask(prompt) {
    const res = await fetch(`${SERVER}/api/chat/turn`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        chatId: this.chatId,
        variant: "large",
        effort: "Medium",
        prompt,
        history: this.history,
        activeFile: this.activeFile,
        files: this.files,
      }),
    });
    const j = await res.json();
    const text = j.answer || j.reply || "";
    this.history.push({ role: "user", text: prompt }, { role: "assistant", text, touchedFiles: j.touchedFiles });
    if (j.focusedFile) this.activeFile = j.focusedFile;
    if (Array.isArray(j.files)) this.files = j.files;
    return { text, circuit: j.circuit || j.strategy || "unknown", files: j.files || [], focusedFile: j.focusedFile };
  }
}

async function main() {
  let pass = 0;
  let total = 0;
  const check = (label, r, fn) => {
    total++;
    const ok = fn(r);
    if (ok) pass++;
    const preview = (r.text || "").replace(/\s+/g, " ").slice(0, 155);
    console.log(`[${ok ? "PASS" : "FAIL"}] ${label} -> (${r.circuit}) ${preview}`);
  };

  // Session A: Multi-surface *.checklist.md + .csv workspace authoring
  const sessA = new LiveSession("audit50_ws");
  const r1 = await sessA.ask(
    "create a checklist flight_test_gate.checklist.md with items Wing static load test, Avionics HIL burn-in, and Telemetry link margin",
  );
  check(
    "1. create flight_test_gate.checklist.md",
    r1,
    (r) => r.focusedFile === "flight_test_gate.checklist.md" || /flight_test_gate\.checklist\.md/i.test(r.text),
  );

  const r2 = await sessA.ask(
    "create a csv table bearing_telemetry.csv with columns rpm, viscosity_pas, load_mpa and 3 rows of turbine test data",
  );
  check(
    "2. create bearing_telemetry.csv",
    r2,
    (r) => r.focusedFile === "bearing_telemetry.csv" || /bearing_telemetry\.csv/i.test(r.text),
  );

  // Session B: Weighted Interval Scheduling, Exact Levenshtein Edit Distance + Replay Script, & Directed Feedback Vertex Set
  const sessB = new LiveSession("audit50_math");
  const r3 = await sessB.ask(
    "find the exact maximum-weight non-overlapping schedule of intervals [[1, 3, 50], [2, 5, 20], [3, 6, 70], [4, 7, 60]]",
  );
  check(
    "3. Exact Weighted Interval Scheduling -> maximum weight 120",
    r3,
    (r) => /\*\*120\*\*/.test(r.text) && r.circuit !== "conversational_fallback",
  );

  const r4 = await sessB.ask(
    'compute the exact Levenshtein edit distance between strings "exponential" and "polynomial"',
  );
  check(
    "4. Exact Levenshtein Edit Distance + Replay Certificate -> distance 6",
    r4,
    (r) => /\*\*6\*\*/.test(r.text) && r.circuit !== "conversational_fallback",
  );

  const r5 = await sessB.ask(
    "find the exact minimum directed feedback vertex set to make directed adjacency matrix [[0, 1, 0, 0], [0, 0, 1, 1], [1, 0, 0, 0], [0, 1, 0, 0]] acyclic",
  );
  check(
    "5. Exact Minimum Directed Feedback Vertex Set -> size 1 ([1])",
    r5,
    (r) => /\*\*1\*\*/.test(r.text) && /\[\s*1\s*\]/.test(r.text) && r.circuit !== "conversational_fallback",
  );

  // Session C: 556th Epistemic Family (Neuber elastoplastic notch product!) audit -> repair -> follow-up
  const sessC = new LiveSession("audit50_epistemic556");
  const r6 = await sessC.ask(
    "Ingest and audit: A notched Neuber structural aluminum lug has theoretical stress concentration factor 3 and nominal elastic stress 120 MPa. Neuber notch hyperbola product is 165000.",
  );
  check(
    "6. Audit 556th-family Neuber mismatch (129600 vs 165000)",
    r6,
    (r) => /NOT_UNDERSTOOD|PARTIALLY_UNDERSTOOD/.test(r.text) && /129600/.test(r.text),
  );

  const r7 = await sessC.ask("Neuber notch hyperbola product is 129600");
  check(
    "7. Socratic repair -> UNDERSTOOD",
    r7,
    (r) => /\bUNDERSTOOD\b/.test(r.text) && !/\\to`\s*\*\*`NOT_UNDERSTOOD`/.test(r.text),
  );

  const r8 = await sessC.ask("What is the Neuber elastic peak notch stress?");
  check("8. Admitted follow-up elastic peak notch stress = 360 MPa", r8, (r) => /\*\*360 MPa\*\*/.test(r.text));

  // Session D: unkernel-linux VM lifecycle with Python integer partition count p(10) = 42
  const sessD = new LiveSession("audit50_vm");
  const r9 = await sessD.ask("spawn a linux computer");
  const vmMatch = /uk_[a-z0-9_]+/i.exec(r9.text);
  const vmId = vmMatch ? vmMatch[0] : null;
  check("9. Spawn unkernel-linux VM", r9, () => Boolean(vmId));

  if (vmId) {
    const r10 = await sessD.ask(
      `run command \`python3 -c "dp=[1]+[0]*10\nfor k in range(1,11):\n  for n in range(k,11): dp[n]+=dp[n-k]\nprint(dp[10])"\` on ${vmId}`,
    );
    check(
      "10. Execute integer partition count p(10) = 42 in unkernel-linux",
      r10,
      (r) => !/Stopped fail-closed|postcondition not met/i.test(r.text) && /\b42\b/.test(r.text),
    );

    const r11 = await sessD.ask(`terminate computer ${vmId}`);
    check("11. Terminate unkernel-linux VM", r11, (r) => /terminat/i.test(r.text));
  }

  console.log(`\n=== LIVE AUDIT #50 SUMMARY: ${pass}/${total} (${((pass / total) * 100).toFixed(1)}%) ===`);
  if (pass !== total) process.exitCode = 1;
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
