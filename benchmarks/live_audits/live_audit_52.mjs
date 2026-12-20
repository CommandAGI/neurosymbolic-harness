// Live Audit #52: Unscripted multi-surface workspace (.slides.json + .eda.json),
// Exact Minimum Set Cover (adversarial greedy trap [[0,1,2],[2,3],[3,4,5],[1,2,3,4]] -> 2 subsets vs greedy 3!),
// Exact Balanced 2-Way Number Partitioning (adversarial LPT greedy trap [8, 7, 6, 5, 4] -> diff 0: [8,7]=15 vs [6,5,4]=15, beating greedy 17 vs 13!),
// Exact Graph Diameter, Radius & Center Vertices (Floyd-Warshall eccentricities),
// 580th-Family Souders-Brown Epistemic Audit, & unkernel-macos VM Derangements !6 = 265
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

  // Session A: Multi-surface .slides.json + .eda.json workspace authoring
  const sessA = new LiveSession("audit52_ws");
  const r1 = await sessA.ask(
    "create a 4-slide presentation consensus_proofs.slides.json covering FLP impossibility, Paxos quorums, Bracha broadcast, and Chandy-Lamport snapshots",
  );
  check(
    "1. create consensus_proofs.slides.json",
    r1,
    (r) => r.focusedFile === "consensus_proofs.slides.json" || /consensus_proofs\.slides\.json/i.test(r.text),
  );

  const r2 = await sessA.ask(
    "create a circuit board photodiode_tia.eda.json with an InGaAs photodiode, transimpedance op-amp, feedback capacitor, and 16-bit ADC",
  );
  check(
    "2. create photodiode_tia.eda.json",
    r2,
    (r) => r.focusedFile === "photodiode_tia.eda.json" || /photodiode_tia\.eda\.json/i.test(r.text),
  );

  // Session B: Exact Minimum Set Cover (greedy trap!), Exact 2-Way Partition (LPT trap!), & Exact Graph Diameter/Radius/Center
  const sessB = new LiveSession("audit52_math");
  const r3 = await sessB.ask(
    "find the exact minimum set cover of universe [0, 1, 2, 3, 4, 5] from subsets [[0, 1, 2], [2, 3], [3, 4, 5], [1, 2, 3, 4]]",
  );
  check(
    "3. Exact Minimum Set Cover -> 2 subsets ([0, 2], beating greedy 3!)",
    r3,
    (r) => /\*\*2\*\*/.test(r.text) && /0\s*,\s*2/.test(r.text) && r.circuit !== "conversational_fallback",
  );

  const r4 = await sessB.ask(
    "partition the numbers [8, 7, 6, 5, 4] into two subsets minimizing the absolute difference of their sums",
  );
  check(
    "4. Exact Balanced 2-Way Partition -> minimum difference 0 ([8, 7] = 15 vs [6, 5, 4] = 15, beating LPT greedy 4!)",
    r4,
    (r) => /\*\*0\*\*/.test(r.text) && /\b15\b/.test(r.text) && r.circuit !== "conversational_fallback",
  );

  const r5 = await sessB.ask(
    "compute the exact graph diameter, radius, and center vertices of undirected adjacency matrix [[0, 1, 0, 0, 0], [1, 0, 1, 1, 0], [0, 1, 0, 0, 1], [0, 1, 0, 0, 0], [0, 0, 1, 0, 0]]",
  );
  check(
    "5. Exact Graph Diameter, Radius & Center -> diameter 3, radius 2, center [1, 2]",
    r5,
    (r) => /\*\*3\*\*/.test(r.text) && /\*\*2\*\*/.test(r.text) && /1\s*,\s*2/.test(r.text) && r.circuit !== "conversational_fallback",
  );

  // Session C: 580th Epistemic Family (Souders-Brown allowable vapor speed!) audit -> repair -> follow-up
  const sessC = new LiveSession("audit52_epistemic580");
  const r6 = await sessC.ask(
    "Ingest and audit: A vertical Souders-Brown vapor-liquid separator drum has Souders-Brown K factor 0.12 m/s and root liquid-vapor density ratio 25. Souders-Brown allowable vapor speed is 4.8.",
  );
  check(
    "6. Audit 580th-family Souders-Brown mismatch (3 vs 4.8)",
    r6,
    (r) => /NOT_UNDERSTOOD|PARTIALLY_UNDERSTOOD/.test(r.text) && /\b3\b/.test(r.text),
  );

  const r7 = await sessC.ask("Souders-Brown allowable vapor speed is 3");
  check(
    "7. Socratic repair -> UNDERSTOOD",
    r7,
    (r) => /\bUNDERSTOOD\b/.test(r.text) && !/\\to`\s*\*\*`NOT_UNDERSTOOD`/.test(r.text),
  );

  const r8 = await sessC.ask("What is the Souders-Brown squared density ratio?");
  check("8. Admitted follow-up squared density ratio = 625", r8, (r) => /\*\*625\*\*/.test(r.text));

  // Session D: unkernel-macos VM lifecycle with Python Subfactorial Derangements !6 = 265
  const sessD = new LiveSession("audit52_vm");
  const r9 = await sessD.ask("spawn a macos computer");
  const vmMatch = /uk_[a-z0-9_]+/i.exec(r9.text);
  const vmId = vmMatch ? vmMatch[0] : null;
  check("9. Spawn unkernel-macos VM", r9, () => Boolean(vmId));

  if (vmId) {
    const r10 = await sessD.ask(
      `run command \`python3 -c "import itertools\nprint(sum(1 for p in itertools.permutations(range(6)) if all(p[i]!=i for i in range(6))))"\` on ${vmId}`,
    );
    check(
      "10. Execute Derangements !6 = 265 in unkernel-macos",
      r10,
      (r) => !/Stopped fail-closed|postcondition not met/i.test(r.text) && /\b265\b/.test(r.text),
    );

    const r11 = await sessD.ask(`terminate computer ${vmId}`);
    check("11. Terminate unkernel-macos VM", r11, (r) => /terminat/i.test(r.text));
  }

  console.log(`\n=== LIVE AUDIT #52 SUMMARY: ${pass}/${total} (${((pass / total) * 100).toFixed(1)}%) ===`);
  if (pass !== total) process.exitCode = 1;
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
