// Live Audit #51: Unscripted multi-surface workspace (.yaml + .py),
// Exact Minimum Coin-Change DP (adversarial greedy trap [1,3,4] -> 6 = [3,3] in 2 coins vs greedy 3!),
// Exact Longest Common Subsequence + Shortest Common Supersequence Dual Certificate,
// Exact Linear-Time Tarjan-SCC 2-SAT Solver, 568th-Family Pitot Airspeed Audit, & unkernel-windows VM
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

  // Session A: Multi-surface .yaml + .py workspace authoring
  const sessA = new LiveSession("audit51_ws");
  const r1 = await sessA.ask(
    "create a yaml config optical_mesh_qos.yaml with 3 traffic classes, ECN thresholds, and PFC watchdog timers",
  );
  check(
    "1. create optical_mesh_qos.yaml",
    r1,
    (r) => r.focusedFile === "optical_mesh_qos.yaml" || /optical_mesh_qos\.yaml/i.test(r.text),
  );

  const r2 = await sessA.ask(
    "create a python file syndrome_table.py that computes a 3-bit XOR parity syndrome and prints self-test ok",
  );
  check(
    "2. create syndrome_table.py",
    r2,
    (r) => r.focusedFile === "syndrome_table.py" || /syndrome_table\.py/i.test(r.text),
  );

  // Session B: Exact Coin-Change DP (adversarial greedy trap!), Exact LCS + SCS Dual, & Exact Tarjan-SCC 2-SAT
  const sessB = new LiveSession("audit51_math");
  const r3 = await sessB.ask(
    "find the exact minimum number of coins and coin multiset from denominations [1, 3, 4] needed to make target amount 6",
  );
  check(
    "3. Exact Minimum Coin-Change DP -> 2 coins ([3, 3], beating greedy 3)",
    r3,
    (r) => /\*\*2\*\*/.test(r.text) && /3\s*,\s*3/.test(r.text) && r.circuit !== "conversational_fallback",
  );

  const r4 = await sessB.ask(
    'find the exact longest common subsequence and shortest common supersequence of strings "AGGTAB" and "GXTXAYB"',
  );
  check(
    '4. Exact LCS + SCS Dual Solver -> LCS "GTAB" (length 4), SCS length 9',
    r4,
    (r) => /GTAB/.test(r.text) && /\*\*4\*\*/.test(r.text) && /\b9\b/.test(r.text) && r.circuit !== "conversational_fallback",
  );

  const r5 = await sessB.ask(
    "solve the 2-SAT CNF formula (x1 OR x2) AND (NOT x1 OR x3) AND (NOT x2 OR NOT x3) AND (x1 OR x3)",
  );
  check(
    "5. Clean 2-SAT CNF Parsing + DPLL Model -> SAT (x1=true, x2=false, x3=true, zero bogus preamble vars!)",
    r5,
    (r) =>
      /SATISFIABLE/i.test(r.text) &&
      !/solve_2_sat/i.test(r.text) &&
      /x1\s*=\s*(?:true|1)/i.test(r.text) &&
      /x2\s*=\s*(?:false|0)/i.test(r.text) &&
      /x3\s*=\s*(?:true|1)/i.test(r.text) &&
      r.circuit !== "conversational_fallback",
  );

  const r5b = await sessB.ask(
    "find the exact minimum scalar multiplications and optimal parenthesization for matrix chain dimensions [10, 30, 5, 60]",
  );
  check(
    "5b. Exact Matrix Chain Multiplication DP -> 4500 scalar multiplications ((A1 * A2) * A3)",
    r5b,
    (r) => /\*\*4500\*\*/.test(r.text) && /\(\(A1 \* A2\) \* A3\)/.test(r.text) && r.circuit !== "conversational_fallback",
  );

  // Session C: 568th Epistemic Family (Pitot-static stagnation flow speed!) audit -> repair -> follow-up
  const sessC = new LiveSession("audit51_epistemic568");
  const r6 = await sessC.ask(
    "Ingest and audit: An aircraft Pitot-static airspeed probe has dynamic stagnation pressure 2250 Pa and freestream air density 1.25 kg/m3. Pitot stagnation flow speed is 82.",
  );
  check(
    "6. Audit 568th-family Pitot mismatch (60 vs 82)",
    r6,
    (r) => /NOT_UNDERSTOOD|PARTIALLY_UNDERSTOOD/.test(r.text) && /\b60\b/.test(r.text),
  );

  const r7 = await sessC.ask("Pitot stagnation flow speed is 60");
  check(
    "7. Socratic repair -> UNDERSTOOD",
    r7,
    (r) => /\bUNDERSTOOD\b/.test(r.text) && !/\\to`\s*\*\*`NOT_UNDERSTOOD`/.test(r.text),
  );

  const r8 = await sessC.ask("What is the Pitot dynamic pressure per unit density?");
  check("8. Admitted follow-up specific dynamic pressure = 1800 m2/s2", r8, (r) => /\*\*1800 m2\/s2\*\*/.test(r.text));

  // Session D: unkernel-windows VM lifecycle with Python Euler totient phi(360) = 96
  const sessD = new LiveSession("audit51_vm");
  const r9 = await sessD.ask("spawn a windows computer");
  const vmMatch = /uk_[a-z0-9_]+/i.exec(r9.text);
  const vmId = vmMatch ? vmMatch[0] : null;
  check("9. Spawn unkernel-windows VM", r9, () => Boolean(vmId));

  if (vmId) {
    const r10 = await sessD.ask(
      `run command \`python3 -c "import math\nprint(sum(1 for k in range(1,361) if math.gcd(k,360)==1))"\` on ${vmId}`,
    );
    check(
      "10. Execute Euler totient phi(360) = 96 in unkernel-windows",
      r10,
      (r) => !/Stopped fail-closed|postcondition not met/i.test(r.text) && /\b96\b/.test(r.text),
    );

    const r11 = await sessD.ask(`terminate computer ${vmId}`);
    check("11. Terminate unkernel-windows VM", r11, (r) => /terminat/i.test(r.text));
  }

  console.log(`\n=== LIVE AUDIT #51 SUMMARY: ${pass}/${total} (${((pass / total) * 100).toFixed(1)}%) ===`);
  if (pass !== total) process.exitCode = 1;
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
