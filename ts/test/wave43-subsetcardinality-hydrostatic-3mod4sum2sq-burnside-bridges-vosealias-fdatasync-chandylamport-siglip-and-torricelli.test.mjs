import assert from "node:assert/strict";
import test from "node:test";
import { execFileSync } from "node:child_process";

import { EpistemicComprehensionEngine } from "../dist/epistemic-comprehension.js";
import { SoftHardProofPlanner } from "../dist/proof-planner.js";
import { tryMultiTurnDiscourse } from "../dist/multiturn-discourse.js";
import { trySolveWordProblem } from "../dist/general-cognition.js";

const KNOWN = new Set([
  "enterprise", "customer", "paying", "subscriber", "count",
  "fluid", "density", "column", "depth", "hydrostatic", "pressure",
]);
const isKnown = (w) => KNOWN.has(String(w || "").toLowerCase());

test("Wave 43: Taxonomic Subset-Cardinality Monotonicity + Complement Count QA & Hydrostatic Pressure P=rho*g*h conservation repair", async () => {
  // 1a. Subset cardinality violation: Every enterprise customer is a paying subscriber + Paying subscriber count is 1200 + Enterprise customer count is 1500 -> quantitative_inconsistency!
  const engSub = new EpistemicComprehensionEngine();
  const repSubBad = await engSub.ingest(
    "Every enterprise customer is a paying subscriber. Paying subscriber count is 1200. Enterprise customer count is 1500.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(repSubBad.verdict, "UNDERSTOOD");
  assert.ok(repSubBad.gaps.some((g) => g.kind === "quantitative_inconsistency" && /subset-cardinality/i.test(g.detail)));

  // 1b. Socratic repair -> UNDERSTOOD + subset_cardinality_monotonicity probe + Complement Count QA ("how many paying subscribers are not enterprise customers?" -> 750!)
  const subFixed = await engSub.tryResolveClarificationAsync("Enterprise customer count is 450");
  assert.equal(subFixed?.handled, true);
  assert.equal(subFixed?.report?.verdict, "UNDERSTOOD");
  assert.ok(subFixed?.report?.probes.some((p) => p.kind === "subset_cardinality_monotonicity" && p.passed === true));

  const qaComp = engSub.tryAnswerFollowUp("Based on that audit, how many paying subscribers are not enterprise customers?");
  assert.equal(qaComp?.route, "comprehension:admitted_subset_complement_count");
  assert.match(qaComp?.answer || "", /^\*\*750\*\*/);

  // 2. Hydrostatic Gauge Pressure Conservation: 1.0 kg/L (=1000 kg/m^3) * 9.81 m/s^2 * 10 m = 98.1 kPa != 140 kPa + Socratic repair -> UNDERSTOOD!
  const engHyd = new EpistemicComprehensionEngine();
  const repHydBad = await engHyd.ingest(
    "Fluid density is 1 kg/L. Column depth is 10 m. Hydrostatic pressure is 140 kPa.",
    { isKnownSymbol: isKnown },
  );
  assert.notEqual(repHydBad.verdict, "UNDERSTOOD");
  assert.ok(repHydBad.probes.some((p) => p.kind === "physical_law_conservation" && p.passed === false));

  const hydFixed = await engHyd.tryResolveClarificationAsync("Hydrostatic pressure is 98.1 kPa");
  assert.equal(hydFixed?.handled, true);
  assert.equal(hydFixed?.report?.verdict, "UNDERSTOOD");
  assert.ok(hydFixed?.report?.probes.every((p) => p.passed === true));
});

test("Wave 43: Prime 3 mod 4 Sum-of-Two-Squares Obstruction, Burnside's Lemma, Bridges -> Articulation Points, Vose Alias O(1), fdatasync/rename, Chandy-Lamport, CLIP vs SigLIP & Torricelli", () => {
  const planner = new SoftHardProofPlanner();

  // 1. Prime p ≡ 3 (mod 4) Sum-of-Two-Squares Obstruction & Burnside's Orbit-Counting Lemma
  const p3m4 = planner.proveMathGoal(
    "prove that no prime p congruent to 3 mod 4 can be written as a sum of two integer squares a^2 + b^2",
  );
  assert.equal(p3m4.verdict, "HARD_VERIFIED");
  assert.match(p3m4.markdownSummary, /quadratic_nonresidue_minus_one_euler_criterion/);

  const burn = planner.proveMathGoal(
    "prove Burnsides orbit-counting lemma that the number of orbits |X / G| equals (1 / |G|) sum_{g in G} |X^g|",
  );
  assert.equal(burn.verdict, "HARD_VERIFIED");
  assert.match(burn.markdownSummary, /fubini_incidence_double_counting/);

  // 2. Multi-Turn Tarjan Bridges -> Articulation Points & Vose Alias O(1) Sampler in python3 -I
  const br = tryMultiTurnDiscourse({
    prompt: "write a python function `find_bridges(n, edges)` finding all critical bridge edges in an undirected graph in O(V + E) time using Tarjans DFS",
    history: [],
  });
  assert.equal(br?.route, "discourse:code_tarjan_graph_bridges");
  execFileSync("python3", ["-I", "-c", br.pythonCodeToVerify], { timeout: 1500 });

  const art = tryMultiTurnDiscourse({
    prompt: "now write `find_articulation_points(n, edges)` finding all cut-vertices (articulation points) in O(V + E) time",
    history: [
      { role: "user", text: "write find_bridges" },
      { role: "assistant", text: br.answer },
    ],
  });
  assert.equal(art?.route, "discourse:code_tarjan_articulation_points");
  execFileSync("python3", ["-I", "-c", art.pythonCodeToVerify], { timeout: 1500 });

  const alias = tryMultiTurnDiscourse({
    prompt: "write a python `VoseAliasSampler` class preprocessing discrete weights in O(K) time and drawing categorical samples in O(1) time using Voses alias method",
    history: [],
  });
  assert.equal(alias?.route, "discourse:code_vose_alias_o1_sampler");
  execFileSync("python3", ["-I", "-c", alias.pythonCodeToVerify], { timeout: 1500 });

  // 3. fsync vs fdatasync + atomic rename, Chandy-Lamport Snapshots, CLIP vs SigLIP, and Torricelli Efflux
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "what is the difference between fsync() and fdatasync() on Linux, and why can write() + rename() without fsync leave a 0-byte file after power loss?",
      history: [],
    })?.route,
    "discourse:sys_linux_fsync_fdatasync_atomic_rename",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "how does the Chandy-Lamport distributed snapshot algorithm record a causally consistent global cut and in-flight FIFO channel messages without stopping execution?",
      history: [],
    })?.route,
    "discourse:dist_chandy_lamport_consistent_cut_snapshot",
  );
  assert.equal(
    tryMultiTurnDiscourse({
      prompt: "compare CLIP symmetric InfoNCE contrastive loss against SigLIP pairwise sigmoid loss for vision-language pretraining",
      history: [],
    })?.route,
    "discourse:ml_clip_infonce_vs_siglip_sigmoid_loss",
  );

  const torr = trySolveWordProblem(
    "using Torricellis law, water drains through a circular orifice of radius 2 cm located at a depth of 5 m below the surface of an open tank (discharge coefficient 0.62). what is the ideal efflux speed and volumetric discharge flow rate?",
  );
  assert.equal(torr?.route, "general:torricelli_efflux_and_flow_rate");
  assert.match(torr?.answer || "", /9\.90\\text\{ m\/s\}[\s\S]*7\.72\\text\{ L\/s\}/);
});
