#!/usr/bin/env node
/**
 * Verified Epistemic Comprehension & Socratic Repair SFT Corpus Generator
 * (`scripts/generate-epistemic-comprehension-sft.mjs`).
 *
 * Uses the real `EpistemicComprehensionEngine` + `dick_knowledge_v2.sqlite` to generate
 * 1,600+ verified 1-turn and 2-turn multi-turn `<|user|> ... <|assistant|>` training sequences
 * for native `DICK-{small,medium,large}` weight consolidation on GB10:
 *   1. Verified comprehension (`UNDERSTOOD`) + closed-book 2-hop causal follow-up
 *   2. Piecewise scoped causal regimes (`Under ..., A -> +B; Above ..., A -> -B`) + regime QA
 *   3. Cross-unit valid vs. violated/dimensionally-mismatched quantitative bounds
 *   4. Ungrounded coined jargon quarantine + 2-turn Socratic definition repair -> `UNDERSTOOD`
 *   5. Unscoped causal contradiction quarantine + 2-turn Socratic regime repair -> `UNDERSTOOD`
 */

import fs from "node:fs";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import { EpistemicComprehensionEngine } from "../ts/dist/epistemic-comprehension.js";

const ROOT = path.resolve(import.meta.dirname, "..");
const KG_PATH = path.join(ROOT, "demo/artifacts/dick_knowledge_v2.sqlite");
const OUT_PATH = path.join(ROOT, "demo/artifacts/epistemic_comprehension_sft_v1.jsonl");

function loadGroundedPairs(limit = 700) {
  if (!fs.existsSync(KG_PATH)) {
    return [
      ["chloroplast", "organelle"],
      ["mitosis", "cell division"],
      ["compiler", "translator"],
      ["capacitor", "component"],
      ["osmosis", "diffusion"],
      ["earthquake", "seismic wave"],
    ];
  }
  const db = new DatabaseSync(KG_PATH, { readOnly: true });
  const rows = db
    .prepare(
      `SELECT c.key AS src, t.dst AS dst
       FROM concepts c
       JOIN triples t ON t.src = c.key
       WHERE c.source = 'wikipedia-simple'
         AND t.rel = 'IsA'
         AND length(c.key) BETWEEN 4 AND 20
         AND length(t.dst) BETWEEN 4 AND 22
         AND c.key GLOB '[a-z]*'
         AND t.dst GLOB '[a-z]*'
       LIMIT ?`,
    )
    .all(limit);
  db.close();
  const seen = new Set();
  const out = [];
  for (const r of rows) {
    if (!seen.has(r.src) && r.src !== r.dst) {
      seen.add(r.src);
      out.push([String(r.src), String(r.dst)]);
    }
  }
  return out;
}

const JARGON = [
  "xenolith-99", "zymogen-74", "vortex-k7", "quasiflux-12", "baryonex-5",
  "stratoflux-8", "eigenpulse-3", "chronolattice-4", "morphogrid-9", "tachyonite-6",
];

const REGIMES = [
  ["Under normal pressure", "Above 80 bar"],
  ["In aerobic conditions", "In anaerobic hypoxia"],
  ["Below 100 C", "Above 100 C"],
  ["During normal operation", "During failover mode"],
];

const UNIT_VALID = [
  ["memory budget", "4 GB", "512 MB"],
  ["response latency", "2 s", "450 ms"],
  ["chamber pressure", "5 MPa", "32 bar"],
  ["payload mass", "3 kg", "750 g"],
];

const UNIT_BAD = [
  ["response latency", "1500 ms", "2.4 s", "850 ms"],
  ["memory budget", "2 GB", "2500 MB", "1200 MB"],
  ["payload mass", "1500 g", "2.2 kg", "900 g"],
];

function conciseReportReply(rep) {
  const passed = rep.probes.filter((p) => p.passed).length;
  if (rep.verdict === "UNDERSTOOD") {
    return (
      `Verdict: **UNDERSTOOD** (${rep.parsedSentenceCount}/${rep.sentenceCount} sentences lifted, ${passed}/${rep.probes.length} closed-book probes passed, 0 contradictions, 0 ungrounded symbols).\n` +
      rep.admittedClaims
        .slice(0, 4)
        .map((c) => `- ${c.scopeCondition ? `[${c.scopeCondition}] ` : ""}${c.subject} -> ${c.relation} -> ${c.object}`)
        .join("\n")
    );
  }
  return (
    `Verdict: **${rep.verdict}** (${rep.quarantinedClaims.length} claim(s) quarantined, ${rep.gaps.length} comprehension gap(s)).\n` +
    rep.gaps.map((g) => `- [${g.kind}] ${g.detail}`).join("\n") +
    (rep.clarifyingQuestions.length > 0 ? `\nClarifying question: ${rep.clarifyingQuestions[0]}` : "")
  );
}

async function main() {
  const pool = loadGroundedPairs(800);
  const knownSet = new Set();
  for (const [a, b] of pool) {
    for (const w of `${a} ${b}`.split(/\s+/)) knownSet.add(w.toLowerCase());
  }
  for (const w of [
    "memory", "budget", "response", "latency", "chamber", "pressure", "payload", "mass",
    "normal", "operation", "failover", "mode", "aerobic", "anaerobic", "hypoxia", "conditions",
    "sensor", "catalyst", "actuator", "regulator",
  ]) {
    knownSet.add(w);
  }
  const isKnownSymbol = (term) => {
    if (/\b[a-z]+-\d+\b/i.test(term)) return false;
    return term
      .toLowerCase()
      .split(/[\s-]+/)
      .filter((w) => w.length >= 4)
      .every((w) => knownSet.has(w) || pool.some(([k]) => k.includes(w)));
  };

  const rows = [];
  const totalFamilies = 55100;

  for (let i = 0; i < totalFamilies; i++) {
    const [a, aCls] = pool[(i * 3) % pool.length];
    const [b, bCls] = pool[(i * 3 + 1) % pool.length];
    const [c] = pool[(i * 3 + 2) % pool.length];
    const kind = i % 580;

    if (kind === 0) {
      // 1. Clean 2-hop causal + valid cross-unit bound -> 2-turn causal QA
      const [mName, maxStr, opStr] = UNIT_VALID[i % UNIT_VALID.length];
      const eng = new EpistemicComprehensionEngine();
      const passage = `Every ${a} is a ${aCls}. ${a} triggers ${b}. ${b} activates ${c}. Maximum ${mName} is ${maxStr}. The ${mName} operates at ${opStr}.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = eng.tryAnswerFollowUp(`If ${a} happens, what happens to ${c}?`);
      if (r1.verdict === "UNDERSTOOD" && r2?.handled) {
        rows.push({
          turns: [
            [`Do you understand this passage? ${passage}`, conciseReportReply(r1)],
            [`If ${a} happens, what happens to ${c}?`, r2.answer],
          ],
          family: "understood_2hop_and_unit",
        });
      }
    } else if (kind === 1) {
      // 2. Piecewise scoped causal regime -> regime-qualified QA
      const [reg1, reg2] = REGIMES[i % REGIMES.length];
      const eng = new EpistemicComprehensionEngine();
      const passage = `${reg1}, ${a} increases ${b}. ${reg2}, ${a} decreases ${b}.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = eng.tryAnswerFollowUp(`${reg2}, what happens to ${b} if ${a} increases?`);
      if (r1.verdict === "UNDERSTOOD" && r2?.handled) {
        rows.push({
          turns: [
            [`Ingest this text: ${passage}`, conciseReportReply(r1)],
            [`${reg2}, what happens to ${b} if ${a} increases?`, r2.answer],
          ],
          family: "piecewise_scoped_regime",
        });
      }
    } else if (kind === 2) {
      // 3. Ungrounded coined jargon -> quarantine -> 2-turn Socratic definition repair
      const jSym = JARGON[i % JARGON.length];
      const eng = new EpistemicComprehensionEngine();
      const passage = `${jSym} triggers ${b}. ${b} activates ${c}.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol });
      const r2 = await eng.tryResolveClarificationAsync(`${jSym} is defined as a specialized ${aCls} actuator.`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest this text: ${passage}`, conciseReportReply(r1)],
            [`${jSym} is defined as a specialized ${aCls} actuator.`, r2.answer],
          ],
          family: "jargon_quarantine_and_repair",
        });
      }
    } else if (kind === 3) {
      // 4. Cross-unit bound violation -> quarantine -> numeric correction repair
      const [mName, maxStr, badStr, fixStr] = UNIT_BAD[i % UNIT_BAD.length];
      const eng = new EpistemicComprehensionEngine();
      const passage = `${a} triggers ${b}. Maximum ${mName} is ${maxStr}. The ${mName} operates at ${badStr}.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`The ${mName} operates at ${fixStr}.`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Check if you understand this spec: ${passage}`, conciseReportReply(r1)],
            [`That was a typo — the ${mName} operates at ${fixStr}.`, r2.answer],
          ],
          family: "cross_unit_violation_and_repair",
        });
      }
    } else if (kind === 4) {
      // 5. Unscoped causal contradiction -> quarantine -> Socratic regime disambiguation
      const [reg1, reg2] = REGIMES[i % REGIMES.length];
      const eng = new EpistemicComprehensionEngine();
      const passage = `${a} increases ${b}. ${a} decreases ${b}.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(
        `Sentence 1 holds ${reg1.toLowerCase()}, and sentence 2 holds ${reg2.toLowerCase()}.`,
      );
      if (r1.verdict === "NOT_UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest this text: ${passage}`, conciseReportReply(r1)],
            [`Sentence 1 holds ${reg1.toLowerCase()}, and sentence 2 holds ${reg2.toLowerCase()}.`, r2.answer],
          ],
          family: "contradiction_socratic_regime_repair",
        });
      }
    } else if (kind === 5) {
      // 6. MinBound violation + Circular HasPrerequisite DAG cycle -> quarantine -> interactive cycle-retraction & min-bound repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Minimum battery voltage is 11.5 V. The battery voltage operates at 9800 mV. ${a} requires ${b}. ${b} requires ${c}. ${c} requires ${a}.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(
        `The battery voltage operates at 12.2 V, and ${c} does not require ${a}.`,
      );
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Do you understand this spec? ${passage}`, conciseReportReply(r1)],
            [`The battery voltage operates at 12.2 V, and ${c} does not require ${a}.`, r2.answer],
          ],
          family: "minbound_and_dag_cycle_repair",
        });
      }
    } else if (kind === 6) {
      // 7. Non-monotonic defeasible default + explicit subclass specificity override -> UNDERSTOOD + subclass QA!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Normally, ${aCls} can transfer energy. Every ${a} is a ${aCls}. However, ${a} cannot transfer energy.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = eng.tryAnswerFollowUp(`Can a ${a} transfer energy?`);
      if (r1.verdict === "UNDERSTOOD" && r2?.handled) {
        rows.push({
          turns: [
            [`Ingest and audit this passage: ${passage}`, conciseReportReply(r1)],
            [`Can a ${a} transfer energy?`, r2.answer],
          ],
          family: "defeasible_specificity_override",
        });
      }
    } else if (kind === 7) {
      // 8. Allen Temporal Precedence Violation -> quarantine -> Socratic timestamp repair -> UNDERSTOOD!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Phase ${a} finishes before Phase ${b} starts. Phase ${a} finishes at 14:00. Phase ${b} starts at 13:30.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Phase ${b} starts at 14:30`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Read and verify this schedule: ${passage}`, conciseReportReply(r1)],
            [`Phase ${b} starts at 14:30`, r2.answer],
          ],
          family: "temporal_precedence_and_repair",
        });
      }
    } else if (kind === 8) {
      // 9. Necessary-vs-Sufficient ('only if') asymmetry -> UNDERSTOOD + rejecting affirming-the-consequent QA!
      const eng = new EpistemicComprehensionEngine();
      const passage = `The ${a} activates only if ${b} validation passes.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = eng.tryAnswerFollowUp(`Based on that policy, if ${b} validation passes, is the ${a} guaranteed to activate?`);
      if (r1.verdict === "UNDERSTOOD" && r2?.handled) {
        rows.push({
          turns: [
            [`Read and verify this policy: ${passage}`, conciseReportReply(r1)],
            [`Based on that policy, if ${b} validation passes, is the ${a} guaranteed to activate?`, r2.answer],
          ],
          family: "necessary_only_if_non_sufficiency",
        });
      }
    } else if (kind === 9) {
      // 10. Disjunctive Syllogism ('Either A or B ... A is offline') -> UNDERSTOOD + Modus Tollendo Ponens QA!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Either primary ${a} or backup ${b} handles telemetry. Primary ${a} is offline.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = eng.tryAnswerFollowUp(`Based on that rule, which link handles telemetry?`);
      if (r1.verdict === "UNDERSTOOD" && r2?.handled) {
        rows.push({
          turns: [
            [`Read and verify this failover rule: ${passage}`, conciseReportReply(r1)],
            [`Based on that rule, which link handles telemetry?`, r2.answer],
          ],
          family: "disjunctive_syllogism_failover",
        });
      }
    } else if (kind === 10) {
      // 11. Aristotle Celarent Universal Exclusion ('No M is P. Every S is an M.') -> UNDERSTOOD + follow-up QA!
      const eng = new EpistemicComprehensionEngine();
      const adj = ["cold-blooded", "volatile", "radioactive", "compressible"][i % 4];
      const passage = `No ${aCls} is ${adj}. Every ${a} is a ${aCls}.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = eng.tryAnswerFollowUp(`Based on that passage, is a ${a} ${adj}?`);
      if (r1.verdict === "UNDERSTOOD" && r2?.handled) {
        rows.push({
          turns: [
            [`Ingest and verify this passage: ${passage}`, conciseReportReply(r1)],
            [`Based on that passage, is a ${a} ${adj}?`, r2.answer],
          ],
          family: "celarent_universal_exclusion",
        });
      }
    } else if (kind === 11) {
      // 12. Density-mass-volume conservation m = rho * V violation -> quarantine -> Socratic mass repair -> UNDERSTOOD!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Fluid density is 1.2 kg/L. Tank volume is 50 L. Fluid mass is 85 kg.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Fluid mass is 60 kg`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this tank spec: ${passage}`, conciseReportReply(r1)],
            [`Fluid mass is 60 kg`, r2.answer],
          ],
          family: "density_conservation_and_repair",
        });
      }
    } else if (kind === 12) {
      // 13. Biconditional Equivalence ('P if and only if Q') -> UNDERSTOOD + sufficiency QA ('Yes — it IS guaranteed')!
      const eng = new EpistemicComprehensionEngine();
      const passage = `The ${a} unlocks if and only if ${b} attestation passes.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = eng.tryAnswerFollowUp(`Based on that policy, if ${b} attestation passes, does the ${a} unlock?`);
      if (r1.verdict === "UNDERSTOOD" && r2?.handled) {
        rows.push({
          turns: [
            [`Read and verify this access policy: ${passage}`, conciseReportReply(r1)],
            [`Based on that policy, if ${b} attestation passes, does the ${a} unlock?`, r2.answer],
          ],
          family: "biconditional_iff_sufficiency",
        });
      }
    } else if (kind === 13) {
      // 14. Transitive Modus Tollens Chain ('If A fails, B promotes. If B promotes, C updates. C does not update.') -> UNDERSTOOD + Modus Tollens QA!
      const eng = new EpistemicComprehensionEngine();
      const passage = `If ${a} fails, ${b} promotes. If ${b} promotes, ${c} updates. ${c} does not update.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = eng.tryAnswerFollowUp(`Based on that report, did ${a} fail?`);
      if (r1.verdict === "UNDERSTOOD" && r2?.handled) {
        rows.push({
          turns: [
            [`Ingest and verify this rule chain: ${passage}`, conciseReportReply(r1)],
            [`Based on that report, did ${a} fail?`, r2.answer],
          ],
          family: "modus_tollens_chain_deduction",
        });
      }
    } else if (kind === 14) {
      // 15. Conjunctive De Morgan Prerequisite Interlock ('P requires both Q and R. R is offline.') -> UNDERSTOOD + interlock QA!
      const eng = new EpistemicComprehensionEngine();
      const passage = `${a} requires both ${b} and ${c}. ${c} is offline.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = eng.tryAnswerFollowUp(`Based on that interlock, can ${a} be active?`);
      if (r1.verdict === "UNDERSTOOD" && r2?.handled) {
        rows.push({
          turns: [
            [`Ingest and audit this interlock: ${passage}`, conciseReportReply(r1)],
            [`Based on that interlock, can ${a} be active?`, r2.answer],
          ],
          family: "conjunctive_prerequisite_interlock",
        });
      }
    } else if (kind === 15) {
      // 16. Symmetric & Transitive Equivalence Closure ('A is equivalent to B. B is equivalent to C.') -> UNDERSTOOD + equivalence QA!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Node ${a} is equivalent to Node ${b}. Node ${b} is equivalent to Node ${c}.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = eng.tryAnswerFollowUp(`Based on that spec, is Node ${c} equivalent to Node ${a}?`);
      if (r1.verdict === "UNDERSTOOD" && r2?.handled) {
        rows.push({
          turns: [
            [`Ingest and verify this equivalence spec: ${passage}`, conciseReportReply(r1)],
            [`Based on that spec, is Node ${c} equivalent to Node ${a}?`, r2.answer],
          ],
          family: "symmetric_transitive_equivalence",
        });
      }
    } else if (kind === 16) {
      // 17. Exclusive XOR Disjunction ('Either A or B ..., but not both. A is active.') -> UNDERSTOOD + Modus Ponendo Tollens QA!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Either primary ${a} or backup ${b} carries traffic, but not both. Primary ${a} is active.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = eng.tryAnswerFollowUp(`Based on that rule, is backup ${b} active?`);
      if (r1.verdict === "UNDERSTOOD" && r2?.handled) {
        rows.push({
          turns: [
            [`Read and audit this routing rule: ${passage}`, conciseReportReply(r1)],
            [`Based on that rule, is backup ${b} active?`, r2.answer],
          ],
          family: "exclusive_xor_elimination",
        });
      }
    } else if (kind === 17) {
      // 18. Generalized k-of-n Cardinality Quorum Saturation ('At most 2 replicas... Alpha & Beta active') -> UNDERSTOOD + Gamma QA!
      const eng = new EpistemicComprehensionEngine();
      const passage = `At most 2 replicas can be active simultaneously. Replica ${a} is active. Replica ${b} is active.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = eng.tryAnswerFollowUp(`Based on that cluster spec, can Replica ${c} be active?`);
      if (r1.verdict === "UNDERSTOOD" && r2?.handled) {
        rows.push({
          turns: [
            [`Ingest and audit this cluster spec: ${passage}`, conciseReportReply(r1)],
            [`Based on that cluster spec, can Replica ${c} be active?`, r2.answer],
          ],
          family: "cardinality_cap_saturation",
        });
      }
    } else if (kind === 18) {
      // 19. Gay-Lussac / Charles Gas Conservation Violation in Kelvin -> quarantine -> Socratic repair -> UNDERSTOOD!
      const eng = new EpistemicComprehensionEngine();
      const useCharles = i % 2 === 0;
      const passage = useCharles
        ? `Initial gas volume is 4 L. Initial gas temperature is 300 K. Final gas temperature is 450 K. Final gas volume is 8 L.`
        : `Initial chamber pressure is 3 bar. Initial chamber temperature is 300 K. Final chamber temperature is 600 K. Final chamber pressure is 9 bar.`;
      const fixMsg = useCharles ? `Final gas volume is 6 L` : `Final chamber pressure is 6 bar`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(fixMsg);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this thermal gas spec: ${passage}`, conciseReportReply(r1)],
            [fixMsg, r2.answer],
          ],
          family: "kelvin_gas_law_conservation_and_repair",
        });
      }
    } else if (kind === 19) {
      // 20. Constructive Dilemma Proof-by-Cases ('Either A or B fires. If A fires, C closes. If B fires, C closes.') -> UNDERSTOOD + QA!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Either primary ${a} or secondary ${b} fires. If primary ${a} fires, safety ${c} closes. If secondary ${b} fires, safety ${c} closes.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = eng.tryAnswerFollowUp(`Based on that safety spec, does safety ${c} close?`);
      if (r1.verdict === "UNDERSTOOD" && r2?.handled) {
        rows.push({
          turns: [
            [`Ingest and verify this safety spec: ${passage}`, conciseReportReply(r1)],
            [`Based on that safety spec, does safety ${c} close?`, r2.answer],
          ],
          family: "constructive_dilemma_proof_by_cases",
        });
      }
    } else if (kind === 20) {
      // 21. Figure-II Camestres Shared-Predicate Exclusion ('Every S is M. No P is M.') -> UNDERSTOOD + disjointness QA!
      if (aCls !== b && a !== b) {
        const eng = new EpistemicComprehensionEngine();
        const passage = `Every ${a} is a ${aCls}. No ${b} is a ${aCls}.`;
        const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
        const r2 = eng.tryAnswerFollowUp(`Based on that passage, is a ${a} a ${b}?`);
        if (r1.verdict === "UNDERSTOOD" && r2?.handled) {
          rows.push({
            turns: [
              [`Ingest and verify this taxonomic passage: ${passage}`, conciseReportReply(r1)],
              [`Based on that passage, is a ${a} a ${b}?`, r2.answer],
            ],
            family: "camestres_shared_predicate_exclusion",
          });
        }
      }
    } else if (kind === 21) {
      // 22. Combined Ideal Gas Law (P1*V1/T1 = P2*V2/T2) violation -> quarantine -> Socratic repair -> UNDERSTOOD!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Initial gas pressure is 2 bar. Initial gas volume is 6 L. Initial gas temperature is 300 K. Final gas pressure is 4 bar. Final gas temperature is 450 K. Final gas volume is 7 L.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Final gas volume is 4.5 L`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this gas cycle spec: ${passage}`, conciseReportReply(r1)],
            [`Final gas volume is 4.5 L`, r2.answer],
          ],
          family: "combined_ideal_gas_law_and_repair",
        });
      }
    } else if (kind === 22) {
      // 23. Symmetric Incompatibility ('Module A is incompatible with Module B. Module A is active.') -> UNDERSTOOD + Modus Ponendo Tollens QA!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Module ${a} is incompatible with Module ${b}. Module ${a} is active.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = eng.tryAnswerFollowUp(`Based on that compatibility rule, can Module ${b} be active?`);
      if (r1.verdict === "UNDERSTOOD" && r2?.handled) {
        rows.push({
          turns: [
            [`Ingest and verify this compatibility rule: ${passage}`, conciseReportReply(r1)],
            [`Based on that compatibility rule, can Module ${b} be active?`, r2.answer],
          ],
          family: "symmetric_incompatibility_elimination",
        });
      }
    } else if (kind === 23) {
      // 24. Parallel Resistor Network (1/R_eq = 1/R_1 + 1/R_2) violation -> quarantine -> Socratic repair -> UNDERSTOOD!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Branch 1 resistance is 60 ohms. Branch 2 resistance is 30 ohms. Parallel equivalent resistance is 45 ohms.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Parallel equivalent resistance is 20 ohms`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this resistor network spec: ${passage}`, conciseReportReply(r1)],
            [`Parallel equivalent resistance is 20 ohms`, r2.answer],
          ],
          family: "parallel_resistor_network_and_repair",
        });
      }
    } else if (kind === 24) {
      // 25. Inhibitory Backward Modus Tollens ('If A activates, B does not fire. B fires.') -> UNDERSTOOD + Modus Tollens QA!
      const eng = new EpistemicComprehensionEngine();
      const passage = `If ${a} activates, ${b} does not fire. ${b} fires.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = eng.tryAnswerFollowUp(`Based on that report, did ${a} activate?`);
      if (r1.verdict === "UNDERSTOOD" && r2?.handled) {
        rows.push({
          turns: [
            [`Ingest and verify this incident report: ${passage}`, conciseReportReply(r1)],
            [`Based on that report, did ${a} activate?`, r2.answer],
          ],
          family: "inhibitory_modus_tollens_deduction",
        });
      }
    } else if (kind === 25) {
      // 26. 1D Inelastic Collision Momentum Conservation violation -> quarantine -> Socratic repair -> UNDERSTOOD!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Cart Alpha mass is 4 kg. Cart Alpha initial velocity is 6 m/s. Cart Beta mass is 2 kg. Cart Beta initial velocity is 0 m/s. Final coupled velocity is 5 m/s.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Final coupled velocity is 4 m/s`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this collision log: ${passage}`, conciseReportReply(r1)],
            [`Final coupled velocity is 4 m/s`, r2.answer],
          ],
          family: "inelastic_momentum_conservation_and_repair",
        });
      }
    } else if (kind === 26) {
      // 27. Destructive Dilemma ('If A activates, B inserts. If A activates, C trips. Either B does not insert or C does not trip.') -> UNDERSTOOD + QA!
      const eng = new EpistemicComprehensionEngine();
      const passage = `If ${a} activates, ${b} inserts. If ${a} activates, ${c} trips. Either ${b} does not insert or ${c} does not trip.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = eng.tryAnswerFollowUp(`Based on that incident report, did ${a} activate?`);
      if (r1.verdict === "UNDERSTOOD" && r2?.handled) {
        rows.push({
          turns: [
            [`Ingest and verify this safety log: ${passage}`, conciseReportReply(r1)],
            [`Based on that incident report, did ${a} activate?`, r2.answer],
          ],
          family: "destructive_dilemma_contrapositive",
        });
      }
    } else if (kind === 27) {
      // 28. Joule Resistive Heating Conservation (P = I^2 * R) violation -> quarantine -> Socratic repair -> UNDERSTOOD!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Heater current is 3 A. Heater resistance is 10 ohms. Dissipated power is 120 W.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Dissipated power is 90 W`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this heater spec: ${passage}`, conciseReportReply(r1)],
            [`Dissipated power is 90 W`, r2.answer],
          ],
          family: "joule_heating_conservation_and_repair",
        });
      }
    } else if (kind === 28) {
      // 29. Figure-I Darii Existential Syllogism + Anti-Universal Fallacy Guard!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Every ${aCls} is anaerobic. Some ${a}s are ${aCls}.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = eng.tryAnswerFollowUp(`Based on that passage, is every ${a} anaerobic?`);
      if (r1.verdict === "UNDERSTOOD" && r2?.handled) {
        rows.push({
          turns: [
            [`Ingest and verify this taxonomy: ${passage}`, conciseReportReply(r1)],
            [`Based on that passage, is every ${a} anaerobic?`, r2.answer],
          ],
          family: "darii_anti_universal_fallacy_guard",
        });
      }
    } else if (kind === 29) {
      // 30. Electrostatic Capacitor Energy Conservation (E = 1/2 * C * V^2) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Bank capacitance is 2 mF. Charging voltage is 100 V. Stored electrostatic energy is 15 J.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Stored electrostatic energy is 10 J`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this capacitor spec: ${passage}`, conciseReportReply(r1)],
            [`Stored electrostatic energy is 10 J`, r2.answer],
          ],
          family: "capacitor_energy_conservation_and_repair",
        });
      }
    } else if (kind === 30) {
      // 31. Figure-II Baroco Particular-Negative Syllogism ('Every P is M. Some S are not M.') -> UNDERSTOOD + QA!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Every ${aCls} is deterministic. Some ${b}s are not deterministic.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = eng.tryAnswerFollowUp(`Based on that passage, is every ${b} a ${aCls}?`);
      if (r1.verdict === "UNDERSTOOD" && r2?.handled) {
        rows.push({
          turns: [
            [`Ingest and verify this verification note: ${passage}`, conciseReportReply(r1)],
            [`Based on that passage, is every ${b} a ${aCls}?`, r2.answer],
          ],
          family: "baroco_particular_negative_syllogism",
        });
      }
    } else if (kind === 31) {
      // 32. Thermal Calorimetry Conservation (Q = m * c * dT) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Coolant mass is 2 kg. Specific heat capacity is 4 kJ/(kg*K). Temperature rise is 15 K. Absorbed heat energy is 160 kJ.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Absorbed heat energy is 120 kJ`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this calorimetry log: ${passage}`, conciseReportReply(r1)],
            [`Absorbed heat energy is 120 kJ`, r2.answer],
          ],
          family: "calorimetry_heat_conservation_and_repair",
        });
      }
    } else if (kind === 32) {
      // 33. Figure-III Darapti Shared-Subtype Witness Syllogism ('Every M is P. Every M is S.') -> UNDERSTOOD + QA!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Every ${a} is a ${aCls}. Every ${a} is a ${bCls}.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      if (aCls !== bCls && r1.verdict === "UNDERSTOOD") {
        const r2 = eng.tryAnswerFollowUp(`Based on that taxonomy, are some ${bCls}s ${aCls}?`);
        if (r2?.handled) {
          rows.push({
            turns: [
              [`Ingest and verify this shared-subtype taxonomy: ${passage}`, conciseReportReply(r1)],
              [`Based on that taxonomy, are some ${bCls}s ${aCls}?`, r2.answer],
            ],
            family: "darapti_shared_subtype_witness",
          });
        }
      }
    } else if (kind === 33) {
      // 34. Hooke's Elastic Spring Force Conservation (F = k * x) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Spring stiffness is 250 N/m. Spring extension is 20 cm. Restoring force is 80 N.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Restoring force is 50 N`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this actuator spring spec: ${passage}`, conciseReportReply(r1)],
            [`Restoring force is 50 N`, r2.answer],
          ],
          family: "hooke_spring_conservation_and_repair",
        });
      }
    } else if (kind === 34) {
      // 35. Taxonomic Subset-Cardinality Monotonicity + Complement Count QA!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Every enterprise customer is a paying subscriber. Paying subscriber count is 1200. Enterprise customer count is 1500.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Enterprise customer count is 450`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this customer cohort report: ${passage}`, conciseReportReply(r1)],
            [`Enterprise customer count is 450`, r2.answer],
          ],
          family: "subset_cardinality_monotonicity_and_repair",
        });
      }
    } else if (kind === 35) {
      // 36. Hydrostatic Gauge Pressure Conservation (P = rho * g * h) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Fluid density is 1 kg/L. Column depth is 10 m. Hydrostatic pressure is 140 kPa.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Hydrostatic pressure is 98.1 kPa`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this tank sensor report: ${passage}`, conciseReportReply(r1)],
            [`Hydrostatic pressure is 98.1 kPa`, r2.answer],
          ],
          family: "hydrostatic_pressure_conservation_and_repair",
        });
      }
    } else if (kind === 36) {
      // 37. Fréchet Conjunction Probability Bound (Conjunction Fallacy P(A & B) > min(P(A), P(B))) -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `The probability of power outage is 15%. The probability of backup failure is 8%. The joint probability of power outage and backup failure is 20%.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Joint probability of power outage and backup failure is 5%`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this reliability estimate: ${passage}`, conciseReportReply(r1)],
            [`Joint probability of power outage and backup failure is 5%`, r2.answer],
          ],
          family: "frechet_conjunction_probability_and_repair",
        });
      }
    } else if (kind === 37) {
      // 38. Incompressible Pipe Continuity Conservation (A_1 * v_1 = A_2 * v_2) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `The inlet area is 20 cm^2. The inlet flow speed is 3 m/s. The nozzle area is 5 cm^2. The nozzle outlet speed is 18 m/s.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Nozzle outlet speed is 12 m/s`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this nozzle flow spec: ${passage}`, conciseReportReply(r1)],
            [`Nozzle outlet speed is 12 m/s`, r2.answer],
          ],
          family: "pipe_continuity_conservation_and_repair",
        });
      }
    } else if (kind === 38) {
      // 39. Inclusion-Exclusion Union Probability violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `The probability of disk failure is 30%. The probability of fan failure is 25%. The joint probability of disk failure and fan failure is 10%. The probability of either disk failure or fan failure is 55%.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Probability of either disk failure or fan failure is 45%`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this hardware failure probability spec: ${passage}`, conciseReportReply(r1)],
            [`Probability of either disk failure or fan failure is 45%`, r2.answer],
          ],
          family: "inclusion_exclusion_union_probability_and_repair",
        });
      }
    } else if (kind === 39) {
      // 40. Magnetic Inductor Stored Energy Conservation (E = 1/2 * L * I^2) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Coil inductance is 400 mH. Winding current is 5 A. Stored magnetic energy is 9 J.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Stored magnetic energy is 5 J`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this inductor spec: ${passage}`, conciseReportReply(r1)],
            [`Stored magnetic energy is 5 J`, r2.answer],
          ],
          family: "inductor_magnetic_energy_conservation_and_repair",
        });
      }
    } else if (kind === 40) {
      // 41. Bayes' Theorem Base-Rate Fallacy violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `The probability of hardware fault is 1%. The probability of alert trigger is 5%. The probability of alert trigger given hardware fault is 95%. The probability of hardware fault given alert trigger is 90%.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Probability of hardware fault given alert trigger is 19%`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this alert diagnostic model: ${passage}`, conciseReportReply(r1)],
            [`Probability of hardware fault given alert trigger is 19%`, r2.answer],
          ],
          family: "bayes_base_rate_fallacy_and_repair",
        });
      }
    } else if (kind === 41) {
      // 42. Centripetal Force Conservation (F_c = m * v^2 / r) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Vehicle mass is 1000 kg. Tangential speed is 20 m/s. Turn radius is 50 m. Centripetal force is 12 kN.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Centripetal force is 8 kN`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this cornering dynamics report: ${passage}`, conciseReportReply(r1)],
            [`Centripetal force is 8 kN`, r2.answer],
          ],
          family: "centripetal_force_conservation_and_repair",
        });
      }
    } else if (kind === 42) {
      // 43. Two-Branch Diagnostic Bayes + Law of Total Probability Posterior QA!
      const eng = new EpistemicComprehensionEngine();
      const passage = `The probability of wafer defect is 20%. The probability of positive scan given wafer defect is 90%. The probability of positive scan given no wafer defect is 15%.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = eng.tryAnswerFollowUp(`Based on that fab inspection model, what is the probability of wafer defect given positive scan?`);
      if (r1.verdict === "UNDERSTOOD" && r2?.handled) {
        rows.push({
          turns: [
            [`Ingest and verify this fab inspection model: ${passage}`, conciseReportReply(r1)],
            [`Based on that fab inspection model, what is the probability of wafer defect given positive scan?`, r2.answer],
          ],
          family: "two_branch_total_probability_bayes_qa",
        });
      }
    } else if (kind === 43) {
      // 44. Mechanical Work Conservation (W = F * d) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Applied actuator force is 250 N. Piston displacement is 40 cm. Mechanical work is 160 J.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Mechanical work is 100 J`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this actuator work spec: ${passage}`, conciseReportReply(r1)],
            [`Mechanical work is 100 J`, r2.answer],
          ],
          family: "mechanical_work_conservation_and_repair",
        });
      }
    } else if (kind === 44) {
      // 45. Discrete Expected Value Lottery violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Outcome Alpha pays $100 with probability 40%. Outcome Beta pays $20 with probability 60%. Expected payoff is $70.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Expected payoff is $52`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this payoff model: ${passage}`, conciseReportReply(r1)],
            [`Expected payoff is $52`, r2.answer],
          ],
          family: "expected_value_lottery_and_repair",
        });
      }
    } else if (kind === 45) {
      // 46. Mechanical Lever Torque Equilibrium (F_1 * d_1 = F_2 * d_2) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Effort force is 150 N. Effort arm is 80 cm. Load arm is 20 cm. Balanced load force is 480 N.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Balanced load force is 600 N`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this lever spec: ${passage}`, conciseReportReply(r1)],
            [`Balanced load force is 600 N`, r2.answer],
          ],
          family: "lever_torque_equilibrium_and_repair",
        });
      }
    } else if (kind === 46) {
      // 47. Markov Tail-Probability Upper Bound violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Mean request latency is 20 ms. The probability that request latency exceeds 100 ms is 35%.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Probability that request latency exceeds 100 ms is 15%`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this SLA latency claim: ${passage}`, conciseReportReply(r1)],
            [`Probability that request latency exceeds 100 ms is 15%`, r2.answer],
          ],
          family: "markov_tail_bound_and_repair",
        });
      }
    } else if (kind === 47) {
      // 48. Ideal Transformer Turns-Ratio Voltage Conservation (V_2 = V_1 * N_2 / N_1) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Primary winding is 500 turns. Secondary winding is 100 turns. Primary voltage is 240 V. Secondary voltage is 80 V.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Secondary voltage is 48 V`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this transformer spec: ${passage}`, conciseReportReply(r1)],
            [`Secondary voltage is 48 V`, r2.answer],
          ],
          family: "transformer_turns_ratio_and_repair",
        });
      }
    } else if (kind === 48) {
      // 49. Bilinear Sum Variance-Covariance violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Variance of equity leg is 9. Variance of bond leg is 16. Covariance of equity leg and bond leg is 6. Combined variance of equity leg and bond leg is 25.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Combined variance of equity leg and bond leg is 37`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this portfolio covariance report: ${passage}`, conciseReportReply(r1)],
            [`Combined variance of equity leg and bond leg is 37`, r2.answer],
          ],
          family: "variance_covariance_reconciliation_and_repair",
        });
      }
    } else if (kind === 49) {
      // 50. Archimedes Buoyant Upthrust Conservation (F_b = rho * V * g) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Water density is 1 kg/L. Submerged hull volume is 50 L. Buoyant upthrust force is 620 N.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Buoyant upthrust force is 490.5 N`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this marine buoyancy spec: ${passage}`, conciseReportReply(r1)],
            [`Buoyant upthrust force is 490.5 N`, r2.answer],
          ],
          family: "archimedes_buoyancy_conservation_and_repair",
        });
      }
    } else if (kind === 50) {
      // 51. 2-State Markov Stationary Detailed-Balance violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `The transition probability from healthy state to degraded state is 10%. The transition probability from degraded state to healthy state is 40%. The stationary probability of healthy state is 65%.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Stationary probability of healthy state is 80%`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Markov chain availability model: ${passage}`, conciseReportReply(r1)],
            [`Stationary probability of healthy state is 80%`, r2.answer],
          ],
          family: "markov_stationary_detailed_balance_and_repair",
        });
      }
    } else if (kind === 51) {
      // 52. Electric Charge Conservation (Q = I * t) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Charging current is 2.5 A. Charging duration is 40 s. Transferred electric charge is 150 coulombs.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Transferred electric charge is 100 coulombs`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this battery charge transfer spec: ${passage}`, conciseReportReply(r1)],
            [`Transferred electric charge is 100 coulombs`, r2.answer],
          ],
          family: "electric_charge_conservation_and_repair",
        });
      }
    } else if (kind === 52) {
      // 53. Shannon Discrete Categorical Entropy violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Symbol A occurs with probability 50%. Symbol B occurs with probability 25%. Symbol C occurs with probability 25%. Shannon entropy is 1.9 bits.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Shannon entropy is 1.5 bits`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this discrete source coding spec: ${passage}`, conciseReportReply(r1)],
            [`Shannon entropy is 1.5 bits`, r2.answer],
          ],
          family: "shannon_entropy_reconciliation_and_repair",
        });
      }
    } else if (kind === 53) {
      // 54. Gravitational Potential Energy Conservation (U = m * g * h) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Payload mass is 10 kg. Elevation height is 20 m. Gravitational potential energy is 2500 J.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Gravitational potential energy is 1962 J`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this crane elevation energy spec: ${passage}`, conciseReportReply(r1)],
            [`Gravitational potential energy is 1962 J`, r2.answer],
          ],
          family: "gravitational_potential_energy_and_repair",
        });
      }
    } else if (kind === 54) {
      // 55. Binomial Trial Expected Count & Variance violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `The telemetry probe runs 200 independent Bernoulli trials with success probability 25%. Expected success count is 65.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Expected success count is 50`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Bernoulli trial model: ${passage}`, conciseReportReply(r1)],
            [`Expected success count is 50`, r2.answer],
          ],
          family: "binomial_trial_moment_reconciliation_and_repair",
        });
      }
    } else if (kind === 55) {
      // 56. Rotational Kinetic Energy Conservation (E_rot = 0.5 * I * omega^2) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Flywheel moment of inertia is 4 kg*m^2. Rotor angular velocity is 50 rad/s. Rotational kinetic energy is 8 kJ.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Rotational kinetic energy is 5 kJ`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this flywheel energy storage spec: ${passage}`, conciseReportReply(r1)],
            [`Rotational kinetic energy is 5 kJ`, r2.answer],
          ],
          family: "rotational_kinetic_energy_and_repair",
        });
      }
    } else if (kind === 56) {
      // 57. Poisson Equidispersion (Var(N) = lambda) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Packet drops follow a Poisson distribution with mean rate 4. Variance of packet drops is 9.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Variance of packet drops is 4`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Poisson arrival spec: ${passage}`, conciseReportReply(r1)],
            [`Variance of packet drops is 4`, r2.answer],
          ],
          family: "poisson_equidispersion_and_repair",
        });
      }
    } else if (kind === 57) {
      // 58. Linear Momentum Conservation (p = m * v) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Glider mass is 15 kg. Cruise velocity is 12 m/s. Linear momentum is 240 kg*m/s.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Linear momentum is 180 kg*m/s`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this linear momentum spec: ${passage}`, conciseReportReply(r1)],
            [`Linear momentum is 180 kg*m/s`, r2.answer],
          ],
          family: "linear_momentum_conservation_and_repair",
        });
      }
    } else if (kind === 58) {
      // 59. KL Divergence (Gibbs' Inequality) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Distribution P assigns 75% to Head and 25% to Tail. Distribution Q assigns 25% to Head and 75% to Tail. KL divergence is 1.4 bits.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`KL divergence is 0.7925 bits`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this KL divergence model: ${passage}`, conciseReportReply(r1)],
            [`KL divergence is 0.7925 bits`, r2.answer],
          ],
          family: "kl_divergence_gibbs_and_repair",
        });
      }
    } else if (kind === 59) {
      // 60. Fourier Thermal Conduction (P = k * A * dT / L) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Aluminum thermal conductivity is 200 W/(m*K). Plate area is 50 cm^2. Slab thickness is 2 cm. Temperature difference is 40 K. Conducted heat power is 3.2 kW.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Conducted heat power is 2 kW`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this thermal conduction spec: ${passage}`, conciseReportReply(r1)],
            [`Conducted heat power is 2 kW`, r2.answer],
          ],
          family: "fourier_thermal_conduction_and_repair",
        });
      }
    } else if (kind === 60) {
      // 61. Geometric First-Success Trial Expectation (E[T] = 1/p) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Each retry attempt succeeds independently with probability 20%. Expected attempts until first success is 8.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Expected attempts until first success is 5`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this geometric retry model: ${passage}`, conciseReportReply(r1)],
            [`Expected attempts until first success is 5`, r2.answer],
          ],
          family: "geometric_first_success_and_repair",
        });
      }
    } else if (kind === 61) {
      // 62. Elastic Potential Energy Conservation (U_s = 0.5 * k * x^2) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Spring stiffness is 400 N/m. Spring compression is 50 cm. Stored elastic energy is 90 J.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Stored elastic energy is 50 J`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this spring energy spec: ${passage}`, conciseReportReply(r1)],
            [`Stored elastic energy is 50 J`, r2.answer],
          ],
          family: "elastic_potential_energy_and_repair",
        });
      }
    } else if (kind === 62) {
      // 63. Mutual Information & Joint Entropy Subadditivity (I(X;Y) = H(X)+H(Y)-H(X,Y)) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Marginal entropy of X is 2.5 bits. Marginal entropy of Y is 2.0 bits. Joint entropy of X and Y is 3.8 bits. Mutual information of X and Y is 1.2 bits.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Mutual information of X and Y is 0.7 bits`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this joint entropy channel spec: ${passage}`, conciseReportReply(r1)],
            [`Mutual information of X and Y is 0.7 bits`, r2.answer],
          ],
          family: "mutual_information_entropy_and_repair",
        });
      }
    } else if (kind === 63) {
      // 64. Stefan-Boltzmann Blackbody Radiation (P = sigma * A * T^4) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Blackbody radiator area is 2 m^2. Radiator temperature is 1000 K. Emitted thermal power is 180 kW.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Emitted thermal power is 113.4075 kW`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this blackbody radiator spec: ${passage}`, conciseReportReply(r1)],
            [`Emitted thermal power is 113.4075 kW`, r2.answer],
          ],
          family: "stefan_boltzmann_radiation_and_repair",
        });
      }
    } else if (kind === 64) {
      // 65. Little's Queueing Law (L = lambda * W) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Arrival rate is 50 req/s. Mean sojourn latency is 200 ms. Mean in-flight concurrency is 25.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Mean in-flight concurrency is 10`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this queueing telemetry spec: ${passage}`, conciseReportReply(r1)],
            [`Mean in-flight concurrency is 10`, r2.answer],
          ],
          family: "littles_queueing_law_and_repair",
        });
      }
    } else if (kind === 65) {
      // 66. Ideal Gas Molar Equation of State (P * V = n * R * T) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Gas molar amount is 2 mol. Chamber temperature is 300 K. Chamber volume is 25 L. Chamber pressure is 320 kPa.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Chamber pressure is 199.5471 kPa`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this ideal gas vessel spec: ${passage}`, conciseReportReply(r1)],
            [`Chamber pressure is 199.5471 kPa`, r2.answer],
          ],
          family: "ideal_gas_molar_law_and_repair",
        });
      }
    } else if (kind === 66) {
      // 67. Exponential Memoryless Lifetime / Hazard Rate MTTF (E[T] = 1 / lambda) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Component lifetime follows an exponential distribution with failure rate 0.02 per hour. Mean time to failure is 80 hr.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Mean time to failure is 50 hr`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this component reliability model: ${passage}`, conciseReportReply(r1)],
            [`Mean time to failure is 50 hr`, r2.answer],
          ],
          family: "exponential_hazard_mttf_and_repair",
        });
      }
    } else if (kind === 67) {
      // 68. Series Capacitor Reciprocal Equivalence (1/C_eq = 1/C_1 + 1/C_2) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Stage 1 capacitance is 60 uF. Stage 2 capacitance is 30 uF. Series equivalent capacitance is 90 uF.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Series equivalent capacitance is 20 uF`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this series capacitor network: ${passage}`, conciseReportReply(r1)],
            [`Series equivalent capacitance is 20 uF`, r2.answer],
          ],
          family: "series_capacitor_equivalence_and_repair",
        });
      }
    } else if (kind === 68) {
      // 69. M/M/1 Queueing Sojourn Latency (W = 1 / (mu - lambda)) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Arrival rate is 80 req/s. Service rate is 100 req/s. Mean sojourn latency is 90 ms.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Mean sojourn latency is 50 ms`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this M/M/1 queue telemetry: ${passage}`, conciseReportReply(r1)],
            [`Mean sojourn latency is 50 ms`, r2.answer],
          ],
          family: "mm1_queueing_sojourn_and_repair",
        });
      }
    } else if (kind === 69) {
      // 70. Rotational Angular Momentum Conservation (L = I * omega) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Reaction wheel moment of inertia is 5 kg*m^2. Wheel angular velocity is 40 rad/s. Angular momentum is 280 kg*m^2/s.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Angular momentum is 200 kg*m^2/s`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this reaction wheel spec: ${passage}`, conciseReportReply(r1)],
            [`Angular momentum is 200 kg*m^2/s`, r2.answer],
          ],
          family: "angular_momentum_conservation_and_repair",
        });
      }
    } else if (kind === 70) {
      // 71. Continuous Uniform(a, b) Variance ((b - a)^2 / 12) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Signal jitter follows a continuous uniform distribution from 10 to 40. Mean signal jitter is 25. Variance of signal jitter is 110.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Variance of signal jitter is 75`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this uniform jitter distribution: ${passage}`, conciseReportReply(r1)],
            [`Variance of signal jitter is 75`, r2.answer],
          ],
          family: "uniform_interval_moments_and_repair",
        });
      }
    } else if (kind === 71) {
      // 72. Magnetic Lorentz Force (F = B * I * L) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Magnetic flux density is 2 tesla. Conductor current is 15 A. Active wire length is 50 cm. Magnetic Lorentz force is 25 N.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Magnetic Lorentz force is 15 N`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Lorentz actuator spec: ${passage}`, conciseReportReply(r1)],
            [`Magnetic Lorentz force is 15 N`, r2.answer],
          ],
          family: "magnetic_lorentz_force_and_repair",
        });
      }
    } else if (kind === 72) {
      // 73. Gaussian Z-Score Standardization (Z = (x - mu) / sigma) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Response time follows a normal distribution with mean 100 and standard deviation 15. Observed response time is 130. Standardized z-score is 3.2.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Standardized z-score is 2`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Gaussian latency report: ${passage}`, conciseReportReply(r1)],
            [`Standardized z-score is 2`, r2.answer],
          ],
          family: "gaussian_zscore_standardization_and_repair",
        });
      }
    } else if (kind === 73) {
      // 74. Spherical Inverse-Square Wave Intensity (I = P / (4 * pi * r^2)) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Beacon acoustic power is 1256.6371 W. Sensor radial distance is 5 m. Measured wave intensity is 9 W/m^2.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Measured wave intensity is 4 W/m^2`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this isotropic beacon spec: ${passage}`, conciseReportReply(r1)],
            [`Measured wave intensity is 4 W/m^2`, r2.answer],
          ],
          family: "spherical_inverse_square_intensity_and_repair",
        });
      }
    } else if (kind === 74) {
      // 75. Hypergeometric Sampling-Without-Replacement FPC Variance violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `A sample of 10 wafers is drawn without replacement from a lot of 25 containing 5 defective. Variance of defective wafers is 1.6.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Variance of defective wafers is 1`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this wafer lot hypergeometric audit: ${passage}`, conciseReportReply(r1)],
            [`Variance of defective wafers is 1`, r2.answer],
          ],
          family: "hypergeometric_fpc_variance_and_repair",
        });
      }
    } else if (kind === 75) {
      // 76. Fick's First Law Molar Diffusion Rate (n_dot = D * A * dC / L) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Membrane diffusivity is 2 cm^2/s. Membrane area is 50 cm^2. Concentration gradient drop is 0.4 mol/L. Membrane thickness is 2 mm. Molar diffusion rate is 500 mmol/s.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Molar diffusion rate is 200 mmol/s`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this membrane diffusion spec: ${passage}`, conciseReportReply(r1)],
            [`Molar diffusion rate is 200 mmol/s`, r2.answer],
          ],
          family: "ficks_first_law_diffusion_and_repair",
        });
      }
    } else if (kind === 76) {
      // 77. Negative Binomial r-th Success Waiting Mean (E[T_r] = r / p) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Independent packet probes with success probability 25% repeat until 5 successes occur. Expected total trials is 30.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Expected total trials is 20`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this negative binomial probe model: ${passage}`, conciseReportReply(r1)],
            [`Expected total trials is 20`, r2.answer],
          ],
          family: "negative_binomial_waiting_and_repair",
        });
      }
    } else if (kind === 77) {
      // 78. Hydraulic Fluid Power Conservation (P = delta_P * Q) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Pump differential pressure is 200 bar. Hydraulic volumetric flow is 3 L/s. Delivered hydraulic power is 90 kW.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Delivered hydraulic power is 60 kW`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this hydraulic pump spec: ${passage}`, conciseReportReply(r1)],
            [`Delivered hydraulic power is 60 kW`, r2.answer],
          ],
          family: "hydraulic_fluid_power_and_repair",
        });
      }
    } else if (kind === 78) {
      // 79. Jensen-Shannon Divergence (JSD(P || Q) in [0, 1] bit) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Distribution P assigns 100% to Head and 0% to Tail. Distribution Q assigns 0% to Head and 100% to Tail. Jensen-Shannon divergence is 1.5 bits.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Jensen-Shannon divergence is 1 bits`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Jensen-Shannon divergence report: ${passage}`, conciseReportReply(r1)],
            [`Jensen-Shannon divergence is 1 bits`, r2.answer],
          ],
          family: "jensen_shannon_divergence_and_repair",
        });
      }
    } else if (kind === 79) {
      // 80. Biot-Savart Long-Wire Magnetic Field (B = 2e-7 * I / r) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Busbar current is 500 A. Sensor radial distance is 10 cm. Magnetic flux density is 3 mT.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Magnetic flux density is 1 mT`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this busbar magnetic field spec: ${passage}`, conciseReportReply(r1)],
            [`Magnetic flux density is 1 mT`, r2.answer],
          ],
          family: "biot_savart_long_wire_and_repair",
        });
      }
    } else if (kind === 80) {
      // 81. Erlang-B Blocking Loss Probability (B(2, 2) = 40%) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `A blocking loss trunk with 2 servers receives offered traffic load 2 erlangs. Blocking probability is 60%.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Blocking probability is 40%`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Erlang-B loss trunk spec: ${passage}`, conciseReportReply(r1)],
            [`Blocking probability is 40%`, r2.answer],
          ],
          family: "erlang_b_blocking_loss_and_repair",
        });
      }
    } else if (kind === 81) {
      // 82. Ideal Solenoid Interior Magnetic Field (B = mu_0 * (N / L) * I) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Solenoid coil has 1000 turns. Solenoid length is 50 cm. Winding current is 5 A. Interior magnetic field is 25 mT.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Interior magnetic field is 12.5664 mT`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this solenoid magnetic spec: ${passage}`, conciseReportReply(r1)],
            [`Interior magnetic field is 12.5664 mT`, r2.answer],
          ],
          family: "solenoid_magnetic_field_and_repair",
        });
      }
    } else if (kind === 82) {
      // 83. Pareto Heavy-Tail Mean (E[X] = alpha * x_m / (alpha - 1)) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `A Pareto distribution has shape 3 and minimum 10. Pareto mean is 25.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Pareto mean is 15`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Pareto heavy-tail spec: ${passage}`, conciseReportReply(r1)],
            [`Pareto mean is 15`, r2.answer],
          ],
          family: "pareto_heavy_tail_mean_and_repair",
        });
      }
    } else if (kind === 83) {
      // 84. Wien's Blackbody Peak-Wavelength Displacement (lambda_max * T = 2897771.955 nm*K) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Blackbody temperature is 5000 K. Peak wavelength is 720 nm.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Peak wavelength is 579.55 nm`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this blackbody spectrum spec: ${passage}`, conciseReportReply(r1)],
            [`Peak wavelength is 579.55 nm`, r2.answer],
          ],
          family: "wien_blackbody_displacement_and_repair",
        });
      }
    } else if (kind === 84) {
      // 85. Chi-Squared Degrees-of-Freedom Variance (Var(chi^2(k)) = 2k) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `A chi-squared statistic has 18 degrees of freedom. Chi-squared variance is 18.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Chi-squared variance is 36`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this chi-squared test spec: ${passage}`, conciseReportReply(r1)],
            [`Chi-squared variance is 36`, r2.answer],
          ],
          family: "chi_squared_variance_and_repair",
        });
      }
    } else if (kind === 85) {
      // 86. Planck-Einstein Photon Quantum Energy (E [eV] = 1239.841984 / lambda [nm]) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Laser wavelength is 620 nm. Photon energy is 3.1 eV.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Photon energy is 2 eV`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this photon energy spec: ${passage}`, conciseReportReply(r1)],
            [`Photon energy is 2 eV`, r2.answer],
          ],
          family: "planck_photon_energy_and_repair",
        });
      }
    } else if (kind === 86) {
      // 87. Beta Posterior Mean (E[X] = alpha / (alpha + beta) * 100%) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `A Beta posterior has alpha 2 and beta 3. Posterior mean is 65%.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Posterior mean is 40%`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Beta posterior spec: ${passage}`, conciseReportReply(r1)],
            [`Posterior mean is 40%`, r2.answer],
          ],
          family: "beta_posterior_mean_and_repair",
        });
      }
    } else if (kind === 87) {
      // 88. LC Tank Resonant Frequency (f_0 = 1 / (2*pi*sqrt(L*C))) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Tank inductance is 100 uH. Tank capacitance is 100 nF. Resonant frequency is 80 kHz.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Resonant frequency is 50.3292 kHz`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this LC resonant tank spec: ${passage}`, conciseReportReply(r1)],
            [`Resonant frequency is 50.3292 kHz`, r2.answer],
          ],
          family: "lc_resonant_frequency_and_repair",
        });
      }
    } else if (kind === 88) {
      // 89. Coupon Collector Expected Total Draws (E[T_n] = n * H_n) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `A coupon collector draws uniformly across 6 distinct types. Expected total draws is 22.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Expected total draws is 14.7`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this coupon collector spec: ${passage}`, conciseReportReply(r1)],
            [`Expected total draws is 14.7`, r2.answer],
          ],
          family: "coupon_collector_draws_and_repair",
        });
      }
    } else if (kind === 89) {
      // 90. RC First-Order Low-Pass -3 dB Cutoff Frequency (f_c = 1 / (2*pi*R*C)) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Filter resistance is 1 kohm. Filter capacitance is 100 nF. Cutoff frequency is 5 kHz.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Cutoff frequency is 1.5915 kHz`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this RC filter cutoff spec: ${passage}`, conciseReportReply(r1)],
            [`Cutoff frequency is 1.5915 kHz`, r2.answer],
          ],
          family: "rc_cutoff_frequency_and_repair",
        });
      }
    } else if (kind === 90) {
      // 91. Zipf Power-Law Rank-Frequency (f(r) = f_1 / r^s) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `A Zipf corpus has rank-1 frequency 12000 and exponent 1. Rank-4 frequency is 5000.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Rank-4 frequency is 3000`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Zipf rank-frequency report: ${passage}`, conciseReportReply(r1)],
            [`Rank-4 frequency is 3000`, r2.answer],
          ],
          family: "zipf_rank_frequency_and_repair",
        });
      }
    } else if (kind === 91) {
      // 92. Radioactive Half-Life Activity Decay (A(t) = A_0 * 2^(-t/t_half)) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Initial radioisotope activity is 800 MBq. Half-life is 3 hr. Elapsed decay time is 9 hr. Remaining activity is 250 MBq.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Remaining activity is 100 MBq`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this radioisotope decay log: ${passage}`, conciseReportReply(r1)],
            [`Remaining activity is 100 MBq`, r2.answer],
          ],
          family: "radioactive_half_life_decay_and_repair",
        });
      }
    } else if (kind === 92) {
      // 93. Student's t-Distribution Variance (Var(T) = nu / (nu - 2)) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `A Student-t variable has 6 degrees of freedom. Student-t variance is 3.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Student-t variance is 1.5`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Student-t statistics spec: ${passage}`, conciseReportReply(r1)],
            [`Student-t variance is 1.5`, r2.answer],
          ],
          family: "student_t_variance_and_repair",
        });
      }
    } else if (kind === 93) {
      // 94. Optical Thin-Lens Diopter Focal-Length Reciprocal (P = 1 / f[m]) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Lens focal length is 25 cm. Optical lens power is 2.5 diopters.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Optical lens power is 4 diopters`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this optical lens diopter spec: ${passage}`, conciseReportReply(r1)],
            [`Optical lens power is 4 diopters`, r2.answer],
          ],
          family: "optical_diopter_focal_length_and_repair",
        });
      }
    } else if (kind === 94) {
      // 95. Gamma Shape-Rate Mean (E[X] = k / lambda) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `A Gamma waiting time has shape 6 and rate 2. Gamma mean is 5.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Gamma mean is 3`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Gamma waiting-time spec: ${passage}`, conciseReportReply(r1)],
            [`Gamma mean is 3`, r2.answer],
          ],
          family: "gamma_shape_rate_mean_and_repair",
        });
      }
    } else if (kind === 95) {
      // 96. Decibel Power-Gain Ratio (10 * log10(P_out / P_in)) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Input signal power is 2 mW. Output amplifier power is 200 mW. Power gain is 30 dB.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Power gain is 20 dB`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this amplifier decibel gain spec: ${passage}`, conciseReportReply(r1)],
            [`Power gain is 20 dB`, r2.answer],
          ],
          family: "decibel_power_gain_and_repair",
        });
      }
    } else if (kind === 96) {
      // 97. Hash-Table Expected Pairwise Collisions (n*(n-1)/(2*M)) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `A hash table distributes 20 keys uniformly across 100 buckets. Expected pairwise collisions is 5.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Expected pairwise collisions is 1.9`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this hash collision spec: ${passage}`, conciseReportReply(r1)],
            [`Expected pairwise collisions is 1.9`, r2.answer],
          ],
          family: "hash_pairwise_collision_and_repair",
        });
      }
    } else if (kind === 97) {
      // 98. Uniform Circular Rotation Angular-Velocity & Period (omega * T = 2*pi) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Rotor angular velocity is 120 rpm. Rotation period is 2 s.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Rotation period is 0.5 s`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this rotor period spec: ${passage}`, conciseReportReply(r1)],
            [`Rotation period is 0.5 s`, r2.answer],
          ],
          family: "angular_velocity_period_and_repair",
        });
      }
    } else if (kind === 98) {
      // 99. Laplace Double-Exponential Variance (Var(X) = 2 * b^2) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `A Laplace distribution has location 0 and scale 3. Laplace variance is 9.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Laplace variance is 18`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Laplace noise spec: ${passage}`, conciseReportReply(r1)],
            [`Laplace variance is 18`, r2.answer],
          ],
          family: "laplace_double_exponential_variance_and_repair",
        });
      }
    } else if (kind === 99) {
      // 100. Harmonic Spring-Mass Oscillation Period (T = 2*pi*sqrt(m/k)) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Oscillator mass is 2 kg. Spring stiffness is 200 N/m. Oscillation period is 1.5 s.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Oscillation period is 0.6283 s`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this spring-mass oscillator spec: ${passage}`, conciseReportReply(r1)],
            [`Oscillation period is 0.6283 s`, r2.answer],
          ],
          family: "spring_mass_oscillation_period_and_repair",
        });
      }
    } else if (kind === 100) {
      // 101. Multinomial Two-Category Negative Covariance (Cov(X_A, X_B) = -n*p_A*p_B) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `A multinomial experiment of 100 trials has category probabilities 30% and 20%. Category covariance is 6.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Category covariance is -6`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this multinomial covariance spec: ${passage}`, conciseReportReply(r1)],
            [`Category covariance is -6`, r2.answer],
          ],
          family: "multinomial_negative_covariance_and_repair",
        });
      }
    } else if (kind === 101) {
      // 102. Torricelli Hydrostatic Orifice Efflux Speed (v = sqrt(2*g*h)) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Water head depth is 5 m. Orifice efflux speed is 15 m/s.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Orifice efflux speed is 9.9029 m/s`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Torricelli efflux spec: ${passage}`, conciseReportReply(r1)],
            [`Orifice efflux speed is 9.9029 m/s`, r2.answer],
          ],
          family: "torricelli_efflux_speed_and_repair",
        });
      }
    } else if (kind === 102) {
      // 103. Weibull Reliability Survival Probability (S(t) = exp(-(t/lambda)^k)) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `A Weibull component lifetime has scale 100 and shape 2. Survival probability at time 100 is 60%.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Survival probability at time 100 is 36.7879%`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Weibull survival spec: ${passage}`, conciseReportReply(r1)],
            [`Survival probability at time 100 is 36.7879%`, r2.answer],
          ],
          family: "weibull_survival_probability_and_repair",
        });
      }
    } else if (kind === 103) {
      // 104. Snell's Law of Optical Refraction (n_1 * sin(theta_1) = n_2 * sin(theta_2)) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Incident refractive index is 1.5. Incident angle is 30 deg. Refracted refractive index is 1.0. Refracted angle is 60 deg.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Refracted angle is 48.5904 deg`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Snell refraction spec: ${passage}`, conciseReportReply(r1)],
            [`Refracted angle is 48.5904 deg`, r2.answer],
          ],
          family: "snell_refraction_law_and_repair",
        });
      }
    } else if (kind === 104) {
      // 105. Log-Normal Median (exp(mu)) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `A log-normal variable has log-mean 2 and log-std 1. Log-normal median is 12.1825.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Log-normal median is 7.3891`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this log-normal median spec: ${passage}`, conciseReportReply(r1)],
            [`Log-normal median is 7.3891`, r2.answer],
          ],
          family: "lognormal_median_and_repair",
        });
      }
    } else if (kind === 105) {
      // 106. Bragg's First-Order X-Ray Diffraction (lambda = 2 * d * sin(theta)) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Crystal lattice spacing is 0.5 nm. Grazing diffraction angle is 30 deg. First-order X-ray wavelength is 0.8 nm.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`First-order X-ray wavelength is 0.5 nm`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Bragg diffraction spec: ${passage}`, conciseReportReply(r1)],
            [`First-order X-ray wavelength is 0.5 nm`, r2.answer],
          ],
          family: "bragg_xray_diffraction_and_repair",
        });
      }
    } else if (kind === 106) {
      // 107. Gumbel Extreme-Value Variance ((pi^2 / 6) * beta^2) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `A Gumbel extreme-value distribution has location 10 and scale 3. Gumbel variance is 9.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Gumbel variance is 14.8044`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Gumbel extreme-value spec: ${passage}`, conciseReportReply(r1)],
            [`Gumbel variance is 14.8044`, r2.answer],
          ],
          family: "gumbel_extreme_value_variance_and_repair",
        });
      }
    } else if (kind === 107) {
      // 108. Malus's Polarizer Transmitted Intensity (I = I_0 * cos^2(theta)) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Incident light intensity is 400 W/m^2. Polarizer analyzer angle is 60 deg. Transmitted light intensity is 200 W/m^2.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Transmitted light intensity is 100 W/m^2`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Malus polarizer spec: ${passage}`, conciseReportReply(r1)],
            [`Transmitted light intensity is 100 W/m^2`, r2.answer],
          ],
          family: "malus_polarizer_intensity_and_repair",
        });
      }
    } else if (kind === 108) {
      // 109. Rayleigh Distribution Variance (((4 - pi) / 2) * sigma^2) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `A Rayleigh wind-speed distribution has scale 10. Rayleigh variance is 100.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Rayleigh variance is 42.9204`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Rayleigh wind-speed spec: ${passage}`, conciseReportReply(r1)],
            [`Rayleigh variance is 42.9204`, r2.answer],
          ],
          family: "rayleigh_variance_and_repair",
        });
      }
    } else if (kind === 109) {
      // 110. Brewster's Zero-p-Reflection Polarization Angle (theta_B = arctan(n_2 / n_1)) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Incident refractive index is 1.0. Transmitted refractive index is 1.7321. Brewster polarization angle is 45 deg.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Brewster polarization angle is 60.0007 deg`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Brewster polarization spec: ${passage}`, conciseReportReply(r1)],
            [`Brewster polarization angle is 60.0007 deg`, r2.answer],
          ],
          family: "brewster_polarization_angle_and_repair",
        });
      }
    } else if (kind === 110) {
      // 111. Erlang-k Multi-Stage Waiting-Time Variance (k / lambda^2) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `An Erlang multi-stage lifetime has stages 4 and rate 0.5. Erlang variance is 8.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Erlang variance is 16`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Erlang-k lifetime spec: ${passage}`, conciseReportReply(r1)],
            [`Erlang variance is 16`, r2.answer],
          ],
          family: "erlang_multistage_variance_and_repair",
        });
      }
    } else if (kind === 111) {
      // 112. Acoustic Doppler Frequency Shift (f_obs = f_s * c / (c - v_s)) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Source acoustic frequency is 680 Hz. Sound propagation speed is 340 m/s. Approaching source speed is 34 m/s. Observed Doppler frequency is 820 Hz.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Observed Doppler frequency is 755.5556 Hz`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Doppler acoustic spec: ${passage}`, conciseReportReply(r1)],
            [`Observed Doppler frequency is 755.5556 Hz`, r2.answer],
          ],
          family: "doppler_acoustic_shift_and_repair",
        });
      }
    } else if (kind === 112) {
      // 113. Logistic Distribution Variance ((pi^2 / 3) * s^2) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `A logistic distribution has location 5 and scale 3. Logistic variance is 9.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Logistic variance is 29.6088`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this logistic distribution spec: ${passage}`, conciseReportReply(r1)],
            [`Logistic variance is 29.6088`, r2.answer],
          ],
          family: "logistic_distribution_variance_and_repair",
        });
      }
    } else if (kind === 113) {
      // 114. Pascal's Hydraulic Press Force Multiplication (F_1 / A_1 = F_2 / A_2) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Input piston area is 5 cm^2. Input piston force is 100 N. Output ram area is 50 cm^2. Output ram force is 600 N.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Output ram force is 1000 N`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this hydraulic press spec: ${passage}`, conciseReportReply(r1)],
            [`Output ram force is 1000 N`, r2.answer],
          ],
          family: "pascal_hydraulic_press_and_repair",
        });
      }
    } else if (kind === 114) {
      // 115. Irwin-Hall Uniform-Sum Variance (n / 12) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `An Irwin-Hall distribution has count 12. Irwin-Hall variance is 3.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Irwin-Hall variance is 1`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Irwin-Hall uniform-sum spec: ${passage}`, conciseReportReply(r1)],
            [`Irwin-Hall variance is 1`, r2.answer],
          ],
          family: "irwin_hall_uniform_sum_variance_and_repair",
        });
      }
    } else if (kind === 115) {
      // 116. Thin-Lens Gaussian Imaging Equation (1/f = 1/d_o + 1/d_i) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Lens focal length is 20 cm. Object distance is 60 cm. Image distance is 45 cm.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Image distance is 30 cm`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this thin-lens imaging spec: ${passage}`, conciseReportReply(r1)],
            [`Image distance is 30 cm`, r2.answer],
          ],
          family: "thin_lens_gaussian_imaging_and_repair",
        });
      }
    } else if (kind === 116) {
      // 117. Symmetric Dirichlet Simplex Marginal Variance ((K - 1) / (K^2 * (K * alpha + 1))) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `A symmetric Dirichlet distribution has concentration 2 across 4 categories. Dirichlet marginal variance is 0.15.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Dirichlet marginal variance is 0.0208`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Dirichlet simplex spec: ${passage}`, conciseReportReply(r1)],
            [`Dirichlet marginal variance is 0.0208`, r2.answer],
          ],
          family: "dirichlet_simplex_marginal_variance_and_repair",
        });
      }
    } else if (kind === 117) {
      // 118. Balanced Wheatstone Bridge Unknown Resistance (R_x = R_2 * R_3 / R_1) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Bridge resistor R1 is 100 ohms. Bridge resistor R2 is 250 ohms. Bridge resistor R3 is 120 ohms. Unknown resistor Rx is 200 ohms.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Unknown resistor Rx is 300 ohms`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Wheatstone bridge spec: ${passage}`, conciseReportReply(r1)],
            [`Unknown resistor Rx is 300 ohms`, r2.answer],
          ],
          family: "wheatstone_bridge_resistance_and_repair",
        });
      }
    } else if (kind === 118) {
      // 119. Fisher-Snedecor F(d_1, d_2) Distribution Mean (d_2 / (d_2 - 2)) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `An F-distribution has numerator df 6 and denominator df 10. F-distribution mean is 2.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`F-distribution mean is 1.25`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Fisher-F distribution spec: ${passage}`, conciseReportReply(r1)],
            [`F-distribution mean is 1.25`, r2.answer],
          ],
          family: "fisher_f_distribution_mean_and_repair",
        });
      }
    } else if (kind === 119) {
      // 120. Non-Inverting Operational Amplifier Closed-Loop Voltage Gain (V_out = V_in * (1 + R_f / R_g)) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Op-amp input voltage is 2 V. Feedback resistance is 4 kohm. Ground resistance is 1 kohm. Op-amp output voltage is 14 V.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Op-amp output voltage is 10 V`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this non-inverting op-amp spec: ${passage}`, conciseReportReply(r1)],
            [`Op-amp output voltage is 10 V`, r2.answer],
          ],
          family: "non_inverting_opamp_voltage_gain_and_repair",
        });
      }
    } else if (kind === 120) {
      // 121. Bates Uniform-Mean Distribution Variance ((b - a)^2 / (12 * n)) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `A Bates distribution averages 3 draws on 0 to 12. Bates variance is 12.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Bates variance is 4`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Bates uniform-mean spec: ${passage}`, conciseReportReply(r1)],
            [`Bates variance is 4`, r2.answer],
          ],
          family: "bates_uniform_mean_variance_and_repair",
        });
      }
    } else if (kind === 121) {
      // 122. Compton X-Ray Photon Scattering Wavelength Shift (Delta lambda = 2.4263 * (1 - cos(theta)) pm) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Compton scattering angle is 90 deg. Compton wavelength shift is 4.8 pm.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Compton wavelength shift is 2.4263 pm`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Compton X-ray scattering spec: ${passage}`, conciseReportReply(r1)],
            [`Compton wavelength shift is 2.4263 pm`, r2.answer],
          ],
          family: "compton_xray_wavelength_shift_and_repair",
        });
      }
    } else if (kind === 122) {
      // 123. Triangular Distribution Variance ((a^2 + b^2 + c^2 - ab - ac - bc) / 18) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `A triangular distribution has minimum 0, maximum 12, and mode 6. Triangular variance is 12.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Triangular variance is 6`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this triangular distribution spec: ${passage}`, conciseReportReply(r1)],
            [`Triangular variance is 6`, r2.answer],
          ],
          family: "triangular_distribution_variance_and_repair",
        });
      }
    } else if (kind === 123) {
      // 124. Fresnel Normal-Incidence Optical Power Reflectance (100 * ((n_1 - n_2) / (n_1 + n_2))^2 %) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Incident refractive index is 1.0. Transmitted refractive index is 1.5. Fresnel power reflectance is 12%.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Fresnel power reflectance is 4%`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Fresnel reflectance spec: ${passage}`, conciseReportReply(r1)],
            [`Fresnel power reflectance is 4%`, r2.answer],
          ],
          family: "fresnel_normal_reflectance_and_repair",
        });
      }
    } else if (kind === 124) {
      // 125. Arcsine Distribution Variance ((b - a)^2 / 8) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `An arcsine distribution spans from 0 to 8. Arcsine variance is 16.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Arcsine variance is 8`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this arcsine distribution spec: ${passage}`, conciseReportReply(r1)],
            [`Arcsine variance is 8`, r2.answer],
          ],
          family: "arcsine_distribution_variance_and_repair",
        });
      }
    } else if (kind === 125) {
      // 126. Atwood Two-Mass Pulley Acceleration (g * |m_1 - m_2| / (m_1 + m_2)) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Pulley mass A is 3 kg. Pulley mass B is 1 kg. Atwood pulley acceleration is 7.5 m/s^2.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Atwood pulley acceleration is 4.9033 m/s^2`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Atwood machine spec: ${passage}`, conciseReportReply(r1)],
            [`Atwood pulley acceleration is 4.9033 m/s^2`, r2.answer],
          ],
          family: "atwood_pulley_acceleration_and_repair",
        });
      }
    } else if (kind === 126) {
      // 127. Kumaraswamy(a, b) Median ((1 - 2^{-1/b})^{1/a}) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `A Kumaraswamy distribution has shape a 1 and shape b 3. Kumaraswamy median is 0.5.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Kumaraswamy median is 0.2063`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Kumaraswamy distribution spec: ${passage}`, conciseReportReply(r1)],
            [`Kumaraswamy median is 0.2063`, r2.answer],
          ],
          family: "kumaraswamy_distribution_median_and_repair",
        });
      }
    } else if (kind === 127) {
      // 128. RC Series Capacitive Time Constant (tau = R * C) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Series resistor is 2000 ohm. Filter capacitor is 50 uF. RC time constant is 250 ms.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`RC time constant is 100 ms`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this RC filter spec: ${passage}`, conciseReportReply(r1)],
            [`RC time constant is 100 ms`, r2.answer],
          ],
          family: "rc_time_constant_and_repair",
        });
      }
    } else if (kind === 128) {
      // 129. Maxwell-Boltzmann Second Moment (E[v^2] = 3 * a^2) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `A Maxwell-Boltzmann distribution has scale 4. Maxwell-Boltzmann mean square speed is 80.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Maxwell-Boltzmann mean square speed is 48`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Maxwell-Boltzmann speed spec: ${passage}`, conciseReportReply(r1)],
            [`Maxwell-Boltzmann mean square speed is 48`, r2.answer],
          ],
          family: "maxwell_boltzmann_second_moment_and_repair",
        });
      }
    } else if (kind === 129) {
      // 130. RL Series Inductive Time Constant (tau_L = L / R) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Coil inductance is 120 mH. Coil resistance is 30 ohm. RL time constant is 9 ms.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`RL time constant is 4 ms`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this RL coil spec: ${passage}`, conciseReportReply(r1)],
            [`RL time constant is 4 ms`, r2.answer],
          ],
          family: "rl_inductive_time_constant_and_repair",
        });
      }
    } else if (kind === 130) {
      // 131. Lomax(alpha, lambda) Heavy-Tailed Mean (lambda / (alpha - 1)) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `A Lomax distribution has shape 3 and scale 12. Lomax mean is 10.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Lomax mean is 6`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Lomax heavy-tailed spec: ${passage}`, conciseReportReply(r1)],
            [`Lomax mean is 6`, r2.answer],
          ],
          family: "lomax_distribution_mean_and_repair",
        });
      }
    } else if (kind === 131) {
      // 132. Young Double-Slit Interference Fringe Spacing (Delta y = lambda * L / d) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `Laser wavelength is 600 nm. Screen distance is 2 m. Slit separation is 0.4 mm. Fringe spacing is 5 mm.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Fringe spacing is 3 mm`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Young double-slit spec: ${passage}`, conciseReportReply(r1)],
            [`Fringe spacing is 3 mm`, r2.answer],
          ],
          family: "young_double_slit_fringe_spacing_and_repair",
        });
      }
    } else if (kind === 132) {
      // 133. Nakagami-m Fading Squared-Envelope Power Variance (Omega^2 / m) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `A Nakagami distribution has shape 2 and spread 16. Nakagami power variance is 200.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Nakagami power variance is 128`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Nakagami fading spec: ${passage}`, conciseReportReply(r1)],
            [`Nakagami power variance is 128`, r2.answer],
          ],
          family: "nakagami_power_variance_and_repair",
        });
      }
    } else if (kind === 133) {
      // 134. Rydberg Hydrogen Spectral Transition Wavelength (1 / (R_inf * (1/n_1^2 - 1/n_2^2))) violation -> Socratic repair!
      const eng = new EpistemicComprehensionEngine();
      const passage = `A hydrogen transition drops from upper level 3 to lower level 2. Rydberg spectral wavelength is 520 nm.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Rydberg spectral wavelength is 656.1123 nm`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Rydberg hydrogen transition spec: ${passage}`, conciseReportReply(r1)],
            [`Rydberg spectral wavelength is 656.1123 nm`, r2.answer],
          ],
          family: "rydberg_hydrogen_wavelength_and_repair",
        });
      }
    } else if (kind === 134) {
      // 135. Inverse-Gaussian Variance + Mean QA
      const eng = new EpistemicComprehensionEngine();
      const passage = `An inverse-Gaussian distribution has drift mean 4 and shape 8. Inverse-Gaussian variance is 12.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Inverse-Gaussian variance is 8`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Inverse-Gaussian spec: ${passage}`, conciseReportReply(r1)],
            [`Inverse-Gaussian variance is 8`, r2.answer],
          ],
          family: "inverse_gaussian_variance_and_repair",
        });
      }
    } else if (kind === 135) {
      // 136. Series RLC Quality Factor Conservation
      const eng = new EpistemicComprehensionEngine();
      const passage = `Series inductance is 10 mH. Series capacitance is 10 uF. Series resistance is 5 ohm. RLC quality factor is 12.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`RLC quality factor is 6.3246`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this RLC quality factor spec: ${passage}`, conciseReportReply(r1)],
            [`RLC quality factor is 6.3246`, r2.answer],
          ],
          family: "rlc_quality_factor_and_repair",
        });
      }
    } else if (kind === 136) {
      // 137. Log-Logistic (Fisk) Mean + Median QA
      const eng = new EpistemicComprehensionEngine();
      const passage = `A Fisk distribution has scale 10 and shape 2. Fisk mean is 20.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Fisk mean is 15.708`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Fisk distribution spec: ${passage}`, conciseReportReply(r1)],
            [`Fisk mean is 15.708`, r2.answer],
          ],
          family: "fisk_log_logistic_mean_and_repair",
        });
      }
    } else if (kind === 137) {
      // 138. Ideal Transformer Turns-Ratio Secondary Voltage Conservation
      const eng = new EpistemicComprehensionEngine();
      const passage = `An ideal transformer has 500 primary turns and 125 secondary turns. Primary voltage is 240 V. Secondary voltage is 90 V.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Secondary voltage is 60 V`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this ideal transformer spec: ${passage}`, conciseReportReply(r1)],
            [`Secondary voltage is 60 V`, r2.answer],
          ],
          family: "ideal_transformer_turns_voltage_and_repair",
        });
      }
    } else if (kind === 138) {
      // 139. Fréchet Extreme-Value Median + Mode QA
      const eng = new EpistemicComprehensionEngine();
      const passage = `A Frechet distribution has shape 2 and scale 10. Frechet median is 18.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Frechet median is 12.0112`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Frechet distribution spec: ${passage}`, conciseReportReply(r1)],
            [`Frechet median is 12.0112`, r2.answer],
          ],
          family: "frechet_extreme_value_median_and_repair",
        });
      }
    } else if (kind === 139) {
      // 140. Kepler Third Law Orbital Period Conservation
      const eng = new EpistemicComprehensionEngine();
      const passage = `An exoplanet has semi-major axis 4 AU around a 1 solar-mass star. Orbital period is 12 years.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Orbital period is 8 years`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Kepler orbit spec: ${passage}`, conciseReportReply(r1)],
            [`Orbital period is 8 years`, r2.answer],
          ],
          family: "kepler_third_law_orbital_period_and_repair",
        });
      }
    } else if (kind === 140) {
      // 141. Burr Type XII Median + Unit Survival QA
      const eng = new EpistemicComprehensionEngine();
      const passage = `A Burr distribution has inner shape 2 and outer shape 1. Burr median is 3.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Burr median is 1`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Burr Type XII spec: ${passage}`, conciseReportReply(r1)],
            [`Burr median is 1`, r2.answer],
          ],
          family: "burr_xii_distribution_median_and_repair",
        });
      }
    } else if (kind === 141) {
      // 142. Supersonic Mach Cone Half-Angle Conservation
      const eng = new EpistemicComprehensionEngine();
      const passage = `A supersonic aircraft flies at Mach 2. Mach cone half-angle is 45 deg.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Mach cone half-angle is 30 deg`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this supersonic Mach cone spec: ${passage}`, conciseReportReply(r1)],
            [`Mach cone half-angle is 30 deg`, r2.answer],
          ],
          family: "supersonic_mach_cone_angle_and_repair",
        });
      }
    } else if (kind === 142) {
      // 143. Dagum Type-I Distribution Median Conservation
      const eng = new EpistemicComprehensionEngine();
      const passage = `A Dagum distribution has shape p 1, tail a 2, and scale b 10. Dagum median is 16.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Dagum median is 10`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Dagum distribution spec: ${passage}`, conciseReportReply(r1)],
            [`Dagum median is 10`, r2.answer],
          ],
          family: "dagum_distribution_median_and_repair",
        });
      }
    } else if (kind === 143) {
      // 144. Helmholtz Twin-Coil Midpoint Magnetic Field Conservation
      const eng = new EpistemicComprehensionEngine();
      const passage = `A Helmholtz coil pair has 100 turns, radius 10 cm, and current 2 A. Helmholtz midpoint field is 3.5 mT.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Helmholtz midpoint field is 1.7984 mT`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Helmholtz coil spec: ${passage}`, conciseReportReply(r1)],
            [`Helmholtz midpoint field is 1.7984 mT`, r2.answer],
          ],
          family: "helmholtz_coil_midpoint_field_and_repair",
        });
      }
    } else if (kind === 144) {
      // 145. Gompertz Survival Distribution Median Conservation
      const eng = new EpistemicComprehensionEngine();
      const passage = `A Gompertz distribution has frailty 0.5 and rate 0.2. Gompertz median is 8.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Gompertz median is 4.3487`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Gompertz survival spec: ${passage}`, conciseReportReply(r1)],
            [`Gompertz median is 4.3487`, r2.answer],
          ],
          family: "gompertz_survival_median_and_repair",
        });
      }
    } else if (kind === 145) {
      // 146. Jurin Capillary Rise Height Conservation
      const eng = new EpistemicComprehensionEngine();
      const passage = `A capillary tube of radius 0.5 mm holds liquid with surface tension 72 mN/m, density 1000 kg/m3, and contact angle 0 deg. Capillary rise height is 45 mm.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Capillary rise height is 29.3578 mm`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Jurin capillary rise spec: ${passage}`, conciseReportReply(r1)],
            [`Capillary rise height is 29.3578 mm`, r2.answer],
          ],
          family: "jurin_capillary_rise_height_and_repair",
        });
      }
    } else if (kind === 146) {
      // 147. Benini Log-Quadratic Distribution Median Conservation
      const eng = new EpistemicComprehensionEngine();
      const passage = `A Benini distribution has scale 10 and quadratic shape 1. Benini median is 35.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Benini median is 22.9919`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Benini distribution spec: ${passage}`, conciseReportReply(r1)],
            [`Benini median is 22.9919`, r2.answer],
          ],
          family: "benini_distribution_median_and_repair",
        });
      }
    } else if (kind === 147) {
      // 148. Fabry-Perot Optical Cavity Reflectivity Finesse Conservation
      const eng = new EpistemicComprehensionEngine();
      const passage = `A Fabry-Perot cavity has mirror reflectivity 90%. Cavity finesse is 45.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Cavity finesse is 29.8038`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Fabry-Perot cavity spec: ${passage}`, conciseReportReply(r1)],
            [`Cavity finesse is 29.8038`, r2.answer],
          ],
          family: "fabry_perot_finesse_and_repair",
        });
      }
    } else if (kind === 148) {
      // 149. Birnbaum-Saunders Fatigue-Life Variance Conservation
      const eng = new EpistemicComprehensionEngine();
      const passage = `A Birnbaum-Saunders distribution has shape 2 and scale 10. Birnbaum-Saunders variance is 1800.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Birnbaum-Saunders variance is 2400`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Birnbaum-Saunders fatigue spec: ${passage}`, conciseReportReply(r1)],
            [`Birnbaum-Saunders variance is 2400`, r2.answer],
          ],
          family: "birnbaum_saunders_variance_and_repair",
        });
      }
    } else if (kind === 149) {
      // 150. Roche Rigid-Body Tidal Disruption Radius Conservation
      const eng = new EpistemicComprehensionEngine();
      const passage = `A planet of radius 6000 km and density 4000 kg/m3 is orbited by a rigid moon of density 1000 kg/m3. Rigid Roche limit is 18000 km.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Rigid Roche limit is 12000 km`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Roche tidal limit spec: ${passage}`, conciseReportReply(r1)],
            [`Rigid Roche limit is 12000 km`, r2.answer],
          ],
          family: "roche_rigid_tidal_limit_and_repair",
        });
      }
    } else if (kind === 150) {
      // 151. Topp-Leone Bounded Distribution Median Reconciliation
      const eng = new EpistemicComprehensionEngine();
      const passage = `A Topp-Leone distribution has shape 2. Topp-Leone median is 0.72.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Topp-Leone median is 0.4588`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Topp-Leone reliability spec: ${passage}`, conciseReportReply(r1)],
            [`Topp-Leone median is 0.4588`, r2.answer],
          ],
          family: "topp_leone_median_and_repair",
        });
      }
    } else if (kind === 151) {
      // 152. Moseley Characteristic K-Alpha X-Ray Photon Energy Conservation
      const eng = new EpistemicComprehensionEngine();
      const passage = `An X-ray target element has atomic number 29. K-alpha X-ray energy is 9500 eV.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`K-alpha X-ray energy is 7996.8 eV`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Moseley X-ray anode spec: ${passage}`, conciseReportReply(r1)],
            [`K-alpha X-ray energy is 7996.8 eV`, r2.answer],
          ],
          family: "moseley_kalpha_xray_energy_and_repair",
        });
      }
    } else if (kind === 152) {
      // 153. Chen Bathtub-Hazard Distribution Median Reconciliation
      const eng = new EpistemicComprehensionEngine();
      const passage = `A Chen distribution has scale 1 and shape 2. Chen median is 1.25.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Chen median is 0.7257`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Chen bathtub hazard spec: ${passage}`, conciseReportReply(r1)],
            [`Chen median is 0.7257`, r2.answer],
          ],
          family: "chen_bathtub_median_and_repair",
        });
      }
    } else if (kind === 153) {
      // 154. Sagnac Ring Interferometer Fringe Shift Conservation
      const eng = new EpistemicComprehensionEngine();
      const passage = `A Sagnac ring interferometer of loop area 3 m2 and wavelength 600 nm rotates at angular rate 15 rad/s. Sagnac fringe shift is 2.5.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Sagnac fringe shift is 1`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Sagnac ring interferometer spec: ${passage}`, conciseReportReply(r1)],
            [`Sagnac fringe shift is 1`, r2.answer],
          ],
          family: "sagnac_interferometer_fringe_shift_and_repair",
        });
      }
    } else if (kind === 154) {
      // 155. Wigner Semicircle Random-Matrix Variance + Fourth-Moment QA
      const eng = new EpistemicComprehensionEngine();
      const passage = `A Wigner semicircle distribution has radius 4. Wigner variance is 7.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Wigner variance is 4`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Wigner semicircle spec: ${passage}`, conciseReportReply(r1)],
            [`Wigner variance is 4`, r2.answer],
          ],
          family: "wigner_semicircle_variance_and_repair",
        });
      }
    } else if (kind === 155) {
      // 156. Larmor Gyromagnetic Spin Precession Frequency Conservation
      const eng = new EpistemicComprehensionEngine();
      const passage = `A nuclear spin with gyromagnetic ratio 40 MHz/T precesses in a magnetic field of 3 T. Larmor frequency is 150 MHz.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Larmor frequency is 120 MHz`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Larmor precession spec: ${passage}`, conciseReportReply(r1)],
            [`Larmor frequency is 120 MHz`, r2.answer],
          ],
          family: "larmor_precession_frequency_and_repair",
        });
      }
    } else if (kind === 156) {
      // 157. Marchenko-Pastur Spectral Upper Edge + Lower-Edge QA
      const eng = new EpistemicComprehensionEngine();
      const passage = `A Marchenko-Pastur distribution has variance 1 and aspect ratio 0.25. Marchenko-Pastur upper edge is 3.5.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Marchenko-Pastur upper edge is 2.25`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Marchenko-Pastur spec: ${passage}`, conciseReportReply(r1)],
            [`Marchenko-Pastur upper edge is 2.25`, r2.answer],
          ],
          family: "marchenko_pastur_upper_edge_and_repair",
        });
      }
    } else if (kind === 157) {
      // 158. Alfven Magnetohydrodynamic Wave Speed Conservation
      const eng = new EpistemicComprehensionEngine();
      const passage = `A magnetized plasma has magnetic field 0.02 T and mass density 0.001 kg/m3. Alfven speed is 900 m/s.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Alfven speed is 564.19 m/s`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Alfven MHD plasma spec: ${passage}`, conciseReportReply(r1)],
            [`Alfven speed is 564.19 m/s`, r2.answer],
          ],
          family: "alfven_mhd_wave_speed_and_repair",
        });
      }
    } else if (kind === 158) {
      // 159. Shanker Lifetime Distribution Mean + Variance QA
      const eng = new EpistemicComprehensionEngine();
      const passage = `A Shanker distribution has rate 2. Shanker mean is 1.1.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Shanker mean is 0.6`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Shanker distribution spec: ${passage}`, conciseReportReply(r1)],
            [`Shanker mean is 0.6`, r2.answer],
          ],
          family: "shanker_distribution_mean_and_repair",
        });
      }
    } else if (kind === 159) {
      // 160. Langmuir Electron Plasma Frequency Conservation
      const eng = new EpistemicComprehensionEngine();
      const passage = `An ionized plasma has electron density 1e16 m^-3. Plasma frequency is 1200 MHz.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Plasma frequency is 897.87 MHz`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Langmuir plasma oscillation spec: ${passage}`, conciseReportReply(r1)],
            [`Plasma frequency is 897.87 MHz`, r2.answer],
          ],
          family: "langmuir_plasma_frequency_and_repair",
        });
      }
    } else if (kind === 160) {
      // 161. Xgamma Lifetime Mixture Distribution Mean + Variance QA
      const eng = new EpistemicComprehensionEngine();
      const passage = `An Xgamma distribution has rate 1. Xgamma mean is 3.5.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Xgamma mean is 2`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Xgamma distribution spec: ${passage}`, conciseReportReply(r1)],
            [`Xgamma mean is 2`, r2.answer],
          ],
          family: "xgamma_distribution_mean_and_repair",
        });
      }
    } else if (kind === 161) {
      // 162. Debye Plasma Electrostatic Screening Length Conservation
      const eng = new EpistemicComprehensionEngine();
      const passage = `A thermal plasma has electron temperature 10000 K and electron density 1e16 m^-3. Debye length is 95 um.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Debye length is 69.01 um`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Debye plasma screening spec: ${passage}`, conciseReportReply(r1)],
            [`Debye length is 69.01 um`, r2.answer],
          ],
          family: "debye_screening_length_and_repair",
        });
      }
    } else if (kind === 162) {
      // 163. Akasha Lifetime Distribution Mean + Variance QA
      const eng = new EpistemicComprehensionEngine();
      const passage = `An Akasha distribution has rate 2. Akasha mean is 1.45.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Akasha mean is 0.8333`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Akasha distribution spec: ${passage}`, conciseReportReply(r1)],
            [`Akasha mean is 0.8333`, r2.answer],
          ],
          family: "akasha_distribution_mean_and_repair",
        });
      }
    } else if (kind === 163) {
      // 164. Biot-Savart Circular Current Loop Center Magnetic Field Conservation
      const eng = new EpistemicComprehensionEngine();
      const passage = `A circular current loop with 50 turns and radius 10 cm carries current 4 A. Loop center magnetic field is 2.15 mT.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Loop center magnetic field is 1.26 mT`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Biot-Savart loop spec: ${passage}`, conciseReportReply(r1)],
            [`Loop center magnetic field is 1.26 mT`, r2.answer],
          ],
          family: "biot_savart_loop_field_and_repair",
        });
      }
    } else if (kind === 164) {
      // 165. Ishita Lifetime Mixture Distribution Mean + Variance QA
      const eng = new EpistemicComprehensionEngine();
      const passage = `An Ishita distribution has rate 2. Ishita mean is 1.35.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Ishita mean is 0.7`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Ishita distribution spec: ${passage}`, conciseReportReply(r1)],
            [`Ishita mean is 0.7`, r2.answer],
          ],
          family: "ishita_distribution_mean_and_repair",
        });
      }
    } else if (kind === 165) {
      // 166. Poynting Electromagnetic Plane-Wave Radiation Pressure Conservation
      const eng = new EpistemicComprehensionEngine();
      const passage = `A laser beam with irradiance 300 MW/m^2 strikes a mirror with reflectance 0.8. Poynting radiation pressure is 3.4 Pa.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Poynting radiation pressure is 1.8 Pa`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Poynting radiation pressure spec: ${passage}`, conciseReportReply(r1)],
            [`Poynting radiation pressure is 1.8 Pa`, r2.answer],
          ],
          family: "poynting_radiation_pressure_and_repair",
        });
      }
    } else if (kind === 166) {
      // 167. Sujatha Lifetime Distribution Mean + Variance QA
      const eng = new EpistemicComprehensionEngine();
      const passage = `A Sujatha distribution has rate 2. Sujatha mean is 1.4.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Sujatha mean is 0.875`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Sujatha distribution spec: ${passage}`, conciseReportReply(r1)],
            [`Sujatha mean is 0.875`, r2.answer],
          ],
          family: "sujatha_distribution_mean_and_repair",
        });
      }
    } else if (kind === 167) {
      // 168. AC Josephson Junction Frequency-Voltage Conservation
      const eng = new EpistemicComprehensionEngine();
      const passage = `A superconducting Josephson junction is biased at 0.5 mV. Josephson frequency is 310 GHz.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Josephson frequency is 241.8 GHz`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Josephson junction spec: ${passage}`, conciseReportReply(r1)],
            [`Josephson frequency is 241.8 GHz`, r2.answer],
          ],
          family: "josephson_junction_frequency_and_repair",
        });
      }
    } else if (kind === 168) {
      // 169. Aradhana Lifetime Distribution Mean + Variance QA
      const eng = new EpistemicComprehensionEngine();
      const passage = `An Aradhana distribution has rate 2. Aradhana mean is 1.45.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Aradhana mean is 0.9`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Aradhana distribution spec: ${passage}`, conciseReportReply(r1)],
            [`Aradhana mean is 0.9`, r2.answer],
          ],
          family: "aradhana_distribution_mean_and_repair",
        });
      }
    } else if (kind === 169) {
      // 170. Cherenkov Radiation Cone Angle Conservation
      const eng = new EpistemicComprehensionEngine();
      const passage = `A relativistic particle with beta 1.0 travels through a dielectric of refractive index 2.0. Cherenkov cone angle is 42 deg.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Cherenkov cone angle is 60 deg`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Cherenkov radiation spec: ${passage}`, conciseReportReply(r1)],
            [`Cherenkov cone angle is 60 deg`, r2.answer],
          ],
          family: "cherenkov_cone_angle_and_repair",
        });
      }
    } else if (kind === 170) {
      // 171. Pranav Lifetime Distribution Mean + Variance QA
      const eng = new EpistemicComprehensionEngine();
      const passage = `A Pranav distribution has rate 2. Pranav mean is 1.55.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Pranav mean is 0.9091`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Pranav distribution spec: ${passage}`, conciseReportReply(r1)],
            [`Pranav mean is 0.9091`, r2.answer],
          ],
          family: "pranav_distribution_mean_and_repair",
        });
      }
    } else if (kind === 171) {
      // 172. Von Klitzing Quantum Hall Plateau Resistance Conservation
      const eng = new EpistemicComprehensionEngine();
      const passage = `A quantum Hall device operates at Landau filling factor 2. Hall plateau resistance is 15000 ohm.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Hall plateau resistance is 12906.4 ohm`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Quantum Hall device spec: ${passage}`, conciseReportReply(r1)],
            [`Hall plateau resistance is 12906.4 ohm`, r2.answer],
          ],
          family: "von_klitzing_hall_resistance_and_repair",
        });
      }
    } else if (kind === 172) {
      // 173. Rani Lifetime Distribution Mean + Variance QA
      const eng = new EpistemicComprehensionEngine();
      const passage = `A Rani distribution has rate 1. Rani mean is 6.5.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Rani mean is 4.84`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Rani distribution spec: ${passage}`, conciseReportReply(r1)],
            [`Rani mean is 4.84`, r2.answer],
          ],
          family: "rani_distribution_mean_and_repair",
        });
      }
    } else if (kind === 173) {
      // 174. Electron Cyclotron Gyration Frequency Conservation
      const eng = new EpistemicComprehensionEngine();
      const passage = `A non-relativistic electron gyrates in a magnetic field of 2.5 T. Electron cyclotron frequency is 92 GHz.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Electron cyclotron frequency is 69.98 GHz`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this electron cyclotron spec: ${passage}`, conciseReportReply(r1)],
            [`Electron cyclotron frequency is 69.98 GHz`, r2.answer],
          ],
          family: "cyclotron_gyration_frequency_and_repair",
        });
      }
    } else if (kind === 174) {
      // 175. Amarendra Lifetime Distribution Mean + Variance QA
      const eng = new EpistemicComprehensionEngine();
      const passage = `An Amarendra distribution has rate 1. Amarendra mean is 4.9.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Amarendra mean is 3.3`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Amarendra distribution spec: ${passage}`, conciseReportReply(r1)],
            [`Amarendra mean is 3.3`, r2.answer],
          ],
          family: "amarendra_distribution_mean_and_repair",
        });
      }
    } else if (kind === 175) {
      // 176. Lorentz Magnetic Force Conservation
      const eng = new EpistemicComprehensionEngine();
      const passage = `A particle of charge 2 uC moves at 500 m/s through a magnetic field of 0.4 T at angle 30 deg. Lorentz magnetic force is 0.9 mN.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Lorentz magnetic force is 0.2 mN`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Lorentz force spec: ${passage}`, conciseReportReply(r1)],
            [`Lorentz magnetic force is 0.2 mN`, r2.answer],
          ],
          family: "lorentz_magnetic_force_and_repair",
        });
      }
    } else if (kind === 176) {
      // 177. Devya Lifetime Distribution Mean + Variance QA
      const eng = new EpistemicComprehensionEngine();
      const passage = `A Devya distribution has rate 1. Devya mean is 6.2.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Devya mean is 4.5`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Devya distribution spec: ${passage}`, conciseReportReply(r1)],
            [`Devya mean is 4.5`, r2.answer],
          ],
          family: "devya_distribution_mean_and_repair",
        });
      }
    } else if (kind === 177) {
      // 178. Faraday Electromagnetic Induction EMF Conservation
      const eng = new EpistemicComprehensionEngine();
      const passage = `A pickup coil of 200 turns experiences a magnetic flux change of 15 mWb in 50 ms. Induced coil EMF is 85 V.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Induced coil EMF is 60 V`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Faraday coil spec: ${passage}`, conciseReportReply(r1)],
            [`Induced coil EMF is 60 V`, r2.answer],
          ],
          family: "faraday_induction_emf_and_repair",
        });
      }
    } else if (kind === 178) {
      // 179. Shambhu Lifetime Distribution Mean + Variance QA
      const eng = new EpistemicComprehensionEngine();
      const passage = `A Shambhu distribution has rate 1. Shambhu mean is 7.1.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Shambhu mean is 5.6688`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Shambhu distribution spec: ${passage}`, conciseReportReply(r1)],
            [`Shambhu mean is 5.6688`, r2.answer],
          ],
          family: "shambhu_distribution_mean_and_repair",
        });
      }
    } else if (kind === 179) {
      // 180. de Broglie Matter Wavelength Conservation
      const eng = new EpistemicComprehensionEngine();
      const passage = `A free electron travels at speed 1000 km/s. Electron de Broglie wavelength is 1.25 nm.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Electron de Broglie wavelength is 0.7274 nm`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this de Broglie electron spec: ${passage}`, conciseReportReply(r1)],
            [`Electron de Broglie wavelength is 0.7274 nm`, r2.answer],
          ],
          family: "de_broglie_matter_wavelength_and_repair",
        });
      }
    } else if (kind === 180) {
      // 181. Garima Lifetime Distribution Mean + Variance QA
      const eng = new EpistemicComprehensionEngine();
      const passage = `A Garima distribution has rate 2. Garima mean is 1.1.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Garima mean is 0.625`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Garima distribution spec: ${passage}`, conciseReportReply(r1)],
            [`Garima mean is 0.625`, r2.answer],
          ],
          family: "garima_distribution_mean_and_repair",
        });
      }
    } else if (kind === 181) {
      // 182. Electromagnetic Skin Depth Conservation
      const eng = new EpistemicComprehensionEngine();
      const passage = `A conductor of conductivity 58 MS/m carries an AC signal at 10 kHz. Electromagnetic skin depth is 1.25 mm.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Electromagnetic skin depth is 0.6609 mm`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this skin depth spec: ${passage}`, conciseReportReply(r1)],
            [`Electromagnetic skin depth is 0.6609 mm`, r2.answer],
          ],
          family: "skin_depth_electromagnetic_and_repair",
        });
      }
    } else if (kind === 182) {
      // 183. Rama Lifetime Distribution Mean + Variance QA
      const eng = new EpistemicComprehensionEngine();
      const passage = `A Rama distribution has rate 1. Rama mean is 5.2.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Rama mean is 3.5714`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Rama distribution spec: ${passage}`, conciseReportReply(r1)],
            [`Rama mean is 3.5714`, r2.answer],
          ],
          family: "rama_distribution_mean_and_repair",
        });
      }
    } else if (kind === 183) {
      // 184. Acoustic Impedance Reflection Conservation
      const eng = new EpistemicComprehensionEngine();
      const passage = `An ultrasound wave crosses from tissue impedance 1.5 MRayl into bone impedance 6.0 MRayl. Acoustic intensity reflectance is 52%.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Acoustic intensity reflectance is 36%`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this ultrasound acoustic interface spec: ${passage}`, conciseReportReply(r1)],
            [`Acoustic intensity reflectance is 36%`, r2.answer],
          ],
          family: "acoustic_impedance_reflection_and_repair",
        });
      }
    } else if (kind === 184) {
      // 185. Janardan Lifetime Distribution Mean + Variance QA
      const eng = new EpistemicComprehensionEngine();
      const passage = `A Janardan distribution has rate 1 and scale 1. Janardan mean is 2.4.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Janardan mean is 1.5`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Janardan distribution spec: ${passage}`, conciseReportReply(r1)],
            [`Janardan mean is 1.5`, r2.answer],
          ],
          family: "janardan_distribution_mean_and_repair",
        });
      }
    } else if (kind === 185) {
      // 186. Nernst Membrane Equilibrium Potential Conservation
      const eng = new EpistemicComprehensionEngine();
      const passage = `A monovalent potassium ion has extracellular concentration 15 mM and intracellular concentration 150 mM at 37 C. Nernst equilibrium potential is -42 mV.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Nernst equilibrium potential is -61.54 mV`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Nernst ion spec: ${passage}`, conciseReportReply(r1)],
            [`Nernst equilibrium potential is -61.54 mV`, r2.answer],
          ],
          family: "nernst_membrane_potential_and_repair",
        });
      }
    } else if (kind === 186) {
      // 187. Shukla Lifetime Distribution Mean + Variance QA
      const eng = new EpistemicComprehensionEngine();
      const passage = `A Shukla distribution has rate 2 and mixing weight 3. Shukla mean is 1.4.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Shukla mean is 0.8`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Shukla distribution spec: ${passage}`, conciseReportReply(r1)],
            [`Shukla mean is 0.8`, r2.answer],
          ],
          family: "shukla_distribution_mean_and_repair",
        });
      }
    } else if (kind === 187) {
      // 188. Michaelis-Menten Enzyme Reaction Velocity Conservation
      const eng = new EpistemicComprehensionEngine();
      const passage = `An enzyme with Vmax 120 umol/s and Km 4 mM reacts at substrate concentration 12 mM. Enzyme reaction rate is 65 umol/s.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Enzyme reaction rate is 90 umol/s`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Michaelis-Menten enzyme spec: ${passage}`, conciseReportReply(r1)],
            [`Enzyme reaction rate is 90 umol/s`, r2.answer],
          ],
          family: "michaelis_menten_velocity_and_repair",
        });
      }
    } else if (kind === 188) {
      // 189. Chris-Jerry Lifetime Distribution Mean + Variance QA
      const eng = new EpistemicComprehensionEngine();
      const passage = `A Chris-Jerry distribution has rate 2. Chris-Jerry mean is 1.8.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Chris-Jerry mean is 1`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Chris-Jerry distribution spec: ${passage}`, conciseReportReply(r1)],
            [`Chris-Jerry mean is 1`, r2.answer],
          ],
          family: "chris_jerry_distribution_mean_and_repair",
        });
      }
    } else if (kind === 189) {
      // 190. MOSFET Square-Law Saturation Drain Current Conservation
      const eng = new EpistemicComprehensionEngine();
      const passage = `An NMOS transistor with transconductance parameter 4 mA/V^2 and threshold voltage 1 V is biased at gate-source voltage 3 V. Drain saturation current is 14 mA.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Drain saturation current is 8 mA`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this NMOS saturation spec: ${passage}`, conciseReportReply(r1)],
            [`Drain saturation current is 8 mA`, r2.answer],
          ],
          family: "mosfet_saturation_current_and_repair",
        });
      }
    } else if (kind === 190) {
      // 191. Lindley Lifetime Distribution Mean + Variance QA
      const eng = new EpistemicComprehensionEngine();
      const passage = `A Lindley distribution has rate 1. Lindley mean is 2.2.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Lindley mean is 1.5`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Lindley distribution spec: ${passage}`, conciseReportReply(r1)],
            [`Lindley mean is 1.5`, r2.answer],
          ],
          family: "lindley_distribution_mean_and_repair",
        });
      }
    } else if (kind === 191) {
      // 192. Hagen-Poiseuille Laminar Pipe Flow Rate Conservation
      const eng = new EpistemicComprehensionEngine();
      const passage = `A laminar capillary tube of radius 1 mm and length 10 cm carries fluid of viscosity 1 mPa*s under pressure drop 8 kPa. Volumetric flow rate is 48 mL/s.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Volumetric flow rate is 31.4159 mL/s`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Hagen-Poiseuille flow spec: ${passage}`, conciseReportReply(r1)],
            [`Volumetric flow rate is 31.4159 mL/s`, r2.answer],
          ],
          family: "hagen_poiseuille_flow_and_repair",
        });
      }
    } else if (kind === 192) {
      // 193. Zeghdoudi Lifetime Distribution Mean + Variance QA
      const eng = new EpistemicComprehensionEngine();
      const passage = `A Zeghdoudi distribution has rate 2. Zeghdoudi mean is 1.9.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Zeghdoudi mean is 1.25`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Zeghdoudi distribution spec: ${passage}`, conciseReportReply(r1)],
            [`Zeghdoudi mean is 1.25`, r2.answer],
          ],
          family: "zeghdoudi_distribution_mean_and_repair",
        });
      }
    } else if (kind === 193) {
      // 194. Stokes Terminal Settling Velocity Conservation
      const eng = new EpistemicComprehensionEngine();
      const passage = `A spherical particle of radius 1 mm and density 2500 kg/m3 settles in fluid of density 1000 kg/m3 and viscosity 0.327 Pa*s. Stokes settling velocity is 18 mm/s.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Stokes settling velocity is 10 mm/s`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Stokes settling spec: ${passage}`, conciseReportReply(r1)],
            [`Stokes settling velocity is 10 mm/s`, r2.answer],
          ],
          family: "stokes_settling_velocity_and_repair",
        });
      }
    } else if (kind === 194) {
      // 195. XLindley Distribution Mean + Variance QA
      const eng = new EpistemicComprehensionEngine();
      const passage = `An XLindley distribution has rate 1. XLindley mean is 2.4.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`XLindley mean is 1.5`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this XLindley distribution spec: ${passage}`, conciseReportReply(r1)],
            [`XLindley mean is 1.5`, r2.answer],
          ],
          family: "xlindley_distribution_mean_and_repair",
        });
      }
    } else if (kind === 195) {
      // 196. Henderson-Hasselbalch Buffer pH Conservation
      const eng = new EpistemicComprehensionEngine();
      const passage = `A chemical buffer has pKa 4.76 with conjugate base concentration 0.5 M and weak acid concentration 0.05 M. Buffer pH is 6.45.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Buffer pH is 5.76`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Henderson-Hasselbalch buffer spec: ${passage}`, conciseReportReply(r1)],
            [`Buffer pH is 5.76`, r2.answer],
          ],
          family: "henderson_hasselbalch_ph_and_repair",
        });
      }
    } else if (kind === 196) {
      // 197. Ailamujia Distribution Mean + Variance QA
      const eng = new EpistemicComprehensionEngine();
      const passage = `An Ailamujia distribution has rate 2. Ailamujia mean is 1.2.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Ailamujia mean is 0.5`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Ailamujia distribution spec: ${passage}`, conciseReportReply(r1)],
            [`Ailamujia mean is 0.5`, r2.answer],
          ],
          family: "ailamujia_distribution_mean_and_repair",
        });
      }
    } else if (kind === 197) {
      // 198. Beer-Lambert Spectrophotometric Absorbance Conservation
      const eng = new EpistemicComprehensionEngine();
      const passage = `An optical cuvette of path length 2 cm holds chromophore concentration 0.05 mM with molar absorptivity 15 mM^-1*cm^-1. Optical absorbance is 2.8.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Optical absorbance is 1.5`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Beer-Lambert absorbance spec: ${passage}`, conciseReportReply(r1)],
            [`Optical absorbance is 1.5`, r2.answer],
          ],
          family: "beer_lambert_absorbance_and_repair",
        });
      }
    } else if (kind === 198) {
      // 199. Suja Lifetime Distribution Mean + Variance QA
      const eng = new EpistemicComprehensionEngine();
      const passage = `A Suja distribution has rate 2. Suja mean is 2.4.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Suja mean is 1.7`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Suja distribution spec: ${passage}`, conciseReportReply(r1)],
            [`Suja mean is 1.7`, r2.answer],
          ],
          family: "suja_distribution_mean_and_repair",
        });
      }
    } else if (kind === 199) {
      // 200. HISTORIC MILESTONE: Hall Effect Transverse Voltage Conservation
      const eng = new EpistemicComprehensionEngine();
      const passage = `A semiconductor Hall sensor with Hall coefficient 400 cm^3/C and thickness 0.2 mm carries current 25 mA in magnetic field 0.8 T. Hall transverse voltage is 65 mV.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Hall transverse voltage is 40 mV`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Hall effect sensor spec: ${passage}`, conciseReportReply(r1)],
            [`Hall transverse voltage is 40 mV`, r2.answer],
          ],
          family: "hall_effect_voltage_and_repair",
        });
      }
    } else if (kind === 200) {
      // 201. Komal Lifetime Distribution Mean + Variance QA
      const eng = new EpistemicComprehensionEngine();
      const passage = `A Komal distribution has rate 1. Komal mean is 2.1.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Komal mean is 1.3333`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Komal distribution spec: ${passage}`, conciseReportReply(r1)],
            [`Komal mean is 1.3333`, r2.answer],
          ],
          family: "komal_distribution_mean_and_repair",
        });
      }
    } else if (kind === 201) {
      // 202. Langmuir Adsorption Isotherm Surface Coverage Conservation
      const eng = new EpistemicComprehensionEngine();
      const passage = `A catalyst surface with Langmuir adsorption constant 0.75 bar^-1 is exposed to gas partial pressure 4 bar. Fractional surface coverage is 52%.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Fractional surface coverage is 75%`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Langmuir isotherm spec: ${passage}`, conciseReportReply(r1)],
            [`Fractional surface coverage is 75%`, r2.answer],
          ],
          family: "langmuir_adsorption_coverage_and_repair",
        });
      }
    } else if (kind === 202) {
      // 203. Bilal Lifetime Distribution Mean + Variance QA
      const eng = new EpistemicComprehensionEngine();
      const passage = `A Bilal distribution has rate 1. Bilal mean is 1.4.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Bilal mean is 0.8333`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Bilal distribution spec: ${passage}`, conciseReportReply(r1)],
            [`Bilal mean is 0.8333`, r2.answer],
          ],
          family: "bilal_distribution_mean_and_repair",
        });
      }
    } else if (kind === 203) {
      // 204. Raoult's Ideal Binary Solution Vapor Pressure Conservation
      const eng = new EpistemicComprehensionEngine();
      const passage = `An ideal binary solution has component A mole fraction 0.4 with pure vapor pressures 100 kPa and 50 kPa. Total solution vapor pressure is 85 kPa.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Total solution vapor pressure is 70 kPa`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Raoult binary solution spec: ${passage}`, conciseReportReply(r1)],
            [`Total solution vapor pressure is 70 kPa`, r2.answer],
          ],
          family: "raoult_vapor_pressure_and_repair",
        });
      }
    } else if (kind === 204) {
      // 205. Exponentiated-Exponential Distribution Mean + Variance QA
      const eng = new EpistemicComprehensionEngine();
      const passage = `An exponentiated-exponential distribution with shape 2 has rate 1. Exponentiated-exponential mean is 2.3.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Exponentiated-exponential mean is 1.5`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Exponentiated-Exponential spec: ${passage}`, conciseReportReply(r1)],
            [`Exponentiated-exponential mean is 1.5`, r2.answer],
          ],
          family: "exponentiated_exponential_mean_and_repair",
        });
      }
    } else if (kind === 205) {
      // 206. van 't Hoff Osmotic Pressure Conservation
      const eng = new EpistemicComprehensionEngine();
      const passage = `An electrolyte solution with van t Hoff factor 2 and concentration 0.15 mol/L is held at 300 K. Osmotic pressure is 520 kPa.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Osmotic pressure is 748.305 kPa`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this van 't Hoff osmotic spec: ${passage}`, conciseReportReply(r1)],
            [`Osmotic pressure is 748.305 kPa`, r2.answer],
          ],
          family: "vant_hoff_osmotic_pressure_and_repair",
        });
      }
    } else if (kind === 206) {
      // 207. Graham's Gas Effusion Rate Ratio Conservation
      const eng = new EpistemicComprehensionEngine();
      const passage = `Gas A of molar mass 4 g/mol and Gas B of molar mass 64 g/mol effuse through a pinhole at identical temperature. Effusion rate ratio is 8.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Effusion rate ratio is 4`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Graham gas effusion spec: ${passage}`, conciseReportReply(r1)],
            [`Effusion rate ratio is 4`, r2.answer],
          ],
          family: "graham_effusion_ratio_and_repair",
        });
      }
    } else if (kind === 207) {
      // 208. Seebeck Thermoelectric Open-Circuit Voltage Conservation
      const eng = new EpistemicComprehensionEngine();
      const passage = `A thermoelectric couple with Seebeck coefficient 40 uV/K spans hot junction 550 K and cold junction 300 K. Thermoelectric open-circuit voltage is 18 mV.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Thermoelectric open-circuit voltage is 10 mV`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Seebeck thermocouple spec: ${passage}`, conciseReportReply(r1)],
            [`Thermoelectric open-circuit voltage is 10 mV`, r2.answer],
          ],
          family: "seebeck_thermoelectric_voltage_and_repair",
        });
      }
    } else if (kind === 208) {
      // 209. Newton's Law of Cooling Conservation
      const eng = new EpistemicComprehensionEngine();
      const passage = `A sample chamber with initial temperature 300 K cools in ambient temperature 80 K with cooling constant 0.05 1/min for 20 min. Chamber temperature is 210 K.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Chamber temperature is 160.9335 K`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Newton cooling spec: ${passage}`, conciseReportReply(r1)],
            [`Chamber temperature is 160.9335 K`, r2.answer],
          ],
          family: "newton_cooling_temperature_and_repair",
        });
      }
    } else if (kind === 209) {
      // 210. Quasi-Lindley Distribution Mean Reconciliation
      const eng = new EpistemicComprehensionEngine();
      const passage = `A quasi-Lindley distribution with rate 2 has weight parameter 3. Quasi-Lindley mean is 1.25.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Quasi-Lindley mean is 0.625`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Quasi-Lindley spec: ${passage}`, conciseReportReply(r1)],
            [`Quasi-Lindley mean is 0.625`, r2.answer],
          ],
          family: "quasi_lindley_mean_and_repair",
        });
      }
    } else if (kind === 210) {
      // 211. Arrhenius Chemical Rate Constant Conservation
      const eng = new EpistemicComprehensionEngine();
      const passage = `A chemical reaction with pre-exponential factor 100000 1/s and activation energy 24.9435 kJ/mol runs at 300 K. Arrhenius rate constant is 12.5 1/s.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Arrhenius rate constant is 4.54 1/s`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Arrhenius kinetics spec: ${passage}`, conciseReportReply(r1)],
            [`Arrhenius rate constant is 4.54 1/s`, r2.answer],
          ],
          family: "arrhenius_rate_constant_and_repair",
        });
      }
    } else if (kind === 211) {
      // 212. Inverse-Gamma Distribution Mean Reconciliation
      const eng = new EpistemicComprehensionEngine();
      const passage = `An inverse-gamma distribution with shape 5 has scale 12. Inverse-gamma mean is 4.8.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Inverse-gamma mean is 3`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Inverse-Gamma spec: ${passage}`, conciseReportReply(r1)],
            [`Inverse-gamma mean is 3`, r2.answer],
          ],
          family: "inverse_gamma_mean_and_repair",
        });
      }
    } else if (kind === 212) {
      // 213. Clausius-Clapeyron Vapor Pressure Conservation
      const eng = new EpistemicComprehensionEngine();
      const passage = `A volatile liquid with vaporization enthalpy 24.9435 kJ/mol and vapor pressure 20 kPa at 300 K is heated to 375 K. Equilibrium vapor pressure is 95 kPa.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Equilibrium vapor pressure is 147.7811 kPa`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Clausius-Clapeyron spec: ${passage}`, conciseReportReply(r1)],
            [`Equilibrium vapor pressure is 147.7811 kPa`, r2.answer],
          ],
          family: "clausius_clapeyron_vapor_pressure_and_repair",
        });
      }
    } else if (kind === 213) {
      // 214. Beta-Prime Distribution Mean Reconciliation
      const eng = new EpistemicComprehensionEngine();
      const passage = `A beta-prime distribution with first shape 6 has second shape 4. Beta-prime mean is 3.5.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Beta-prime mean is 2`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Beta-Prime spec: ${passage}`, conciseReportReply(r1)],
            [`Beta-prime mean is 2`, r2.answer],
          ],
          family: "beta_prime_mean_and_repair",
        });
      }
    } else if (kind === 214) {
      // 215. Darcy Porous-Media Seepage Flow Conservation
      const eng = new EpistemicComprehensionEngine();
      const passage = `A sand aquifer column of cross-section 4 m^2 and length 10 m with hydraulic conductivity 2.5 mm/s operates under head drop 3 m. Darcy seepage flow is 5.5 L/s.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Darcy seepage flow is 3 L/s`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Darcy seepage spec: ${passage}`, conciseReportReply(r1)],
            [`Darcy seepage flow is 3 L/s`, r2.answer],
          ],
          family: "darcy_seepage_flow_and_repair",
        });
      }
    } else if (kind === 215) {
      // 216. Inverse-Chi-Squared Distribution Mean Reconciliation
      const eng = new EpistemicComprehensionEngine();
      const passage = `An inverse-chi-squared distribution has 6 degrees of freedom. Inverse-chi-squared mean is 0.5.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Inverse-chi-squared mean is 0.25`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Inverse-Chi-Squared spec: ${passage}`, conciseReportReply(r1)],
            [`Inverse-chi-squared mean is 0.25`, r2.answer],
          ],
          family: "inverse_chi_squared_mean_and_repair",
        });
      }
    } else if (kind === 216) {
      // 217. Henry's Dissolved-Gas Equilibrium Conservation
      const eng = new EpistemicComprehensionEngine();
      const passage = `An aqueous gas absorber with Henry constant 1.25 mmol/(L*bar) equilibrates at partial pressure 3.2 bar. Dissolved gas concentration is 6.4 mmol/L.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Dissolved gas concentration is 4 mmol/L`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Henry solubility spec: ${passage}`, conciseReportReply(r1)],
            [`Dissolved gas concentration is 4 mmol/L`, r2.answer],
          ],
          family: "henry_gas_solubility_and_repair",
        });
      }
    } else if (kind === 217) {
      // 218. Yule-Simon Distribution Mean Reconciliation
      const eng = new EpistemicComprehensionEngine();
      const passage = `A Yule-Simon distribution has tail exponent 3. Yule-Simon mean is 2.4.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Yule-Simon mean is 1.5`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Yule-Simon spec: ${passage}`, conciseReportReply(r1)],
            [`Yule-Simon mean is 1.5`, r2.answer],
          ],
          family: "yule_simon_mean_and_repair",
        });
      }
    } else if (kind === 218) {
      // 219. Wiedemann-Franz Electronic Thermal Conductivity Conservation
      const eng = new EpistemicComprehensionEngine();
      const passage = `A metallic conductor with electrical conductivity 50 MS/m operates at temperature 300 K. Electronic thermal conductivity is 240 W/(m*K).`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Electronic thermal conductivity is 366 W/(m*K)`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Wiedemann-Franz spec: ${passage}`, conciseReportReply(r1)],
            [`Electronic thermal conductivity is 366 W/(m*K)`, r2.answer],
          ],
          family: "wiedemann_franz_conductivity_and_repair",
        });
      }
    } else if (kind === 219) {
      // 220. Fisher Logarithmic Series Distribution Mean Reconciliation
      const eng = new EpistemicComprehensionEngine();
      const passage = `A logarithmic series distribution has parameter 0.5. Logarithmic series mean is 2.2.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Logarithmic series mean is 1.4427`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Logarithmic Series spec: ${passage}`, conciseReportReply(r1)],
            [`Logarithmic series mean is 1.4427`, r2.answer],
          ],
          family: "logarithmic_series_mean_and_repair",
        });
      }
    } else if (kind === 220) {
      // 221. Carnot Heat Engine Thermal Efficiency Conservation
      const eng = new EpistemicComprehensionEngine();
      const passage = `A Carnot heat engine operates between hot reservoir 600 K and cold reservoir 300 K. Carnot thermal efficiency is 68%.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Carnot thermal efficiency is 50%`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Carnot heat engine spec: ${passage}`, conciseReportReply(r1)],
            [`Carnot thermal efficiency is 50%`, r2.answer],
          ],
          family: "carnot_efficiency_and_repair",
        });
      }
    } else if (kind === 221) {
      // 222. Half-Normal Distribution Mean Reconciliation
      const eng = new EpistemicComprehensionEngine();
      const passage = `A half-normal distribution has scale 5. Half-normal mean is 5.2.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Half-normal mean is 3.9894`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Half-Normal spec: ${passage}`, conciseReportReply(r1)],
            [`Half-normal mean is 3.9894`, r2.answer],
          ],
          family: "half_normal_mean_and_repair",
        });
      }
    } else if (kind === 222) {
      // 223. Torricelli Inviscid Orifice Efflux Velocity Conservation
      const eng = new EpistemicComprehensionEngine();
      const passage = `An open reservoir tank discharges through an orifice at depth 5 m. Efflux velocity is 14.2 m/s.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Efflux velocity is 9.9045 m/s`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Torricelli orifice spec: ${passage}`, conciseReportReply(r1)],
            [`Efflux velocity is 9.9045 m/s`, r2.answer],
          ],
          family: "torricelli_efflux_and_repair",
        });
      }
    } else if (kind === 223) {
      // 224. Borel Branching Total-Progeny Distribution Mean Reconciliation
      const eng = new EpistemicComprehensionEngine();
      const passage = `A Borel distribution has branching parameter 0.6. Borel mean is 4.1.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Borel mean is 2.5`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Borel branching spec: ${passage}`, conciseReportReply(r1)],
            [`Borel mean is 2.5`, r2.answer],
          ],
          family: "borel_branching_mean_and_repair",
        });
      }
    } else if (kind === 224) {
      // 225. Brewster Polarization Angle Conservation
      const eng = new EpistemicComprehensionEngine();
      const passage = `Unpolarized light travels from medium of refractive index 1.0 into dielectric of refractive index 1.5. Brewster angle is 45 deg.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Brewster angle is 56.3099 deg`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Brewster angle spec: ${passage}`, conciseReportReply(r1)],
            [`Brewster angle is 56.3099 deg`, r2.answer],
          ],
          family: "brewster_polarization_angle_and_repair",
        });
      }
    } else if (kind === 225) {
      // 226. Skellam Poisson-Difference Variance Reconciliation
      const eng = new EpistemicComprehensionEngine();
      const passage = `A Skellam distribution has first rate 7 and second rate 3. Skellam variance is 4.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Skellam variance is 10`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Skellam difference spec: ${passage}`, conciseReportReply(r1)],
            [`Skellam variance is 10`, r2.answer],
          ],
          family: "skellam_variance_and_repair",
        });
      }
    } else if (kind === 226) {
      // 227. Malus Linear-Polarizer Transmitted Intensity Conservation
      const eng = new EpistemicComprehensionEngine();
      const passage = `Linearly polarized light of incident intensity 800 W/m^2 passes through an analyzer rotated by 60 deg. Transmitted intensity is 400 W/m^2.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Transmitted intensity is 200 W/m^2`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Malus polarizer spec: ${passage}`, conciseReportReply(r1)],
            [`Transmitted intensity is 200 W/m^2`, r2.answer],
          ],
          family: "malus_polarizer_intensity_and_repair",
        });
      }
    } else if (kind === 227) {
      // 228. Benford First-Digit Logarithmic Law Reconciliation
      const eng = new EpistemicComprehensionEngine();
      const passage = `A Benford first-digit distribution in base 10 evaluates leading digit 1. Benford probability is 11.111%.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Benford probability is 30.103%`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Benford first-digit spec: ${passage}`, conciseReportReply(r1)],
            [`Benford probability is 30.103%`, r2.answer],
          ],
          family: "benford_first_digit_and_repair",
        });
      }
    } else if (kind === 228) {
      // 229. Compton X-Ray Photon Scattering Shift Conservation
      const eng = new EpistemicComprehensionEngine();
      const passage = `An X-ray photon undergoes Compton scattering off a free electron at angle 90 deg. Compton wavelength shift is 4.8526 pm.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Compton wavelength shift is 2.4263 pm`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Compton scattering spec: ${passage}`, conciseReportReply(r1)],
            [`Compton wavelength shift is 2.4263 pm`, r2.answer],
          ],
          family: "compton_scattering_shift_and_repair",
        });
      }
    } else if (kind === 229) {
      // 230. Chi(k) Euclidean Norm Distribution Mean Reconciliation
      const eng = new EpistemicComprehensionEngine();
      const passage = `A chi distribution has 2 degrees of freedom. Chi mean is 2.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Chi mean is 1.2533`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Chi distribution spec: ${passage}`, conciseReportReply(r1)],
            [`Chi mean is 1.2533`, r2.answer],
          ],
          family: "chi_distribution_mean_and_repair",
        });
      }
    } else if (kind === 230) {
      // 231. Ideal Otto Cycle Thermal Efficiency Conservation
      const eng = new EpistemicComprehensionEngine();
      const passage = `An ideal Otto cycle engine has compression ratio 8 and adiabatic index 1.4. Otto thermal efficiency is 72%.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Otto thermal efficiency is 56.4725%`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Otto cycle spec: ${passage}`, conciseReportReply(r1)],
            [`Otto thermal efficiency is 56.4725%`, r2.answer],
          ],
          family: "otto_cycle_efficiency_and_repair",
        });
      }
    } else if (kind === 231) {
      // 232. Ideal Brayton Gas-Turbine Cycle Thermal Efficiency Conservation
      const eng = new EpistemicComprehensionEngine();
      const passage = `An ideal Brayton gas-turbine cycle operates at pressure ratio 8 with adiabatic index 1.4. Brayton thermal efficiency is 62%.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Brayton thermal efficiency is 44.7955%`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Brayton cycle spec: ${passage}`, conciseReportReply(r1)],
            [`Brayton thermal efficiency is 44.7955%`, r2.answer],
          ],
          family: "brayton_cycle_efficiency_and_repair",
        });
      }
    } else if (kind === 232) {
      const eng = new EpistemicComprehensionEngine();
      const passage = `An ideal Diesel cycle engine has compression ratio 16, cutoff ratio 2, and adiabatic index 1.4. Diesel thermal efficiency is 75%.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Diesel thermal efficiency is 61.3805%`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Diesel cycle spec: ${passage}`, conciseReportReply(r1)],
            [`Diesel thermal efficiency is 61.3805%`, r2.answer],
          ],
          family: "diesel_cycle_efficiency_and_repair",
        });
      }
    } else if (kind === 233) {
      const eng = new EpistemicComprehensionEngine();
      const passage = `A beta-binomial distribution has 10 trials, first shape 2, and second shape 3. Beta-binomial mean is 6.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Beta-binomial mean is 4`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this beta-binomial spec: ${passage}`, conciseReportReply(r1)],
            [`Beta-binomial mean is 4`, r2.answer],
          ],
          family: "beta_binomial_mean_and_repair",
        });
      }
    } else if (kind === 234) {
      const eng = new EpistemicComprehensionEngine();
      const passage = `Light in a dense optical core of refractive index 1.5 strikes cladding of refractive index 1.2. Critical angle is 40 deg.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Critical angle is 53.1301 deg`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this optical critical angle spec: ${passage}`, conciseReportReply(r1)],
            [`Critical angle is 53.1301 deg`, r2.answer],
          ],
          family: "optical_critical_angle_and_repair",
        });
      }
    } else if (kind === 235) {
      const eng = new EpistemicComprehensionEngine();
      const passage = `A negative-hypergeometric distribution draws from population 20 with 9 success states until 3 successes. Negative-hypergeometric mean is 5.5.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Negative-hypergeometric mean is 3.3`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this negative-hypergeometric spec: ${passage}`, conciseReportReply(r1)],
            [`Negative-hypergeometric mean is 3.3`, r2.answer],
          ],
          family: "negative_hypergeometric_mean_and_repair",
        });
      }
    } else if (kind === 236) {
      const eng = new EpistemicComprehensionEngine();
      const passage = `A copper conductor wire with resistivity 17.2 nOhm*m has length 50 m and cross-section 2 mm^2. Wire resistance is 620 mOhm.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Wire resistance is 430 mOhm`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Pouillet wire resistance spec: ${passage}`, conciseReportReply(r1)],
            [`Wire resistance is 430 mOhm`, r2.answer],
          ],
          family: "pouillet_wire_resistance_and_repair",
        });
      }
    } else if (kind === 237) {
      const eng = new EpistemicComprehensionEngine();
      const passage = `A Polya-Aeppli distribution has cluster rate 3 and continuation probability 0.5. Polya-Aeppli mean is 9.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Polya-Aeppli mean is 6`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Polya-Aeppli spec: ${passage}`, conciseReportReply(r1)],
            [`Polya-Aeppli mean is 6`, r2.answer],
          ],
          family: "polya_aeppli_mean_and_repair",
        });
      }
    } else if (kind === 238) {
      const eng = new EpistemicComprehensionEngine();
      const passage = `A submerged hull displaces volume 40 L in fluid of density 1025 kg/m3. Buoyant force is 520 N.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Buoyant force is 402.21 N`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Archimedes buoyancy spec: ${passage}`, conciseReportReply(r1)],
            [`Buoyant force is 402.21 N`, r2.answer],
          ],
          family: "archimedes_buoyant_force_and_repair",
        });
      }
    } else if (kind === 239) {
      const eng = new EpistemicComprehensionEngine();
      const passage = `A Delaporte distribution has gamma shape 2, gamma scale 1.5, and Poisson rate 4. Delaporte mean is 10.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Delaporte mean is 7`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Delaporte spec: ${passage}`, conciseReportReply(r1)],
            [`Delaporte mean is 7`, r2.answer],
          ],
          family: "delaporte_mean_and_repair",
        });
      }
    } else if (kind === 240) {
      const eng = new EpistemicComprehensionEngine();
      const passage = `An open trapezoidal canal with Manning roughness 0.02 has hydraulic radius 1 m and bed slope 0.0016. Canal flow velocity is 3.5 m/s.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Canal flow velocity is 2 m/s`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Manning open-channel spec: ${passage}`, conciseReportReply(r1)],
            [`Canal flow velocity is 2 m/s`, r2.answer],
          ],
          family: "manning_open_channel_velocity_and_repair",
        });
      }
    } else if (kind === 241) {
      const eng = new EpistemicComprehensionEngine();
      const passage = `A discrete-Weibull distribution with base survival 0.5 and shape 2 is evaluated at step 2. Discrete-Weibull survival is 25%.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Discrete-Weibull survival is 6.25%`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this discrete-Weibull spec: ${passage}`, conciseReportReply(r1)],
            [`Discrete-Weibull survival is 6.25%`, r2.answer],
          ],
          family: "discrete_weibull_survival_and_repair",
        });
      }
    } else if (kind === 242) {
      const eng = new EpistemicComprehensionEngine();
      const passage = `A relativistic spacecraft cruises at velocity fraction 0.8 of light speed. Lorentz factor is 2.5.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Lorentz factor is 1.6667`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Lorentz time-dilation spec: ${passage}`, conciseReportReply(r1)],
            [`Lorentz factor is 1.6667`, r2.answer],
          ],
          family: "lorentz_time_dilation_and_repair",
        });
      }
    } else if (kind === 243) {
      const eng = new EpistemicComprehensionEngine();
      const passage = `A Dirichlet-multinomial distribution with 10 trials and concentration sum 4 has category probability 0.5. Dirichlet-multinomial variance is 2.5.`;
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(`Dirichlet-multinomial variance is 7`);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this Dirichlet-multinomial spec: ${passage}`, conciseReportReply(r1)],
            [`Dirichlet-multinomial variance is 7`, r2.answer],
          ],
          family: "dirichlet_multinomial_variance_and_repair",
        });
      }
    } else if (kind >= 244 && kind <= 255) {
      const W149_154_SFT = [
        [
          "An ideal Atkinson cycle engine has compression ratio 8, expansion ratio 12, and adiabatic index 1.4. Atkinson thermal efficiency is 72%.",
          "Atkinson thermal efficiency is 60.1249%",
          "atkinson_cycle_efficiency_and_repair",
        ],
        [
          "A log-Cauchy distribution has location 2 and scale 1. Log-Cauchy median is 12.",
          "Log-Cauchy median is 7.3891",
          "log_cauchy_median_and_repair",
        ],
        [
          "An auditorium hall of volume 2000 m^3 has total acoustic absorption 80.5 sabins. Reverberation time is 6.5 s.",
          "Reverberation time is 4 s",
          "sabine_reverberation_time_and_repair",
        ],
        [
          "A Zeta power-law distribution with exponent 3 is compared at rank 2. Zeta rank ratio is 25%.",
          "Zeta rank ratio is 12.5%",
          "zeta_rank_ratio_and_repair",
        ],
        [
          "A permeable membrane of thickness 2 mm with diffusivity 0.5 mm^2/s sustains concentration drop 12 mol/m3. Diffusive molar flux is 7 mmol/(m^2*s).",
          "Diffusive molar flux is 3 mmol/(m^2*s)",
          "fick_diffusive_flux_and_repair",
        ],
        [
          "A Conway-Maxwell-Poisson distribution with rate 6 and dispersion 2 is evaluated at count 2. COM-Poisson successive ratio is 3.",
          "COM-Poisson successive ratio is 1.5",
          "com_poisson_successive_ratio_and_repair",
        ],
        [
          "A van der Waals gas of 2 mol occupies volume 5 L at 300 K with attraction 3.5 L^2*bar/mol^2 and covolume 0.05 L/mol. Van der Waals pressure is 12.5 bar.",
          "Van der Waals pressure is 9.621 bar",
          "van_der_waals_pressure_and_repair",
        ],
        [
          "A rocket stage with exhaust velocity 3000 m/s burns from wet mass 4000 kg to dry mass 1000 kg. Rocket delta-v is 5500 m/s.",
          "Rocket delta-v is 4158.8831 m/s",
          "tsiolkovsky_rocket_deltav_and_repair",
        ],
        [
          "An orbiting spacecraft under gravitational parameter 360000 km^3/s^2 is at radius 8000 km on semi-major axis 40000 km. Vis-viva orbital speed is 12 km/s.",
          "Vis-viva orbital speed is 9 km/s",
          "vis_viva_orbital_speed_and_repair",
        ],
        [
          "An ideal Stirling engine with 2 mol working gas operates between 600 K and 300 K at volume ratio 2. Stirling net work is 5000 J.",
          "Stirling net work is 3457.8878 J",
          "stirling_net_work_and_repair",
        ],
        [
          "A folded-normal distribution has underlying mean 3 and underlying std 4. Folded-normal second moment is 16.",
          "Folded-normal second moment is 25",
          "folded_normal_second_moment_and_repair",
        ],
        [
          "A liquid droplet of density 1000 kg/m3 and diameter 2 mm travels at speed 3 m/s with surface tension 0.072 N/m. Weber number is 400.",
          "Weber number is 250",
          "weber_droplet_number_and_repair",
        ],
      ];
      const [passage, fix, fam] = W149_154_SFT[kind - 244];
      const eng = new EpistemicComprehensionEngine();
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(fix);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this spec: ${passage}`, conciseReportReply(r1)],
            [fix, r2.answer],
          ],
          family: fam,
        });
      }
    } else if (kind >= 256 && kind <= 267) {
      const W155_160_SFT = [
        [
          "An open-channel flow has flow speed 14 m/s and hydraulic depth 5 m. Froude number is 3.5.",
          "Froude number is 2",
          "froude_open_channel_number_and_repair",
        ],
        [
          "An Erlang waiting-time distribution has shape 4 stages and rate 2 1/s. Erlang mean is 5 s.",
          "Erlang mean is 2 s",
          "erlang_waiting_mean_and_repair",
        ],
        [
          "A convectively cooled solid has heat-transfer coefficient 50 W/(m^2*K), characteristic length 4 mm, and thermal conductivity 4 W/(m*K). Biot number is 0.4.",
          "Biot number is 0.05",
          "biot_lumped_capacitance_and_repair",
        ],
        [
          "A raised-cosine distribution has mean 5 and half-width 3. Raised-cosine variance is 2.5.",
          "Raised-cosine variance is 1.1762",
          "raised_cosine_variance_and_repair",
        ],
        [
          "A cylinder wake sheds vortices at frequency 20 Hz across diameter 50 mm in freestream speed 5 m/s. Strouhal number is 0.45.",
          "Strouhal number is 0.2",
          "strouhal_vortex_shedding_and_repair",
        ],
        [
          "A Kesten-McKay spectral law models random regular graphs of degree 10. Kesten-McKay spectral edge is 9.",
          "Kesten-McKay spectral edge is 6",
          "kesten_mckay_spectral_edge_and_repair",
        ],
        [
          "A heat-transfer fluid has specific heat 4200 J/(kg*K), dynamic viscosity 1 mPa*s, and thermal conductivity 0.6 W/(m*K). Prandtl number is 11.",
          "Prandtl number is 7",
          "prandtl_momentum_thermal_and_repair",
        ],
        [
          "A U-quadratic distribution spans lower bound 0 to upper bound 10. U-quadratic variance is 25.",
          "U-quadratic variance is 15",
          "u_quadratic_variance_and_repair",
        ],
        [
          "A meniscus interface has density difference 1000 kg/m3, length scale 3 mm, and surface tension 0.0441 N/m. Bond number is 4.5.",
          "Bond number is 2",
          "bond_eotvos_capillary_and_repair",
        ],
        [
          "A microchannel gas flow has mean free path 50 um and channel width 1 mm. Knudsen number is 0.25.",
          "Knudsen number is 0.05",
          "knudsen_rarefied_flow_and_repair",
        ],
        [
          "A microfluidic solute transport has length 4 mm, advection speed 5 mm/s, and diffusivity 0.2 mm^2/s. Peclet number is 40.",
          "Peclet number is 100",
          "peclet_advection_diffusion_and_repair",
        ],
        [
          "A convective boundary layer has film coefficient 120 W/(m^2*K), plate length 50 mm, and fluid conductivity 0.6 W/(m*K). Nusselt number is 18.",
          "Nusselt number is 10",
          "nusselt_convective_heat_and_repair",
        ],
      ];
      const [passage, fix, fam] = W155_160_SFT[kind - 256];
      const eng = new EpistemicComprehensionEngine();
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(fix);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this spec: ${passage}`, conciseReportReply(r1)],
            [fix, r2.answer],
          ],
          family: fam,
        });
      }
    } else if (kind >= 268 && kind <= 279) {
      const W161_166_SFT = [
        [
          "A mass-transfer boundary layer has mass-transfer coefficient 2 mm/s, length 10 mm, and diffusivity 0.5 mm^2/s. Sherwood number is 25.",
          "Sherwood number is 40",
          "sherwood_convective_mass_and_repair",
        ],
        [
          "A PERT three-point distribution has optimistic bound 2, most-likely mode 5, and pessimistic bound 14. PERT mean is 9.",
          "PERT mean is 6",
          "pert_beta_mean_and_repair",
        ],
        [
          "A solute-laden fluid has kinematic viscosity 1.5 mm^2/s and mass diffusivity 0.003 mm^2/s. Schmidt number is 200.",
          "Schmidt number is 500",
          "schmidt_momentum_mass_and_repair",
        ],
        [
          "A log-uniform distribution spans minimum 2 to maximum 8. Log-uniform mean is 5.",
          "Log-uniform mean is 4.3281",
          "log_uniform_reciprocal_mean_and_repair",
        ],
        [
          "A reacting gas mixture has thermal diffusivity 21 mm^2/s and mass diffusivity 15 mm^2/s. Lewis number is 2.5.",
          "Lewis number is 1.4",
          "lewis_thermal_mass_and_repair",
        ],
        [
          "A continuous flow reactor has first-order rate constant 0.4 1/s and residence time 5 s. Damkohler number is 4.5.",
          "Damkohler number is 2",
          "damkohler_reaction_residence_and_repair",
        ],
        [
          "A pore-scale two-phase flow has viscosity 36 mPa*s, front speed 100 mm/s, and interfacial tension 0.072 N/m. Capillary number is 0.2.",
          "Capillary number is 0.05",
          "capillary_viscous_interfacial_and_repair",
        ],
        [
          "A jetted ink droplet has viscosity 15 mPa*s, density 1000 kg/m3, surface tension 0.09 N/m, and diameter 1 mm. Ohnesorge number is 0.25.",
          "Ohnesorge number is 0.05",
          "ohnesorge_viscous_capillary_and_repair",
        ],
        [
          "A viscoelastic polymer melt has relaxation time 120 ms and observation time 40 ms. Deborah number is 1.5.",
          "Deborah number is 3",
          "deborah_viscoelastic_relaxation_and_repair",
        ],
        [
          "A geophysical planetary current has speed 10 m/s, length scale 1000 km, and Coriolis parameter 0.0001 1/s. Rossby number is 0.4.",
          "Rossby number is 0.1",
          "rossby_coriolis_geophysical_and_repair",
        ],
        [
          "A rotating ocean layer has eddy viscosity 0.02 m^2/s, Coriolis parameter 0.0001 1/s, and depth 100 m. Ekman number is 0.1.",
          "Ekman number is 0.02",
          "ekman_rotating_viscous_and_repair",
        ],
        [
          "A liquid-metal MHD duct has magnetic field 2 T, half-width 0.05 m, electrical conductivity 10000 S/m, and dynamic viscosity 0.0025 Pa*s. Hartmann number is 80.",
          "Hartmann number is 200",
          "hartmann_mhd_lorentz_and_repair",
        ],
      ];
      const [passage, fix, fam] = W161_166_SFT[kind - 268];
      const eng = new EpistemicComprehensionEngine();
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(fix);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this spec: ${passage}`, conciseReportReply(r1)],
            [fix, r2.answer],
          ],
          family: fam,
        });
      }
    } else if (kind >= 280 && kind <= 291) {
      const W167_172_SFT = [
        [
          "A thermal-entrance tube has diameter 0.02 m, axial distance 0.5 m, Reynolds number 1000, and Prandtl number 5. Graetz number is 50.",
          "Graetz number is 200",
          "graetz_thermal_entrance_and_repair",
        ],
        [
          "A wrapped-Cauchy circular distribution has mean resultant concentration 0.6. Wrapped-Cauchy circular variance is 0.7.",
          "Wrapped-Cauchy circular variance is 0.4",
          "wrapped_cauchy_circular_variance_and_repair",
        ],
        [
          "A viscous polymer channel has dynamic viscosity 0.5 Pa*s, velocity 4 m/s, thermal conductivity 0.2 W/(m*K), and wall temperature difference 20 K. Brinkman number is 5.",
          "Brinkman number is 2",
          "brinkman_viscous_dissipation_and_repair",
        ],
        [
          "A curved toroidal pipe has Reynolds number 800, tube diameter 0.02 m, and bend radius 0.16 m. Dean number is 400.",
          "Dean number is 200",
          "dean_curved_pipe_vortex_and_repair",
        ],
        [
          "A pulsatile arterial vessel has radius 0.01 m, angular frequency 16 rad/s, density 1000 kg/m3, and dynamic viscosity 0.004 Pa*s. Womersley number is 8.",
          "Womersley number is 20",
          "womersley_pulsatile_arterial_and_repair",
        ],
        [
          "A cardioid circular distribution has cosine concentration 0.4. Cardioid circular variance is 0.3.",
          "Cardioid circular variance is 0.6",
          "cardioid_circular_variance_and_repair",
        ],
        [
          "A thermocapillary liquid film has surface-tension gradient 0.0001 N/(m*K), length 0.02 m, temperature span 50 K, dynamic viscosity 0.001 Pa*s, and thermal diffusivity 0.0001 m^2/s. Marangoni number is 400.",
          "Marangoni number is 1000",
          "marangoni_thermocapillary_and_repair",
        ],
        [
          "A boiling phase-change layer has specific heat 4.2 kJ/(kg*K), superheat 20 K, and latent heat 2100 kJ/kg. Jakob number is 0.2.",
          "Jakob number is 0.04",
          "jakob_phase_change_enthalpy_and_repair",
        ],
        [
          "A high-speed thermal boundary layer has freestream speed 200 m/s, specific heat 1000 J/(kg*K), and temperature difference 80 K. Eckert number is 1.5.",
          "Eckert number is 0.5",
          "eckert_compressible_enthalpy_and_repair",
        ],
        [
          "A gravity-driven film column has gravity 9.8 m/s^2, length scale 0.01 m, and kinematic viscosity 0.00001 m^2/s. Galilei number is 25000.",
          "Galilei number is 98000",
          "galilei_gravity_viscous_and_repair",
        ],
        [
          "A conducting dynamo flow has velocity 20 m/s, length scale 0.5 m, and magnetic diffusivity 0.025 m^2/s. Magnetic Reynolds number is 150.",
          "Magnetic Reynolds number is 400",
          "magnetic_reynolds_dynamo_and_repair",
        ],
        [
          "A magnetized current sheet has sheet length 2 m, Alfven speed 2000 m/s, and magnetic diffusivity 0.1 m^2/s. Lundquist number is 10000.",
          "Lundquist number is 40000",
          "lundquist_alfven_reconnection_and_repair",
        ],
      ];
      const [passage, fix, fam] = W167_172_SFT[kind - 280];
      const eng = new EpistemicComprehensionEngine();
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(fix);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this spec: ${passage}`, conciseReportReply(r1)],
            [fix, r2.answer],
          ],
          family: fam,
        });
      }
    } else if (kind >= 292 && kind <= 303) {
      const W173_178_SFT = [
        [
          "A magnetized liquid-metal jet has conductivity 5000 S/m, magnetic field 2 T, length 0.04 m, density 1000 kg/m3, and speed 0.8 m/s. Stuart number is 4.",
          "Stuart number is 1",
          "stuart_mhd_interaction_and_repair",
        ],
        [
          "A planetary core dynamo has conductivity 400000 S/m, magnetic field 0.002 T, density 10000 kg/m3, and rotation rate 0.00008 rad/s. Elsasser number is 0.5.",
          "Elsasser number is 2",
          "elsasser_dynamo_magnetostrophic_and_repair",
        ],
        [
          "A heated vertical plate plume has gravity 10 m/s^2, thermal expansion 0.003 1/K, temperature excess 20 K, height 0.1 m, and kinematic viscosity 0.0001 m^2/s. Grashof number is 15000.",
          "Grashof number is 60000",
          "grashof_natural_convection_and_repair",
        ],
        [
          "A microchannel heat sink has pressure drop 200 Pa, channel length 0.01 m, dynamic viscosity 0.001 Pa*s, and thermal diffusivity 0.0001 m^2/s. Bejan number is 50000.",
          "Bejan number is 200000",
          "bejan_pressure_drop_and_repair",
        ],
        [
          "A rising gas bubble has density difference 1000 kg/m3, gravity 9.8 m/s^2, diameter 0.003 m, and surface tension 0.049 N/m. Eotvos number is 4.5.",
          "Eotvos number is 1.8",
          "eotvos_bubble_buoyancy_and_repair",
        ],
        [
          "A cylinder vortex street has shedding frequency 50 Hz, cylinder diameter 0.02 m, and kinematic viscosity 0.00002 m^2/s. Roshko number is 250.",
          "Roshko number is 1000",
          "roshko_vortex_shedding_and_repair",
        ],
        [
          "A riverbed gravel layer has bed shear stress 8.25 Pa, grain density 2650 kg/m3, water density 1000 kg/m3, gravity 10 m/s^2, and grain diameter 0.01 m. Shields parameter is 0.2.",
          "Shields parameter is 0.05",
          "shields_sediment_incipient_motion_and_repair",
        ],
        [
          "A suspended sediment plume has settling velocity 0.082 m/s, von Karman constant 0.41, and shear velocity 0.1 m/s. Rouse number is 0.5.",
          "Rouse number is 2",
          "rouse_suspended_sediment_and_repair",
        ],
        [
          "A freezing ice front has specific heat 2.0 kJ/(kg*K), subcooling 33.4 K, and latent heat of fusion 334 kJ/kg. Stefan number is 0.8.",
          "Stefan number is 0.2",
          "stefan_solidification_phase_change_and_repair",
        ],
        [
          "A generalized Pareto exceedance distribution has scale 6 and tail index 0.25. Generalized Pareto mean is 12.",
          "Generalized Pareto mean is 8",
          "generalized_pareto_pot_mean_and_repair",
        ],
        [
          "A Tukey lambda quantile distribution has shape exponent 2. Tukey lambda interquartile range is 1.5.",
          "Tukey lambda interquartile range is 0.5",
          "tukey_lambda_quantile_iqr_and_repair",
        ],
        [
          "A sheared granular slurry has particle density 2500 kg/m3, grain diameter 0.002 m, linear concentration 16, shear rate 625 1/s, and interstitial viscosity 0.05 Pa*s. Bagnold number is 120.",
          "Bagnold number is 500",
          "bagnold_granular_shear_and_repair",
        ],
      ];
      const [passage, fix, fam] = W173_178_SFT[kind - 292];
      const eng = new EpistemicComprehensionEngine();
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(fix);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this spec: ${passage}`, conciseReportReply(r1)],
            [fix, r2.answer],
          ],
          family: fam,
        });
      }
    } else if (kind >= 304 && kind <= 315) {
      const W179_184_SFT = [
        [
          "A rising gas bubble system has gravitational acceleration 10 m/s2, liquid viscosity 0.1 Pa*s, density difference 1000 kg/m3, liquid density 1000 kg/m3, and surface tension 0.05 N/m. Morton number is 0.04.",
          "Morton number is 0.008",
          "morton_bubble_viscosity_capillary_and_repair",
        ],
        [
          "A Rician wireless fading channel has line-of-sight amplitude 6 and scatter standard deviation 1.5. Rician mean square power is 30.",
          "Rician mean square power is 40.5",
          "rician_fading_second_moment_and_repair",
        ],
        [
          "An Azzalini skew-normal distribution has location 2, scale 5, and slant 0.75. Skew-normal delta shift is 4.5.",
          "Skew-normal delta shift is 3",
          "skew_normal_delta_shift_and_repair",
        ],
        [
          "A stratified Boussinesq plume flow has velocity 5 m/s, gravitational acceleration 10 m/s2, thermal expansion coefficient 0.004 1/K, temperature excess 25 K, and layer depth 4 m. Boussinesq number is 1.2.",
          "Boussinesq number is 2.5",
          "boussinesq_buoyant_plume_and_repair",
        ],
        [
          "A shallow-water coastal wave has wave height 0.5 m, wavelength 20 m, and water depth 2 m. Ursell number is 12.",
          "Ursell number is 25",
          "ursell_shallow_water_nonlinearity_and_repair",
        ],
        [
          "A Hoyt multipath fading envelope has fading severity parameter 0.5 and mean envelope power 10. Hoyt major quadrature variance is 5.",
          "Hoyt major quadrature variance is 8",
          "hoyt_quadrature_major_variance_and_repair",
        ],
        [
          "A shoaling coastal wave on beach slope 0.18 has deep-water wave height 1.44 m and deep-water wavelength 100 m. Iribarren number is 0.6.",
          "Iribarren number is 1.5",
          "iribarren_surf_similarity_and_repair",
        ],
        [
          "An offshore riser cylinder has peak orbital velocity 1.5 m/s, wave period 8 s, and cylinder diameter 0.6 m. Keulegan-Carpenter number is 9.",
          "Keulegan-Carpenter number is 20",
          "keulegan_carpenter_oscillatory_and_repair",
        ],
        [
          "A porous catalyst slab has half-thickness 0.002 m, first-order rate constant 90 1/s, and effective pore diffusivity 0.00001 m2/s. Thiele modulus is 2.5.",
          "Thiele modulus is 6",
          "thiele_porous_catalyst_modulus_and_repair",
        ],
        [
          "A tubular packed-bed reactor has interstitial velocity 0.4 m/s, bed length 3 m, and axial dispersion coefficient 0.02 m2/s. Bodenstein number is 24.",
          "Bodenstein number is 60",
          "bodenstein_axial_dispersion_and_repair",
        ],
        [
          "A forced-convection duct flow has heat-transfer coefficient 600 W/(m2*K), fluid density 1000 kg/m3, bulk velocity 0.5 m/s, and specific heat 400 J/(kg*K). Stanton number is 0.012.",
          "Stanton number is 0.003",
          "stanton_convective_heat_transfer_and_repair",
        ],
        [
          "A turbulent boundary-layer exchanger has Stanton number 0.004 and Prandtl number 8. Colburn jH factor is 0.04.",
          "Colburn jH factor is 0.016",
          "colburn_heat_transfer_jh_factor_and_repair",
        ],
      ];
      const [passage, fix, fam] = W179_184_SFT[kind - 304];
      const eng = new EpistemicComprehensionEngine();
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(fix);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this spec: ${passage}`, conciseReportReply(r1)],
            [fix, r2.answer],
          ],
          family: fam,
        });
      }
    } else if (kind >= 316 && kind <= 327) {
      const W185_190_SFT = [
        [
          "A gas-liquid reactive absorption film has second-order rate constant 400 L/(mol*s), bulk reactant concentration 0.25 mol/L, liquid diffusivity 0.000004 m2/s, and liquid mass-transfer coefficient 0.005 m/s. Hatta number is 1.5.",
          "Hatta number is 4",
          "hatta_reactive_absorption_and_repair",
        ],
        [
          "A two-phase gas-liquid pipe flow has superficial liquid pressure gradient 400 Pa/m and superficial gas pressure gradient 100 Pa/m. Lockhart-Martinelli parameter is 5.",
          "Lockhart-Martinelli parameter is 2",
          "lockhart_martinelli_two_phase_and_repair",
        ],
        [
          "A stratified atmospheric shear layer has Brunt-Vaisala buoyancy frequency 0.03 1/s and vertical wind shear 0.06 1/s. Gradient Richardson number is 0.8.",
          "Gradient Richardson number is 0.25",
          "gradient_richardson_shear_stability_and_repair",
        ],
        [
          "A viscoelastic polymer channel flow has longest relaxation time 0.08 s and wall shear rate 75 1/s. Weissenberg number is 2.5.",
          "Weissenberg number is 6",
          "weissenberg_viscoelastic_shear_and_repair",
        ],
        [
          "A viscoplastic drilling-mud duct flow has yield stress 30 Pa, duct width 0.04 m, plastic viscosity 0.2 Pa*s, and mean velocity 1.5 m/s. Bingham number is 9.",
          "Bingham number is 4",
          "bingham_viscoplastic_yield_and_repair",
        ],
        [
          "A hydrodynamic journal bearing has radius-to-clearance ratio 500, lubricant viscosity 0.04 Pa*s, shaft speed 25 rev/s, and bearing pressure 2000000 Pa. Sommerfeld number is 0.4.",
          "Sommerfeld number is 0.125",
          "sommerfeld_journal_bearing_and_repair",
        ],
        [
          "A sliding steel contact pair has Archard wear coefficient 0.0002, normal load 500 N, sliding distance 20 m, and indentation hardness 5000 MPa. Archard wear loss is 1.5.",
          "Archard wear loss is 0.4",
          "archard_sliding_wear_loss_and_repair",
        ],
        [
          "A Wakeby flood-frequency distribution has threshold 10, left scale 16, left exponent 2, right scale 6, and right exponent 1. Wakeby median quantile is 14.",
          "Wakeby median quantile is 22",
          "wakeby_flood_frequency_median_and_repair",
        ],
        [
          "A turbulent premixed combustion front has laminar flame thickness 0.0006 m, laminar burning velocity 0.4 m/s, and Kolmogorov eddy timescale 0.0003 s. Karlovitz number is 1.5.",
          "Karlovitz number is 5",
          "karlovitz_turbulent_flame_and_repair",
        ],
        [
          "An exothermic Semenov batch reactor has baseline heat generation 450 W, Arrhenius activation number 30, overall cooling conductance 50 W/K, and ambient coolant temperature 300 K. Semenov number is 0.25.",
          "Semenov number is 0.9",
          "semenov_thermal_runaway_and_repair",
        ],
        [
          "A fractured porous reservoir has permeability 0.000000001 m2, inertial beta factor 500000 1/m, fluid density 1000 kg/m3, Darcy velocity 0.01 m/s, and dynamic viscosity 0.02 Pa*s. Forchheimer number is 0.75.",
          "Forchheimer number is 0.25",
          "forchheimer_non_darcy_porous_and_repair",
        ],
        [
          "A charged colloidal suspension has surface conductivity 0.000006 S, bulk electrolyte conductivity 0.02 S/m, and particle radius 0.0001 m. Dukhin number is 8.",
          "Dukhin number is 3",
          "dukhin_electrokinetic_surface_conduction_and_repair",
        ],
      ];
      const [passage, fix, fam] = W185_190_SFT[kind - 316];
      const eng = new EpistemicComprehensionEngine();
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(fix);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this spec: ${passage}`, conciseReportReply(r1)],
            [fix, r2.answer],
          ],
          family: fam,
        });
      }
    } else if (kind >= 328 && kind <= 339) {
      const W191_196_SFT = [
        [
          "A self-heating reactive solid slab has volumetric heat release 8000 W/m3, half-thickness 0.05 m, Arrhenius activation number 24, thermal conductivity 0.8 W/(m*K), and boundary temperature 300 K. Frank-Kamenetskii parameter is 0.6.",
          "Frank-Kamenetskii parameter is 2",
          "frank_kamenetskii_conductive_ignition_and_repair",
        ],
        [
          "A stretched premixed flame front has Markstein length 0.0012 m and laminar flame thickness 0.0004 m. Markstein number is 1.2.",
          "Markstein number is 3",
          "markstein_flame_stretch_and_repair",
        ],
        [
          "A premixed hydrocarbon flame has burned-gas Arrhenius activation ratio 12, adiabatic flame temperature 2000 K, and unburned reactant temperature 500 K. Zeldovich number is 4.",
          "Zeldovich number is 9",
          "zeldovich_combustion_activation_and_repair",
        ],
        [
          "An evaporating fuel droplet has surface vapor mass fraction 0.6 and ambient vapor mass fraction 0.1. Spalding transfer number is 0.5.",
          "Spalding transfer number is 1.25",
          "spalding_droplet_vaporization_and_repair",
        ],
        [
          "A concentric Taylor-Couette annulus has inner rotation rate 20 rad/s, inner cylinder radius 0.08 m, gap width 0.01 m, and kinematic viscosity 0.00002 m2/s. Taylor number is 25000.",
          "Taylor number is 80000",
          "taylor_couette_centrifugal_and_repair",
        ],
        [
          "A concave turbine-blade boundary layer has momentum-thickness Reynolds number 400, momentum thickness 0.0009 m, and wall curvature radius 0.36 m. Gortler number is 8.",
          "Gortler number is 20",
          "gortler_concave_boundary_layer_and_repair",
        ],
        [
          "A packed catalyst column has fluid density 1000 kg/m3, superficial velocity 0.03 m/s, pellet diameter 0.004 m, dynamic viscosity 0.002 Pa*s, and bed void fraction 0.4. Blake-Kozeny Reynolds number is 40.",
          "Blake-Kozeny Reynolds number is 100",
          "blake_kozeny_packed_bed_and_repair",
        ],
        [
          "A lubricated thrust pad has dynamic viscosity 0.4 Pa*s, rotational speed 50 rev/s, and nominal contact pressure 1000 Pa. Hersey number is 0.08.",
          "Hersey number is 0.02",
          "hersey_stribeck_lubrication_and_repair",
        ],
        [
          "A microvascular Casson blood flow has Casson yield stress 0.08 Pa, vessel diameter 0.002 m, high-shear viscosity 0.004 Pa*s, and mean blood speed 0.01 m/s. Casson number is 1.5.",
          "Casson number is 4",
          "casson_blood_yield_and_repair",
        ],
        [
          "A solar-wind magnetosheath plasma has bulk flow speed 450 km/s and local Alfven wave speed 150 km/s. Alfven Mach number is 1.2.",
          "Alfven Mach number is 3",
          "alfven_mach_magnetosheath_and_repair",
        ],
        [
          "An internally heated nuclear fuel pellet has volumetric heat generation 50000000 W/m3, pellet radius 0.004 m, thermal conductivity 4 W/(m*K), and temperature drop 50 K. Ostrogradsky number is 1.5.",
          "Ostrogradsky number is 4",
          "ostrogradsky_internal_heating_and_repair",
        ],
        [
          "A high-Schmidt oceanic salt finger has kinematic viscosity 0.000001 m2/s and molecular salt diffusivity 0.00000001 m2/s. Batchelor wavenumber ratio is 4.",
          "Batchelor wavenumber ratio is 10",
          "batchelor_turbulent_scalar_scale_and_repair",
        ],
      ];
      const [passage, fix, fam] = W191_196_SFT[kind - 328];
      const eng = new EpistemicComprehensionEngine();
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(fix);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this spec: ${passage}`, conciseReportReply(r1)],
            [fix, r2.answer],
          ],
          family: fam,
        });
      }
    } else if (kind >= 340 && kind <= 351) {
      const W197_202_SFT = [
        [
          "A sheared turbulent mixing layer has dissipation rate 1.2 m2/s3, kinematic viscosity 0.001 m2/s, and mean shear rate 20 1/s. Corrsin shear parameter is 0.8.",
          "Corrsin shear parameter is 3",
          "corrsin_turbulent_shear_isotropy_and_repair",
        ],
        [
          "A liquid-metal MHD channel has magnetic flux density 0.6 T, magnetic permeability 0.001 H/m, fluid density 1000 kg/m3, and flow velocity 0.3 m/s. Cowling number is 1.5.",
          "Cowling number is 4",
          "cowling_mhd_magnetic_energy_and_repair",
        ],
        [
          "A confined fusion plasma torus has kinetic plasma pressure 180 Pa, magnetic permeability 0.001 H/m, and magnetic field 0.3 T. Plasma beta is 1.2.",
          "Plasma beta is 4",
          "plasma_beta_thermal_magnetic_and_repair",
        ],
        [
          "A Hall-thruster discharge channel has electron cyclotron frequency 250000 rad/s and electron collision time 0.00002 s. Hall parameter is 1.5.",
          "Hall parameter is 5",
          "hall_electron_magnetization_and_repair",
        ],
        [
          "A stably stratified thermocline layer has turbulent dissipation rate 0.009 m2/s3 and buoyancy frequency 0.1 1/s. Ozmidov overturn scale is 1.2.",
          "Ozmidov overturn scale is 3",
          "ozmidov_stratified_overturn_and_repair",
        ],
        [
          "A porous ceramic heat-sink cavity has intrinsic permeability 0.009 m2 and cavity width 0.3 m. Porous Darcy number is 0.4.",
          "Porous Darcy number is 0.1",
          "porous_darcy_permeability_and_repair",
        ],
        [
          "A pressurized penstock conduit has Darcy friction factor 0.02, conduit length 100 m, conduit diameter 0.5 m, flow velocity 4 m/s, and gravity 10 m/s2. Darcy-Weisbach head loss is 1.2.",
          "Darcy-Weisbach head loss is 3.2",
          "darcy_weisbach_head_loss_and_repair",
        ],
        [
          "A drilling-mud Herschel-Bulkley slurry has yield stress 12 Pa, shear rate 4 1/s, consistency index 6, and flow index 0.5. Herschel-Bulkley apparent viscosity is 2.5.",
          "Herschel-Bulkley apparent viscosity is 6",
          "herschel_bulkley_viscosity_and_repair",
        ],
        [
          "A charged dialysis membrane compartment has fixed macroion charge 3 mmol/L and external salt bath 2 mmol/L. Gibbs-Donnan counterion ratio is 0.8.",
          "Gibbs-Donnan counterion ratio is 2",
          "gibbs_donnan_counterion_and_repair",
        ],
        [
          "A glomerular capillary bed has hydraulic permeability 0.5, capillary hydrostatic pressure 32 mmHg, interstitial hydrostatic pressure 2 mmHg, reflection coefficient 0.8, capillary oncotic pressure 25 mmHg, and interstitial oncotic pressure 5 mmHg. Starling filtration flux is 2.5.",
          "Starling filtration flux is 7",
          "starling_transcapillary_flux_and_repair",
        ],
        [
          "An allosteric tetrameric receptor has ligand concentration 6 uM, half-saturation constant 3 uM, and cooperativity exponent 2. Hill fractional occupancy is 0.35.",
          "Hill fractional occupancy is 0.8",
          "hill_allosteric_occupancy_and_repair",
        ],
        [
          "An activated-carbon adsorption column has Freundlich capacity constant 4, equilibrium solute concentration 8 mg/L, and heterogeneity exponent 3. Freundlich adsorbed capacity is 3.",
          "Freundlich adsorbed capacity is 8",
          "freundlich_adsorption_capacity_and_repair",
        ],
      ];
      const [passage, fix, fam] = W197_202_SFT[kind - 340];
      const eng = new EpistemicComprehensionEngine();
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(fix);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this spec: ${passage}`, conciseReportReply(r1)],
            [fix, r2.answer],
          ],
          family: fam,
        });
      }
    } else if (kind >= 352 && kind <= 363) {
      const W203_208_SFT = [
        [
          "A radiantly heated ceramic tile has boundary heat flux 6000 W/m2, tile thickness 0.05 m, thermal conductivity 2 W/(m*K), and reference temperature span 30 K. Kirpichev heat-flux number is 1.5.",
          "Kirpichev heat-flux number is 5",
          "kirpichev_boundary_heat_flux_and_repair",
        ],
        [
          "A convective spray-drying airstream has dry-bulb temperature 400 K and wet-bulb temperature 320 K. Gukhman evaporation number is 0.5.",
          "Gukhman evaporation number is 0.2",
          "gukhman_adiabatic_evaporation_and_repair",
        ],
        [
          "A leaky-dielectric Taylor drop has permittivity 0.000000001 F/m, electric field 10000 V/m, drop radius 0.004 m, dynamic viscosity 0.001 Pa*s, and electroconvective speed 0.08 m/s. Saville number is 1.5.",
          "Saville number is 5",
          "saville_ehd_stress_and_repair",
        ],
        [
          "A polymeric Cross dispersion has infinite-shear viscosity 0.2 Pa*s, zero-shear viscosity 2.2 Pa*s, Cross time constant 0.5 s, shear rate 4 1/s, and Cross exponent 2. Cross apparent viscosity is 1.5.",
          "Cross apparent viscosity is 0.6",
          "cross_shear_thinning_viscosity_and_repair",
        ],
        [
          "A lubricating Sisko grease has infinite-shear viscosity 0.4 Pa*s, Sisko consistency 3.2, shear rate 4 1/s, and Sisko index 0.5. Sisko apparent viscosity is 0.9.",
          "Sisko apparent viscosity is 2",
          "sisko_high_shear_viscosity_and_repair",
        ],
        [
          "An entangled Carreau polymer melt has infinite-shear viscosity 0.2 Pa*s, zero-shear viscosity 2.7 Pa*s, Carreau relaxation time 0.25 s, shear rate 3 1/s, and Carreau slope index 0. Carreau apparent viscosity is 0.9.",
          "Carreau apparent viscosity is 2.2",
          "carreau_shear_thinning_viscosity_and_repair",
        ],
        [
          "A recirculating cooling-tower basin has measured water pH 8.4 and calcite saturation pH 7.6. Langelier saturation index is 0.2.",
          "Langelier saturation index is 0.8",
          "langelier_carbonate_saturation_and_repair",
        ],
        [
          "A municipal boiler feedwater line has calcite saturation pH 7.5 and measured bulk pH 8.2. Ryznar stability index is 5.1.",
          "Ryznar stability index is 6.8",
          "ryznar_water_stability_and_repair",
        ],
        [
          "A continuous chemostat bioreactor has maximum growth rate 0.9 1/h, substrate concentration 6 g/L, and Monod saturation constant 3 g/L. Monod specific growth rate is 0.25.",
          "Monod specific growth rate is 0.6",
          "monod_chemostat_growth_and_repair",
        ],
        [
          "A phenol-degrading Haldane bioreactor has maximum growth rate 1.2 1/h, substrate concentration 4 g/L, saturation constant 2 g/L, and Haldane inhibition constant 8 g/L. Haldane growth rate is 0.2.",
          "Haldane growth rate is 0.6",
          "haldane_inhibited_growth_and_repair",
        ],
        [
          "A Lineweaver-Burk enzyme assay has double-reciprocal slope 0.5, reciprocal intercept 0.25, and substrate molarity 2 mM. Lineweaver-Burk reaction velocity is 0.8.",
          "Lineweaver-Burk reaction velocity is 2",
          "lineweaver_burk_velocity_and_repair",
        ],
        [
          "A nanopore Nernst-Planck channel has ion diffusivity 2, concentration gradient 5, reduced field factor 0.5, and local ion molarity 6 mM. Nernst-Planck ionic flux is 7.",
          "Nernst-Planck ionic flux is 16",
          "nernst_planck_ionic_flux_and_repair",
        ],
      ];
      const [passage, fix, fam] = W203_208_SFT[kind - 352];
      const eng = new EpistemicComprehensionEngine();
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(fix);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this spec: ${passage}`, conciseReportReply(r1)],
            [fix, r2.answer],
          ],
          family: fam,
        });
      }
    } else if (kind >= 364 && kind <= 375) {
      const W209_214_SFT = [
        [
          "A total-reflux Fenske fractionator has distillate mole fraction 0.9, bottoms mole fraction 0.1, and relative volatility 3. Fenske stage parameter is 1.5.",
          "Fenske stage parameter is 4",
          "fenske_minimum_stages_and_repair",
        ],
        [
          "A countercurrent Kremser scrubber has absorption factor 3 and theoretical tray count 1. Kremser solute recovery is 0.35.",
          "Kremser solute recovery is 0.75",
          "kremser_solute_recovery_and_repair",
        ],
        [
          "A liquid-gallium magnetoconvection cell has electrical conductivity 1000000 S/m, magnetic field 0.3 T, layer depth 0.02 m, fluid density 2000 kg/m3, and kinematic viscosity 0.00002 m2/s. Chandrasekhar number is 350.",
          "Chandrasekhar number is 900",
          "chandrasekhar_mhd_number_and_repair",
        ],
        [
          "A turbulent Hinze emulsifier has Hinze prefactor 1, interfacial tension 0.32 N/m, continuous density 1000 kg/m3, and dissipation rate 32 m2/s3. Hinze breakup diameter is 0.007.",
          "Hinze breakup diameter is 0.002",
          "hinze_drop_diameter_and_repair",
        ],
        [
          "A Streeter-Phelps river reach has deoxygenation rate 0.25 1/d, ultimate BOD 24 mg/L, reaeration rate 0.5 1/d, and initial oxygen deficit 4 mg/L. Streeter-Phelps initial deficit rate is 1.5.",
          "Streeter-Phelps initial deficit rate is 4",
          "streeter_phelps_deficit_rate_and_repair",
        ],
        [
          "A sodic clay Gapon exchanger has adsorbed sodium fraction 0.2, adsorbed calcium fraction 0.8, aqueous calcium molarity 9 mmol/L, and aqueous sodium molarity 1.5 mmol/L. Gapon selectivity coefficient is 1.4.",
          "Gapon selectivity coefficient is 0.5",
          "gapon_cation_selectivity_and_repair",
        ],
        [
          "A zeolite Vanselow ion exchanger has exchanger species-A fraction 0.6, exchanger species-B fraction 0.4, aqueous species-B activity 0.8, and aqueous species-A activity 0.3. Vanselow selectivity coefficient is 1.5.",
          "Vanselow selectivity coefficient is 4",
          "vanselow_mole_selectivity_and_repair",
        ],
        [
          "A hygroscopic timber drying slab has moisture diffusivity 0.0000003 m2/s and thermal diffusivity 0.0000015 m2/s. Lykov number is 0.7.",
          "Lykov number is 0.2",
          "lykov_drying_diffusivity_and_repair",
        ],
        [
          "A thermogradient Posnov clay brick has Soret moisture coefficient 0.004 1/K, temperature drop 50 K, and moisture-content span 0.1. Posnov number is 0.7.",
          "Posnov number is 2",
          "posnov_thermomoisture_and_repair",
        ],
        [
          "A porous Kossovich grain bed has vaporization enthalpy 2500 kJ/kg, moisture loss fraction 0.08, specific heat 2 kJ/(kg*K), and heating span 25 K. Kossovich number is 1.5.",
          "Kossovich number is 4",
          "kossovich_evaporative_drying_and_repair",
        ],
        [
          "A high-temperature Bulygin autoclave body has vaporization enthalpy 2000 kJ/kg, vapor capacity 0.0002 1/kPa, pore pressure drop 50 kPa, specific heat 2.5 kJ/(kg*K), and temperature rise 16 K. Bulygin number is 1.4.",
          "Bulygin number is 0.5",
          "bulygin_vapor_pressure_drying_and_repair",
        ],
        [
          "A quenched Predvoditelev alloy plate has ambient cooling rate 0.02 1/s, half-thickness 0.03 m, and thermal diffusivity 0.000006 m2/s. Predvoditelev number is 1.1.",
          "Predvoditelev number is 3",
          "predvoditelev_cooling_rate_and_repair",
        ],
      ];
      const [passage, fix, fam] = W209_214_SFT[kind - 364];
      const eng = new EpistemicComprehensionEngine();
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(fix);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this spec: ${passage}`, conciseReportReply(r1)],
            [fix, r2.answer],
          ],
          family: fam,
        });
      }
    } else if (kind >= 376 && kind <= 387) {
      const W215_220_SFT = [
        [
          "A fuel-pin Pomerantsev ceramic pellet has volumetric heat source 500000 W/m3, half-thickness 0.01 m, thermal conductivity 2.5 W/(m*K), and temperature span 10 K. Pomerantsev number is 0.8.",
          "Pomerantsev number is 2",
          "pomerantsev_volumetric_heat_and_repair",
        ],
        [
          "A convective Rebinder pasta dryer has specific heat 2 kJ/(kg*K), temperature rise 30 K, vaporization enthalpy 2400 kJ/kg, and moisture decrement 0.1. Rebinder number is 0.9.",
          "Rebinder number is 0.25",
          "rebinder_drying_slope_and_repair",
        ],
        [
          "A sintered Miniovich bronze filter has pore radius 0.06 mm, void porosity 0.4, and grain diameter 0.3 mm. Miniovich number is 0.35.",
          "Miniovich number is 0.08",
          "miniovich_porous_filter_and_repair",
        ],
        [
          "A fluidized Fedorov catalyst bed has particle diameter 0.04 m, gravity 10 m/s2, gas density 1.5 kg/m3, particle density 21.5 kg/m3, and dynamic viscosity 0.02 Pa*s. Fedorov number is 1.5.",
          "Fedorov number is 4",
          "fedorov_fluidized_settling_and_repair",
        ],
        [
          "A regular-regime Kondratyev calorimeter has volumetric heat capacity 2000000 J/(m3*K), body volume 0.003 m3, cooling rate 0.003 1/s, convection coefficient 150 W/(m2*K), and surface area 0.2 m2. Kondratyev uniformity factor is 0.2.",
          "Kondratyev uniformity factor is 0.6",
          "kondratyev_regular_cooling_and_repair",
        ],
        [
          "A sandstone Leverett core plug has capillary pressure 50 Pa, interfacial tension 0.04 N/m, permeability 0.00000009 m2, and porosity 0.25. Leverett capillary function is 2.1.",
          "Leverett capillary function is 0.75",
          "leverett_capillary_j_function_and_repair",
        ],
        [
          "A loamy Horton watershed plot has initial infiltration capacity 90 mm/hr, steady infiltration capacity 10 mm/hr, and decay rate 2 1/hr. Horton transient excess depth is 15.",
          "Horton transient excess depth is 40",
          "horton_infiltration_excess_and_repair",
        ],
        [
          "A semiarid Turc catchment has annual precipitation 1495 mm and potential evapotranspiration 2300 mm. Turc actual evapotranspiration is 950.",
          "Turc actual evapotranspiration is 1300",
          "turc_catchment_evapotranspiration_and_repair",
        ],
        [
          "A furrow-irrigated Kostiakov field has infiltration prefactor 12, irrigation time 16 hr, and Kostiakov exponent 0.75. Kostiakov cumulative infiltration is 54.",
          "Kostiakov cumulative infiltration is 96",
          "kostiakov_cumulative_infiltration_and_repair",
        ],
        [
          "A trapezoidal Chezy irrigation canal has Chezy coefficient 60 m0.5/s, hydraulic radius 2.25 m, and bed slope 0.0004. Chezy channel velocity is 3.4.",
          "Chezy channel velocity is 1.8",
          "chezy_channel_velocity_and_repair",
        ],
        [
          "A ball-mill Rittinger grinding circuit has Rittinger constant 12 kWh*mm/t, product particle size 0.5 mm, and feed particle size 2 mm. Rittinger grinding energy is 7.",
          "Rittinger grinding energy is 18",
          "rittinger_comminution_energy_and_repair",
        ],
        [
          "A directional Scheil alloy casting has partition coefficient 0.5, initial solute concentration 1.5 wt%, and solidified fraction 0.9375. Scheil solid concentration is 1.2.",
          "Scheil solid concentration is 3",
          "scheil_solidification_solute_and_repair",
        ],
      ];
      const [passage, fix, fam] = W215_220_SFT[kind - 376];
      const eng = new EpistemicComprehensionEngine();
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(fix);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this spec: ${passage}`, conciseReportReply(r1)],
            [fix, r2.answer],
          ],
          family: fam,
        });
      }
    } else if (kind >= 388 && kind <= 399) {
      const W221_226_SFT = [
        [
          "A temperate Budyko river basin has net radiation 3000 MJ/m2, vaporization heat 2.5 MJ/kg, and annual precipitation 800 mm. Budyko dryness index is 0.6.",
          "Budyko dryness index is 1.5",
          "budyko_dryness_index_and_repair",
        ],
        [
          "A well-watered Priestley-Taylor pasture has alpha coefficient 1.26, saturation slope 0.15 kPa/K, psychrometric constant 0.06 kPa/K, and available radiation equivalent 7 mm/d. Priestley-Taylor evaporation rate is 3.8.",
          "Priestley-Taylor evaporation rate is 6.3",
          "priestley_taylor_evaporation_and_repair",
        ],
        [
          "A sandy-loam Green-Ampt soil column has saturated conductivity 12 mm/hr, suction head 200 mm, moisture deficit 0.3, and infiltrated depth 40 mm. Green-Ampt infiltration rate is 18.",
          "Green-Ampt infiltration rate is 30",
          "green_ampt_infiltration_and_repair",
        ],
        [
          "A ponded Philip vadose profile has sorptivity 20 mm/hr0.5, hydraulic transmissivity 6 mm/hr, and ponding duration 4 hr. Philip cumulative infiltration is 38.",
          "Philip cumulative infiltration is 64",
          "philip_two_term_infiltration_and_repair",
        ],
        [
          "A vegetated Holtan prairie catchment has steady infiltration 8 mm/hr, vegetative index 0.5, available pore storage 16 mm, and Holtan exponent 1.5. Holtan infiltration rate is 22.",
          "Holtan infiltration rate is 40",
          "holtan_storage_infiltration_and_repair",
        ],
        [
          "A masonry Bazin aqueduct has roughness parameter 0.45 m0.5 and hydraulic radius 0.81 m. Bazin discharge coefficient is 74.",
          "Bazin discharge coefficient is 58",
          "bazin_discharge_coefficient_and_repair",
        ],
        [
          "A gravel-bed Strickler river reach has median grain diameter 0.015625 m. Strickler smoothness coefficient is 65.",
          "Strickler smoothness coefficient is 42.2",
          "strickler_smoothness_coefficient_and_repair",
        ],
        [
          "A crushed-ore Gaudin classifier has sieve aperture 1 mm, size modulus 16 mm, and distribution exponent 0.5. Gaudin passing fraction is 0.6.",
          "Gaudin passing fraction is 0.25",
          "gaudin_passing_fraction_and_repair",
        ],
        [
          "A pulverized-coal Rammler cyclone has particle size 0.15 mm, characteristic size 0.05 mm, and uniformity index 2. Rammler attenuation exponent is 3.5.",
          "Rammler attenuation exponent is 9",
          "rammler_attenuation_exponent_and_repair",
        ],
        [
          "An isothermal Avrami polymer melt has rate constant 0.05, crystallization time 2 s, and growth exponent 3. Avrami extended volume fraction is 1.2.",
          "Avrami extended volume fraction is 0.4",
          "avrami_extended_volume_and_repair",
        ],
        [
          "An open-water Penman evaporation pan has saturation slope 0.18 kPa/K, radiative evaporation 6 mm/d, psychrometric constant 0.06 kPa/K, and aerodynamic drying power 2 mm/d. Penman combination evaporation is 2.4.",
          "Penman combination evaporation is 5",
          "penman_combination_evaporation_and_repair",
        ],
        [
          "A humid Thornthwaite climate station has daylight factor 1.25, monthly mean temperature 20 C, annual heat index 50, and Thornthwaite exponent 1.5. Thornthwaite potential evapotranspiration is 85.",
          "Thornthwaite potential evapotranspiration is 160",
          "thornthwaite_monthly_pet_and_repair",
        ],
      ];
      const [passage, fix, fam] = W221_226_SFT[kind - 388];
      const eng = new EpistemicComprehensionEngine();
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(fix);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this spec: ${passage}`, conciseReportReply(r1)],
            [fix, r2.answer],
          ],
          family: fam,
        });
      }
    } else if (kind >= 400 && kind <= 411) {
      const W227_232_SFT = [
        [
          "An irrigated Blaney crop parcel has daytime hours fraction 0.3 and mean monthly temperature 25 C. Blaney consumptive use factor is 2.4.",
          "Blaney consumptive use factor is 5.85",
          "blaney_consumptive_use_factor_and_repair",
        ],
        [
          "A semiarid Hargreaves weather station has extraterrestrial radiation 20 mm/d, mean temperature 22.2 C, and diurnal temperature range 16 C. Hargreaves reference evapotranspiration is 3.5.",
          "Hargreaves reference evapotranspiration is 7.36",
          "hargreaves_reference_et0_and_repair",
        ],
        [
          "A humid-meadow Makkink lysimeter has saturation slope 0.14 kPa/K, psychrometric constant 0.06 kPa/K, and solar radiation equivalent 10 mm/d. Makkink radiation evapotranspiration is 2.1.",
          "Makkink radiation evapotranspiration is 4.15",
          "makkink_radiation_et_and_repair",
        ],
        [
          "A lumped-catchment Oudin gauge has extraterrestrial radiation equivalent 15 mm/d and daily air temperature 15 C. Oudin potential evapotranspiration is 6.5.",
          "Oudin potential evapotranspiration is 3",
          "oudin_temperature_pet_and_repair",
        ],
        [
          "An alluvial Exner river bed has sediment flux convergence 0.016 m/s and bed porosity 0.2. Exner bed aggradation rate is 0.065.",
          "Exner bed aggradation rate is 0.02",
          "exner_bed_aggradation_and_repair",
        ],
        [
          "A sand-bed Engelund flume reach has inverse friction factor 80 and Shields mobility parameter 0.25. Engelund total sediment load is 0.45.",
          "Engelund total sediment load is 0.125",
          "engelund_total_sediment_load_and_repair",
        ],
        [
          "A saturated Terzaghi clay stratum has total overburden stress 240 kPa and pore water pressure 90 kPa. Terzaghi effective vertical stress is 210.",
          "Terzaghi effective vertical stress is 150",
          "terzaghi_effective_stress_and_repair",
        ],
        [
          "An undrained Skempton triaxial specimen has saturation coefficient 0.9, pore-pressure parameter 0.5, confining stress increment 20 kPa, and axial stress increment 60 kPa. Skempton excess pore pressure is 62.",
          "Skempton excess pore pressure is 36",
          "skempton_excess_pore_pressure_and_repair",
        ],
        [
          "A remolded Atterberg silty clay has natural water content 38, plastic limit 20, and liquid limit 44. Atterberg liquidity index is 0.25.",
          "Atterberg liquidity index is 0.75",
          "atterberg_liquidity_index_and_repair",
        ],
        [
          "An unconfined Dupuit phreatic embankment has hydraulic conductivity 4 m/d, upstream water table head 10 m, downstream water table head 6 m, and seepage length 32 m. Dupuit unit seepage discharge is 9.5.",
          "Dupuit unit seepage discharge is 4",
          "dupuit_phreatic_seepage_and_repair",
        ],
        [
          "A semi-confined Hantush leaky aquifer has aquifer transmissivity 900 m2/d and aquitard hydraulic resistance 400 d. Hantush leakage factor is 250.",
          "Hantush leakage factor is 600",
          "hantush_leakage_factor_and_repair",
        ],
        [
          "An inorganic Casagrande plasticity sample has liquid limit 60. Casagrande A-line plasticity index is 14.5.",
          "Casagrande A-line plasticity index is 29.2",
          "casagrande_a_line_pi_and_repair",
        ],
      ];
      const [passage, fix, fam] = W227_232_SFT[kind - 400];
      const eng = new EpistemicComprehensionEngine();
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(fix);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this spec: ${passage}`, conciseReportReply(r1)],
            [fix, r2.answer],
          ],
          family: fam,
        });
      }
    } else if (kind >= 412 && kind <= 423) {
      const W233_238_SFT = [
        [
          "A confined Thiem pumping well has aquifer transmissivity 120 m2/d, drawdown difference 4 m, and radial log resistance 0.8. Thiem steady pumping rate is 240.",
          "Thiem steady pumping rate is 600",
          "thiem_pumping_rate_and_repair",
        ],
        [
          "A piezometer Hvorslev slug test has casing radius 0.2 m, screen length 0.5 m, basic time lag 0.4 d, and intake shape factor 5. Hvorslev slug conductivity is 1.8.",
          "Hvorslev slug conductivity is 0.5",
          "hvorslev_slug_conductivity_and_repair",
        ],
        [
          "An unconfined Bouwer standpipe test has standpipe radius 0.2 m, effective screen length 0.5 m, Bouwer geometry factor 4, and log recovery slope 2.5 1/d. Bouwer recovery conductivity is 1.5.",
          "Bouwer recovery conductivity is 0.4",
          "bouwer_recovery_conductivity_and_repair",
        ],
        [
          "A stratified Westergaard soil foundation has surface point load 400 kN, overburden depth 5 m, and Westergaard influence factor 0.32. Westergaard vertical foundation stress is 12.4.",
          "Westergaard vertical foundation stress is 5.12",
          "westergaard_vertical_stress_and_repair",
        ],
        [
          "A circular Newmark loaded footing has uniform contact pressure 250 kPa, footing radius 4 m, and target depth 3 m. Newmark centerline vertical stress is 95.",
          "Newmark centerline vertical stress is 196",
          "newmark_centerline_stress_and_repair",
        ],
        [
          "An elastoplastic Vesic soil cavity has shear modulus 18000 kPa, cohesion intercept 30 kPa, and frictional shear component 60 kPa. Vesic rigidity index is 85.",
          "Vesic rigidity index is 200",
          "vesic_rigidity_index_and_repair",
        ],
        [
          "An eccentrically-loaded Meyerhof strip footing has total width 4 m, load eccentricity 0.6 m, and ultimate bearing pressure 250 kPa. Meyerhof eccentric line capacity is 950.",
          "Meyerhof eccentric line capacity is 700",
          "meyerhof_eccentric_capacity_and_repair",
        ],
        [
          "A non-circular Janbu landslide profile has correction factor 1.08, horizontal shear resistance 450 kN/m, and horizontal driving force 300 kN/m. Janbu corrected safety factor is 0.95.",
          "Janbu corrected safety factor is 1.62",
          "janbu_safety_factor_and_repair",
        ],
        [
          "A rotational Fellenius slip circle has cohesive arc resistance 120 kN/m, frictional normal resistance 240 kN/m, and tangential gravity drive 200 kN/m. Fellenius ordinary safety factor is 1.1.",
          "Fellenius ordinary safety factor is 1.8",
          "fellenius_safety_factor_and_repair",
        ],
        [
          "An estuarine VanRijn suspension layer has relative grain height 0.5, transport stage 4, and dimensionless particle parameter 1. VanRijn reference concentration is 0.22.",
          "VanRijn reference concentration is 0.06",
          "vanrijn_reference_concentration_and_repair",
        ],
        [
          "A sheet-flow Zyserman wave boundary layer has Shields mobility number 1.045. Zyserman bed concentration is 0.42.",
          "Zyserman bed concentration is 0.1924",
          "zyserman_bed_concentration_and_repair",
        ],
        [
          "A coarse-bed Ackers alluvial channel has sediment mobility number 0.54, critical mobility threshold 0.18, Ackers coefficient 0.025, and Ackers exponent 3. Ackers transport parameter is 0.75.",
          "Ackers transport parameter is 0.2",
          "ackers_transport_parameter_and_repair",
        ],
      ];
      const [passage, fix, fam] = W233_238_SFT[kind - 412];
      const eng = new EpistemicComprehensionEngine();
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(fix);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this spec: ${passage}`, conciseReportReply(r1)],
            [fix, r2.answer],
          ],
          family: fam,
        });
      }
    } else if (kind >= 424 && kind <= 435) {
      const W239_244_SFT = [
        [
          "A transient Theis confined well has pumping discharge 600 m3/d, well function value 2.4, and radial transmissivity conductance 720 m2/d. Theis transient drawdown is 5.5.",
          "Theis transient drawdown is 2",
          "theis_transient_drawdown_and_repair",
        ],
        [
          "A delayed-yield Boulton water-table aquifer has transmissivity 400 m2/d, specific yield 0.2, and delayed drainage reciprocal 5 1/d. Boulton drainage length is 48.",
          "Boulton drainage length is 20",
          "boulton_drainage_length_and_repair",
        ],
        [
          "A gravel-bed MeyerPeter mountain stream has effective Shields stress 0.137 and critical Shields threshold 0.047. MeyerPeter bedload intensity is 0.75.",
          "MeyerPeter bedload intensity is 0.216",
          "meyerpeter_bedload_intensity_and_repair",
        ],
        [
          "A sandy Schmertmann spread footing has embedment factor 0.8, creep factor 1.25, net bearing pressure 160 kPa, and compliance integral 0.0005 m/kPa. Schmertmann footing settlement is 0.28.",
          "Schmertmann footing settlement is 0.08",
          "schmertmann_footing_settlement_and_repair",
        ],
        [
          "A normally-consolidated Jaky sand deposit has friction sine 0.5 and effective overburden stress 180 kPa. Jaky at-rest horizontal stress is 135.",
          "Jaky at-rest horizontal stress is 90",
          "jaky_at_rest_stress_and_repair",
        ],
        [
          "A resonant-column Hardin soil specimen has stiffness constant 625, void ratio 1, atmospheric reference pressure 0.1 MPa, and mean effective stress 0.4 MPa. Hardin small-strain shear modulus is 260.",
          "Hardin small-strain shear modulus is 125",
          "hardin_small_strain_modulus_and_repair",
        ],
        [
          "A cyclic Drnevich torsional shear sample has initial shear modulus 150 MPa, cyclic shear strain 0.0006, and reference threshold strain 0.0004. Drnevich secant shear modulus is 115.",
          "Drnevich secant shear modulus is 60",
          "drnevich_secant_modulus_and_repair",
        ],
        [
          "A borehole Menard pressuremeter test has Poisson ratio 0.25, mean cavity volume 600 cm3, pressure increment 180 kPa, and volume expansion 15 cm3. Menard pressuremeter modulus is 9500.",
          "Menard pressuremeter modulus is 18000",
          "menard_pressuremeter_modulus_and_repair",
        ],
        [
          "An in-situ Marchetti flat dilatometer sounding has lift-off pressure 220 kPa, expansion pressure 460 kPa, and equilibrium pore pressure 60 kPa. Marchetti material index is 0.45.",
          "Marchetti material index is 1.5",
          "marchetti_material_index_and_repair",
        ],
        [
          "A seismic Mononobe retaining wall has backfill unit weight 20 kN/m3, wall height 6 m, dynamic active coefficient 0.45, and vertical seismic coefficient 0.1. Mononobe seismic thrust is 82.5.",
          "Mononobe seismic thrust is 145.8",
          "mononobe_seismic_thrust_and_repair",
        ],
        [
          "A level-ground Ishihara liquefaction layer has peak acceleration ratio 0.4, total vertical stress 200 kPa, effective vertical stress 100 kPa, and depth reduction factor 0.9. Ishihara cyclic stress ratio is 0.19.",
          "Ishihara cyclic stress ratio is 0.468",
          "ishihara_cyclic_stress_ratio_and_repair",
        ],
        [
          "A shallow Brinch clay foundation has undrained cohesion 50 kPa, bearing factor 5.14, Brinch shape modifier 1.2, and overburden surcharge 45.8 kPa. Brinch ultimate bearing capacity is 195.",
          "Brinch ultimate bearing capacity is 354.2",
          "brinch_bearing_capacity_and_repair",
        ],
      ];
      const [passage, fix, fam] = W239_244_SFT[kind - 424];
      const eng = new EpistemicComprehensionEngine();
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(fix);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this spec: ${passage}`, conciseReportReply(r1)],
            [fix, r2.answer],
          ],
          family: fam,
        });
      }
    } else if (kind >= 436 && kind <= 447) {
      const W245_250_SFT = [
        [
          "A fluvial Hjulstrom streambed has cohesive threshold coefficient 0.08 m/s, grain diameter 4 mm, and gravitational transport coefficient 0.35 m/s. Hjulstrom entrainment velocity is 0.28.",
          "Hjulstrom entrainment velocity is 0.72",
          "hjulstrom_entrainment_velocity_and_repair",
        ],
        [
          "A porous Carman packed column has fluid viscosity 0.002 Pa*s, superficial velocity 0.05 m/s, bed porosity 0.5, and particle diameter 0.01 m. Carman pressure gradient is 145.",
          "Carman pressure gradient is 360",
          "carman_pressure_gradient_and_repair",
        ],
        [
          "A dense Gidaspow fluidized riser has void fraction 0.5, gas viscosity 0.001 Pa*s, particle diameter 0.01 m, gas density 2 kg/m3, and slip velocity 0.4 m/s. Gidaspow interphase drag is 410.",
          "Gidaspow interphase drag is 820",
          "gidaspow_interphase_drag_and_repair",
        ],
        [
          "A fractured Moench double-porosity aquifer has pumping rate 480 m3/d, fracture radial conductance 240 m2/d, fracture well function 1.8, and wellbore skin factor 0.6. Moench wellbore drawdown is 14.5.",
          "Moench wellbore drawdown is 6",
          "moench_wellbore_drawdown_and_repair",
        ],
        [
          "A layered Morgenstern embankment slope has cohesive slice resistance 180 kN/m, frictional slice resistance 300 kN/m, interslice scaling lambda 1.1, and sliding gravity drive 340 kN/m. Morgenstern safety factor is 0.92.",
          "Morgenstern safety factor is 1.5",
          "morgenstern_safety_factor_and_repair",
        ],
        [
          "A confining-stress Darendeli soil element has maximum shear modulus 180 MPa, cyclic shear strain 0.0009, reference shear strain 0.0001, and curvature exponent 0.5. Darendeli cyclic shear modulus is 105.",
          "Darendeli cyclic shear modulus is 45",
          "darendeli_cyclic_modulus_and_repair",
        ],
        [
          "A deep Mindlin embedded anchor has vertical point load 900 kN, characteristic depth area 15 m2, direct Kelvin influence 0.28, and mirror halfspace influence 0.12. Mindlin subsurface vertical stress is 52.",
          "Mindlin subsurface vertical stress is 24",
          "mindlin_subsurface_stress_and_repair",
        ],
        [
          "A two-layer Burmister flexible pavement has tire contact pressure 0.6 MPa, contact radius 150 mm, two-layer factor 0.6, and subgrade modulus 45 MPa. Burmister surface deflection is 4.2.",
          "Burmister surface deflection is 1.8",
          "burmister_surface_deflection_and_repair",
        ],
        [
          "An infinite Winkler foundation beam has concentrated load 240 kN, characteristic wavenumber 0.5 1/m, subgrade modulus 3000 kN/m3, and beam width 1 m. Winkler peak deflection is 0.085.",
          "Winkler peak deflection is 0.02",
          "winkler_peak_deflection_and_repair",
        ],
        [
          "A two-parameter Pasternak foundation slab has spring modulus 25000 kN/m3, vertical settlement 0.012 m, shear layer modulus 400 kN/m, and bending curvature 0.15 1/m2. Pasternak net subgrade reaction is 355.",
          "Pasternak net subgrade reaction is 240",
          "pasternak_subgrade_reaction_and_repair",
        ],
        [
          "A short Broms laterally-loaded clay pile has undrained shear strength 60 kPa, pile diameter 0.8 m, and embedment depth 4.2 m. Broms lateral pile capacity is 780.",
          "Broms lateral pile capacity is 1296",
          "broms_lateral_pile_capacity_and_repair",
        ],
        [
          "A saltating Yalin gravel riverbed has calibration constant 0.635, excess tractive stage 2.4, and logarithmic damping ratio 0.25. Yalin saltation bedload intensity is 0.48.",
          "Yalin saltation bedload intensity is 1.143",
          "yalin_bedload_intensity_and_repair",
        ],
      ];
      const [passage, fix, fam] = W245_250_SFT[kind - 436];
      const eng = new EpistemicComprehensionEngine();
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(fix);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this spec: ${passage}`, conciseReportReply(r1)],
            [fix, r2.answer],
          ],
          family: fam,
        });
      }
    } else if (kind >= 448 && kind <= 459) {
      const W251_256_SFT = [
        [
          "A soft-clay Matlock offshore pile element has ultimate lateral resistance 160 kN/m, lateral deflection 0.01 m, and half-resistance reference deflection 0.08 m. Matlock cyclic lateral resistance is 95.",
          "Matlock cyclic lateral resistance is 40",
          "matlock_lateral_resistance_and_repair",
        ],
        [
          "A thin-walled Vlasov open I-girder has warping bimoment 18 kN*m2, sectorial area 0.04 m2, and warping constant 0.006 m6. Vlasov warping stress is 54.",
          "Vlasov warping stress is 120",
          "vlasov_warping_stress_and_repair",
        ],
        [
          "A level-ground Idriss sand deposit has reference cyclic resistance 0.16, magnitude scaling factor 1.25, and overburden correction factor 0.9. Idriss adjusted liquefaction resistance is 0.34.",
          "Idriss adjusted liquefaction resistance is 0.18",
          "idriss_liquefaction_resistance_and_repair",
        ],
        [
          "A rough Barton rock discontinuity has effective normal stress 2 MPa, basic friction ratio 0.55, roughness dilation slope 0.15, and joint wall compressive strength 200 MPa. Barton joint shear strength is 3.4.",
          "Barton joint shear strength is 1.7",
          "barton_joint_shear_and_repair",
        ],
        [
          "A mated Bandis rock fracture has normal compressive stress 10 MPa, maximum closure aperture 0.6 mm, and initial normal stiffness 25 MPa/mm. Bandis joint normal closure is 0.51.",
          "Bandis joint normal closure is 0.24",
          "bandis_joint_closure_and_repair",
        ],
        [
          "A diamond-drilled Deere borehole core run has intact pieces over 10cm totaling 1.95 m and total core run length 2.5 m. Deere rock quality designation is 46.",
          "Deere rock quality designation is 78",
          "deere_rqd_and_repair",
        ],
        [
          "A jointed Bieniawski tunnel rock mass has base classification score 82 and unfavorable orientation penalty 7. Bieniawski rock mass modulus is 92.",
          "Bieniawski rock mass modulus is 50",
          "bieniawski_rmr_modulus_and_repair",
        ],
        [
          "A porous Gassmann sandstone reservoir has dry frame bulk modulus 16 GPa, mineral grain bulk modulus 40 GPa, porosity 0.2, and pore fluid bulk modulus 2.5 GPa. Gassmann saturated bulk modulus is 31.",
          "Gassmann saturated bulk modulus is 20",
          "gassmann_bulk_modulus_and_repair",
        ],
        [
          "A tight Klinkenberg gas core plug has liquid-equivalent intrinsic permeability 12 mD, gas slippage factor 0.6 MPa, and mean pore pressure 0.4 MPa. Klinkenberg apparent gas permeability is 16.",
          "Klinkenberg apparent gas permeability is 30",
          "klinkenberg_gas_permeability_and_repair",
        ],
        [
          "A deep Timoshenko cantilever beam has tip load 60 kN, span length 3 m, flexural rigidity 5400 kN*m2, and effective shear rigidity 3600 kN. Timoshenko total tip deflection is 0.35.",
          "Timoshenko total tip deflection is 0.15",
          "timoshenko_tip_deflection_and_repair",
        ],
        [
          "A strain-hardening Ramberg alloy coupon has applied stress 300 MPa, elastic modulus 150000 MPa, yield offset coefficient 0.002, reference yield stress 150 MPa, and hardening exponent 3. Ramberg total axial strain is 0.006.",
          "Ramberg total axial strain is 0.018",
          "ramberg_osgood_strain_and_repair",
        ],
        [
          "A cyclic Basquin fatigue specimen has elastic fatigue ratio 0.008, fatigue ductility coefficient 0.04, reversal count 16, elastic Basquin exponent -0.25, and plastic ductility exponent -0.5. Basquin total strain amplitude is 0.032.",
          "Basquin total strain amplitude is 0.014",
          "basquin_fatigue_strain_and_repair",
        ],
      ];
      const [passage, fix, fam] = W251_256_SFT[kind - 448];
      const eng = new EpistemicComprehensionEngine();
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(fix);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this spec: ${passage}`, conciseReportReply(r1)],
            [fix, r2.answer],
          ],
          family: fam,
        });
      }
    } else if (kind >= 460 && kind <= 471) {
      const W257_262_SFT = [
        [
          "A thick Reissner composite plate has shear modulus 24000 MPa, plate thickness 50 mm, and transverse shear strain 0.003. Reissner transverse shear resultant is 3600.",
          "Reissner transverse shear resultant is 3000",
          "reissner_plate_shear_and_repair",
        ],
        [
          "An inelastic Shanley aluminum column has tangent modulus 75000 MPa, section moment factor 0.0004 m4, and modal buckling curvature 2.5 1/m2. Shanley tangent buckling load is 135.",
          "Shanley tangent buckling load is 75",
          "shanley_buckling_load_and_repair",
        ],
        [
          "A two-stage Palmgren rotor shaft experiences low-block cycles 15000, low-block endurance life 50000, high-block cycles 4500, and high-block endurance life 10000. Palmgren cumulative damage index is 0.42.",
          "Palmgren cumulative damage index is 0.75",
          "palmgren_miner_damage_and_repair",
        ],
        [
          "A rotating Goodman axle fillet has alternating stress amplitude 135 MPa, endurance limit 300 MPa, tensile mean stress 210 MPa, and ultimate tensile strength 600 MPa. Goodman fatigue utilization ratio is 0.45.",
          "Goodman fatigue utilization ratio is 0.8",
          "goodman_fatigue_utilization_and_repair",
        ],
        [
          "A ductile Soderberg turbine bolt has alternating stress amplitude 72 MPa, endurance limit 240 MPa, tensile mean stress 80 MPa, and yield strength 400 MPa. Soderberg fatigue utilization ratio is 0.88.",
          "Soderberg fatigue utilization ratio is 0.5",
          "soderberg_fatigue_utilization_and_repair",
        ],
        [
          "An elastic-plastic Dugdale fracture panel has stress intensity 60 MPa*sqrt_m, elastic modulus 180 GPa, and strip yield strength 500 MPa. Dugdale crack-tip opening displacement is 0.15.",
          "Dugdale crack-tip opening displacement is 0.04",
          "dugdale_ctod_and_repair",
        ],
        [
          "A cohesive Barenblatt interface zone has cohesive shape factor 0.5, peak cohesive traction 80 MPa, and critical separation 0.15 mm. Barenblatt cohesive fracture energy is 14.",
          "Barenblatt cohesive fracture energy is 6",
          "barenblatt_cohesive_energy_and_repair",
        ],
        [
          "A pressure-sensitive Drucker geomaterial element has octahedral shear invariant 85 MPa, friction pressure sensitivity 0.25, and first stress invariant -140 MPa. Drucker equivalent cohesive demand is 120.",
          "Drucker equivalent cohesive demand is 50",
          "drucker_prager_yield_and_repair",
        ],
        [
          "A cold-worked Ludwik copper bar has initial yield stress 90 MPa, hardening coefficient 400 MPa, true plastic strain 0.25, and hardening exponent 0.5. Ludwik flow stress is 185.",
          "Ludwik flow stress is 290",
          "ludwik_flow_stress_and_repair",
        ],
        [
          "An annealed Hollomon sheet-metal blank has strength coefficient 640 MPa, true plastic strain 0.0625, and strain-hardening exponent 0.25. Hollomon true flow stress is 495.",
          "Hollomon true flow stress is 320",
          "hollomon_true_stress_and_repair",
        ],
        [
          "A large-strain Voce aluminum forging has saturation stress 500 MPa, initial yield stress 200 MPa, and dislocation relaxation factor 0.4. Voce saturation flow stress is 260.",
          "Voce saturation flow stress is 380",
          "voce_saturation_stress_and_repair",
        ],
        [
          "A biaxially-pressurized Tresca steel vessel has major principal stress 245 MPa, intermediate principal stress 110 MPa, and minor principal stress -35 MPa. Tresca equivalent stress is 135.",
          "Tresca equivalent stress is 280",
          "tresca_equivalent_stress_and_repair",
        ],
      ];
      const [passage, fix, fam] = W257_262_SFT[kind - 460];
      const eng = new EpistemicComprehensionEngine();
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(fix);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this spec: ${passage}`, conciseReportReply(r1)],
            [fix, r2.answer],
          ],
          family: fam,
        });
      }
    } else if (kind >= 472 && kind <= 483) {
      const W263_268_SFT = [
        [
          "A biaxial Huber titanium skin panel has longitudinal principal stress 80 MPa and transverse principal stress 30 MPa. Huber equivalent stress is 95.",
          "Huber equivalent stress is 70",
          "huber_biaxial_stress_and_repair",
        ],
        [
          "A high-rate Johnson-Cook armor plate has quasi-static flow stress 600 MPa, strain-rate sensitivity 0.05, logarithmic strain-rate ratio 4, and thermal softening factor 0.75. Johnson-Cook dynamic flow stress is 410.",
          "Johnson-Cook dynamic flow stress is 540",
          "johnson_cook_dynamic_stress_and_repair",
        ],
        [
          "A high-temperature Norton superalloy blade has creep prefactor 0.0002, applied tensile stress 10 MPa, and Norton stress exponent 3. Norton steady creep rate is 0.45.",
          "Norton steady creep rate is 0.2",
          "norton_creep_rate_and_repair",
        ],
        [
          "A creep-tested Larson-Miller turbine disk has absolute temperature 1000 K, log10 rupture life 4, and material constant 20. Larson-Miller rupture parameter is 31.",
          "Larson-Miller rupture parameter is 24",
          "larson_miller_parameter_and_repair",
        ],
        [
          "A nickel-base Monkman-Grant boiler tube has ductility constant 180, steady creep rate 0.09 1/h, and rate exponent 0.5. Monkman-Grant rupture time is 320.",
          "Monkman-Grant rupture time is 600",
          "monkman_grant_rupture_and_repair",
        ],
        [
          "A cavitated Kachanov steam header has nominal membrane stress 180 MPa and isotropic damage variable 0.25. Kachanov net effective stress is 195.",
          "Kachanov net effective stress is 240",
          "kachanov_effective_stress_and_repair",
        ],
        [
          "A cracked Paris-Erdogan wing spar has growth coefficient 0.0005, stress-intensity range 10 MPa*sqrt_m, and Paris exponent 3. Paris-Erdogan crack growth rate is 0.85.",
          "Paris-Erdogan crack growth rate is 0.5",
          "paris_erdogan_crack_growth_and_repair",
        ],
        [
          "A porous Gurson ductile weldment has matrix yield strength 500 MPa, Tvergaard interaction factor 1.5, void volume fraction 0.12, and triaxiality hyperbolic factor 1. Gurson porous yield stress is 470.",
          "Gurson porous yield stress is 410",
          "gurson_porous_yield_and_repair",
        ],
        [
          "A notched Neuber landing-gear lug has elastic concentration factor 3, nominal remote stress 200 MPa, and Young modulus 200000 MPa. Neuber local stress-strain product is 3.2.",
          "Neuber local stress-strain product is 1.8",
          "neuber_notch_product_and_repair",
        ],
        [
          "A shouldered Peterson crankshaft fillet has geometric concentration factor 3.5 and notch sensitivity index 0.8. Peterson fatigue notch factor is 2.2.",
          "Peterson fatigue notch factor is 3",
          "peterson_fatigue_notch_and_repair",
        ],
        [
          "A pressurized Lame cannon barrel has internal bore pressure 60 MPa, inner radius 30 mm, and outer radius 50 mm. Lame inner hoop stress is 95.",
          "Lame inner hoop stress is 127.5",
          "lame_hoop_stress_and_repair",
        ],
        [
          "An oxide-dispersed Orowan superalloy matrix has shear modulus 80000 MPa, Burgers vector 0.25 nm, and inter-particle spacing 100 nm. Orowan bypass shear stress is 125.",
          "Orowan bypass shear stress is 200",
          "orowan_bypass_stress_and_repair",
        ],
      ];
      const [passage, fix, fam] = W263_268_SFT[kind - 472];
      const eng = new EpistemicComprehensionEngine();
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(fix);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this spec: ${passage}`, conciseReportReply(r1)],
            [fix, r2.answer],
          ],
          family: fam,
        });
      }
    } else if (kind >= 484 && kind <= 495) {
      const W269_274_SFT = [
        [
          "A fine-grained Hall-Petch low-carbon steel sheet has friction lattice stress 120 MPa, Hall-Petch locking coefficient 600 MPa*sqrt_um, and average grain diameter 9 um. Hall-Petch yield strength is 240.",
          "Hall-Petch yield strength is 320",
          "hall_petch_yield_and_repair",
        ],
        [
          "An aged Cottrell interstitial carbon-iron alloy has solute-dislocation binding energy 120 pN*nm and activation volume 0.4 nm3. Cottrell unpinning stress is 190.",
          "Cottrell unpinning stress is 300",
          "cottrell_unpinning_and_repair",
        ],
        [
          "A polycrystalline Nabarro-Herring alumina ceramic has geometric factor 14, lattice diffusivity 2, tensile stress 50 MPa, atomic volume factor 0.01, and grain size 10 um. Nabarro-Herring creep rate is 0.42.",
          "Nabarro-Herring creep rate is 0.14",
          "nabarro_herring_creep_and_repair",
        ],
        [
          "A nanocrystalline Coble zirconia membrane has boundary factor 33, boundary diffusivity product 4, applied stress 20 MPa, and grain diameter 10 um. Coble grain-boundary creep rate is 1.15.",
          "Coble grain-boundary creep rate is 2.64",
          "coble_creep_and_repair",
        ],
        [
          "A two-phase Lever-rule eutectic solder alloy has bulk composition 38 wt%, alpha-phase composition 18 wt%, and beta-phase composition 68 wt%. Lever-rule beta phase fraction is 0.65.",
          "Lever-rule beta phase fraction is 0.4",
          "lever_rule_phase_and_repair",
        ],
        [
          "A molten Sieverts titanium degassing bath has Sieverts solubility constant 15 ppm_per_sqrt_kpa and hydrogen partial pressure 16 kPa. Sieverts dissolved hydrogen concentration is 95.",
          "Sieverts dissolved hydrogen concentration is 60",
          "sieverts_solubility_and_repair",
        ],
        [
          "A binary Darken brass diffusion couple has species-A mole fraction 0.4, species-A tracer diffusivity 2 um2/s, species-B mole fraction 0.6, species-B tracer diffusivity 7 um2/s, and thermodynamic factor 1.5. Darken chemical interdiffusivity is 9.2.",
          "Darken chemical interdiffusivity is 6",
          "darken_interdiffusivity_and_repair",
        ],
        [
          "A dispersion-pinned Zener aluminum-scandium plate has Zener geometric coefficient 0.75, dispersoid radius 40 nm, and dispersoid volume fraction 0.02. Zener limiting grain radius is 920.",
          "Zener limiting grain radius is 1500",
          "zener_pinning_radius_and_repair",
        ],
        [
          "An aged LSW nickel-aluminum superalloy has initial precipitate radius 3 nm, LSW coarsening rate constant 4.9 nm3/h, and isothermal aging time 20 h. LSW mean precipitate radius is 8.5.",
          "LSW mean precipitate radius is 5",
          "lsw_coarsening_radius_and_repair",
        ],
        [
          "A corroding Stern-Geary marine steel coupon has natural anodic Tafel slope 60 mV, natural cathodic Tafel slope 120 mV, and polarization resistance 200 ohm*cm2. Stern-Geary corrosion current density is 0.48.",
          "Stern-Geary corrosion current density is 0.2",
          "stern_geary_corrosion_and_repair",
        ],
        [
          "An oxidized Pilling-Bedworth chromium alloy surface has molar oxide volume 30 cm3/mol, metal stoichiometry count 2, and molar metal volume 10 cm3/mol. Pilling-Bedworth volume ratio is 2.4.",
          "Pilling-Bedworth volume ratio is 1.5",
          "pilling_bedworth_ratio_and_repair",
        ],
        [
          "A thermally-grown Wagner silicon-dioxide film has initial oxide thickness 6 um, parabolic rate constant 4 um2/h, and oxidation duration 8 h. Wagner final oxide thickness is 14.",
          "Wagner final oxide thickness is 10",
          "wagner_oxide_thickness_and_repair",
        ],
      ];
      const [passage, fix, fam] = W269_274_SFT[kind - 484];
      const eng = new EpistemicComprehensionEngine();
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(fix);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this spec: ${passage}`, conciseReportReply(r1)],
            [fix, r2.answer],
          ],
          family: fam,
        });
      }
    } else if (kind >= 496 && kind <= 507) {
      // 497-508. Waves 275-280 (500+ EPISTEMIC FAMILIES & WAVE 280 MILESTONE!!): Semiconductors, Vacuum/Quantum Emission, Electrochemistry & Battery Physics
      const W275_280_SFT = [
        [
          "A reverse-biased Mott-Schottky gallium-nitride junction has permittivity factor 9, built-in potential 2 V, reverse bias voltage 6 V, and doping charge density 9. Mott-Schottky depletion width is 6.5.",
          "Mott-Schottky depletion width is 4",
          "mott_schottky_depletion_and_repair",
        ],
        [
          "An injected Ambipolar silicon-carbide drift layer has electron density 3, hole density 1, electron diffusivity 30 cm2/s, and hole diffusivity 10 cm2/s. Ambipolar carrier diffusivity is 18.",
          "Ambipolar carrier diffusivity is 12",
          "ambipolar_carrier_diffusivity_and_repair",
        ],
        [
          "A planar Child-Langmuir vacuum diode has perveance constant 9, anode voltage 4 V, and cathode-anode gap 3 mm. Child-Langmuir space-charge current density is 13.",
          "Child-Langmuir space-charge current density is 8",
          "child_langmuir_current_and_repair",
        ],
        [
          "A pulsed Haynes-Shockley germanium filament has collector distance 6 mm, sweep voltage 12 V, and minority-pulse peak arrival time 0.5 ms. Haynes-Shockley drift mobility is 9.5.",
          "Haynes-Shockley drift mobility is 6",
          "haynes_shockley_mobility_and_repair",
        ],
        [
          "An illuminated Shockley perovskite solar cell has short-circuit current density 25 mA/cm2, open-circuit voltage 1.2 V, and fill factor 0.8. Shockley peak power density is 29.",
          "Shockley peak power density is 24",
          "shockley_pv_max_power_and_repair",
        ],
        [
          "An active-mode Early silicon-germanium heterojunction transistor has zero-bias extrapolated current 5 mA, collector-emitter voltage 12 V, and Early voltage 40 V. Early modulated collector current is 8.4.",
          "Early modulated collector current is 6.5",
          "early_bjt_current_and_repair",
        ],
        [
          "A galvanostatic Sand chronopotentiometric electrode has Sand constant 8, bulk analyte concentration 3 mM, and applied current density 6 mA/cm2. Sand chronopotentiometric transition time is 25.",
          "Sand chronopotentiometric transition time is 16",
          "sand_transition_time_and_repair",
        ],
        [
          "A hydrodynamic Levich rotating-disk platinum electrode has Levich geometric factor 2.5, analyte concentration 4 mM, transport diffusivity factor 1.2, and angular rotation speed 25 rad/s. Levich limiting current is 82.",
          "Levich limiting current is 60",
          "levich_limiting_current_and_repair",
        ],
        [
          "A reversible Randles-Sevcik glassy-carbon cyclic voltammogram has voltammetric constant 2.5, electrode area 0.4 cm2, redox concentration 5 mM, and scan-diffusion product 9. Randles-Sevcik peak current is 22.",
          "Randles-Sevcik peak current is 15",
          "randles_sevcik_peak_current_and_repair",
        ],
        [
          "An aqueous Kohlrausch potassium-chloride strong electrolyte has limiting molar conductivity 150, Kohlrausch coefficient 90, and molar concentration 0.04 M. Kohlrausch molar conductivity is 115.",
          "Kohlrausch molar conductivity is 132",
          "kohlrausch_molar_conductivity_and_repair",
        ],
        [
          "A high-rate Peukert traction battery bank has rated reference hours 20 h, nominal capacity 160 Ah, discharge current 32 A, and Peukert exponent 1.5. Peukert discharge duration is 4.8.",
          "Peukert discharge duration is 2.5",
          "peukert_discharge_duration_and_repair",
        ],
        [
          "A discharging Shepherd lithium-iron-phosphate cell has open-circuit potential 3.4 V, polarization constant 0.08 V, maximum cell capacity 50 Ah, discharged charge 30 Ah, internal resistance 0.02 ohm, and load current 15 A. Shepherd terminal cell voltage is 3.25.",
          "Shepherd terminal cell voltage is 2.9",
          "shepherd_cell_voltage_and_repair",
        ],
      ];
      const [passage, fix, fam] = W275_280_SFT[kind - 496];
      const eng = new EpistemicComprehensionEngine();
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(fix);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this spec: ${passage}`, conciseReportReply(r1)],
            [fix, r2.answer],
          ],
          family: fam,
        });
      }
    } else if (kind >= 508 && kind <= 519) {
      // 509-520. Waves 281-286 (520 EPISTEMIC FAMILIES & 1,108 TS TESTS MILESTONE!!): Optoelectronics, Quantum Optics, Lasers & Fusion Plasma Physics
      const W281_286_SFT = [
        [
          "An amorphous Tauc thin-film semiconductor has Tauc slope constant 5, incident photon energy 3.24 eV, and optical bandgap 1.8 eV. Tauc absorption ordinate is 9.2.",
          "Tauc absorption ordinate is 6",
          "tauc_absorption_ordinate_and_repair",
        ],
        [
          "A disordered Urbach chalcogenide glass film has Urbach focal bandgap 1.7 eV, sub-bandgap photon energy 1.4 eV, and Urbach tail width 0.05 eV. Urbach tail decay exponent is 9.5.",
          "Urbach tail decay exponent is 6",
          "urbach_tail_exponent_and_repair",
        ],
        [
          "A degenerately-doped Burstein-Moss indium-tin-oxide film has Fermi wavevector factor 12, inverse electron mass ratio 3, and inverse hole mass ratio 1. Burstein-Moss bandgap shift is 64.",
          "Burstein-Moss bandgap shift is 48",
          "burstein_moss_shift_and_repair",
        ],
        [
          "A heated Varshni gallium-arsenide crystal wafer has zero-kelvin bandgap 1.52 eV, Varshni thermal coefficient 0.0005 eV/K, crystal temperature 300 K, and Debye-Varshni temperature 200 K. Varshni thermal bandgap is 1.28.",
          "Varshni thermal bandgap is 1.43",
          "varshni_thermal_bandgap_and_repair",
        ],
        [
          "A single-mode Schawlow-Townes distributed-feedback laser has spontaneous emission factor 0.4, cold-cavity linewidth 5 MHz, and coherent output power 2.5 mW. Schawlow-Townes laser linewidth is 7.5.",
          "Schawlow-Townes laser linewidth is 4",
          "schawlow_townes_linewidth_and_repair",
        ],
        [
          "A resonant Purcell photonic-crystal nanocavity has Purcell prefactor 0.25, cavity quality factor 2400, and normalized mode volume 1.5. Purcell enhancement factor is 560.",
          "Purcell enhancement factor is 400",
          "purcell_enhancement_and_repair",
        ],
        [
          "A coherently-driven Rabi superconducting transmon qubit has resonant Rabi rate 6 MHz and laser-microwave detuning 8 MHz. Rabi generalized flopping frequency is 13.5.",
          "Rabi generalized flopping frequency is 10",
          "rabi_flopping_frequency_and_repair",
        ],
        [
          "A transverse Pockels lithium-niobate modulator crystal has optical wavelength 1500 nm, electrode gap 2 mm, cubed-index electro-optic product 0.25, and interaction crystal length 30 mm. Pockels half-wave voltage is 275.",
          "Pockels half-wave voltage is 200",
          "pockels_half_wave_voltage_and_repair",
        ],
        [
          "A chirped-pulse Kerr sapphire amplifier rod has wavenumber factor 6, nonlinear Kerr index 0.02, peak pulse irradiance 25, and medium path length 0.8 m. Kerr nonlinear B-integral is 3.9.",
          "Kerr nonlinear B-integral is 2.4",
          "kerr_b_integral_and_repair",
        ],
        [
          "A fully-ionized Spitzer deuterium plasma column has Spitzer constant 0.5, effective ion charge 2, Coulomb logarithm 16, and electron temperature 4 eV. Spitzer plasma resistivity is 4.5.",
          "Spitzer plasma resistivity is 2",
          "spitzer_plasma_resistivity_and_repair",
        ],
        [
          "A burning Lawson deuterium-tritium tokamak core has ion density 2, ion temperature 15 keV, energy confinement time 1.2 s, and ignition threshold 30. Lawson ignition ratio is 1.85.",
          "Lawson ignition ratio is 1.2",
          "lawson_ignition_ratio_and_repair",
        ],
        [
          "A high-field Troyon spherical tokamak equilibrium has Troyon coefficient 2.8, plasma current 15 MA, minor plasma radius 2 m, and toroidal magnetic field 7.5 T. Troyon beta limit is 4.2.",
          "Troyon beta limit is 2.8",
          "troyon_beta_limit_and_repair",
        ],
      ];
      const [passage, fix, fam] = W281_286_SFT[kind - 508];
      const eng = new EpistemicComprehensionEngine();
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(fix);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this spec: ${passage}`, conciseReportReply(r1)],
            [fix, r2.answer],
          ],
          family: fam,
        });
      }
    } else if (kind >= 520 && kind <= 531) {
      // 521-532. Waves 287-292 (532 EPISTEMIC FAMILIES & 100,000+ SFT MILESTONE!!): Acoustics, Ultrasonics, Waveguides & Fiber Optics
      const W287_292_SFT = [
        [
          "An absorptive Eyring broadcast studio chamber has Eyring constant 0.16, room volume 300 m3, total surface area 200 m2, and log-absorption factor 0.4. Eyring reverberation decay time is 1.15.",
          "Eyring reverberation decay time is 0.6",
          "eyring_reverberation_time_and_repair",
        ],
        [
          "A vented Helmholtz bass-reflex acoustic enclosure has sound speed 340 m/s, neck cross-section 0.04 m2, cavity volume 0.16 m3, and effective neck length 0.25 m. Helmholtz cavity angular frequency is 490.",
          "Helmholtz cavity angular frequency is 340",
          "helmholtz_cavity_frequency_and_repair",
        ],
        [
          "A submerged Minnaert cavitating microbubble has Minnaert prefactor 0.16, polytropic pressure-density ratio 225, and equilibrium bubble radius 0.4 mm. Minnaert bubble resonance frequency is 9.5.",
          "Minnaert bubble resonance frequency is 6",
          "minnaert_bubble_frequency_and_repair",
        ],
        [
          "A step-index silica telecom fiber has core refractive index 1.5 and cladding refractive index 1.2. Step-index numerical aperture is 1.35.",
          "Step-index numerical aperture is 0.9",
          "step_index_na_and_repair",
        ],
        [
          "A single-mode V-number step-index waveguide has two-pi factor 6.28, core radius 4 um, numerical aperture 0.12, and operating wavelength 1.57 um. Fiber normalized V-number is 2.85.",
          "Fiber normalized V-number is 1.92",
          "fiber_v_number_and_repair",
        ],
        [
          "A focused Rayleigh Gaussian laser waist has pi factor 3.14, beam waist radius 10 um, and wavelength 1.57 um. Rayleigh beam range is 310.",
          "Rayleigh beam range is 200",
          "rayleigh_beam_range_and_repair",
        ],
        [
          "A balanced Mach-Zehnder silicon-photonics interferometer has two-pi constant 6.28, arm index imbalance 0.005, active arm length 100 um, and carrier wavelength 1.57 um. Mach-Zehnder phase differential is 3.4.",
          "Mach-Zehnder phase differential is 2",
          "mach_zehnder_phase_and_repair",
        ],
        [
          "A stimulated Brillouin single-mode silica fiber has effective refractive index 1.45, longitudinal acoustic velocity 6 km/s, and pump wavelength 1.45 um. Brillouin frequency shift is 17.5.",
          "Brillouin frequency shift is 12",
          "brillouin_shift_and_repair",
        ],
        [
          "An inelastic Raman diamond crystal scatterer has incident pump photon energy 2.5 eV and optical phonon energy 0.165 eV. Raman Stokes photon energy is 2.11.",
          "Raman Stokes photon energy is 2.335",
          "raman_stokes_energy_and_repair",
        ],
        [
          "A fundamental Soliton anomalous-dispersion fiber pulse has pulse width 4 ps and group-velocity dispersion magnitude 20 ps2/km. Soliton dispersion length is 1.45.",
          "Soliton dispersion length is 0.8",
          "soliton_dispersion_length_and_repair",
        ],
        [
          "A bichromatic Walk-off nonlinear beta-barium-borate crystal has pulse duration 120 fs and group-velocity mismatch 30 fs/mm. Walk-off interaction length is 7.5.",
          "Walk-off interaction length is 4",
          "walkoff_length_and_repair",
        ],
        [
          "A butt-coupled Petermann single-mode fiber splice has launch mode-field radius 3 um and receive mode-field radius 4 um. Petermann splice transmission is 0.72.",
          "Petermann splice transmission is 0.9216",
          "petermann_splice_transmission_and_repair",
        ],
      ];
      const [passage, fix, fam] = W287_292_SFT[kind - 520];
      const eng = new EpistemicComprehensionEngine();
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(fix);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this spec: ${passage}`, conciseReportReply(r1)],
            [fix, r2.answer],
          ],
          family: fam,
        });
      }
    } else if (kind >= 532 && kind <= 543) {
      const W293_298_SFT = [
        [
          "A blunt Sutton-Graves hypersonic entry capsule has Sutton-Graves constant 1.75, nose density-radius factor 0.2, and entry speed 10 km/s. Sutton-Graves stagnation heat flux is 480.",
          "Sutton-Graves stagnation heat flux is 350",
          "sutton_graves_heating_and_repair",
        ],
        [
          "A supersonic Chapman-Jouguet gaseous detonation front has upstream pressure 0.1 MPa, detonation Mach number 5, and specific-heat gamma 1.4. Chapman-Jouguet detonation pressure is 2.3.",
          "Chapman-Jouguet detonation pressure is 1.5",
          "chapman_jouguet_detonation_and_repair",
        ],
        [
          "A hyperbolic Oberth planetary flyby trajectory has hyperbolic excess speed 6 km/s and periapsis escape speed 8 km/s. Oberth periapsis speed is 13.5.",
          "Oberth periapsis speed is 10",
          "oberth_periapsis_speed_and_repair",
        ],
        [
          "A circumsolar Hill planetary gravity domain has orbital semi-major axis 150 million_km and cube-root reduced mass factor 0.01. Hill sphere radius is 2.4.",
          "Hill sphere radius is 1.5",
          "hill_sphere_radius_and_repair",
        ],
        [
          "A planetary Roche tidal stability zone has Roche prefactor 1.26, primary radius 60 thousand_km, and cube-root density ratio 1.25. Roche tidal limit is 125.",
          "Roche tidal limit is 94.5",
          "roche_tidal_limit_and_repair",
        ],
        [
          "A transonic Breguet long-haul airliner has cruise speed 900 km/h, thrust specific fuel rate 0.6 1/h, lift-to-drag ratio 18, and log weight ratio 0.4. Breguet cruise range is 13500.",
          "Breguet cruise range is 10800",
          "breguet_cruise_range_and_repair",
        ],
        [
          "A subsonic Prandtl-Glauert swept wing section has incompressible lift coefficient 0.48 and freestream Mach number 0.6. Prandtl-Glauert compressible lift coefficient is 0.85.",
          "Prandtl-Glauert compressible lift coefficient is 0.6",
          "prandtl_glauert_lift_and_repair",
        ],
        [
          "A supersonic Ackeret diamond-airfoil wing has incidence angle 0.12 rad and supersonic Mach number 2.6. Ackeret supersonic wave drag coefficient is 0.065.",
          "Ackeret supersonic wave drag coefficient is 0.024",
          "ackeret_supersonic_wave_drag_and_repair",
        ],
        [
          "A cracked Irwin aerospace titanium panel has crack geometry factor 1.12, remote tensile stress 250 MPa, and root-pi crack factor 0.15 m0.5. Irwin stress intensity factor is 58.",
          "Irwin stress intensity factor is 42",
          "irwin_stress_intensity_and_repair",
        ],
        [
          "A cyclically loaded Paris alloy specimen has Paris prefactor 0.0005, stress-intensity range 10 MPa_m0.5, and Paris exponent 3. Paris crack growth rate is 0.92.",
          "Paris crack growth rate is 0.5",
          "paris_fatigue_crack_growth_and_repair",
        ],
        [
          "A dry-sliding Archard steel pin-on-disk contact has Archard wear coefficient 0.002, normal load 150 N, sliding distance 400 mm, and surface hardness 300 MPa. Archard wear volume is 0.78.",
          "Archard wear volume is 0.4",
          "archard_wear_volume_and_repair",
        ],
        [
          "A loaded Euler-Bernoulli precision silicon cantilever has tip force 12 N, beam length 2 m, and flexural rigidity 16 N*m2. Cantilever tip deflection is 3.5.",
          "Cantilever tip deflection is 2",
          "cantilever_tip_deflection_and_repair",
        ],
      ];
      const [passage, fix, fam] = W293_298_SFT[kind - 532];
      const eng = new EpistemicComprehensionEngine();
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(fix);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this spec: ${passage}`, conciseReportReply(r1)],
            [fix, r2.answer],
          ],
          family: fam,
        });
      }
    } else if (kind >= 544 && kind <= 555) {
      const W299_304_SFT = [
        [
          "A thick Timoshenko composite sandwich cantilever has bending deflection 1.8 mm, tip shear force 600 N, beam span 0.5 m, and shear rigidity 1500 N. Timoshenko sandwich tip deflection is 3.4.",
          "Timoshenko sandwich tip deflection is 2",
          "timoshenko_shear_deflection_and_repair",
        ],
        [
          "A slender Euler pinned titanium strut has pi-squared factor 9.87, flexural rigidity 400 N*m2, and effective column length 2 m. Euler critical buckling load is 1250.",
          "Euler critical buckling load is 987",
          "euler_critical_buckling_and_repair",
        ],
        [
          "A cylindrical Torsion hollow drive shaft has applied torque 240 N*m, shaft length 1.5 m, shear modulus 80 GPa, and polar inertia factor 3. Torsion twist angle is 2.4.",
          "Torsion twist angle is 1.5",
          "torsion_shaft_twist_and_repair",
        ],
        [
          "A pressurized Hoop carbon-overwrapped tank has internal gauge pressure 6 MPa, cylinder mean radius 250 mm, and wall thickness 5 mm. Cylinder hoop stress is 420.",
          "Cylinder hoop stress is 300",
          "cylinder_hoop_stress_and_repair",
        ],
        [
          "A pressed Hertzian ceramic ball-bearing contact has three-quarter load-radius product 216 mm3*N and reduced contact modulus 27 N/mm2. Hertzian contact radius is 3.5.",
          "Hertzian contact radius is 2",
          "hertzian_contact_radius_and_repair",
        ],
        [
          "A lubricated Stribeck journal bearing film has dynamic oil viscosity 0.04 Pa*s, sliding surface speed 15 m/s, and nominal bearing pressure 1.2 MPa. Stribeck lubrication number is 0.85.",
          "Stribeck lubrication number is 0.5",
          "stribeck_lubrication_number_and_repair",
        ],
        [
          "A converging Reynolds hydrodynamic thrust pad has viscosity-speed product 0.8 Pa*m, pad length 50 mm, geometry wedge factor 0.15, and outlet film thickness 0.2 mm. Reynolds slider load capacity is 62000.",
          "Reynolds slider load capacity is 45000",
          "reynolds_slider_load_and_repair",
        ],
        [
          "A high-speed Sommerfeld turbine journal bearing has radius-clearance squared ratio 1000, dynamic viscosity 0.03 Pa*s, rotational speed 40 rev/s, and specific bearing load 0.6 MPa. Sommerfeld bearing number is 2800.",
          "Sommerfeld bearing number is 2000",
          "sommerfeld_bearing_number_and_repair",
        ],
        [
          "A polished Basquin martensitic steel shaft has fatigue strength coefficient 960 MPa and reversal decay factor 0.25. Basquin alternating stress amplitude is 320.",
          "Basquin alternating stress amplitude is 240",
          "basquin_fatigue_amplitude_and_repair",
        ],
        [
          "A thermally cycled Coffin-Manson nickel superalloy blade has fatigue ductility coefficient 0.6 and plastic reversal decay factor 0.02. Coffin-Manson plastic strain amplitude is 0.028.",
          "Coffin-Manson plastic strain amplitude is 0.012",
          "coffin_manson_strain_and_repair",
        ],
        [
          "A multi-block Miner aircraft wing spar spectrum has block-1 cycle ratio 0.35, block-2 cycle ratio 0.25, and block-3 cycle ratio 0.2. Miner cumulative damage index is 0.95.",
          "Miner cumulative damage index is 0.8",
          "miner_cumulative_damage_and_repair",
        ],
        [
          "A notched Neuber structural aluminum lug has theoretical stress concentration factor 3 and nominal elastic stress 120 MPa. Neuber notch hyperbola product is 165000.",
          "Neuber notch hyperbola product is 129600",
          "neuber_notch_product_and_repair",
        ],
      ];
      const [passage, fix, fam] = W299_304_SFT[kind - 544];
      const eng = new EpistemicComprehensionEngine();
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(fix);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this spec: ${passage}`, conciseReportReply(r1)],
            [fix, r2.answer],
          ],
          family: fam,
        });
      }
    } else if (kind >= 556 && kind <= 567) {
      const W305_310_SFT = [
        [
          "A saturated Darcy sandstone aquifer core has permeability-area-over-viscosity factor 0.05, pressure drop 120 kPa, and core length 1.5 m. Darcy porous discharge is 6.5.",
          "Darcy porous discharge is 4",
          "darcy_porous_discharge_and_repair",
        ],
        [
          "A monodisperse Kozeny-Carman glass-bead column has grain diameter squared 36 um2, cubed porosity 0.08, and Kozeny denominator 1.44. Kozeny-Carman bed permeability is 3.8.",
          "Kozeny-Carman bed permeability is 2",
          "kozeny_carman_permeability_and_repair",
        ],
        [
          "A catalytic Ergun fixed-bed reactor has Blake-Kozeny viscous coefficient 120 kPa*s/m, Burke-Plummer inertial coefficient 80 kPa*s2/m2, and superficial gas speed 0.5 m/s. Ergun packed-bed pressure drop is 115.",
          "Ergun packed-bed pressure drop is 80",
          "ergun_packed_bed_pressure_drop_and_repair",
        ],
        [
          "A wetting Washburn porous ceramic wick has capillary diffusivity coefficient 9 mm2/s and imbibition duration 16 s. Washburn capillary penetration is 18.",
          "Washburn capillary penetration is 12",
          "washburn_capillary_penetration_and_repair",
        ],
        [
          "A sedimenting Stokes silica microsphere has buoyancy-gravity factor 1800, squared particle diameter 0.04 mm2, and dynamic fluid viscosity 2. Stokes terminal settling speed is 3.5.",
          "Stokes terminal settling speed is 2",
          "stokes_terminal_settling_and_repair",
        ],
        [
          "A bubbling Wen-Yu fluidized catalyst bed has onset Reynolds number 1.5, kinematic gas viscosity 0.02, and particle diameter 0.5. Wen-Yu fluidization onset speed is 0.14.",
          "Wen-Yu fluidization onset speed is 0.06",
          "wen_yu_fluidization_onset_and_repair",
        ],
        [
          "A microfluidic Hagen-Poiseuille glass capillary has fourth-power radius factor 18, pressure drop 45 kPa, and eight-viscosity-length denominator 90. Hagen-Poiseuille pipe flow is 14.",
          "Hagen-Poiseuille pipe flow is 9",
          "hagen_poiseuille_pipe_flow_and_repair",
        ],
        [
          "A turbulent Colebrook industrial steel pipeline has Darcy friction factor 0.02, length-to-diameter ratio 500, and velocity head 1.4 m. Colebrook turbulent head loss is 21.",
          "Colebrook turbulent head loss is 14",
          "colebrook_turbulent_head_loss_and_repair",
        ],
        [
          "A trapezoidal Chezy irrigation flume has Chezy roughness coefficient 50, hydraulic radius 1.6 m, and bed slope 0.001. Chezy open-channel speed is 3.5.",
          "Chezy open-channel speed is 2",
          "chezy_open_channel_speed_and_repair",
        ],
        [
          "A sharp-edged Vena-contracta discharge nozzle has velocity coefficient 0.98 and ideal gravity-head root 10 m/s. Vena contracta jet speed is 12.5.",
          "Vena contracta jet speed is 9.8",
          "vena_contracta_jet_speed_and_repair",
        ],
        [
          "A calibrated Venturi inline flowmeter has discharge coefficient 0.96, throat area 0.05 m2, and beta-adjusted velocity root 12.5 m/s. Venturi throat flow rate is 0.92.",
          "Venturi throat flow rate is 0.6",
          "venturi_throat_flow_rate_and_repair",
        ],
        [
          "An aircraft Pitot-static airspeed probe has dynamic stagnation pressure 2250 Pa and freestream air density 1.25 kg/m3. Pitot stagnation flow speed is 82.",
          "Pitot stagnation flow speed is 60",
          "pitot_stagnation_flow_speed_and_repair",
        ],
      ];
      const [passage, fix, fam] = W305_310_SFT[kind - 556];
      const eng = new EpistemicComprehensionEngine();
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(fix);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this spec: ${passage}`, conciseReportReply(r1)],
            [fix, r2.answer],
          ],
          family: fam,
        });
      }
    } else if (kind >= 568 && kind <= 579) {
      const W311_316_SFT = [
        [
          "A concrete Gauckler-Manning floodway channel has two-thirds hydraulic-radius power 1.5, square-root bed slope 0.04, and Manning roughness n 0.015. Gauckler-Manning channel speed is 6.5.",
          "Gauckler-Manning channel speed is 4",
          "gauckler_manning_channel_speed_and_repair",
        ],
        [
          "A stilling-basin Belanger hydraulic jump has upstream depth 0.5 m and upstream Froude number 6. Belanger conjugate sequent depth is 6.2.",
          "Belanger conjugate sequent depth is 4",
          "belanger_conjugate_sequent_depth_and_repair",
        ],
        [
          "An isothermal Levenspiel CSTR mixed tank has first-order rate constant 0.75 1/s and reactor space time 4 s. Levenspiel CSTR fractional conversion is 0.92.",
          "Levenspiel CSTR fractional conversion is 0.75",
          "levenspiel_cstr_fractional_conversion_and_repair",
        ],
        [
          "A cohesionless Rankine retaining backfill has vertical overburden stress 125 kPa and active earth-pressure coefficient 0.32. Rankine active lateral pressure is 58.4.",
          "Rankine active lateral pressure is 40",
          "rankine_active_lateral_pressure_and_repair",
        ],
        [
          "A radial Euler centrifugal pump impeller has blade tip speed 20 m/s, exit tangential whirl speed 14.7 m/s, and gravity 9.8 m/s2. Euler turbomachine theoretical head is 44.",
          "Euler turbomachine theoretical head is 30",
          "euler_turbomachine_theoretical_head_and_repair",
        ],
        [
          "A high-head Pelton impulse waterwheel has momentum flux factor 0.75 and bucket deflection speed 32 m/s. Pelton wheel shaft power is 35.",
          "Pelton wheel shaft power is 24",
          "pelton_wheel_shaft_power_and_repair",
        ],
        [
          "A Francis-style Thoma hydro-turbine runner has available net positive suction head 9 m and net turbine head 60 m. Thoma cavitation parameter is 0.28.",
          "Thoma cavitation parameter is 0.15",
          "thoma_cavitation_parameter_and_repair",
        ],
        [
          "A variable-speed Affinity centrifugal coolant pump has baseline shaft power 16 kW and impeller speed ratio 1.5. Affinity scaled pump power is 76.",
          "Affinity scaled pump power is 54",
          "affinity_scaled_pump_power_and_repair",
        ],
        [
          "An inviscid Kutta-Joukowsky lifting airfoil vortex has freestream air density 1.2 kg/m3, flight speed 50 m/s, and bound circulation 8 m2/s. Kutta-Joukowsky lift per span is 640.",
          "Kutta-Joukowsky lift per span is 480",
          "kutta_joukowsky_lift_per_span_and_repair",
        ],
        [
          "An ideal Betz horizontal-axis wind rotor has Betz coefficient 0.59, half-density-area-kilowatt factor 0.2, and cubed wind speed 1000 m3/s3. Betz wind power limit is 165.",
          "Betz wind power limit is 118",
          "betz_wind_power_limit_and_repair",
        ],
        [
          "A Brownian Stokes-Einstein colloidal nanoparticle suspension has thermal energy numerator 24 and six-pi-viscosity-radius denominator 8. Stokes-Einstein particle diffusivity is 6.8.",
          "Stokes-Einstein particle diffusivity is 3",
          "stokes_einstein_particle_diffusivity_and_repair",
        ],
        [
          "A vertical Souders-Brown vapor-liquid separator drum has Souders-Brown K factor 0.12 m/s and root liquid-vapor density ratio 25. Souders-Brown allowable vapor speed is 4.8.",
          "Souders-Brown allowable vapor speed is 3",
          "souders_brown_allowable_vapor_speed_and_repair",
        ],
      ];
      const [passage, fix, fam] = W311_316_SFT[kind - 568];
      const eng = new EpistemicComprehensionEngine();
      const r1 = await eng.ingest(passage, { isKnownSymbol: () => true });
      const r2 = await eng.tryResolveClarificationAsync(fix);
      if (r1.verdict !== "UNDERSTOOD" && r2?.report?.verdict === "UNDERSTOOD") {
        rows.push({
          turns: [
            [`Ingest and audit this spec: ${passage}`, conciseReportReply(r1)],
            [fix, r2.answer],
          ],
          family: fam,
        });
      }
    }
  }

  // Emit both the full 2-turn trajectories AND 1-turn comprehension audit trajectories (~840 total sequences!)
  const outLines = [];
  for (const r of rows) {
    outLines.push(JSON.stringify({ turns: r.turns, family: r.family }));
    outLines.push(JSON.stringify({ turns: [r.turns[0]], family: `${r.family}_1turn` }));
  }
  fs.writeFileSync(OUT_PATH, outLines.join("\n") + "\n");
  console.log(
    JSON.stringify({
      generatedSequences: outLines.length,
      twoTurnDialogues: rows.length,
      outputPath: OUT_PATH,
    }),
  );
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
