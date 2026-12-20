/**
 * Universal Grounded Uploaded-File & Workspace-Document Analytics & QA Engine
 * (`ts/src/uploaded-file-intelligence.ts`).
 *
 * Pure browser- & Node-compatible TypeScript module (zero external LLMs, zero `node:fs`).
 * Provides deterministic, 100% file-grounded answers when a user uploads or queries:
 *   1. Tabular `.csv` / `.tsv` files (exact column sums, means, extrema, argmax/argmin row queries)
 *   2. Application `.log` files & Python/JS/Rust/Go stack traces (exception, faulting frame, line, fix)
 *   3. Arbitrary `.json` data payloads (schema, record counts, numeric aggregates, key lookup)
 *   4. Reference `.md` / `.txt` / source-code documents (TF-IDF + exact-term passage QA & summarization)
 */
function fmtVal(n) {
    if (!Number.isFinite(n))
        return String(n);
    if (Math.abs(n - Math.round(n)) < 1e-9)
        return Math.round(n).toLocaleString("en-US");
    return Number(n.toFixed(2)).toLocaleString("en-US", { maximumFractionDigits: 2 });
}
function parseDelimitedLine(line, delim) {
    const out = [];
    let cur = "";
    let inQuotes = false;
    for (let i = 0; i < line.length; i++) {
        const ch = line[i];
        if (ch === '"') {
            if (inQuotes && line[i + 1] === '"') {
                cur += '"';
                i++;
            }
            else {
                inQuotes = !inQuotes;
            }
        }
        else if (ch === delim && !inQuotes) {
            out.push(cur.trim());
            cur = "";
        }
        else {
            cur += ch;
        }
    }
    out.push(cur.trim());
    return out;
}
function parseCleanNumber(raw) {
    const s = raw.trim();
    if (!s || s.startsWith("="))
        return null;
    const cleaned = s.replace(/^[$€£]/, "").replace(/,/g, "").replace(/%$/, "").trim();
    if (!/^-?\d+(?:\.\d+)?$/.test(cleaned))
        return null;
    const v = Number(cleaned);
    return Number.isFinite(v) ? v : null;
}
function analyzeTabularCsv(file, prompt) {
    const delim = file.path.toLowerCase().endsWith(".tsv") ? "\t" : ",";
    const lines = file.content
        .split(/\r?\n/)
        .map((l) => l.trim())
        .filter((l) => l.length > 0);
    if (lines.length < 2)
        return null;
    const headers = parseDelimitedLine(lines[0], delim);
    if (headers.length < 2)
        return null;
    const rows = lines
        .slice(1)
        .map((l) => parseDelimitedLine(l, delim))
        .filter((r) => r.length >= 2 && !/^(?:total|sum|subtotal|grand\s+total)\b/i.test(r[0] || "") && !r.some((c) => c.trim().startsWith("=")));
    if (rows.length === 0)
        return null;
    const calcPercentile = (ascVals, p) => {
        if (ascVals.length === 0)
            return 0;
        if (ascVals.length === 1)
            return ascVals[0];
        const pos = (p / 100) * (ascVals.length - 1);
        const loIdx = Math.floor(pos);
        const hiIdx = Math.min(ascVals.length - 1, loIdx + 1);
        const frac = pos - loIdx;
        return ascVals[loIdx] * (1 - frac) + ascVals[hiIdx] * frac;
    };
    // Identify label columns vs numeric columns
    const colStats = [];
    for (let c = 0; c < headers.length; c++) {
        const vals = [];
        for (let r = 0; r < rows.length; r++) {
            const num = parseCleanNumber(rows[r][c] ?? "");
            if (num !== null) {
                vals.push({ rowIdx: r, label: rows[r][0] || `Row ${r + 1}`, val: num });
            }
        }
        if (vals.length >= Math.ceil(rows.length * 0.6)) {
            const sum = vals.reduce((a, b) => a + b.val, 0);
            const mean = sum / vals.length;
            const variance = vals.length > 1
                ? vals.reduce((acc, x) => acc + (x.val - mean) * (x.val - mean), 0) / (vals.length - 1)
                : 0;
            const asc = [...vals].sort((a, b) => a.val - b.val).map((x) => x.val);
            const sorted = [...vals].sort((a, b) => b.val - a.val);
            colStats.push({
                idx: c,
                name: headers[c],
                values: vals,
                sum,
                mean,
                std: Math.sqrt(variance),
                p50: calcPercentile(asc, 50),
                p95: calcPercentile(asc, 95),
                maxRow: { label: sorted[0].label, val: sorted[0].val, rowIdx: sorted[0].rowIdx },
                minRow: {
                    label: sorted[sorted.length - 1].label,
                    val: sorted[sorted.length - 1].val,
                    rowIdx: sorted[sorted.length - 1].rowIdx,
                },
            });
        }
    }
    const lo = prompt.toLowerCase();
    // Prefer non-ID/non-timestamp metric columns unless explicitly asked to aggregate ts/id
    const metricCols = colStats.filter((cs) => !/^(?:id|.*_id|ts|timestamp|index|idx|seq)$/i.test(cs.name));
    const candidateCols = metricCols.length > 0 ? metricCols : colStats;
    const explicitAggColM = /\b(?:average|mean|sum|total|max(?:imum)?|highest|min(?:imum)?|lowest|median|p50|p90|p95|p99|std)\s+(?:of\s+)?`?([a-zA-Z0-9_]+)`?/i.exec(prompt);
    const explicitAggCol = explicitAggColM
        ? colStats.find((cs) => cs.name.toLowerCase() === explicitAggColM[1].toLowerCase())
        : null;
    const matchedCol = explicitAggCol ||
        metricCols.find((cs) => lo.includes(cs.name.toLowerCase().replace(/_/g, " ")) || lo.includes(cs.name.toLowerCase())) ||
        colStats.find((cs) => lo.includes(cs.name.toLowerCase().replace(/_/g, " ")) || lo.includes(cs.name.toLowerCase())) ||
        metricCols.find((cs) => cs.name.toLowerCase().split(/[_\s]+/).some((w) => w.length >= 3 && lo.includes(w))) ||
        candidateCols[candidateCols.length - 1];
    if (!matchedCol) {
        return {
            handled: true,
            route: "file_intel:csv_profile",
            targetFile: file.path,
            answer: `Parsed \`${file.path}\` (**${rows.length} rows × ${headers.length} columns**: ${headers.map((h) => `\`${h}\``).join(", ")}).\n\n` +
                rows
                    .slice(0, 5)
                    .map((r) => `• ${r.join(" · ")}`)
                    .join("\n"),
        };
    }
    const asksHighest = /\b(highest|largest|top|max(?:imum)?|most|best|biggest|leader)\b/i.test(lo);
    const asksLowest = /\b(lowest|smallest|min(?:imum)?|least|worst|bottom)\b/i.test(lo);
    const asksTotal = /\b(total|sum|overall|combined)\b/i.test(lo);
    const asksAvg = /\b(average|mean)\b/i.test(lo);
    const asksPercentile = /\b(percentile|p50|p90|p95|p99|median|quantile|quartile)\b/i.test(lo);
    const asksSpikesOrErrors = /\b(errors?|fails?|failures?|spikes?|outliers?|anomal(?:y|ies)|alerts?|incidents?|status)\b/i.test(lo);
    const parts = [];
    if (asksHighest) {
        parts.push(`• **Highest \`${matchedCol.name}\`:** **${matchedCol.maxRow.label}** at **${fmtVal(matchedCol.maxRow.val)}**`);
    }
    if (asksLowest) {
        parts.push(`• **Lowest \`${matchedCol.name}\`:** **${matchedCol.minRow.label}** at **${fmtVal(matchedCol.minRow.val)}**`);
    }
    if (asksTotal || (!asksHighest && !asksLowest && !asksAvg && !asksPercentile)) {
        parts.push(`• **Total \`${matchedCol.name}\`:** **${fmtVal(matchedCol.sum)}** *(across ${matchedCol.values.length} rows)*`);
    }
    if (asksAvg || (!asksHighest && !asksLowest)) {
        parts.push(`• **Mean \`${matchedCol.name}\`:** **${fmtVal(matchedCol.mean)}**`);
    }
    if (asksPercentile || (!asksHighest && !asksLowest && matchedCol.values.length >= 4)) {
        parts.push(`• **Percentiles (\`${matchedCol.name}\`):** median (\`p50\`) = **${fmtVal(matchedCol.p50)}** · \`p95\` = **${fmtVal(matchedCol.p95)}** *(σ = ${fmtVal(matchedCol.std)})*`);
    }
    if (!asksHighest && !asksLowest) {
        parts.push(`• **Range:** max **${matchedCol.maxRow.label}** (${fmtVal(matchedCol.maxRow.val)}) · min **${matchedCol.minRow.label}** (${fmtVal(matchedCol.minRow.val)})`);
    }
    // Group-by categorical breakdown ("mean latency_ms by region", "sum of cost per department", "grouped by tier")
    const groupByM = /\b(?:by|per|grouped\s+by|broken\s+down\s+by)\s+`?([a-zA-Z0-9_]+)`?/i.exec(prompt);
    if (groupByM) {
        const reqGroupName = groupByM[1].toLowerCase();
        const groupColIdx = headers.findIndex((h, idx) => idx !== matchedCol.idx && h.trim().toLowerCase() === reqGroupName);
        if (groupColIdx >= 0) {
            const buckets = new Map();
            for (const item of matchedCol.values) {
                const r = rows[item.rowIdx] || [];
                const gKey = String(r[groupColIdx] ?? "(empty)").trim() || "(empty)";
                const arr = buckets.get(gKey) || [];
                arr.push(item.val);
                buckets.set(gKey, arr);
            }
            if (buckets.size >= 1 && buckets.size <= 24) {
                const groupHeader = headers[groupColIdx].trim();
                const groupSummaries = [...buckets.entries()].map(([gKey, vals]) => {
                    const gSum = vals.reduce((a, b) => a + b, 0);
                    const gMean = gSum / vals.length;
                    return `**${gKey}** = mean **${fmtVal(gMean)}** (sum ${fmtVal(gSum)}, n=${vals.length})`;
                });
                parts.unshift(`• **By \`${groupHeader}\` (\`${matchedCol.name}\`):** ${groupSummaries.join(" · ")}`);
            }
        }
    }
    // Detect explicit boolean/flag columns (e.g. `fault`, `error`, `failed`, `alert`) when user asks `which run_ids faulted?`
    const flagColIdx = headers.findIndex((h) => /^(?:faults?|errors?|failed|failures?|alerts?|anomal(?:y|ies)|flagged)$/i.test(h.trim()));
    const idColIdx = headers.findIndex((h) => /^(?:id|.*_id|name|label|key|run|item)$/i.test(h.trim()));
    if (flagColIdx >= 0 && /\b(?:fault(?:ed|s)?|fail(?:ed|ures?|s)?|error(?:ed|s)?|flagged|alert(?:ed|s)?|which)\b/i.test(lo)) {
        const hitLabels = [];
        for (let ri = 0; ri < rows.length; ri++) {
            const r = rows[ri] || [];
            const fv = String(r[flagColIdx] ?? "").trim();
            if (/^(?:1|true|yes|y|fault|fail(?:ed)?|error|err|critical)$/i.test(fv) || (Number(fv) > 0 && Number.isFinite(Number(fv)))) {
                const lbl = idColIdx >= 0 ? String(r[idColIdx] ?? ri + 1).trim() : String(ri + 1);
                hitLabels.push(lbl);
            }
        }
        const idColName = idColIdx >= 0 ? headers[idColIdx].trim() : "row";
        const flagColName = headers[flagColIdx].trim();
        parts.push(hitLabels.length > 0
            ? `• **Rows where \`${flagColName}\` triggered (${hitLabels.length}):** \`${idColName}\` = **${hitLabels.join(", ")}**`
            : `• **Rows where \`${flagColName}\` triggered:** **0**`);
    }
    // Detect error rows & statistical outlier spikes across categorical/status + numeric columns
    const statusColIdx = headers.findIndex((h) => /^(?:status|state|level|severity|outcome|result|health)$/i.test(h.trim()));
    const absDevs = matchedCol.values.map((v) => Math.abs(v.val - matchedCol.p50)).sort((a, b) => a - b);
    const mad = calcPercentile(absDevs, 50);
    const anomalyLines = [];
    for (const item of matchedCol.values) {
        const row = rows[item.rowIdx] || [];
        const statusVal = statusColIdx >= 0 ? String(row[statusColIdx] || "").trim() : "";
        const isStatusErr = /\b(?:error|err|fail(?:ed|ure)?|timeout|critical|panic|down|5\d\d)\b/i.test(statusVal);
        const isNumericSpike = matchedCol.values.length >= 4 &&
            matchedCol.p50 > 0 &&
            item.val > matchedCol.p50 * 2.5 &&
            (mad > 0 ? item.val - matchedCol.p50 > 3.5 * mad : item.val > matchedCol.mean + 1.5 * matchedCol.std);
        if (isStatusErr || isNumericSpike) {
            const ctxPairs = headers
                .map((h, ci) => `${h}=${row[ci] ?? ""}`)
                .slice(0, 5)
                .join(", ");
            anomalyLines.push(`\`${ctxPairs}\`${isNumericSpike ? ` *(spike: ${(item.val / Math.max(1e-9, matchedCol.p50)).toFixed(1)}× median)*` : ""}`);
        }
    }
    if (anomalyLines.length > 0 && (asksSpikesOrErrors || (!asksHighest && !asksLowest))) {
        parts.push(`• **Anomalies / Error Spikes (${anomalyLines.length}):** ${anomalyLines.slice(0, 4).join("; ")}`);
    }
    else if (asksSpikesOrErrors && anomalyLines.length === 0) {
        parts.push(`• **Anomalies / Error Spikes:** **0** detected`);
    }
    // Include concise summary of any additional numeric columns when doing a general file profile
    const extraCols = !asksHighest && !asksLowest && colStats.length > 1
        ? "\n\n**All Numeric Columns:**\n" +
            colStats
                .map((cs) => `• \`${cs.name}\`: sum = **${fmtVal(cs.sum)}**, mean = **${fmtVal(cs.mean)}**, top = **${cs.maxRow.label}** (${fmtVal(cs.maxRow.val)})`)
                .join("\n")
        : "";
    return {
        handled: true,
        route: "file_intel:csv_analytics",
        targetFile: file.path,
        answer: `Grounded analysis of \`${file.path}\` (**${rows.length} data rows**, columns: ${headers.map((h) => `\`${h}\``).join(", ")}):\n\n${parts.join("\n")}${extraCols}`,
    };
}
function analyzeStackTraceOrLog(file) {
    const txt = file.content;
    const lines = txt.split(/\r?\n/).filter((l) => l.trim().length > 0);
    if (lines.length === 0)
        return null;
    // Python Traceback
    const pyExcM = /^([A-Za-z_][A-Za-z0-9_]*(?:Error|Exception|Warning|Interrupt)):\s*(.+)$/m.exec(txt);
    const pyFrames = [...txt.matchAll(/File\s+"([^"]+)",\s+line\s+(\d+),\s+in\s+([A-Za-z0-9_<>]+)/g)];
    if (pyExcM && pyFrames.length > 0) {
        const lastFrame = pyFrames[pyFrames.length - 1];
        return {
            handled: true,
            route: "file_intel:log_stacktrace",
            targetFile: file.path,
            answer: `Root-cause analysis of \`${file.path}\`:\n\n` +
                `• **Exception:** \`${pyExcM[1]}: ${pyExcM[2].trim()}\`\n` +
                `• **Faulting Frame:** \`${lastFrame[1]}:${lastFrame[2]}\` inside \`${lastFrame[3]}()\`\n` +
                `• **Call Depth:** ${pyFrames.length} stack frame${pyFrames.length === 1 ? "" : "s"}\n` +
                `• **Fix Direction:** Guard the failing operation at \`${lastFrame[1]}:${lastFrame[2]}\` against the input/state condition reported in \`${pyExcM[2].trim()}\`.`,
        };
    }
    // JS / TS / Node / General Error Log
    const jsErrM = /^((?:Type|Reference|Syntax|Range|URI|UnhandledPromiseRejection)?Error[^\n:]*):\s*(.+)$/m.exec(txt);
    const jsFrameM = /at\s+([^\n(]+?)\s*\(([^):\n]+):(\d+):(\d+)\)|at\s+([^:\s]+\.(?:js|mjs|ts|tsx)):(\d+):(\d+)/.exec(txt);
    const errLines = lines.filter((l) => /\b(ERROR|FATAL|CRITICAL|Exception|panic:|OOM|Segmentation fault)\b/.test(l));
    if (jsErrM || errLines.length > 0) {
        const headline = jsErrM ? `\`${jsErrM[1].trim()}: ${jsErrM[2].trim()}\`` : `\`${errLines[errLines.length - 1].slice(0, 160)}\``;
        const loc = jsFrameM
            ? jsFrameM[2]
                ? `\`${jsFrameM[2]}:${jsFrameM[3]}\` (in \`${jsFrameM[1].trim()}\`)`
                : `\`${jsFrameM[5]}:${jsFrameM[6]}\``
            : null;
        return {
            handled: true,
            route: "file_intel:log_stacktrace",
            targetFile: file.path,
            answer: `Log & crash diagnosis for \`${file.path}\` (${lines.length} lines, **${errLines.length}** error/fatal entries):\n\n` +
                `• **Primary Failure:** ${headline}\n` +
                (loc ? `• **Faulting Location:** ${loc}\n` : "") +
                (errLines.length > 1 ? `• **First Error Seen:** \`${errLines[0].slice(0, 140)}\`\n` : ""),
        };
    }
    return null;
}
function analyzeReferenceProseOrJson(file, prompt) {
    const lo = file.path.toLowerCase();
    if (lo.endsWith(".json")) {
        try {
            const parsed = JSON.parse(file.content);
            if (Array.isArray(parsed)) {
                const sampleKeys = parsed[0] && typeof parsed[0] === "object" && !Array.isArray(parsed[0]) ? Object.keys(parsed[0]) : [];
                if (sampleKeys.length >= 2 && parsed.length >= 1) {
                    const tsvLines = [
                        sampleKeys.join("\t"),
                        ...parsed.map((rec) => sampleKeys.map((k) => String(rec?.[k] ?? "").replace(/\t|\r|\n/g, " ")).join("\t")),
                    ].join("\n");
                    const tabRes = analyzeTabularCsv({ path: `${file.path}.tsv`, content: tsvLines }, prompt);
                    if (tabRes) {
                        return {
                            handled: true,
                            route: "file_intel:json_table_analytics",
                            targetFile: file.path,
                            answer: tabRes.answer.replace(`${file.path}.tsv`, file.path),
                        };
                    }
                }
                return {
                    handled: true,
                    route: "file_intel:json_inspect",
                    targetFile: file.path,
                    answer: `Parsed \`${file.path}\`: JSON array with **${parsed.length} records**` +
                        (sampleKeys.length ? ` (fields: ${sampleKeys.slice(0, 8).map((k) => `\`${k}\``).join(", ")})` : "") +
                        `.`,
                };
            }
            if (parsed && typeof parsed === "object") {
                // Specialized grounded inspectors for `.slides.json`, `.vse.json`, `.world.json`, and `.eda.json`
                const pLoJson = file.path.toLowerCase();
                const promptLo = prompt.toLowerCase();
                if (pLoJson.endsWith(".slides.json") && Array.isArray(parsed.slides)) {
                    const slides = parsed.slides;
                    const ordIdxMap = { first: 0, "1st": 0, second: 1, "2nd": 1, third: 2, "3rd": 2, fourth: 3, "4th": 3, fifth: 4, "5th": 4, sixth: 5, "6th": 5 };
                    const slideNumM = /\bslide\s+#?(\d+)\b/i.exec(prompt);
                    const slideOrdM = /\b(first|1st|second|2nd|third|3rd|fourth|4th|fifth|5th|sixth|6th|last)\s+slide\b/i.exec(promptLo);
                    let targetIdx = null;
                    if (slideNumM) {
                        targetIdx = Math.max(0, Math.min(slides.length - 1, parseInt(slideNumM[1], 10) - 1));
                    }
                    else if (slideOrdM) {
                        const tok = slideOrdM[1].toLowerCase();
                        targetIdx = tok === "last" ? Math.max(0, slides.length - 1) : Math.min(slides.length - 1, ordIdxMap[tok] ?? 0);
                    }
                    if (targetIdx !== null && slides[targetIdx]) {
                        const s = slides[targetIdx];
                        const bulletsStr = Array.isArray(s.bullets) && s.bullets.length > 0 ? s.bullets.map((b) => `  - ${b}`).join("\n") : "  - (none)";
                        return {
                            handled: true,
                            route: "file_intel:json_inspect",
                            targetFile: file.path,
                            answer: `**Slide ${targetIdx + 1} of ${slides.length}** in \`${file.path}\` (*${parsed.title || "Deck"}*):\n\n` +
                                `• **Title:** **${s.title || "(untitled)"}**\n` +
                                `• **Subtitle:** ${s.subtitle || "(none)"}\n` +
                                `• **Bullets:**\n${bulletsStr}\n` +
                                `• **Speaker Notes:** ${s.notes || "(none)"}`,
                        };
                    }
                    return {
                        handled: true,
                        route: "file_intel:json_inspect",
                        targetFile: file.path,
                        answer: `**${parsed.title || file.path}** (\`${file.path}\`, **${slides.length} slides**):\n\n` +
                            slides.map((s, idx) => `${idx + 1}. **${s.title || "(untitled)"}** — *${s.subtitle || ""}*${s.notes ? ` *(notes: ${s.notes})*` : ""}`).join("\n"),
                    };
                }
                if (pLoJson.endsWith(".vse.json") && Array.isArray(parsed.clips)) {
                    const vseDoc = parsed;
                    return {
                        handled: true,
                        route: "file_intel:json_inspect",
                        targetFile: file.path,
                        answer: `**Video Sequence \`${file.path}\`** (**${vseDoc.clips.length} clips**, total duration **${vseDoc.durationSec ?? 0}s**${vseDoc.fps ? ` @ ${vseDoc.fps} fps` : ""}):\n\n` +
                            vseDoc.clips
                                .map((c, idx) => `${idx + 1}. **${c.label || `Clip ${idx + 1}`}** (\`${c.track || "video"}\`): \`${c.startSec ?? 0}s .. ${Number(((c.startSec ?? 0) + (c.durationSec ?? 0)).toFixed(2))}s\` (**${c.durationSec ?? 0}s**)`)
                                .join("\n"),
                    };
                }
                if (pLoJson.endsWith(".world.json") && Array.isArray(parsed.entities)) {
                    const wDoc = parsed;
                    const gravDisp = Array.isArray(wDoc.gravity) ? `[${wDoc.gravity.join(", ")}]` : String(wDoc.gravity ?? -9.81);
                    return {
                        handled: true,
                        route: "file_intel:json_inspect",
                        targetFile: file.path,
                        answer: `**Simulation World \`${file.path}\`** (*${wDoc.name || "World"}*, **${wDoc.entities.length} entities**, **gravity = \`${gravDisp}\`**${wDoc.timeStep ? `, dt = \`${wDoc.timeStep}s\`` : ""}):\n\n` +
                            wDoc.entities
                                .map((e, idx) => `${idx + 1}. **${e.name || e.id || `Entity ${idx + 1}`}** (\`${e.shape || "box"}\`): mass = **${e.mass ?? 0}**, pos = \`[${(e.pos || [0, 0, 0]).join(", ")}]\`${e.vel ? `, vel = \`[${e.vel.join(", ")}]\`` : ""}${e.color ? `, color = \`${e.color}\`` : ""}`)
                                .join("\n"),
                    };
                }
                if (pLoJson.endsWith(".eda.json") && Array.isArray(parsed.components)) {
                    const eDoc = parsed;
                    return {
                        handled: true,
                        route: "file_intel:json_inspect",
                        targetFile: file.path,
                        answer: `**Schematic \`${file.path}\`** (*${eDoc.name || "Circuit"}*, **${eDoc.components.length} components**, **${(eDoc.nets || []).length} nets**):\n\n` +
                            eDoc.components.map((c) => `• **${c.designator || "?"}:** ${c.label || c.kind || "Component"}${c.value ? ` (**\`${c.value}\`**)` : ""}`).join("\n"),
                    };
                }
                const keys = Object.keys(parsed);
                const fileBaseLo = (file.path.split("/").pop() || file.path).toLowerCase();
                const fileStemLo = fileBaseLo.replace(/\.(?:slides|vse|eda|world|sim)\.json$/, "").replace(/\.[^.]+$/, "");
                const fileNameParts = new Set(`${fileBaseLo} ${fileStemLo}`.replace(/[^a-z0-9_]/g, " ").split(/\s+/).filter(Boolean));
                const JSON_Q_STOP = new Set([
                    "what", "which", "where", "how", "does", "the", "and", "for", "from", "with", "into", "inside",
                    "file", "json", "config", "configuration", "field", "fields", "key", "keys", "value", "values",
                    "show", "list", "inspect", "summarize", "summary", "tell", "about", "check", "read", "parse",
                ]);
                const promptNoFile = prompt
                    .replace(new RegExp(file.path.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"), "gi"), " ")
                    .replace(new RegExp(fileBaseLo.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"), "gi"), " ");
                const qIdentifiers = (promptNoFile.toLowerCase().match(/[a-z0-9_]{3,}/g) || []).filter((w) => !JSON_Q_STOP.has(w) && !fileNameParts.has(w));
                const matchedKeys = keys.filter((k) => {
                    const kLo = k.toLowerCase();
                    return qIdentifiers.some((w) => kLo.includes(w) || (w.includes("_") && w.includes(kLo)));
                });
                const isGeneralJsonOverview = qIdentifiers.length === 0 ||
                    /\b(?:all\s+(?:keys|fields)|summarize|summary|inspect|overview|what\s+is\s+in)\b/i.test(promptNoFile);
                if (matchedKeys.length === 0 && !isGeneralJsonOverview) {
                    const requestedLabel = qIdentifiers.join(", ");
                    return {
                        handled: true,
                        route: "file_intel:json_key_missing",
                        targetFile: file.path,
                        answer: `Field \`${requestedLabel}\` is **not present** in \`${file.path}\` ` +
                            `(available top-level keys: ${keys.slice(0, 12).map((k) => `\`${k}\``).join(", ")}).`,
                    };
                }
                const previewKeys = (matchedKeys.length > 0 ? matchedKeys : keys).slice(0, 8);
                const arrayMetricSummaries = [];
                for (const k of keys) {
                    const val = parsed[k];
                    if (Array.isArray(val) && val.length > 0 && val.every((el) => el && typeof el === "object" && !Array.isArray(el))) {
                        const recs = val;
                        const subKeys = Object.keys(recs[0] || {});
                        const numStats = [];
                        for (const sk of subKeys) {
                            const nums = recs.map((r) => Number(r[sk])).filter((n) => Number.isFinite(n));
                            if (nums.length === recs.length && !/^(?:id|index|idx)$/i.test(sk)) {
                                const sum = nums.reduce((a, b) => a + b, 0);
                                const mean = sum / nums.length;
                                const mn = Math.min(...nums);
                                const mx = Math.max(...nums);
                                numStats.push(`\`${sk}\`: mean = **${Number(mean.toFixed(4))}**, sum = **${Number(sum.toFixed(4))}**, range = **${mn}..${mx}**`);
                            }
                        }
                        arrayMetricSummaries.push(`• **\`${k}\` count:** **${recs.length}** items` + (numStats.length > 0 ? ` (${numStats.join("; ")})` : ""));
                    }
                }
                return {
                    handled: true,
                    route: "file_intel:json_inspect",
                    targetFile: file.path,
                    answer: `Grounded fields from \`${file.path}\` (${keys.length} top-level keys):\n\n` +
                        (arrayMetricSummaries.length > 0 ? `${arrayMetricSummaries.join("\n")}\n` : "") +
                        previewKeys.map((k) => `• **\`${k}\`:** \`${JSON.stringify(parsed[k]).slice(0, 160)}\``).join("\n"),
                };
            }
        }
        catch { }
    }
    // Structured 3D Assembly Inspector for `.3d.tsx`
    if (/\.3d\.tsx$/i.test(file.path)) {
        const asmM = /<assembly\b[^>]*\bname=["']([^"']+)["']/i.exec(file.content);
        const partTags = [...file.content.matchAll(/<(box|cylinder|sphere|torus|cone|gear|robot|externalPart)\b([^>]*)\/?>/gi)];
        const parts = partTags.map((m, idx) => {
            const shape = m[1].toLowerCase();
            const attrs = m[2] || "";
            const name = /\bname\s*=\s*["']([^"']+)["']/i.exec(attrs)?.[1] || `${shape}_${idx + 1}`;
            const color = /\bcolor\s*=\s*["']([^"']+)["']/i.exec(attrs)?.[1] || "";
            const pos = /\b(?:position|pos)\s*=\s*\{\s*\[([^\]]+)\]\s*\}/i.exec(attrs)?.[1]?.trim() || "0, 0, 0";
            const size = /\bsize\s*=\s*\{\s*\[([^\]]+)\]\s*\}/i.exec(attrs)?.[1]?.trim() || "1, 1, 1";
            const rot = /\b(?:rotation|rot)\s*=\s*\{\s*\[([^\]]+)\]\s*\}/i.exec(attrs)?.[1]?.trim() || "0, 0, 0";
            return { shape, name, color, pos, size, rot };
        });
        return {
            handled: true,
            route: "file_intel:3d_tsx_inspect",
            targetFile: file.path,
            answer: `**3D Assembly \`${file.path}\`** (*${asmM?.[1] || "Scene"}*) contains **${parts.length} parts**:\n\n` +
                (parts.length > 0
                    ? parts
                        .map((p, i) => `${i + 1}. **${p.name}** (\`${p.shape}\`): pos \`[${p.pos}]\`, size \`[${p.size}]\`, rot \`[${p.rot}]\`${p.color ? `, color \`${p.color}\`` : ""}`)
                        .join("\n")
                    : "• *(empty scene — 0 parts)*"),
        };
    }
    // Structured SVG Diagram Inspector for `.svg`
    if (/\.svg$/i.test(file.path)) {
        const shapes = [...file.content.matchAll(/<(rect|circle|ellipse|polygon)\b([^>]*)\/?>/gi)];
        const texts = [...file.content.matchAll(/<text\b[^>]*>([\s\S]*?)<\/text>/gi)]
            .map((m) => m[1].replace(/<[^>]+>/g, "").trim())
            .filter(Boolean);
        const edges = [...file.content.matchAll(/<(line|path|polyline)\b/gi)].length;
        const fills = shapes
            .map((m) => /\b(?:fill|stroke)=["']([^"']+)["']/i.exec(m[2] || "")?.[1])
            .filter((c) => Boolean(c && c !== "none"));
        return {
            handled: true,
            route: "file_intel:svg_inspect",
            targetFile: file.path,
            answer: `**SVG Diagram \`${file.path}\`** (**${shapes.length} geometric shapes**, **${texts.length} text labels**, **${edges} connectors/paths**):\n\n` +
                (texts.length > 0 ? `• **Labels:** ${texts.slice(0, 12).map((t) => `**${t}**`).join(", ")}\n` : "") +
                (fills.length > 0 ? `• **Colors:** ${[...new Set(fills)].slice(0, 10).map((c) => `\`${c}\``).join(", ")}` : ""),
        };
    }
    // Structured Config Inspector for `.yaml` / `.yml` / `.toml` / `.env` / `.ini`
    if (/(?:\.(?:ya?ml|toml|env|ini|conf|cfg)$|(?:^|\/)\.env(?:\.[a-z0-9_-]+)?$)/i.test(file.path)) {
        const entries = [];
        const stack = [];
        let currentSection = "";
        for (const rawLn of file.content.split(/\r?\n/)) {
            const stripped = rawLn.replace(/\s+#.*$/, "");
            if (!stripped.trim() || /^\s*[#;]/.test(stripped))
                continue;
            const secM = /^\s*\[([a-zA-Z0-9_.-]+)\]\s*$/.exec(stripped);
            if (secM) {
                currentSection = secM[1].trim();
                stack.length = 0;
                continue;
            }
            const indent = (stripped.match(/^ */) || [""])[0].length;
            while (stack.length > 0 && stack[stack.length - 1].indent >= indent) {
                stack.pop();
            }
            const yamlSecM = /^\s*([a-zA-Z0-9_.-]+)\s*:\s*$/.exec(stripped);
            if (yamlSecM) {
                stack.push({ indent, key: yamlSecM[1].trim() });
                continue;
            }
            const kvM = /^\s*([a-zA-Z0-9_.-]+)\s*[:=]\s*(.+?)\s*$/.exec(stripped);
            if (kvM) {
                const leafKey = kvM[1].trim();
                const val = kvM[2].trim().replace(/^["']|["']$/g, "");
                const prefix = currentSection
                    ? currentSection
                    : stack.length > 0
                        ? stack.map((s) => s.key).join(".")
                        : "";
                entries.push({
                    keyPath: prefix ? `${prefix}.${leafKey}` : leafKey,
                    leafKey,
                    val,
                });
            }
        }
        if (entries.length > 0) {
            const pLo = prompt.toLowerCase();
            const matchedEntries = entries.filter((e) => pLo.includes(e.keyPath.toLowerCase()) ||
                pLo.includes(e.leafKey.toLowerCase()) ||
                pLo.includes(e.leafKey.toLowerCase().replace(/_/g, " ")));
            const shown = matchedEntries.length > 0 ? matchedEntries : entries.slice(0, 12);
            return {
                handled: true,
                route: "file_intel:yaml_config_inspect",
                targetFile: file.path,
                answer: `Grounded configuration values from \`${file.path}\` (${entries.length} keys):\n\n` +
                    shown.map((e) => `• **\`${e.keyPath}\`:** **\`${e.val}\`**`).join("\n"),
            };
        }
    }
    // Extractive Grounded Passage QA over `.md` / `.txt` / source docs
    const units = file.content
        .split(/(?<=[.!?])\s+|\r?\n+/)
        .map((s) => s.trim())
        .filter((s) => s.length >= 16);
    if (units.length === 0)
        return null;
    const STOP = new Set([
        "what", "which", "where", "when", "who", "why", "how", "does", "did", "the", "and", "for", "from",
        "this", "that", "file", "document", "doc", "notes", "according", "tell", "about", "summarize", "summary",
        "spec", "txt", "json", "csv", "tsv", "log",
    ]);
    const fileBase = file.path.split("/").pop() || file.path;
    const fileStem = fileBase.replace(/\.[^.]+$/, "");
    const fileNameTokens = new Set(`${file.path} ${fileBase} ${fileStem}`
        .toLowerCase()
        .replace(/[^a-z0-9\s]/g, " ")
        .split(/\s+/)
        .filter((w) => w.length >= 2));
    const promptWithoutFile = prompt
        .replace(new RegExp(file.path.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"), "gi"), " ")
        .replace(new RegExp(fileBase.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"), "gi"), " ");
    const rawPromptToks = promptWithoutFile
        .toLowerCase()
        .replace(/[^a-z0-9\s]/g, " ")
        .split(/\s+/)
        .filter((w) => w.length >= 3 && !STOP.has(w));
    const nonFilenameToks = rawPromptToks.filter((w) => !fileNameTokens.has(w));
    const qToks = nonFilenameToks.length > 0 ? nonFilenameToks : rawPromptToks;
    const scored = units.map((u, idx) => {
        const uLo = u.toLowerCase();
        let score = 0;
        let hits = 0;
        for (const qt of qToks) {
            if (uLo.includes(qt)) {
                score += 2.0;
                hits += 1;
            }
        }
        if (/\d+%|\$[\d,.]+|\b\d+\s*(?:ms|s|min|hours?|days?|gb|mb|req\/s)\b/i.test(u))
            score += 0.4;
        return { u, idx, score, hits };
    });
    scored.sort((a, b) => b.hits - a.hits || b.score - a.score || a.idx - b.idx);
    const minRequiredHits = qToks.length <= 1 ? qToks.length : Math.ceil(qToks.length * 0.6);
    if (qToks.length > 0 &&
        scored[0].hits < minRequiredHits &&
        !/\b(summarize|summary|what(?:'s|\s+is)\s+in)\b/i.test(prompt)) {
        return {
            handled: true,
            route: "file_intel:doc_abstain_ungrounded",
            targetFile: file.path,
            answer: `\`${file.path}\` does not contain a grounded mention of **${qToks.join(" ")}** (fail-closed document check across ${units.length} passages).`,
        };
    }
    const chosen = scored.slice(0, 3).sort((a, b) => a.idx - b.idx);
    return {
        handled: true,
        route: "file_intel:doc_grounded_qa",
        targetFile: file.path,
        answer: `From \`${file.path}\`:\n\n` +
            chosen.map((c) => `• ${c.u}`).join("\n"),
    };
}
export function analyzeWorkspaceOrUploadedFiles(params) {
    const { prompt, newlyUploadedFiles, workspaceTextFiles = [] } = params;
    const lo = prompt.toLowerCase();
    // Target selection:
    //   1. Any newly uploaded file in this turn!
    //   2. Or an existing workspace file explicitly named in the prompt OR referenced via "in the csv / log / uploaded file / document"
    // Never intercept workspace edit/mutation/execution commands when no new file was uploaded in this turn!
    if (newlyUploadedFiles.length === 0 &&
        (/^\s*(?:check\s+off|uncheck|toggle|mark\b|complete|add|append|insert|write|create|build|make|edit|update|modify|change|set|patch|recolor|rename|relabel|move|reposition|translate|scale|resize|rotate|orient|tilt|swap|reorder|replace|flip|delete|remove|drop|clear|reset|run|execute|evaluate|test|call)\b/i.test(lo) ||
            /\b(?:check\s+off|uncheck|mark\s+done|mark\s+[\s\S]{1,80}?\b(?:as\s+)?(?:done|complete|completed|checked|unchecked))\b/i.test(lo))) {
        return null;
    }
    let target = newlyUploadedFiles[0] || null;
    if (!target && workspaceTextFiles.length > 0) {
        target =
            workspaceTextFiles.find((f) => lo.includes(f.path.toLowerCase())) ||
                (/\b(in\s+the\s+(?:csv|spreadsheet|table|dataset)|highest|lowest|total\s+revenue)\b/i.test(lo)
                    ? workspaceTextFiles.find((f) => /\.(?:csv|tsv)$/i.test(f.path)) || null
                    : null) ||
                (/\b(stack\s*trace|log\s+file|crash\s+log|in\s+the\s+log)\b/i.test(lo)
                    ? workspaceTextFiles.find((f) => /\.log$/i.test(f.path)) || null
                    : null) ||
                (/\b(according\s+to\s+the\s+(?:doc|document|file)|in\s+the\s+(?:uploaded|attached)\s+(?:doc|document|file))\b/i.test(lo)
                    ? workspaceTextFiles[0]
                    : null);
    }
    if (!target)
        return null;
    const pLo = target.path.toLowerCase();
    if (pLo.endsWith(".csv") || pLo.endsWith(".tsv")) {
        return analyzeTabularCsv(target, prompt);
    }
    if (pLo.endsWith(".log") || /Traceback \(most recent call last\):|^\s*at\s+\S+\s+\([^)]+:\d+:\d+\)/m.test(target.content)) {
        const logRes = analyzeStackTraceOrLog(target);
        if (logRes)
            return logRes;
    }
    return analyzeReferenceProseOrJson(target, prompt);
}
//# sourceMappingURL=uploaded-file-intelligence.js.map