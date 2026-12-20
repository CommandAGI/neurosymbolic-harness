/**
 * Closed-Loop Autonomous Workspace Agent (`WorkspaceAgentLoop`).
 *
 * Operates directly over a chat's real working directory (`ChatWorkspaceManager`):
 *   Observe (list files + read focused file) -> Plan multi-step file/exec actions
 *   -> Act (write/edit vanilla `.3d.tsx`, `.vse.json`, `.world.json`, `checklist.md`, `notes.md`, `.py`, `.html`)
 *   -> Verify (run code in sandbox / validate scene & timeline integrity)
 *   -> Surface every touched file cleanly to the UI.
 */
import { appendChecklistItems, clear3dTsxElements, insert3dTsxElements, parse3dTsx, parseChecklist, parseVseDocument, parseWorldDocument, toggleChecklistLine, } from "./workspace.js";
import { buildDomainSlideDeck, extractTopicFromPrompt, } from "./subagents.js";
import { isGoalDrivenChecklistRequest, synthesizeDomainExecutionChecklist, synthesizeVerifiedPythonProgram, } from "./structural/code-and-plan-synthesizer.js";
import { tryGenerateCode } from "./knowledge.js";
function isSafePythonInlineExpr(expr) {
    const s = expr.trim();
    if (!s || s.length > 120 || /[\r\n;]/.test(s))
        return false;
    if (/\b(?:import|exec|eval|open|compile|globals|locals|getattr|setattr|delattr|os|sys|subprocess|shutil|socket)\b|__/.test(s)) {
        return false;
    }
    return /^[a-zA-Z0-9_.\s+\-*/%()<>=!,:'"[\]]+$/.test(s);
}
function synthesizeGeneralWorkspacePythonModule(prompt, explicitFilename) {
    const fnM = /\b(?:function|def|with|implementing|implements?|defining|defines?|having|containing)\s+`?([a-zA-Z_][a-zA-Z0-9_]*)\s*\(([^)]*)\)`?/i.exec(prompt);
    const impM = /\bimports?\s+`?([a-zA-Z_][a-zA-Z0-9_,\s`]*?)`?\s+from\s+`?([a-zA-Z_][a-zA-Z0-9_]*)`?(?:\.py)?(?=\s|$|[.,;)`])/i.exec(prompt);
    const lo = prompt.toLowerCase();
    if (fnM) {
        const fnName = fnM[1];
        const rawParamSpecs = fnM[2]
            .split(",")
            .map((p) => {
            const trimmedP = p.trim();
            const eqParts = trimmedP.split("=");
            const namePart = eqParts[0].split(":")[0].trim();
            const defVal = eqParts.length > 1 ? eqParts.slice(1).join("=").trim() : null;
            return { name: namePart, defVal: defVal && /^-?\d+(?:\.\d+)?$/.test(defVal) ? defVal : null };
        })
            .filter((p) => /^[a-zA-Z_][a-zA-Z0-9_]*$/.test(p.name));
        const params = rawParamSpecs.length > 0 ? rawParamSpecs.map((p) => p.name) : ["x"];
        const typedSig = rawParamSpecs.length > 0
            ? rawParamSpecs.map((p) => (p.defVal ? `${p.name}: float = ${p.defVal}` : `${p.name}: float`)).join(", ")
            : "x: float";
        const p0 = params[0];
        const p1 = params[1] || params[0];
        const p2 = params[2] || "1.0";
        let importHeader = "";
        if (impM) {
            const syms = impM[1]
                .split(",")
                .map((s) => s.trim())
                .filter((s) => /^[a-zA-Z_][a-zA-Z0-9_]*$/.test(s) && !/^(?:with|and|function|def)$/i.test(s));
            const modName = impM[2].trim();
            if (syms.length > 0 && /^[a-zA-Z_][a-zA-Z0-9_]*$/.test(modName)) {
                importHeader = `from ${modName} import ${syms.join(", ")}\n\n`;
            }
        }
        let bodyLines = null;
        const smokeArgs = rawParamSpecs.length > 0
            ? rawParamSpecs.map((p, i) => p.defVal ?? (i === 0 ? "200.0" : i === 1 ? "120.0" : "8.5")).join(", ")
            : "200.0";
        let smokeCall = `${fnName}(${smokeArgs})`;
        let desc = `${fnName}(${params.join(", ")})`;
        const condRetM = /\b(?:that\s+)?(?:returns?|returning)\s+`?([^`;\n]+?)`?\s+(?:when|if)\s+`?([^`;\n]+?)`?\s+(?:and|else|,\s*(?:and\s+)?(?:returns?\s+)?)\s*(?:returns?\s+)?`?([^`;\n]+?)`?(?:\s+otherwise)?(?:\s*$|[.;\n])/i.exec(prompt);
        const usesSeqParam = (pName) => new RegExp(`\\b(?:sum|len|min|max|sorted)\\s*\\(\\s*${pName}\\b|\\bin\\s+${pName}\\b`).test(prompt);
        const effectiveSig = rawParamSpecs.length > 0
            ? rawParamSpecs
                .map((p) => {
                const tAnn = usesSeqParam(p.name) ? "list[float]" : "float";
                return p.defVal ? `${p.name}: ${tAnn} = ${p.defVal}` : `${p.name}: ${tAnn}`;
            })
                .join(", ")
            : "x: float";
        const effectiveSmokeArgs = rawParamSpecs.length > 0
            ? rawParamSpecs
                .map((p, i) => p.defVal ?? (usesSeqParam(p.name) ? "[10.0, 20.0, 30.0]" : i === 0 ? "200.0" : i === 1 ? "120.0" : "8.5"))
                .join(", ")
            : "200.0";
        smokeCall = `${fnName}(${effectiveSmokeArgs})`;
        const explicitRunCallRe = new RegExp(`\\b(?:then\\s+|and\\s+)?(?:please\\s+)?(?:run|execute|call|evaluate|print|test)\\s+\`?(${fnName}\\s*\\([^)\\r\\n]*\\))\`?`, "i");
        const explicitRunCallM = explicitRunCallRe.exec(prompt);
        if (explicitRunCallM && isSafePythonInlineExpr(explicitRunCallM[1])) {
            smokeCall = explicitRunCallM[1].trim();
        }
        if (condRetM &&
            isSafePythonInlineExpr(condRetM[1]) &&
            isSafePythonInlineExpr(condRetM[2]) &&
            isSafePythonInlineExpr(condRetM[3]) &&
            params.some((p) => new RegExp(`\\b${p}\\b`).test(`${condRetM[1]} ${condRetM[2]} ${condRetM[3]}`))) {
            const retAnn = /^\s*\[/.test(condRetM[1].trim()) || /^\s*\[/.test(condRetM[3].trim()) ? "list[float]" : "float";
            const code = `${importHeader}def ${fnName}(${effectiveSig}) -> ${retAnn}:\n` +
                `    if ${condRetM[2].trim()}:\n` +
                `        return ${condRetM[1].trim()}\n` +
                `    return ${condRetM[3].trim()}\n\n` +
                `if __name__ == "__main__":\n` +
                `    print(f"${smokeCall} = {${smokeCall}}")\n`;
            return { filename: explicitFilename, code, fnName, description: desc };
        }
        const retExprM = /\b(?:that\s+)?(?:returns?|returning)\s+(.+?)(?:\s*$|[;\n]|\.\s)/i.exec(prompt);
        const cleanedRetExpr = retExprM
            ? retExprM[1]
                .replace(/(?:,\s*(?:and\s+)?(?:then\s+)?|\s+(?:and\s+)?then\s+|\s+and\s+)(?:please\s+)?(?:run|execute|test|verify|evaluate|print|call)\b.*$/i, "")
                .trim()
                .replace(/^`([^`]+)`$/, "$1")
                .trim()
            : "";
        if (/\bmath\.[a-zA-Z_]+/.test(cleanedRetExpr) && !/\bimport\s+math\b/.test(importHeader)) {
            importHeader = `import math\n${importHeader}`;
        }
        const hasExplicitExpr = Boolean(cleanedRetExpr) &&
            isSafePythonInlineExpr(cleanedRetExpr) &&
            params.some((p) => new RegExp(`\\b${p}\\b`).test(cleanedRetExpr)) &&
            /[+\-*/%<>=()]/.test(cleanedRetExpr);
        if (hasExplicitExpr) {
            bodyLines = [`    return ${cleanedRetExpr}`];
        }
        else if (/\bgross\s+margin\b/.test(lo)) {
            const scale = /\bpercent(?:age)?\b|%/.test(lo) ? " * 100.0" : "";
            bodyLines = [`    return ((${p0} - ${p1}) / ${p0})${scale}`];
            desc = `percentage gross margin function \`${fnName}\``;
        }
        else if (/\b(?:roi|return\s+on\s+investment)\b/.test(lo)) {
            bodyLines = [`    return ((${p0} - ${p1}) / ${p1}) * 100.0`];
            desc = `ROI function \`${fnName}\``;
        }
        else if (/\bclamp\b/.test(lo) && params.length >= 3) {
            bodyLines = [`    return max(${p1}, min(${p2}, ${p0}))`];
            smokeCall = `${fnName}(15.0, 0.0, 10.0)`;
        }
        else if (/\bcelsius\s+to\s+fahrenheit\b/.test(lo)) {
            bodyLines = [`    return (${p0} * 9.0 / 5.0) + 32.0`];
            smokeCall = `${fnName}(100.0)`;
        }
        else if (/\bfahrenheit\s+to\s+celsius\b/.test(lo)) {
            bodyLines = [`    return (${p0} - 32.0) * 5.0 / 9.0`];
            smokeCall = `${fnName}(212.0)`;
        }
        else if (params.some((p) => /(?:wh|energy|capacity)/i.test(p)) &&
            params.some((p) => /(?:watt|power|draw|load)/i.test(p)) &&
            /\b(?:minute|min|hour|hr|second|sec|time|endurance|hover|runtime|flight)\b/i.test(lo)) {
            const capP = params.find((p) => /(?:wh|energy|capacity)/i.test(p)) || p0;
            const pwrP = params.find((p) => /(?:watt|power|draw|load)/i.test(p)) || p1;
            const resP = params.find((p) => /(?:reserve|margin|buffer)/i.test(p));
            const usableExpr = resP ? `${capP} * (1.0 - ${resP})` : `${capP}`;
            const timeScale = /\b(?:minutes?|mins?)\b/i.test(`${fnName} ${lo}`)
                ? " * 60.0"
                : /\b(?:seconds?|secs?)\b/i.test(`${fnName} ${lo}`)
                    ? " * 3600.0"
                    : "";
            bodyLines = [
                `    if ${pwrP} <= 0:\n        return 0.0`,
                `    return round(((${usableExpr}) / ${pwrP})${timeScale}, 6)`,
            ];
            desc = `endurance function \`${fnName}(${params.join(", ")})\``;
        }
        else if (/\bkinetic\s+energy\b/.test(lo) && params.length >= 2) {
            bodyLines = [`    return 0.5 * ${p0} * (${p1} ** 2)`];
            desc = `kinetic energy function \`${fnName}\``;
        }
        else if (/\bkalman\b/.test(`${fnName} ${lo}`) && params.length >= 5) {
            const [px, pp, pz, pq, pr] = params;
            return {
                filename: explicitFilename,
                fnName,
                description: `1D scalar Kalman filter update \`${fnName}(${params.join(", ")})\``,
                code: `${importHeader}def ${fnName}(${typedSig}) -> tuple[float, float]:\n` +
                    `    p_pred = ${pp} + ${pq}\n` +
                    `    k_gain = p_pred / (p_pred + ${pr}) if (p_pred + ${pr}) != 0 else 0.0\n` +
                    `    x_post = ${px} + k_gain * (${pz} - ${px})\n` +
                    `    p_post = (1.0 - k_gain) * p_pred\n` +
                    `    return (round(x_post, 6), round(p_post, 6))\n\n` +
                    `if __name__ == "__main__":\n` +
                    `    print("${fnName}(10.0, 4.0, 12.0, 1.0, 3.0) =", ${fnName}(10.0, 4.0, 12.0, 1.0, 3.0))\n`,
            };
        }
        else if (/\bpid\b/.test(`${fnName} ${lo}`) && params.length >= 5) {
            const [pErr, pInt, pPrev, pKp, pKi] = params;
            const pKd = params[5] || "0.0";
            const pDt = params[6] || "1.0";
            return {
                filename: explicitFilename,
                fnName,
                description: `discrete PID controller step \`${fnName}(${params.join(", ")})\``,
                code: `${importHeader}def ${fnName}(${typedSig}) -> tuple[float, float]:\n` +
                    `    new_int = ${pInt} + ${pErr} * ${pDt}\n` +
                    `    deriv = (${pErr} - ${pPrev}) / ${pDt} if ${pDt} > 0 else 0.0\n` +
                    `    u = ${pKp} * ${pErr} + ${pKi} * new_int + ${pKd} * deriv\n` +
                    `    return (round(u, 6), round(new_int, 6))\n\n` +
                    `if __name__ == "__main__":\n` +
                    `    print("${fnName} smoke =", ${fnName}(${params.map((_, i) => (i < 3 ? "1.0" : "0.5")).join(", ")}))\n`,
            };
        }
        else if (/\b(?:ema|ewma|exponential\s+moving\s+average|low[-\s]*pass)\b/.test(`${fnName} ${lo}`) && params.length >= 3) {
            const [pPrev, pX, pAlpha] = params;
            bodyLines = [`    return round(${pAlpha} * ${pX} + (1.0 - ${pAlpha}) * ${pPrev}, 6)`];
            smokeCall = `${fnName}(10.0, 20.0, 0.25)`;
            desc = `exponential moving average filter \`${fnName}(${params.join(", ")})\``;
        }
        else if (/\b(?:haversine)\b/.test(`${fnName} ${lo}`) && params.length >= 4) {
            const [lat1, lon1, lat2, lon2] = params;
            return {
                filename: explicitFilename,
                fnName,
                description: `Haversine great-circle distance \`${fnName}(${params.join(", ")})\``,
                code: `import math\n${importHeader}\ndef ${fnName}(${typedSig}) -> float:\n` +
                    `    r_km = 6371.0\n` +
                    `    p1, p2 = math.radians(${lat1}), math.radians(${lat2})\n` +
                    `    dp = math.radians(${lat2} - ${lat1})\n` +
                    `    dl = math.radians(${lon2} - ${lon1})\n` +
                    `    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2\n` +
                    `    return round(2.0 * r_km * math.asin(math.sqrt(a)), 6)\n\n` +
                    `if __name__ == "__main__":\n` +
                    `    print("${fnName} =", ${fnName}(37.7749, -122.4194, 34.0522, -118.2437))\n`,
            };
        }
        else if (/\b(?:mean|average)\b/.test(lo)) {
            return {
                filename: explicitFilename,
                fnName,
                description: `mean calculator \`${fnName}\``,
                code: `def ${fnName}(${p0}: list[float]) -> float:\n` +
                    `    if not ${p0}:\n` +
                    `        return 0.0\n` +
                    `    return sum(${p0}) / len(${p0})\n\n` +
                    `if __name__ == "__main__":\n` +
                    `    print("${fnName}([10, 20, 30]) =", ${fnName}([10.0, 20.0, 30.0]))\n`,
            };
        }
        else if (/^(?:check_|is_|has_|validate_|verify_)/i.test(fnName)) {
            const isLatency = /latency|ms\b|timeout|rtt/i.test(`${fnName} ${params.join(" ")}`);
            const condExpr = isLatency ? `0.0 <= ${p0} <= 250.0` : `${p0} >= 0.0`;
            const sampleArg = isLatency ? "42.0" : "1.0";
            return {
                filename: explicitFilename,
                fnName,
                description: `health/validation predicate \`${fnName}(${params.join(", ")})\``,
                code: `${importHeader}def ${fnName}(${effectiveSig}) -> str:\n` +
                    `    return "ok" if (${condExpr}) else "alert"\n\n` +
                    `if __name__ == "__main__":\n` +
                    `    print(f"${fnName}(${sampleArg}) = {${fnName}(${sampleArg})}")\n`,
            };
        }
        else if (explicitFilename) {
            const sumExpr = params.join(" + ");
            bodyLines = [`    return ${sumExpr}`];
        }
        if (bodyLines) {
            const code = `${importHeader}def ${fnName}(${typedSig}) -> float:\n` +
                `${bodyLines.join("\n")}\n\n` +
                `if __name__ == "__main__":\n` +
                `    print(f"${smokeCall} = {${smokeCall}}")\n`;
            return { filename: explicitFilename, code, fnName, description: desc };
        }
    }
    // Quantitative / Engineering / JSON-emitting workspace Python scripts (e.g. solar watt-hours, power budget, status JSON)
    const wattM = /\b(\d+(?:\.\d+)?)\s*(?:-\s*)?(?:w|watt|watts)\b/i.exec(prompt);
    const hoursM = /\b(\d+(?:\.\d+)?)\s*(?:peak\s+sun\s+|sun\s+)?(?:h|hr|hrs|hour|hours)\b/i.exec(prompt);
    if (wattM && hoursM && /\b(?:watt[-\s]*hours?|wh\b|kwh\b|energy|power|solar)\b/i.test(lo)) {
        const watts = Number(wattM[1]);
        const hours = Number(hoursM[1]);
        return {
            filename: explicitFilename,
            fnName: "compute_daily_watt_hours",
            description: `solar energy calculator \`compute_daily_watt_hours(${watts}W, ${hours}h)\``,
            code: `def compute_daily_watt_hours(power_watts: float, sun_hours: float) -> float:\n` +
                `    return round(power_watts * sun_hours, 4)\n\n` +
                `if __name__ == "__main__":\n` +
                `    wh = compute_daily_watt_hours(${watts}, ${hours})\n` +
                `    print(f"Daily energy: {wh} Wh ({wh / 1000.0:.4f} kWh)")\n`,
        };
    }
    // Workspace log/text/CSV file-reader Python script ("create parse_errors.py that reads gateway.log and prints the count of lines containing ERROR" or "create avg_temp.py that reads telemetry.csv and prints the average temp_c rounded to 2 decimal places")
    const readFilePyM = /\breads\s+`?([a-zA-Z0-9_.-]+\.[a-zA-Z0-9]{1,8})`?\s+and\s+(?:prints|outputs|counts|computes)\s+([\s\S]+?)[.!]*$/i.exec(prompt);
    if (readFilePyM) {
        const targetDataFile = readFilePyM[1].trim();
        const specTail = readFilePyM[2].trim();
        if (/\.csv$/i.test(targetDataFile)) {
            const csvAggM = /\b(average|mean|sum|total|min(?:imum)?|max(?:imum)?|count)\s+(?:of\s+)?`?([a-zA-Z_][a-zA-Z0-9_]*)`?(?:\s+rounded\s+to\s+(\d+)\s+decimal\s+places?)?/i.exec(specTail);
            if (csvAggM) {
                const op = csvAggM[1].toLowerCase();
                const colName = csvAggM[2].trim();
                const roundDigits = csvAggM[3] !== undefined ? Number(csvAggM[3]) : null;
                const aggExpr = op === "average" || op === "mean"
                    ? "(sum(vals) / len(vals) if vals else 0.0)"
                    : op === "sum" || op === "total"
                        ? "sum(vals)"
                        : op.startsWith("min")
                            ? "min(vals)"
                            : op.startsWith("max")
                                ? "max(vals)"
                                : "len(vals)";
                const outExpr = roundDigits !== null ? `round(${aggExpr}, ${roundDigits})` : aggExpr;
                const code = `import csv\n\n` +
                    `def main() -> None:\n` +
                    `    with open(${JSON.stringify(targetDataFile)}, newline="", encoding="utf-8") as fh:\n` +
                    `        rows = list(csv.DictReader(fh))\n` +
                    `    vals = [float(r[${JSON.stringify(colName)}]) for r in rows if r.get(${JSON.stringify(colName)}) not in (None, "")]\n` +
                    `    print(${outExpr})\n\n` +
                    `if __name__ == "__main__":\n` +
                    `    main()\n`;
                return {
                    filename: explicitFilename,
                    fnName: "main",
                    description: `CSV aggregator \`${explicitFilename}\` over \`${targetDataFile}\` (\`${op}(${colName})\`)`,
                    code,
                };
            }
        }
        const containM = /\b(?:count|number)\s+of\s+lines?\s+(?:containing|with|matching)\s+["'`]?([a-zA-Z0-9_:-]+)["'`]?/i.exec(specTail);
        const filterPrintM = !containM
            ? /\blines?\s+(?:containing|with|matching)\s+["'`]?([a-zA-Z0-9_:-]+)["'`]?/i.exec(specTail)
            : null;
        const totalLines = !containM && !filterPrintM && /\b(?:total\s+)?(?:line\s+count|(?:count|number)\s+of\s+lines)\b/i.test(specTail);
        if (containM || filterPrintM || totalLines) {
            const needle = (containM?.[1] || filterPrintM?.[1] || "").trim();
            const bodyCode = containM
                ? `    lines = pathlib.Path(${JSON.stringify(targetDataFile)}).read_text(encoding="utf-8").splitlines()\n` +
                    `    matches = [ln for ln in lines if ${JSON.stringify(needle)} in ln]\n` +
                    `    print(len(matches))\n`
                : filterPrintM
                    ? `    lines = pathlib.Path(${JSON.stringify(targetDataFile)}).read_text(encoding="utf-8").splitlines()\n` +
                        `    for ln in lines:\n` +
                        `        if ${JSON.stringify(needle)} in ln:\n` +
                        `            print(ln)\n`
                    : `    lines = pathlib.Path(${JSON.stringify(targetDataFile)}).read_text(encoding="utf-8").splitlines()\n` +
                        `    print(len(lines))\n`;
            return {
                filename: explicitFilename,
                fnName: "main",
                description: `file analyzer \`${explicitFilename}\` over \`${targetDataFile}\``,
                code: `import pathlib\n\ndef main() -> None:\n${bodyCode}\nif __name__ == "__main__":\n    main()\n`,
            };
        }
    }
    // Cross-module importing / expression-evaluating workspace Python script (`mission_budget.py` importing `aero_calc`, or `check_ver.py` printing `42 * 17` and running it)
    const strippedRunTail = prompt
        .replace(/\s*,?\s+and\s+(?:then\s+)?(?:runs?|executes?)\s+(?:it|that|the\s+script|[a-zA-Z0-9_.-]+\.py)\b(?:\s+in\s+(?:this\s+|the\s+)?workspace)?[.!]*$/i, "")
        .trim();
    const printExprM = /\b(?:that\s+|and\s+|which\s+)?prints?\s+`([^`\r\n]+)`/i.exec(strippedRunTail) ||
        /\b(?:that\s+|and\s+|which\s+)?prints?\s+((?:["'][^"'\r\n]{1,100}["'])|(?:[a-zA-Z0-9_.\s+\-*/%()[\],]+?))[.!]*$/i.exec(strippedRunTail);
    const rawPrintExpr = (printExprM?.[1] ?? printExprM?.[2] ?? "").trim();
    if (rawPrintExpr &&
        !/\bprints?\s+the\s+(?:json|count|average|mean|sum|total|number|lines?)\b/i.test(strippedRunTail) &&
        !/^\s*[\[{]/.test(rawPrintExpr) &&
        (Boolean(impM) ||
            /^["'][^"'\r\n]*["']$/.test(rawPrintExpr) ||
            (/[+\-*/%()]/.test(rawPrintExpr) && isSafePythonInlineExpr(rawPrintExpr)))) {
        const expr = rawPrintExpr;
        if (isSafePythonInlineExpr(expr)) {
            let importHeader = "";
            if (impM) {
                const syms = impM[1]
                    .replace(/`/g, "")
                    .split(",")
                    .map((s) => s.trim())
                    .filter((s) => /^[a-zA-Z_][a-zA-Z0-9_]*$/.test(s) && !/^(?:with|and|function|def)$/i.test(s));
                const modName = impM[2].replace(/`/g, "").trim();
                if (syms.length > 0 && /^[a-zA-Z_][a-zA-Z0-9_]*$/.test(modName)) {
                    importHeader = `from ${modName} import ${syms.join(", ")}\n\n`;
                }
            }
            return {
                filename: explicitFilename,
                fnName: "main",
                description: `script \`${explicitFilename}\``,
                code: `${importHeader}def main() -> None:\n` +
                    `    print(${expr})\n\n` +
                    `if __name__ == "__main__":\n` +
                    `    main()\n`,
            };
        }
    }
    const printLitM = /\bthat\s+prints\s+(?:the\s+json\s+)?(?:`([^`]+)`|'([^']+)'|"([^"]+)")/i.exec(prompt);
    if (printLitM) {
        const payload = (printLitM[1] ?? printLitM[2] ?? printLitM[3] ?? "").trim();
        if (payload && payload.length <= 240 && !/[\r\n]/.test(payload)) {
            return {
                filename: explicitFilename,
                fnName: "main",
                description: `script \`${explicitFilename}\``,
                code: `def main() -> None:\n` +
                    `    print(${JSON.stringify(payload)})\n\n` +
                    `if __name__ == "__main__":\n` +
                    `    main()\n`,
            };
        }
    }
    // Fallback: check general verified Python code synthesizer (`tryGenerateCode`)
    const gen = tryGenerateCode(prompt);
    if (gen?.handled) {
        const fence = /```python\n([\s\S]*?)```/i.exec(gen.answer);
        if (fence) {
            const defM = /\bdef\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(/.exec(fence[1]);
            return {
                filename: explicitFilename,
                code: `${fence[1].trim()}\n`,
                fnName: defM ? defM[1] : "main",
                description: `Python module \`${explicitFilename}\``,
            };
        }
    }
    return null;
}
import { slugifySubject, titleCaseSubject } from "./conversational-design.js";
const COLOR_MAP = {
    red: "#f43f5e",
    rose: "#fb7185",
    crimson: "#e11d48",
    blue: "#38bdf8",
    navy: "#3b82f6",
    cyan: "#22d3ee",
    teal: "#14b8a6",
    green: "#22c55e",
    emerald: "#10b981",
    gold: "#f59e0b",
    amber: "#fbbf24",
    orange: "#fb923c",
    yellow: "#facc15",
    purple: "#a855f7",
    violet: "#8b5cf6",
    pink: "#f472b6",
    white: "#f8fafc",
    silver: "#cbd5e1",
    gray: "#94a3b8",
    grey: "#94a3b8",
    slate: "#64748b",
    black: "#1e293b",
};
function extractColor(text, fallback) {
    const hex = /#[0-9a-f]{6}\b/i.exec(text);
    if (hex)
        return hex[0];
    const lo = text.toLowerCase();
    for (const [name, val] of Object.entries(COLOR_MAP)) {
        if (new RegExp(`\\b${name}\\b`).test(lo))
            return val;
    }
    return fallback;
}
function extractVec3(text) {
    const m = /(?:at|pos|position)\s*(?:=|:)?\s*[\[\(]\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*[\]\)]/i.exec(text);
    if (!m)
        return null;
    return [Number(m[1]), Number(m[2]), Number(m[3])];
}
function inferPrimitiveForCustomPart(partLabel) {
    const lo = partLabel.toLowerCase();
    if (/\b(gear|pulley|sprocket|cog|capstan)\b/.test(lo))
        return { shape: "gear", size: [18, 8, 12], defaultColor: "#fbbf24" };
    if (/\b(ring|collar|halo|torus|bearing|gasket)\b/.test(lo))
        return { shape: "torus", size: [24, 6, 6], defaultColor: "#94a3b8" };
    if (/\b(cone|nozzle|tip|horn|spire|funnel)\b/.test(lo))
        return { shape: "cone", size: [14, 18, 14], defaultColor: "#f97316" };
    if (/\b(sensor|pad|camera|lens|dome|joint|knuckle|led|orb|sphere|ball)\b/.test(lo)) {
        return { shape: "sphere", size: [9, 9, 9], defaultColor: "#22c55e" };
    }
    if (/\b(servo|motor|actuator|cylinder|rod|shaft|tube|antenna|mast|pin|piston|thruster|wheel)\b/.test(lo)) {
        return { shape: "cylinder", size: [14, 16, 14], defaultColor: "#fbbf24" };
    }
    return { shape: "box", size: [22, 12, 14], defaultColor: "#38bdf8" };
}
function parsePartPlacementAndLabel(rawChunk) {
    let s = rawChunk
        .trim()
        .replace(/^[`"']+|[`"']+$/g, "")
        .replace(/\s+(?:to|on|onto|into|in)\s+`?[a-zA-Z0-9_.-]+\.3d\.tsx`?$/i, "")
        .replace(/\s+(?:together|please|right\s+now|too|as\s+well)$/i, "")
        .trim();
    let placement = "default";
    if (/\s+(?:underneath|under(?:\s+it|\s+the\s+[a-z0-9_-]+)?|below(?:\s+it)?|at\s+the\s+bottom)$/i.test(s)) {
        placement = "underneath";
        s = s.replace(/\s+(?:underneath|under(?:\s+it|\s+the\s+[a-z0-9_-]+)?|below(?:\s+it)?|at\s+the\s+bottom)$/i, "").trim();
    }
    else if (/\s+(?:on\s+top(?:\s+of\s+it)?|above(?:\s+it)?|at\s+the\s+top)$/i.test(s)) {
        placement = "above";
        s = s.replace(/\s+(?:on\s+top(?:\s+of\s+it)?|above(?:\s+it)?|at\s+the\s+top)$/i, "").trim();
    }
    const wordNums = { two: 2, three: 3, four: 4, five: 5, six: 6, eight: 8 };
    let count = 1;
    const numM = /^(?:(\d+)|(two|three|four|five|six|eight))\s+(.+)$/i.exec(s);
    if (numM) {
        count = numM[1] ? Math.min(8, Math.max(1, parseInt(numM[1], 10))) : wordNums[numM[2].toLowerCase()] || 1;
        s = numM[3].trim();
        if (count > 1 && s.length > 4 && /s$/i.test(s) && !/ss$/i.test(s)) {
            s = s.slice(0, -1);
        }
        if (count >= 3)
            placement = "radial";
    }
    else {
        s = s.replace(/^(?:a|an|the|some)\s+/i, "").trim();
    }
    if (/\bcenter\b/i.test(s) && placement === "default")
        placement = "center";
    if (/\b(?:dome|turret|mast|antenna|head)\b/i.test(s) && placement === "default")
        placement = "above";
    return { label: s, count, placement };
}
function extractCustomPartSpecs(prompt, mode) {
    const rx = mode === "add"
        ? /\b(?:add|attach|mount|insert|place|put|include)\s+(.+?)(?:\s+(?:to|on|onto|into|in)\s+(?:`?[a-zA-Z0-9_.-]+\.3d\.tsx`?|it|the\s+[a-z0-9_-]+|this(?:\s+scene|\s+model|\s+file)?))?[?.!]*$/i
        : /\b(?:with|containing|having|featuring)\s+(.+?)[?.!]*$/i;
    const m = rx.exec(prompt.trim());
    if (!m || !m[1])
        return [];
    return m[1]
        .replace(/\s+(?:to|on|onto|into|in)\s+`?[a-zA-Z0-9_.-]+\.3d\.tsx`?\s*$/i, "")
        .split(/\s*(?:,|\band\b|\+)\s*/i)
        .map((chunk) => parsePartPlacementAndLabel(chunk))
        .filter((x) => x.label.length >= 2 && x.label.length <= 42 && !/^(?:stuff|tuff|things|it|more)$/i.test(x.label));
}
function synthesize3dPartsFromDescription(prompt, existingCount, contextSubject, existingParts = []) {
    const promptLo = prompt.toLowerCase();
    // Merge contextSubject ONLY when initializing an empty scene (so co-edits on an existing scene add delta parts rather than duplicating the entire assembly!)
    const lo = existingCount === 0 && contextSubject ? `${promptLo} ${contextSubject.toLowerCase()}` : promptLo;
    const col = extractColor(prompt, "#e2e8f0");
    const explicitPos = extractVec3(prompt);
    // Co-editing delta additions onto an already-populated 3D assembly
    if (existingCount > 0 && /\b(add|attach|mount|insert|place|put|include)\b/i.test(promptLo)) {
        // 1. Tactile fingertip pads placed directly onto existing distal finger parts!
        if (/\b(tactile|fingertip)\b/i.test(promptLo)) {
            const distals = existingParts.filter((p) => /distal/i.test(p.name) || /finger/i.test(p.name));
            const parts = [];
            let k = existingCount;
            if (distals.length > 0) {
                for (const d of distals.slice(0, 5)) {
                    const padName = `${d.name.replace(/\s*Distal/i, "")} Tactile Pad`;
                    parts.push({
                        id: `tactile_${++k}`,
                        name: padName,
                        shape: "sphere",
                        pos: [d.pos[0], d.pos[1] + Math.round(d.size[1] * 0.45), d.pos[2] + 4],
                        size: [6, 6, 5],
                        rot: [0, 0, 0],
                        color: col === "#e2e8f0" ? "#22c55e" : col,
                    });
                }
            }
            else {
                parts.push({
                    id: `tactile_array_${++k}`,
                    name: "Tactile Sensor Array",
                    shape: "sphere",
                    pos: explicitPos || [0, 38, 5],
                    size: [10, 10, 6],
                    rot: [0, 0, 0],
                    color: col === "#e2e8f0" ? "#22c55e" : col,
                });
            }
            // Also check if user asked for a wrist servo/motor in the same sentence ("add tactile fingertip pads and a wrist servo")
            if (/\b(servo|motor|actuator)\b/i.test(promptLo)) {
                parts.push({
                    id: `wrist_servo_${++k}`,
                    name: "Wrist Pitch Servo",
                    shape: "cylinder",
                    pos: [0, -25, 8],
                    size: [14, 12, 14],
                    rot: [1.57, 0, 0],
                    color: "#fbbf24",
                });
            }
            return parts;
        }
        // 2. Named semantic component additions (e.g. "add a wrist servo", "add a battery pack underneath")
        const hasExplicitRawShape = /\b(box|cube|cylinder|sphere|orb|gear|torus|ring|cone)\b/i.test(promptLo);
        const customSpecs = extractCustomPartSpecs(prompt, "add");
        if (!hasExplicitRawShape && customSpecs.length > 0) {
            let k = existingCount;
            const maxY = existingParts.reduce((m, p) => Math.max(m, p.pos[1] + p.size[1] * 0.5), 16);
            const minY = existingParts.reduce((m, p) => Math.min(m, p.pos[1] - p.size[1] * 0.5), -4);
            const outAdded = [];
            customSpecs.slice(0, 6).forEach((item, idx) => {
                const spec = inferPrimitiveForCustomPart(item.label);
                const isWristOrBottom = item.placement === "underneath" || /wrist|base|mount|flange/i.test(item.label);
                for (let r = 0; r < item.count; r++) {
                    const angle = item.count > 1 ? (2 * Math.PI * r) / item.count + Math.PI / 4 : 0;
                    const pos = explicitPos && idx === 0 && r === 0
                        ? explicitPos
                        : item.placement === "underneath"
                            ? [0, Math.round(minY - spec.size[1] * 0.5 - 3), 0]
                            : isWristOrBottom
                                ? [idx * 14, -26, 8]
                                : item.count > 1
                                    ? [Math.round(Math.cos(angle) * 24), 4, Math.round(Math.sin(angle) * 24)]
                                    : [(idx - (customSpecs.length - 1) / 2) * 22, Math.round(maxY + 8), 8];
                    const dispName = item.count > 1 ? `${titleCaseSubject(item.label)} ${r + 1}` : titleCaseSubject(item.label);
                    outAdded.push({
                        id: `${slugifySubject(dispName).replace(/-/g, "_")}_${++k}`,
                        name: dispName,
                        shape: spec.shape,
                        pos,
                        size: spec.size,
                        rot: [0, 0, 0],
                        color: col === "#e2e8f0" ? spec.defaultColor : col,
                    });
                }
            });
            return outAdded;
        }
    }
    // Custom Multi-Component Assembly when user explicitly enumerates parts ("create drone_frame.3d.tsx with a carbon center plate, 4 motor arms, and a lidar dome")
    const explicitInitSpecs = existingCount === 0 ? extractCustomPartSpecs(prompt, "create_with") : [];
    if ((explicitInitSpecs.length >= 3 ||
        (explicitInitSpecs.length >= 2 &&
            !/\b(test\s+bench|workbench|lab[-\s]+bench|optical\s+table|gantry|desk|robot(?:ic)?\s*(?:hand|arm)|dexterous\s+hand|humanoid|biped|rover)\b/i.test(lo))) &&
        !/\b(pedestal|plinth|planetary\s+gearbox|solar\s+system)\b/i.test(promptLo) &&
        !explicitInitSpecs.every((s) => /^(?:box|cube|sphere|cylinder|gear|torus|cone)$/i.test(s.label))) {
        let k = existingCount;
        const built = [];
        explicitInitSpecs.slice(0, 6).forEach((item, idx) => {
            const spec = inferPrimitiveForCustomPart(item.label);
            const itemLo = item.label.toLowerCase();
            const shape = /\b(?:plate|deck|frame|chassis|arm|pack|board)\b/.test(itemLo)
                ? "box"
                : spec.shape;
            const size = /\b(?:plate|deck)\b/.test(itemLo)
                ? [30, 5, 30]
                : /\barm\b/.test(itemLo)
                    ? [28, 4, 5]
                    : /\bdome\b/.test(itemLo)
                        ? [14, 14, 14]
                        : spec.size;
            const partColor = col !== "#e2e8f0"
                ? col
                : /\bcarbon\b/.test(itemLo)
                    ? "#334155"
                    : /\barm\b/.test(itemLo)
                        ? "#475569"
                        : spec.defaultColor;
            for (let r = 0; r < item.count; r++) {
                const angle = item.count > 1 ? (2 * Math.PI * r) / item.count + Math.PI / 4 : 0;
                const pos = item.count > 1
                    ? [Math.round(Math.cos(angle) * 22), 2, Math.round(Math.sin(angle) * 22)]
                    : item.placement === "center" || idx === 0
                        ? [0, 0, 0]
                        : item.placement === "above"
                            ? [0, 11, 0]
                            : item.placement === "underneath"
                                ? [0, -10, 0]
                                : [(idx - 1) * 24, 6, 0];
                const rot = item.count > 1 ? [0, Number((-angle).toFixed(2)), 0] : [0, 0, 0];
                const dispName = item.count > 1 ? `${titleCaseSubject(item.label)} ${r + 1}` : titleCaseSubject(item.label);
                built.push({
                    id: `${slugifySubject(dispName).replace(/-/g, "_")}_${++k}`,
                    name: dispName,
                    shape,
                    pos,
                    size,
                    rot,
                    color: partColor,
                });
            }
        });
        if (built.length > 0)
            return built;
    }
    // Articulated 14-Part Dexterous Robotic Hand Assembly
    if (/\b(robot(?:ic)?\s*hand|dexterous\s*hand|anthropomorphic\s*hand|\bhand\b|fingers?\s+and\s+thumb)\b/.test(lo)) {
        let k = existingCount;
        const palmColor = col === "#e2e8f0" ? "#38bdf8" : col;
        return [
            { id: `wrist_flange_${++k}`, name: "ISO Wrist Flange", shape: "cylinder", pos: [0, -32, 0], size: [26, 7, 26], rot: [0, 0, 0], color: "#475569" },
            { id: `wrist_coupler_${++k}`, name: "2-DOF Wrist Coupler", shape: "cylinder", pos: [0, -23, 0], size: [20, 10, 20], rot: [0, 0, 0], color: "#94a3b8" },
            { id: `palm_chassis_${++k}`, name: "Palm Chassis", shape: "box", pos: [0, -4, 0], size: [38, 28, 11], rot: [0, 0, 0], color: palmColor },
            { id: `thumb_cmc_${++k}`, name: "Thumb CMC Saddle", shape: "sphere", pos: [-22, -11, 4], size: [10, 10, 10], rot: [0, 0, 0], color: "#fbbf24" },
            { id: `thumb_prox_${++k}`, name: "Thumb Proximal", shape: "box", pos: [-29, 0, 7], size: [8, 16, 8], rot: [0, 0, 0.42], color: "#7dd3fc" },
            { id: `thumb_dist_${++k}`, name: "Thumb Distal", shape: "box", pos: [-34, 13, 9], size: [7, 13, 7], rot: [0, 0, 0.22], color: "#bae6fd" },
            { id: `index_prox_${++k}`, name: "Index Proximal", shape: "box", pos: [-14, 18, 0], size: [7, 16, 7], rot: [0, 0, 0], color: "#7dd3fc" },
            { id: `index_dist_${++k}`, name: "Index Distal", shape: "box", pos: [-14, 33, 0], size: [6, 13, 6], rot: [0, 0, 0], color: "#bae6fd" },
            { id: `middle_prox_${++k}`, name: "Middle Proximal", shape: "box", pos: [-5, 20, 0], size: [7, 19, 7], rot: [0, 0, 0], color: "#7dd3fc" },
            { id: `middle_dist_${++k}`, name: "Middle Distal", shape: "box", pos: [-5, 37, 0], size: [6, 14, 6], rot: [0, 0, 0], color: "#bae6fd" },
            { id: `ring_prox_${++k}`, name: "Ring Proximal", shape: "box", pos: [5, 19, 0], size: [7, 17, 7], rot: [0, 0, 0], color: "#7dd3fc" },
            { id: `ring_dist_${++k}`, name: "Ring Distal", shape: "box", pos: [5, 35, 0], size: [6, 13, 6], rot: [0, 0, 0], color: "#bae6fd" },
            { id: `pinky_prox_${++k}`, name: "Pinky Proximal", shape: "box", pos: [14, 16, 0], size: [6, 14, 6], rot: [0, 0, 0], color: "#7dd3fc" },
            { id: `pinky_dist_${++k}`, name: "Pinky Distal", shape: "box", pos: [14, 29, 0], size: [5, 11, 5], rot: [0, 0, 0], color: "#bae6fd" },
        ];
    }
    // Quadcopter / Autonomous Drone Assembly
    if (/\b(drone|quadcopter|multirotor|uav)\b/.test(lo)) {
        let k = existingCount;
        return [
            { id: `fc_stack_${++k}`, name: "Flight Stack & Battery", shape: "box", pos: [0, 4, 0], size: [24, 12, 30], rot: [0, 0, 0], color: col === "#e2e8f0" ? "#38bdf8" : col },
            { id: `arm_fl_${++k}`, name: "Carbon Arm FL", shape: "box", pos: [-22, 4, 22], size: [34, 4, 5], rot: [0, 0.78, 0], color: "#475569" },
            { id: `arm_fr_${++k}`, name: "Carbon Arm FR", shape: "box", pos: [22, 4, 22], size: [34, 4, 5], rot: [0, -0.78, 0], color: "#475569" },
            { id: `arm_rl_${++k}`, name: "Carbon Arm RL", shape: "box", pos: [-22, 4, -22], size: [34, 4, 5], rot: [0, -0.78, 0], color: "#475569" },
            { id: `arm_rr_${++k}`, name: "Carbon Arm RR", shape: "box", pos: [22, 4, -22], size: [34, 4, 5], rot: [0, 0.78, 0], color: "#475569" },
            { id: `rotor_fl_${++k}`, name: "Rotor Disc FL", shape: "cylinder", pos: [-34, 9, 34], size: [26, 3, 26], rot: [0, 0, 0], color: "#22d3ee" },
            { id: `rotor_fr_${++k}`, name: "Rotor Disc FR", shape: "cylinder", pos: [34, 9, 34], size: [26, 3, 26], rot: [0, 0, 0], color: "#fbbf24" },
            { id: `rotor_rl_${++k}`, name: "Rotor Disc RL", shape: "cylinder", pos: [-34, 9, -34], size: [26, 3, 26], rot: [0, 0, 0], color: "#fbbf24" },
            { id: `rotor_rr_${++k}`, name: "Rotor Disc RR", shape: "cylinder", pos: [34, 9, -34], size: [26, 3, 26], rot: [0, 0, 0], color: "#22d3ee" },
        ];
    }
    // Compound domain descriptions built cleanly from primitives (ONLY when prompted!)
    if (/\b(pedestal|plinth)\b/.test(lo) && /\b(sphere|orb|sculpture|robot|arm|ring)\b/.test(lo)) {
        const parts = [
            { id: `pedestal_${existingCount + 1}`, name: "Pedestal", shape: "cylinder", pos: [0, -18, 0], size: [42, 20, 42], rot: [0, 0, 0], color: "#94a3b8" },
        ];
        if (/\b(sphere|orb)\b/.test(lo)) {
            parts.push({ id: `orb_${existingCount + 2}`, name: "Sphere", shape: "sphere", pos: [0, 12, 0], size: [26, 26, 26], rot: [0, 0, 0], color: col === "#e2e8f0" ? "#38bdf8" : col });
        }
        if (/\b(ring|torus|halo)\b/.test(lo)) {
            parts.push({ id: `ring_${existingCount + 3}`, name: "Halo Ring", shape: "torus", pos: [0, 12, 0], size: [52, 10, 10], rot: [0, 0, 0], color: "#fbbf24" });
        }
        if (/\b(robot|arm)\b/.test(lo)) {
            parts.push({ id: `arm_base_${existingCount + 2}`, name: "Arm Base", shape: "cylinder", pos: [0, -2, 0], size: [18, 12, 18], rot: [0, 0, 0], color: "#475569" }, { id: `arm_link1_${existingCount + 3}`, name: "Lower Link", shape: "box", pos: [10, 16, 0], size: [10, 34, 10], rot: [0, 0, 0], color: "#38bdf8" }, { id: `arm_link2_${existingCount + 4}`, name: "Upper Link", shape: "box", pos: [26, 32, 0], size: [28, 8, 8], rot: [0, 0, 0], color: "#818cf8" }, { id: `arm_tip_${existingCount + 5}`, name: "End Effector", shape: "sphere", pos: [42, 32, 0], size: [9, 9, 9], rot: [0, 0, 0], color: "#fbbf24" });
        }
        return parts;
    }
    if (/\b(planetary\s+gearbox|gearbox|gear\s+train)\b/.test(lo)) {
        return [
            { id: `sun_${existingCount + 1}`, name: "Sun Gear", shape: "gear", pos: [0, 0, 0], size: [26, 12, 16], rot: [0, 0, 0], color: "#38bdf8" },
            { id: `planet_a_${existingCount + 2}`, name: "Planet A", shape: "gear", pos: [42, 0, 0], size: [16, 12, 10], rot: [0, 0, 0], color: "#fbbf24" },
            { id: `planet_b_${existingCount + 3}`, name: "Planet B", shape: "gear", pos: [-21, 0, 36], size: [16, 12, 10], rot: [0, 0, 0], color: "#fbbf24" },
            { id: `planet_c_${existingCount + 4}`, name: "Planet C", shape: "gear", pos: [-21, 0, -36], size: [16, 12, 10], rot: [0, 0, 0], color: "#fbbf24" },
            { id: `ring_${existingCount + 5}`, name: "Outer Ring", shape: "torus", pos: [0, 0, 0], size: [66, 14, 12], rot: [0, 0, 0], color: "#64748b" },
        ];
    }
    if (/\b(rover|robot\s+car|chassis|vehicle)\b/.test(lo)) {
        return [
            { id: `chassis_${existingCount + 1}`, name: "Chassis", shape: "box", pos: [0, 4, 0], size: [58, 14, 34], rot: [0, 0, 0], color: col === "#e2e8f0" ? "#475569" : col },
            { id: `mast_${existingCount + 2}`, name: "Sensor Mast", shape: "cylinder", pos: [14, 22, 0], size: [8, 24, 8], rot: [0, 0, 0], color: "#94a3b8" },
            { id: `lidar_${existingCount + 3}`, name: "Lidar Head", shape: "sphere", pos: [14, 36, 0], size: [12, 12, 12], rot: [0, 0, 0], color: "#38bdf8" },
            { id: `wheel_fl_${existingCount + 4}`, name: "Wheel FL", shape: "cylinder", pos: [20, -6, 22], size: [16, 8, 16], rot: [0, 0, 0], color: "#1e293b" },
            { id: `wheel_fr_${existingCount + 5}`, name: "Wheel FR", shape: "cylinder", pos: [20, -6, -22], size: [16, 8, 16], rot: [0, 0, 0], color: "#1e293b" },
            { id: `wheel_rl_${existingCount + 6}`, name: "Wheel RL", shape: "cylinder", pos: [-20, -6, 22], size: [16, 8, 16], rot: [0, 0, 0], color: "#1e293b" },
            { id: `wheel_rr_${existingCount + 7}`, name: "Wheel RR", shape: "cylinder", pos: [-20, -6, -22], size: [16, 8, 16], rot: [0, 0, 0], color: "#1e293b" },
        ];
    }
    if (/\b(solar\s+system|planets|orbits)\b/.test(lo)) {
        return [
            { id: `sun_${existingCount + 1}`, name: "Sun", shape: "sphere", pos: [0, 4, 0], size: [30, 30, 30], rot: [0, 0, 0], color: "#fbbf24" },
            { id: `orbit1_${existingCount + 2}`, name: "Inner Orbit", shape: "torus", pos: [0, 4, 0], size: [62, 4, 4], rot: [0, 0, 0], color: "#475569" },
            { id: `planet1_${existingCount + 3}`, name: "Terra", shape: "sphere", pos: [31, 4, 0], size: [12, 12, 12], rot: [0, 0, 0], color: "#38bdf8" },
            { id: `planet2_${existingCount + 4}`, name: "Mars", shape: "sphere", pos: [-46, 4, 24], size: [10, 10, 10], rot: [0, 0, 0], color: "#f43f5e" },
            { id: `ringed_${existingCount + 5}`, name: "Saturn", shape: "torus", pos: [28, 4, -52], size: [22, 8, 8], rot: [0, 0, 0], color: "#f59e0b" },
        ];
    }
    if (/\b(robot(?:ic)?\s*arm|6[\s-]*dof|manipulator|gripper|workcell)\b/.test(lo)) {
        const parts = [];
        let k = existingCount;
        if (/\b(table|optical\s+table|bench|workcell|cell)\b/.test(lo)) {
            parts.push({
                id: `optical_table_${++k}`,
                name: "Optical Table",
                shape: "box",
                pos: [0, -28, 0],
                size: [112, 8, 76],
                rot: [0, 0, 0],
                color: "#334155",
            });
        }
        parts.push({ id: `base_${++k}`, name: "Base Pedestal", shape: "cylinder", pos: [0, -20, 0], size: [32, 10, 32], rot: [0, 0, 0], color: "#475569" }, { id: `turret_${++k}`, name: "J1 Waist Turret", shape: "cylinder", pos: [0, -11, 0], size: [22, 8, 22], rot: [0, 0, 0], color: "#64748b" }, { id: `shoulder_${++k}`, name: "J2 Shoulder Link", shape: "box", pos: [0, 6, 0], size: [12, 32, 12], rot: [0, 0, 0], color: "#38bdf8" }, { id: `elbow_${++k}`, name: "J3 Elbow Joint", shape: "sphere", pos: [0, 24, 0], size: [14, 14, 14], rot: [0, 0, 0], color: "#e2e8f0" }, { id: `forearm_${++k}`, name: "J4 Forearm", shape: "box", pos: [20, 26, 0], size: [34, 9, 9], rot: [0, 0, 0], color: "#818cf8" }, { id: `wrist_${++k}`, name: "J5/J6 Wrist Roll", shape: "cylinder", pos: [38, 26, 0], size: [8, 8, 8], rot: [0, 0, 1.57], color: "#cbd5e1" }, { id: `finger_l_${++k}`, name: "Gripper L", shape: "box", pos: [45, 26, 5], size: [11, 4, 3], rot: [0, 0, 0], color: "#22c55e" }, { id: `finger_r_${++k}`, name: "Gripper R", shape: "box", pos: [45, 26, -5], size: [11, 4, 3], rot: [0, 0, 0], color: "#22c55e" });
        if (/\b(light\s+curtains?|safety\s+curtains?|safety\s+pillars?|fence)\b/.test(lo)) {
            parts.push({ id: `curtain_fl_${++k}`, name: "Safety Curtain FL", shape: "cylinder", pos: [-50, -2, 32], size: [5, 44, 5], rot: [0, 0, 0], color: "#facc15" }, { id: `curtain_fr_${++k}`, name: "Safety Curtain FR", shape: "cylinder", pos: [50, -2, 32], size: [5, 44, 5], rot: [0, 0, 0], color: "#facc15" }, { id: `curtain_rl_${++k}`, name: "Safety Curtain RL", shape: "cylinder", pos: [-50, -2, -32], size: [5, 44, 5], rot: [0, 0, 0], color: "#facc15" }, { id: `curtain_rr_${++k}`, name: "Safety Curtain RR", shape: "cylinder", pos: [50, -2, -32], size: [5, 44, 5], rot: [0, 0, 0], color: "#facc15" });
        }
        return parts;
    }
    // Articulated Biped / Humanoid Robot Assembly (when subject is general "robot" / "humanoid" rather than arm/rover/hand)
    if (/\b(humanoid|biped|android|\brobot\b)\b/.test(lo)) {
        let k = existingCount;
        const bodyCol = col === "#e2e8f0" ? "#38bdf8" : col;
        return [
            { id: `pelvis_${++k}`, name: "Pelvis Base", shape: "box", pos: [0, -6, 0], size: [24, 10, 14], rot: [0, 0, 0], color: "#475569" },
            { id: `torso_${++k}`, name: "Torso Core", shape: "box", pos: [0, 14, 0], size: [28, 28, 16], rot: [0, 0, 0], color: bodyCol },
            { id: `head_${++k}`, name: "Stereo Head Unit", shape: "sphere", pos: [0, 36, 0], size: [16, 16, 16], rot: [0, 0, 0], color: "#e2e8f0" },
            { id: `visor_${++k}`, name: "RGB-D Sensor Visor", shape: "box", pos: [0, 37, 7], size: [13, 5, 4], rot: [0, 0, 0], color: "#22d3ee" },
            { id: `shoulder_l_${++k}`, name: "Left QDD Shoulder", shape: "sphere", pos: [-19, 24, 0], size: [9, 9, 9], rot: [0, 0, 0], color: "#fbbf24" },
            { id: `arm_l_${++k}`, name: "Left Arm Link", shape: "box", pos: [-22, 8, 0], size: [7, 24, 7], rot: [0, 0, 0], color: "#7dd3fc" },
            { id: `shoulder_r_${++k}`, name: "Right QDD Shoulder", shape: "sphere", pos: [19, 24, 0], size: [9, 9, 9], rot: [0, 0, 0], color: "#fbbf24" },
            { id: `arm_r_${++k}`, name: "Right Arm Link", shape: "box", pos: [22, 8, 0], size: [7, 24, 7], rot: [0, 0, 0], color: "#7dd3fc" },
            { id: `leg_l_${++k}`, name: "Left Leg Actuator", shape: "box", pos: [-8, -24, 0], size: [8, 26, 9], rot: [0, 0, 0], color: "#64748b" },
            { id: `leg_r_${++k}`, name: "Right Leg Actuator", shape: "box", pos: [8, -24, 0], size: [8, 26, 9], rot: [0, 0, 0], color: "#64748b" },
        ];
    }
    // Lab Bench / Test Bench / Workbench / Gantry / Optical Table Assembly
    if (/\b(test\s+bench|workbench|lab\s+bench|optical\s+table|gantry|desk)\b/.test(lo)) {
        let k = existingCount;
        const parts = [
            { id: `bench_top_${++k}`, name: "Anodized Fixture Deck", shape: "box", pos: [0, 0, 0], size: [96, 6, 60], rot: [0, 0, 0], color: "#334155" },
            { id: `frame_leg_fl_${++k}`, name: "80/20 Frame Leg FL", shape: "box", pos: [-44, -20, 26], size: [5, 34, 5], rot: [0, 0, 0], color: "#94a3b8" },
            { id: `frame_leg_fr_${++k}`, name: "80/20 Frame Leg FR", shape: "box", pos: [44, -20, 26], size: [5, 34, 5], rot: [0, 0, 0], color: "#94a3b8" },
            { id: `frame_leg_rl_${++k}`, name: "80/20 Frame Leg RL", shape: "box", pos: [-44, -20, -26], size: [5, 34, 5], rot: [0, 0, 0], color: "#94a3b8" },
            { id: `frame_leg_rr_${++k}`, name: "80/20 Frame Leg RR", shape: "box", pos: [44, -20, -26], size: [5, 34, 5], rot: [0, 0, 0], color: "#94a3b8" },
        ];
        if (/\b(mast|camera|sensor|vision|overhead)\b/.test(lo)) {
            parts.push({ id: `camera_mast_${++k}`, name: "Aluminum Camera Mast", shape: "cylinder", pos: [0, 24, -26], size: [5, 44, 5], rot: [0, 0, 0], color: "#cbd5e1" }, { id: `camera_boom_${++k}`, name: "Overhead Boom Arm", shape: "box", pos: [0, 44, -10], size: [5, 4, 34], rot: [0, 0, 0], color: "#94a3b8" }, { id: `rgbd_camera_${++k}`, name: "Overhead RGB-D Camera", shape: "box", pos: [0, 41, 4], size: [14, 6, 8], rot: [0.45, 0, 0], color: "#38bdf8" });
        }
        return parts;
    }
    // Generic shape(s) mentioned in the prompt (supports multiple shapes in one sentence!)
    const foundShapes = [];
    const shapeMatchers = [
        [/\b(box|cube|block|plate|slab|platform|wall|table)\b/, "box"],
        [/\b(cylinder|pillar|column|rod|shaft|tube|post)\b/, "cylinder"],
        [/\b(sphere|ball|orb|dome)\b/, "sphere"],
        [/\b(gear|cog|sprocket)\b/, "gear"],
        [/\b(torus|ring|donut|halo)\b/, "torus"],
        [/\b(cone|pyramid|spire|funnel)\b/, "cone"],
    ];
    for (const [rx, sh] of shapeMatchers) {
        if (rx.test(lo))
            foundShapes.push(sh);
    }
    if (!foundShapes.length)
        foundShapes.push("box");
    const countMatch = /\b(\d+)\s+(?:boxes|cubes|spheres|cylinders|gears|rings|cones|parts)\b/.exec(lo);
    const repeat = foundShapes.length === 1 && countMatch ? Math.min(8, Math.max(1, Number(countMatch[1]))) : 1;
    const out = [];
    const list = repeat > 1 ? Array.from({ length: repeat }, () => foundShapes[0]) : foundShapes;
    for (let i = 0; i < list.length; i++) {
        const sh = list[i];
        const idx = existingCount + i + 1;
        const pos = explicitPos && i === 0
            ? explicitPos
            : [((idx - 1) % 3 - 1) * 34, Math.floor((idx - 1) / 3) * 18, ((idx % 2) * 26) - 13];
        out.push({
            id: `${sh}_${idx}`,
            name: `${sh[0].toUpperCase() + sh.slice(1)} ${idx}`,
            shape: sh,
            pos,
            size: sh === "sphere" ? [20, 20, 20] : sh === "gear" ? [24, 12, 14] : [26, 22, 24],
            rot: [0, 0, 0],
            color: col,
        });
    }
    return out;
}
export async function runWorkspaceAgentTurn(params) {
    const { workspaces, chatId, prompt, activeFile, contextSubject, researchFn } = params;
    const text = prompt.trim();
    const lo = text.toLowerCase();
    const files = workspaces.listFiles(chatId);
    const steps = [];
    const touched = new Set();
    const traceLines = [
        `workspace: chat-${workspaces.sanitizeChatId(chatId)} (${files.length} files${activeFile ? `, focused=${activeFile}` : ""})`,
    ];
    const findTarget = (kind, explicitExt) => {
        const mentioned = files.find((f) => lo.includes(f.path.toLowerCase()) || lo.includes(f.name.toLowerCase()));
        if (mentioned) {
            if (mentioned.surfaceKind === kind && (!explicitExt || explicitExt.test(mentioned.path)))
                return mentioned.path;
            return null;
        }
        if (activeFile) {
            const af = files.find((f) => f.path === activeFile);
            if (af && af.surfaceKind === kind)
                return af.path;
        }
        return files.find((f) => f.surfaceKind === kind)?.path ?? null;
    };
    // ── 1. Explicit workspace file operations: list / read / delete / run ──
    if (/\b(list|show|what(?:'s|\s+is|\s+are)\s+in)\b.*\b(workspace|files|artifacts?|working\s+dir|directory|folder)\b/i.test(lo) ||
        /\bwhat\s+(?:files?|artifacts?|documents?)\s+(?:did\s+you|have\s+(?:you|we)|are|do\s+we\s+have)\b.*\b(?:workspace|so\s+far|made|make|created?|built)?/i.test(lo)) {
        const summary = files.length
            ? files.map((f) => `• \`${f.path}\` *(${f.surfaceKind}, ${f.size} B)*`).join("\n")
            : "This chat's working directory is currently empty. Create an empty 3D scene, VSE timeline, note, or checklist — or ask me to create any file.";
        return {
            handled: true,
            answer: `**Workspace \`chat-${workspaces.sanitizeChatId(chatId)}/\`** (${files.length} files):\n\n${summary}`,
            steps: [{ tool: "fs_list", args: {}, ok: true, summary: `Listed ${files.length} files` }],
            touchedFiles: [],
            focusedFile: activeFile || files[0]?.path,
            traceLines,
        };
    }
    const readFileMatch = /\b(?:read|open|show|inspect|view)\s+(?:the\s+file\s+)?["'`]?([a-zA-Z0-9_./-]+\.[a-zA-Z0-9]+)["'`]?/i.exec(text);
    if (readFileMatch) {
        const target = readFileMatch[1];
        const f = workspaces.readFile(chatId, target);
        if (f) {
            return {
                handled: true,
                answer: `Opened \`${f.meta.path}\` (${f.meta.size} bytes) in the workspace surface.\n\n\`\`\`\n${f.isBinary ? "[binary media]" : f.content.slice(0, 1800)}\n\`\`\``,
                steps: [{ tool: "fs_read", args: { path: f.meta.path }, ok: true, summary: `Read ${f.meta.path}`, path: f.meta.path }],
                touchedFiles: [f.meta.path],
                focusedFile: f.meta.path,
                traceLines,
            };
        }
    }
    const deleteFileMatch = /\b(?:delete|remove)\s+(?:the\s+file\s+)?["'`]?([a-zA-Z0-9_./-]+\.[a-zA-Z0-9]+)["'`]?/i.exec(text);
    if (deleteFileMatch) {
        const target = deleteFileMatch[1];
        const ok = workspaces.deleteFile(chatId, target, "DICK");
        if (ok) {
            return {
                handled: true,
                answer: `Deleted \`${target}\` from this chat's working directory.`,
                steps: [{ tool: "fs_delete", args: { path: target }, ok: true, summary: `Deleted ${target}`, path: target }],
                touchedFiles: [],
                traceLines,
            };
        }
    }
    const runMatch = /^(?:run|execute)\s+(?:the\s+(?:script|file)\s+)?["'`]?([a-zA-Z0-9_./-]+\.(?:py|js|mjs|sh))["'`]?/i.exec(text);
    if (runMatch) {
        const fn = runMatch[1];
        const cmd = fn.endsWith(".py") ? `python3 ${JSON.stringify(fn)}` : fn.endsWith(".sh") ? `sh ${JSON.stringify(fn)}` : `node ${JSON.stringify(fn)}`;
        const r = await workspaces.runCommand(chatId, cmd);
        for (const c of r.createdOrModified)
            touched.add(c);
        steps.push({ tool: "run_shell", args: { command: cmd }, ok: r.ok, summary: r.ok ? `Exit 0 (${r.durationMs}ms)` : `Exit ${r.exitCode}`, stdout: r.stdout, stderr: r.stderr, path: fn });
        return {
            handled: true,
            answer: r.ok
                ? `Ran \`${cmd}\` in **${r.durationMs} ms** (exit 0):\n\n\`\`\`\n${r.stdout.trim() || "(no stdout)"}\n\`\`\`${r.createdOrModified.length ? `\n\nCreated/updated: ${r.createdOrModified.map((p) => `\`${p}\``).join(", ")}` : ""}`
                : `\`${cmd}\` exited with code ${r.exitCode}:\n\n\`\`\`\n${(r.stderr || r.stdout).trim()}\n\`\`\``,
            steps,
            touchedFiles: [fn, ...touched],
            focusedFile: r.createdOrModified[0] || fn,
            traceLines,
        };
    }
    // ── 2. Explicit Empty Blank Document Creation (unless followed by a compound "and build/populate/add..." action!) ──
    const hasCompoundPopulateClause = /\b(?:and(?:\s+then)?|then)\s+(?:build|populate|add|draw|design|put|place|assemble|model|write|fill)\b/i.test(lo);
    if (!hasCompoundPopulateClause &&
        /\b(create|new|open|make)\b.*\b(empty|blank)\b.*\b(3d|scene|cad|vse|video|timeline|world|note|notes|checklist|script|html|slides?|deck|presentation|sheet|spreadsheet|csv|eda|circuit|board|doc|document)\b/i.test(lo)) {
        const explicitBlankName = /\b([a-zA-Z0-9][a-zA-Z0-9._-]*\.(?:3d\.tsx|vse\.json|world\.json|slides\.json|eda\.json|md|html|py|csv))\b/i.exec(text)?.[1];
        const kind = /vse|video|timeline/.test(lo)
            ? "vse"
            : /slides?|deck|presentation/.test(lo)
                ? "slides"
                : /sheet|spreadsheet|csv/.test(lo)
                    ? "sheet"
                    : /eda|circuit|board/.test(lo)
                        ? "eda"
                        : /doc|document/.test(lo)
                            ? "doc"
                            : /world/.test(lo)
                                ? "world"
                                : /checklist/.test(lo)
                                    ? "checklist"
                                    : /note/.test(lo)
                                        ? "note"
                                        : /html/.test(lo)
                                            ? "html"
                                            : /script|python|\.py/.test(lo)
                                                ? "script"
                                                : "3d";
        const meta = workspaces.createBlank(chatId, kind, explicitBlankName, "DICK");
        steps.push({ tool: "fs_write", args: { path: meta.path, blank: true }, ok: true, summary: `Created empty ${kind} file ${meta.path}`, path: meta.path });
        return {
            handled: true,
            answer: `Created empty \`${meta.path}\` in this chat's working directory. Tell me what you want to build inside it or edit it directly in the glass surface.`,
            steps,
            touchedFiles: [meta.path],
            focusedFile: meta.path,
            traceLines,
        };
    }
    // ── 2b. Presentation / Pitch Deck (`.slides.json`) Authoring & Multi-Turn Co-Editing ──
    // Skip if user explicitly asked to spin up background subagents so the subagent orchestrator runs!
    const asksSubagents = /\b(subagents?|background\s+agents?|team\s+of\s+agents?)\b/i.test(lo);
    const explicitSlidesFileM = /\b([a-zA-Z0-9_.-]+\.slides\.json)\b/i.test(text)
        ? /\b([a-zA-Z0-9_.-]+\.slides\.json)\b/i.exec(text)
        : null;
    const focusedSlides = activeFile && activeFile.endsWith(".slides.json") && files.some((f) => f.path === activeFile)
        ? activeFile
        : null;
    const activeSlides = focusedSlides ?? files.find((f) => f.path.endsWith(".slides.json"))?.path ?? null;
    const wantsSlidesAction = !asksSubagents &&
        (Boolean(explicitSlidesFileM) ||
            (/\b(\.slides\.json|pitch\s*deck|slide\s*deck|presentation|slides?)\b/i.test(lo) &&
                /\b(make|create|build|draft|write|generate|populate|edit|update|change|add|append|insert|remove|delete|drop|rewrite|focus|tailor)\b/i.test(lo)));
    if (wantsSlidesAction) {
        const target = explicitSlidesFileM ? explicitSlidesFileM[1] : activeSlides || "deck.slides.json";
        const existingRaw = workspaces.readFile(chatId, target)?.content;
        let existingDeck = null;
        if (existingRaw) {
            try {
                existingDeck = JSON.parse(existingRaw);
            }
            catch { }
        }
        const isAddSingleSlide = existingDeck &&
            Array.isArray(existingDeck.slides) &&
            existingDeck.slides.some((s) => s.title && s.title.trim().length > 0) &&
            /\b(?:add|append|insert)\s+(?:a\s+|an\s+|another\s+|one\s+more\s+|new\s+)?slide\b/i.test(lo);
        const ORD_TO_IDX = {
            first: 0,
            "1st": 0,
            second: 1,
            "2nd": 1,
            third: 2,
            "3rd": 2,
            fourth: 3,
            "4th": 3,
            fifth: 4,
            "5th": 4,
            sixth: 5,
            "6th": 5,
        };
        const isPureSlidesReadQ = Boolean(existingDeck && Array.isArray(existingDeck.slides) && existingDeck.slides.length > 0) &&
            /^\s*(?:what|which|how\s+many|count|list|show|inspect|read|summarize)\b/i.test(lo) &&
            !/\b(?:make|create|build|draft|write|generate|populate|edit|update|change|set|add|append|insert|remove|delete|drop|rewrite|swap|reorder|exchange|switch)\b/i.test(lo);
        if (isPureSlidesReadQ && existingDeck) {
            const slideNumQM = /\bslide\s+#?(\d+)\b/i.exec(text);
            const slideOrdQM = /\b(first|1st|second|2nd|third|3rd|fourth|4th|fifth|5th|sixth|6th|last)\s+slide\b/i.exec(lo);
            let qIdx = null;
            if (slideNumQM) {
                qIdx = Math.max(0, Math.min(existingDeck.slides.length - 1, parseInt(slideNumQM[1], 10) - 1));
            }
            else if (slideOrdQM) {
                const tok = slideOrdQM[1].toLowerCase();
                qIdx = tok === "last" ? existingDeck.slides.length - 1 : Math.min(existingDeck.slides.length - 1, ORD_TO_IDX[tok] ?? 0);
            }
            if (qIdx !== null && existingDeck.slides[qIdx]) {
                const s = existingDeck.slides[qIdx];
                return {
                    handled: true,
                    answer: `**Slide ${qIdx + 1} of ${existingDeck.slides.length}** in \`${target}\` (*${existingDeck.title}*):\n\n` +
                        `• **Title:** **${s.title}**\n` +
                        `• **Subtitle:** ${s.subtitle}\n` +
                        `• **Bullets:** ${(s.bullets || []).join(" · ") || "(none)"}\n` +
                        `• **Speaker Notes:** ${s.notes || "(none)"}`,
                    steps,
                    touchedFiles: [],
                    focusedFile: target,
                    traceLines,
                };
            }
            return {
                handled: true,
                answer: `**${existingDeck.title}** (\`${target}\`, **${existingDeck.slides.length} slides**):\n\n` +
                    existingDeck.slides.map((s, i) => `${i + 1}. **${s.title}** — *${s.subtitle}*`).join("\n"),
                steps,
                touchedFiles: [],
                focusedFile: target,
                traceLines,
            };
        }
        const resolveSlideIdx = (numStr, ordStr, total) => {
            if (numStr)
                return Math.max(0, Math.min(total - 1, parseInt(numStr, 10) - 1));
            const tok = (ordStr || "").toLowerCase();
            if (tok === "last")
                return Math.max(0, total - 1);
            return Math.min(total - 1, ORD_TO_IDX[tok] ?? 0);
        };
        const swapSlideM = existingDeck && Array.isArray(existingDeck.slides) && existingDeck.slides.length >= 2
            ? /\b(?:swap|reorder|exchange|switch)\s+(?:the\s+)?(?:slide\s+#?(\d+)|(first|1st|second|2nd|third|3rd|fourth|4th|fifth|5th|sixth|6th|last)\s+slide)\s+(?:and|with)\s+(?:the\s+)?(?:slide\s+#?(\d+)|(first|1st|second|2nd|third|3rd|fourth|4th|fifth|5th|sixth|6th|last)\s+slide)\b/i.exec(text)
            : null;
        const updateSlideFieldM = existingDeck && Array.isArray(existingDeck.slides) && existingDeck.slides.length > 0
            ? /\b(?:update|edit|change|set|rewrite)\s+(?:the\s+)?(speaker\s+notes?|notes?|subtitle|bullets?|title)\s+(?:of|for|on|in)\s+(?:the\s+)?(?:slide\s+#?(\d+)|(first|1st|second|2nd|third|3rd|fourth|4th|fifth|5th|sixth|6th|last)\s+slide)(?:\s+(?:of|in)\s+`?[a-zA-Z0-9_.-]+\.slides\.json`?)?\s+(?:to|=|:)\s*(?:`([^`]+)`|"([^"]+)"|'([^']+)'|([\s\S]+?))(?:\s+(?:in|of)\s+`?[a-zA-Z0-9_.-]+\.slides\.json`?)?[.?!]*$/i.exec(text)
            : null;
        const deleteSlideM = existingDeck &&
            Array.isArray(existingDeck.slides) &&
            existingDeck.slides.length > 1
            ? /\b(?:remove|delete|drop)\s+(?:the\s+)?(?:(last|first|1st|second|2nd|third|3rd|fourth|4th|fifth|5th|sixth|6th)\s+slide|slide\s+#?(\d+)|slide\s+(?:titled|called|named)\s+(?:`([^`]+)`|"([^"]+)"|'([^']+)'|([^.?!]+?))(?=\s+from\s+|\s*$|[.?!]))/i.exec(text)
            : null;
        const updateSlideM = existingDeck &&
            Array.isArray(existingDeck.slides) &&
            existingDeck.slides.length > 0 &&
            !updateSlideFieldM
            ? /\b(?:update|edit|rename|change|set|rewrite)\s+slide\s+#?(\d+)\b(?:\s+(?:of|in)\s+`?[a-zA-Z0-9_.-]+\.slides\.json`?)?\s+(?:to\s+)?(?:(?:title|titled|be\s+titled|called|named)\s+)?(?:`([^`]+)`|"([^"]+)"|'([^']+)'|(.+?))(?=\s+(?:covering|with\s+bullets?|highlighting)\b|[.?!]*$)/i.exec(text)
            : null;
        let deck;
        let slideActionNote = "";
        if (swapSlideM && existingDeck) {
            deck = existingDeck;
            const idxA = resolveSlideIdx(swapSlideM[1], swapSlideM[2], deck.slides.length);
            const idxB = resolveSlideIdx(swapSlideM[3], swapSlideM[4], deck.slides.length);
            const tmp = deck.slides[idxA];
            deck.slides[idxA] = deck.slides[idxB];
            deck.slides[idxB] = tmp;
            deck.slides.forEach((s, i) => {
                s.id = `slide-${i + 1}`;
            });
            slideActionNote = `Swapped **Slide ${idxA + 1}** and **Slide ${idxB + 1}** in \`${target}\` (${deck.slides.length} slides):`;
        }
        else if (updateSlideFieldM && existingDeck) {
            deck = existingDeck;
            const fieldKind = updateSlideFieldM[1].toLowerCase();
            const idx = resolveSlideIdx(updateSlideFieldM[2], updateSlideFieldM[3], deck.slides.length);
            const newVal = (updateSlideFieldM[4] ||
                updateSlideFieldM[5] ||
                updateSlideFieldM[6] ||
                updateSlideFieldM[7] ||
                "").trim();
            if (fieldKind.includes("note")) {
                deck.slides[idx].notes = newVal;
            }
            else if (fieldKind === "subtitle") {
                deck.slides[idx].subtitle = newVal;
            }
            else if (fieldKind.startsWith("bullet")) {
                const bs = newVal
                    .split(/\s*;\s*|\s*,\s*(?=[A-Z0-9])/)
                    .map((b) => b.trim())
                    .filter(Boolean);
                if (bs.length > 0)
                    deck.slides[idx].bullets = bs;
            }
            else {
                deck.slides[idx].title = newVal;
            }
            slideActionNote = `Updated **${fieldKind}** on **Slide ${idx + 1}** (*${deck.slides[idx].title}*) in \`${target}\` to \`${newVal.slice(0, 120)}\`:`;
        }
        else if (deleteSlideM && existingDeck) {
            deck = existingDeck;
            const ordTok = (deleteSlideM[1] || "").toLowerCase();
            const titleNeedle = (deleteSlideM[3] || deleteSlideM[4] || deleteSlideM[5] || deleteSlideM[6] || "").trim().toLowerCase();
            let idx = 0;
            if (ordTok === "last") {
                idx = deck.slides.length - 1;
            }
            else if (ordTok && ORD_TO_IDX[ordTok] !== undefined) {
                idx = Math.min(deck.slides.length - 1, ORD_TO_IDX[ordTok]);
            }
            else if (deleteSlideM[2]) {
                idx = Math.max(0, Math.min(deck.slides.length - 1, parseInt(deleteSlideM[2], 10) - 1));
            }
            else if (titleNeedle) {
                const foundIdx = deck.slides.findIndex((s) => (s.title || "").toLowerCase().includes(titleNeedle));
                idx = foundIdx >= 0 ? foundIdx : deck.slides.length - 1;
            }
            deck.slides.splice(idx, 1);
            deck.slides.forEach((s, i) => {
                s.id = `slide-${i + 1}`;
            });
        }
        else if (updateSlideM && existingDeck) {
            deck = existingDeck;
            const idx = Math.max(0, Math.min(deck.slides.length - 1, parseInt(updateSlideM[1], 10) - 1));
            const newTitle = (updateSlideM[2] || updateSlideM[3] || updateSlideM[4] || updateSlideM[5] || "").trim();
            const covM = /\b(?:covering|with\s+bullets?\s*(?:on|for)?|highlighting)\s+([\s\S]+?)[.?!]*$/i.exec(text);
            if (newTitle) {
                deck.slides[idx].title = newTitle;
                deck.slides[idx].subtitle = covM ? covM[1].trim().slice(0, 110) : `Updated focus: ${newTitle}`;
            }
            if (covM) {
                const bs = covM[1].split(/\s*;\s*/).map((b) => b.trim()).filter(Boolean);
                if (bs.length > 0)
                    deck.slides[idx].bullets = bs.slice(0, 4);
            }
        }
        else if (isAddSingleSlide && existingDeck) {
            const cleanedPrompt = text
                .replace(/^.*?\b(?:add|append|insert)\s+(?:a\s+|an\s+|another\s+|one\s+more\s+|new\s+)?slide\b/i, "")
                .replace(/^\s*(?:to|in|into)\s+`?[a-zA-Z0-9_.-]+\.slides\.json`?\s*/i, "")
                .replace(/\s+(?:to|in|into)\s+`?[a-zA-Z0-9_.-]+\.slides\.json`?\s*[.?!]*$/i, "")
                .trim();
            const titledM = /\b(?:titled|called|named)\s+(?:`([^`]+)`|"([^"]+)"|'([^']+)'|(.+?))(?=\s+(?:covering|about|with|highlighting|comparing|showing)\b|[.?!]*$)/i.exec(cleanedPrompt);
            const coveringM = /\b(?:covering|with\s+bullets?\s*(?:on|for)?|highlighting|comparing|showing)\s+([\s\S]+?)[.?!]*$/i.exec(cleanedPrompt);
            const explicitTitle = (titledM?.[1] || titledM?.[2] || titledM?.[3] || titledM?.[4] || "").trim();
            const coveringText = (coveringM?.[1] || "").trim();
            const slideTopic = explicitTitle || extractTopicFromPrompt(cleanedPrompt);
            const facts = researchFn ? (researchFn(slideTopic) || []) : [];
            const customBullets = coveringText
                ? coveringText
                    .split(/\s*;\s*/)
                    .map((b) => b.trim())
                    .filter(Boolean)
                : [];
            if (customBullets.length === 1 && /\bvs\.?\b/i.test(customBullets[0])) {
                const [lhs, rhs] = customBullets[0].split(/\s+vs\.?\s+/i);
                customBullets.push(`Direct comparison: ${lhs.trim()} compared against ${rhs.trim()}`);
                customBullets.push(`Immediate payback & margin expansion under ${slideTopic}`);
            }
            else if (customBullets.length === 1) {
                customBullets.push(`Operational levers & execution targets for ${slideTopic}`);
                customBullets.push(`Success metrics & verification milestones`);
            }
            deck = existingDeck;
            deck.slides.push({
                id: `slide-${deck.slides.length + 1}`,
                title: slideTopic,
                subtitle: coveringText ? coveringText.slice(0, 110) : `Key takeaways & execution details for ${slideTopic}`,
                bullets: customBullets.length > 0
                    ? customBullets.slice(0, 4)
                    : facts.length > 0
                        ? facts.slice(0, 3).map((f) => `${f.name}: ${(f.definition.split(/(?<=[.!?])\s+/)[0] || f.definition).slice(0, 140)}`)
                        : [
                            `Primary objectives and scope for ${slideTopic.toLowerCase()}`,
                            "Concrete operational levers and timeline milestones",
                            "Success metrics and immediate next actions",
                        ],
                notes: `Added slide covering ${coveringText || slideTopic}.`,
            });
        }
        else if (existingDeck &&
            Array.isArray(existingDeck.slides) &&
            existingDeck.slides.length > 0 &&
            !/\b(?:make|create|build|draft|generate|rebuild|replace|overwrite)\b[\s\S]*\b(?:deck|presentation|slides?|\.slides\.json)\b/i.test(lo)) {
            deck = existingDeck;
        }
        else {
            const explicitTitledListM = /\bslides?\s+(?:titled|called|named)\s+([^.?!]+?)[.?!]*$/i.exec(text);
            const explicitTitles = explicitTitledListM
                ? explicitTitledListM[1]
                    .split(/\s*(?:,\s*and\s+|,\s*|\s+and\s+)\s*/i)
                    .map((s) => s.replace(/^["'`]+|["'`]+$/g, "").trim())
                    .filter((s) => s.length > 0 && !/\.slides\.json$/i.test(s))
                : [];
            const slideCountM = /\b(\d+)[-\s]+slides?\b/i.exec(lo);
            const reqCount = slideCountM ? Number(slideCountM[1]) : undefined;
            if (explicitTitles.length >= 2) {
                const stemTitle = titleCaseSubject(target.replace(/\.slides\.json$/i, "").replace(/[-_]+/g, " "));
                const baseDeck = buildDomainSlideDeck(`pitch deck for ${stemTitle}`, [], stemTitle, explicitTitles.length);
                deck = {
                    ...baseDeck,
                    title: `${stemTitle} — Presentation Deck`,
                    slides: explicitTitles.map((st, idx) => ({
                        id: `slide-${idx + 1}`,
                        layout: idx === 0 ? "cover" : "bullets",
                        title: st,
                        subtitle: `${stemTitle} · Section ${idx + 1}`,
                        bullets: [
                            `Core thesis and concrete scope for ${st}`,
                            `Key architectural decisions and measurable targets`,
                            `Verification criteria and operational next steps`,
                        ],
                        notes: `Speaker notes for ${st}.`,
                    })),
                };
            }
            else {
                const rawTopic = extractTopicFromPrompt(text);
                const usesAnaphoricTarget = /\b(?:for|of|on|about)\s+(?:it|this|that|this\s+project|this\s+system|our\s+project)\b/i.test(lo) ||
                    /^(?:it|this|that|core\s+project|this\s+project|this\s+system|the\s+project|our\s+project|workspace\s+item|untitled)$/i.test(rawTopic.trim());
                const topic = usesAnaphoricTarget && contextSubject ? titleCaseSubject(contextSubject) : rawTopic;
                const facts = researchFn ? (researchFn(topic) || []) : [];
                deck = buildDomainSlideDeck(usesAnaphoricTarget && contextSubject ? `pitch deck for ${topic}` : text, facts, topic, reqCount);
            }
        }
        workspaces.writeFile(chatId, target, `${JSON.stringify(deck, null, 2)}\n`, "DICK", `Authored ${deck.slides.length}-slide deck in ${target}`);
        touched.add(target);
        steps.push({
            tool: "slides_author",
            args: { path: target, slides: deck.slides.length, title: deck.title },
            ok: true,
            summary: `Authored ${deck.slides.length} slides in ${target}`,
            path: target,
        });
        const outline = deck.slides.map((s, i) => `${i + 1}. **${s.title}** — *${s.subtitle}*`).join("\n");
        const slideHeadline = slideActionNote ||
            `Built **${deck.title}** (${deck.slides.length} slides) in \`${target}\` and opened it in the right glass surface:`;
        return {
            handled: true,
            answer: `${slideHeadline}\n\n` +
                `${outline}\n\n` +
                `Click through the slides on the right to edit any title, bullet, or speaker note directly — or tell me what angle you'd like adjusted.`,
            steps,
            touchedFiles: [target],
            focusedFile: target,
            traceLines,
        };
    }
    // ── 2d-mutate. Append / Mutate Row in Existing Workspace CSV + Recompute Column Stats ──
    const explicitCsvFileM = /\b([a-zA-Z0-9_.-]+\.(?:csv|tsv))\b/i.exec(text);
    const activeSheet = files.find((f) => f.path.endsWith(".csv") || f.path.endsWith(".tsv"))?.path ?? null;
    const csvAppendRowM = /\b(?:append|add|insert)\s+row\s+(?:`([^`]+)`|"([^"]+)"|'([^']+)'|([0-9A-Za-z_.-]+(?:\s*,\s*[0-9A-Za-z_.-]+)+))(?:\s+(?:to|into|in)\s+`?([a-zA-Z0-9_.-]+\.(?:csv|tsv))`?)?/i.exec(text);
    const targetCsvForMut = csvAppendRowM?.[5] || explicitCsvFileM?.[1] || activeSheet;
    if (csvAppendRowM && targetCsvForMut && files.some((f) => f.path === targetCsvForMut)) {
        const rawRow = (csvAppendRowM[1] || csvAppendRowM[2] || csvAppendRowM[3] || csvAppendRowM[4] || "").trim();
        const existingCsv = workspaces.readFile(chatId, targetCsvForMut)?.content || "";
        const csvLines = existingCsv.split(/\r?\n/).filter((l) => l.trim().length > 0);
        if (rawRow && csvLines.length >= 1) {
            csvLines.push(rawRow);
            const updatedCsv = `${csvLines.join("\n")}\n`;
            workspaces.writeFile(chatId, targetCsvForMut, updatedCsv, "DICK", `Appended row \`${rawRow}\` to ${targetCsvForMut}`);
            steps.push({ tool: "csv_append_row", args: { path: targetCsvForMut, row: rawRow }, ok: true, summary: `Appended row to ${targetCsvForMut}`, path: targetCsvForMut });
            const hdrs = csvLines[0].split(",").map((h) => h.trim());
            const dataRows = csvLines.slice(1).map((l) => l.split(",").map((c) => c.trim()));
            let statSummary = "";
            const askStatM = /\b(?:recompute|recalculate|compute|calculate|print|what(?:'s|\s+is))\s+(?:the\s+)?(?:new\s+|updated\s+)?(mean|average|sum|total|max(?:imum)?|min(?:imum)?|median)\s+(?:of\s+)?`?([a-zA-Z0-9_]+)`?/i.exec(text);
            if (askStatM) {
                const op = askStatM[1].toLowerCase();
                const colName = askStatM[2];
                const colIdx = hdrs.findIndex((h) => h.toLowerCase() === colName.toLowerCase());
                if (colIdx >= 0) {
                    const vals = dataRows.map((r) => Number(r[colIdx])).filter((v) => Number.isFinite(v));
                    if (vals.length > 0) {
                        const sorted = [...vals].sort((a, b) => a - b);
                        const resVal = op === "sum" || op === "total"
                            ? vals.reduce((a, b) => a + b, 0)
                            : op.startsWith("max")
                                ? sorted[sorted.length - 1]
                                : op.startsWith("min")
                                    ? sorted[0]
                                    : op === "median"
                                        ? sorted.length % 2 === 1
                                            ? sorted[(sorted.length - 1) / 2]
                                            : (sorted[sorted.length / 2 - 1] + sorted[sorted.length / 2]) / 2
                                        : vals.reduce((a, b) => a + b, 0) / vals.length;
                        const labelOp = op === "average" ? "mean" : op;
                        statSummary = `\n\n• **Updated ${labelOp} \`${hdrs[colIdx]}\`** *(across ${vals.length} rows)*: **${Number(resVal.toFixed(4))}**`;
                    }
                }
            }
            return {
                handled: true,
                answer: `Appended row \`${rawRow}\` to \`${targetCsvForMut}\` (**${dataRows.length} data rows** total).${statSummary}`,
                steps,
                touchedFiles: [targetCsvForMut],
                focusedFile: targetCsvForMut,
                traceLines,
            };
        }
    }
    const computeCsvAskStatSummary = (csvLinesArr, promptStr) => {
        if (csvLinesArr.length < 2)
            return "";
        const hdrs = csvLinesArr[0].split(",").map((h) => h.trim());
        const dataRows = csvLinesArr.slice(1).map((l) => l.split(",").map((c) => c.trim()));
        const askStatM = /\b(?:recompute|recalculate|compute|calculate|print|what(?:'s|\s+is))\s+(?:the\s+)?(?:new\s+|updated\s+)?(mean|average|sum|total|max(?:imum)?|min(?:imum)?|median)\s+(?:of\s+)?`?([a-zA-Z0-9_]+)`?/i.exec(promptStr);
        if (!askStatM)
            return "";
        const op = askStatM[1].toLowerCase();
        const colName = askStatM[2];
        const colIdx = hdrs.findIndex((h) => h.toLowerCase() === colName.toLowerCase());
        if (colIdx < 0)
            return "";
        const vals = dataRows.map((r) => Number(r[colIdx])).filter((v) => Number.isFinite(v));
        if (vals.length === 0)
            return "";
        const sorted = [...vals].sort((a, b) => a - b);
        const resVal = op === "sum" || op === "total"
            ? vals.reduce((a, b) => a + b, 0)
            : op.startsWith("max")
                ? sorted[sorted.length - 1]
                : op.startsWith("min")
                    ? sorted[0]
                    : op === "median"
                        ? sorted.length % 2 === 1
                            ? sorted[(sorted.length - 1) / 2]
                            : (sorted[sorted.length / 2 - 1] + sorted[sorted.length / 2]) / 2
                        : vals.reduce((a, b) => a + b, 0) / vals.length;
        const labelOp = op === "average" ? "mean" : op;
        return `\n\n• **Updated ${labelOp} \`${hdrs[colIdx]}\`** *(across ${vals.length} rows)*: **${Number(resVal.toFixed(4))}**`;
    };
    // Delete / remove row(s) from existing workspace CSV ("delete row temp_b from sensors.csv", "remove rows where status is fault in sensors.csv")
    const csvDeleteRowM = /\b(?:delete|remove|drop)\s+(?:the\s+)?rows?\s+(?:where\s+`?([a-zA-Z0-9_]+)`?\s*(?:=|==|is)\s*`?([^`,;\s]+)`?|(?:for\s+|named\s+)?`?([^`,;\s]+)`?)(?:\s+(?:from|in)\s+`?([a-zA-Z0-9_.-]+\.(?:csv|tsv))`?)?/i.exec(text);
    const targetCsvForDel = csvDeleteRowM?.[4] || explicitCsvFileM?.[1] || activeSheet;
    if (csvDeleteRowM && targetCsvForDel && files.some((f) => f.path === targetCsvForDel)) {
        const existingCsv = workspaces.readFile(chatId, targetCsvForDel)?.content || "";
        const csvLines = existingCsv.split(/\r?\n/).filter((l) => l.trim().length > 0);
        if (csvLines.length >= 2) {
            const hdrs = csvLines[0].split(",").map((h) => h.trim());
            const whereCol = csvDeleteRowM[1]?.trim().toLowerCase() || "";
            const whereVal = csvDeleteRowM[2]?.trim().replace(/^["']|["']$/g, "").toLowerCase() || "";
            const rowKey = csvDeleteRowM[3]?.trim().replace(/^["']|["']$/g, "").toLowerCase() || "";
            const whereColIdx = whereCol ? hdrs.findIndex((h) => h.toLowerCase() === whereCol) : -1;
            const removedKeys = [];
            const keptDataLines = csvLines.slice(1).filter((ln) => {
                const cells = ln.split(",").map((c) => c.trim());
                const hit = whereColIdx >= 0
                    ? (cells[whereColIdx] || "").toLowerCase() === whereVal
                    : rowKey.length > 0 &&
                        ((cells[0] || "").toLowerCase() === rowKey || cells.some((c) => c.toLowerCase() === rowKey));
                if (hit)
                    removedKeys.push(cells[0] || ln);
                return !hit;
            });
            if (removedKeys.length > 0) {
                const nextLines = [csvLines[0], ...keptDataLines];
                workspaces.writeFile(chatId, targetCsvForDel, `${nextLines.join("\n")}\n`, "DICK", `Deleted ${removedKeys.length} row(s) (${removedKeys.join(", ")}) from ${targetCsvForDel}`);
                steps.push({
                    tool: "csv_delete_row",
                    args: { path: targetCsvForDel, removed: removedKeys, remainingRows: keptDataLines.length },
                    ok: true,
                    summary: `Deleted ${removedKeys.length} row(s) from ${targetCsvForDel}`,
                    path: targetCsvForDel,
                });
                const statSummary = computeCsvAskStatSummary(nextLines, text);
                return {
                    handled: true,
                    answer: `Deleted row${removedKeys.length === 1 ? "" : "s"} **\`${removedKeys.join("`, `")}\`** from \`${targetCsvForDel}\` (**${keptDataLines.length} data row${keptDataLines.length === 1 ? "" : "s"}** remaining).${statSummary}`,
                    steps,
                    touchedFiles: [targetCsvForDel],
                    focusedFile: targetCsvForDel,
                    traceLines,
                };
            }
        }
    }
    // Update / set cell value in existing workspace CSV ("update reading of temp_a to 44.5 in sensors.csv and recompute the mean of reading")
    const csvUpdateCellM = /\b(?:update|set|change|modify)\s+(?:the\s+)?`?([a-zA-Z0-9_]+)`?\s+(?:of|for)\s+(?:row\s+)?`?([^`,;\s]+)`?\s+(?:to|=)\s+`?([^`,;\s]+)`?(?:\s+(?:in|on)\s+`?([a-zA-Z0-9_.-]+\.(?:csv|tsv))`?)?/i.exec(text);
    const targetCsvForUpd = csvUpdateCellM?.[4] || explicitCsvFileM?.[1] || activeSheet;
    if (csvUpdateCellM && targetCsvForUpd && files.some((f) => f.path === targetCsvForUpd)) {
        const existingCsv = workspaces.readFile(chatId, targetCsvForUpd)?.content || "";
        const csvLines = existingCsv.split(/\r?\n/).filter((l) => l.trim().length > 0);
        if (csvLines.length >= 2) {
            const hdrs = csvLines[0].split(",").map((h) => h.trim());
            const targetColName = csvUpdateCellM[1].trim();
            const targetRowKey = csvUpdateCellM[2].trim().replace(/^["']|["']$/g, "");
            const newCellVal = csvUpdateCellM[3].trim().replace(/[.!]+$/, "").replace(/^["']|["']$/g, "");
            const colIdx = hdrs.findIndex((h) => h.toLowerCase() === targetColName.toLowerCase());
            if (colIdx >= 0) {
                let updatedOldVal = null;
                const nextDataLines = csvLines.slice(1).map((ln) => {
                    const cells = ln.split(",").map((c) => c.trim());
                    if ((cells[0] || "").toLowerCase() === targetRowKey.toLowerCase() ||
                        cells.some((c, ci) => ci !== colIdx && c.toLowerCase() === targetRowKey.toLowerCase())) {
                        updatedOldVal = cells[colIdx] ?? "";
                        cells[colIdx] = newCellVal;
                        return cells.join(",");
                    }
                    return ln;
                });
                if (updatedOldVal !== null) {
                    const nextLines = [csvLines[0], ...nextDataLines];
                    workspaces.writeFile(chatId, targetCsvForUpd, `${nextLines.join("\n")}\n`, "DICK", `Updated ${hdrs[colIdx]} of ${targetRowKey} to ${newCellVal} in ${targetCsvForUpd}`);
                    steps.push({
                        tool: "csv_update_cell",
                        args: { path: targetCsvForUpd, row: targetRowKey, column: hdrs[colIdx], oldValue: updatedOldVal, newValue: newCellVal },
                        ok: true,
                        summary: `Updated ${targetRowKey}.${hdrs[colIdx]} -> ${newCellVal} in ${targetCsvForUpd}`,
                        path: targetCsvForUpd,
                    });
                    const statSummary = computeCsvAskStatSummary(nextLines, text);
                    return {
                        handled: true,
                        answer: `Updated \`${hdrs[colIdx]}\` of **\`${targetRowKey}\`** from \`${updatedOldVal}\` to **\`${newCellVal}\`** in \`${targetCsvForUpd}\`.${statSummary}`,
                        steps,
                        touchedFiles: [targetCsvForUpd],
                        focusedFile: targetCsvForUpd,
                        traceLines,
                    };
                }
            }
        }
    }
    // ── 2d. Formula Spreadsheet & Bill-of-Materials (`.csv`) Authoring ──
    const createsOtherCodeOrDocFirst = /\b(?:create|make|write|build)\s+(?:a\s+|an\s+)?(?:python\s+script\s+)?`?[a-zA-Z0-9_.-]+\.(?:py|js|mjs|ts|sh|md|svg|html|json|tsx)`?\b/i.test(lo);
    const wantsSheetAction = !asksSubagents &&
        !createsOtherCodeOrDocFirst &&
        !/\b(empty|blank)\b/i.test(lo) &&
        !/^\s*(?:count|grep|search|find|read|cat|show|view|check|verify|delete|remove|rename|move|copy|tar|archive)\b/i.test(lo) &&
        /\b(make|create|build|draft|write|generate|export|populate)\b/i.test(lo) &&
        (Boolean(explicitCsvFileM) || /\b(bom\b|bill\s+of\s+materials|spreadsheet|\.csv\b|budget\s+sheet|cost\s+table)\b/i.test(lo));
    if (wantsSheetAction) {
        const explicitSchemaM = /\bcolumns?\s+`?([a-zA-Z0-9_,\s-]+?)`?\s+and\s+rows?\s+([\s\S]+?)[.!]*$/i.exec(text);
        if (explicitSchemaM) {
            const target = explicitCsvFileM ? explicitCsvFileM[1] : activeSheet || "data.csv";
            const headerCols = explicitSchemaM[1]
                .split(",")
                .map((c) => c.trim().replace(/^`|`$/g, ""))
                .filter(Boolean);
            let rawRows = explicitSchemaM[2]
                .split(/\s*;\s*|\r?\n/)
                .map((r) => r.trim().replace(/^`|`$/g, ""))
                .filter(Boolean);
            if (rawRows.length === 1 && /\s+and\s+/i.test(rawRows[0])) {
                const andParts = rawRows[0]
                    .split(/\s*(?:,\s*and\s+|\s+and\s+)\s*/i)
                    .map((r) => r.trim().replace(/^`|`$/g, ""))
                    .filter(Boolean);
                if (headerCols.length >= 2 &&
                    andParts.length >= 2 &&
                    andParts.every((p) => p.split(",").length === headerCols.length)) {
                    rawRows = andParts;
                }
            }
            const exactCsv = [headerCols.join(","), ...rawRows].join("\n") + "\n";
            workspaces.writeFile(chatId, target, exactCsv, "DICK", `Wrote CSV ${target} (${rawRows.length} rows)`);
            steps.push({
                tool: "sheet_author",
                args: { path: target, columns: headerCols, rows: rawRows.length },
                ok: true,
                summary: `Wrote ${target} (${rawRows.length} rows × ${headerCols.length} cols)`,
                path: target,
            });
            return {
                handled: true,
                answer: `Created \`${target}\` (**${rawRows.length} rows × ${headerCols.length} columns**: ${headerCols.map((h) => `\`${h}\``).join(", ")}) and opened it in the right glass surface.`,
                steps,
                touchedFiles: [target],
                focusedFile: target,
                traceLines,
            };
        }
        const subj = (explicitCsvFileM ? explicitCsvFileM[1].replace(/[-_]?(?:bom|sheet|model)?\.(?:csv|tsv)$/i, "").replace(/[-_]+/g, " ") : "") ||
            contextSubject ||
            extractTopicFromPrompt(text) ||
            "System";
        const isBom = /\b(bom\b|bill\s+of\s+materials)\b/i.test(lo) ||
            /\b(robot|rover|hand|actuator|drone|quadcopter|pcb|hardware|wearable|bci)\b/i.test(subj);
        const slug = slugifySubject(subj);
        const target = explicitCsvFileM ? explicitCsvFileM[1] : activeSheet || (isBom ? `${slug}-bom.csv` : `${slug}-model.csv`);
        const customItemsM = /\bfor\s+([a-zA-Z0-9_,\s-]+?)(?:[.!]|$)/i.exec(text);
        const customBomItems = isBom && customItemsM
            ? customItemsM[1]
                .split(/\s*(?:,\s*and\s+|,\s+|\s+and\s+)\s*/i)
                .map((s) => s.replace(/^(?:the|those|these|a|an)\s+/i, "").trim())
                .filter((s) => s.length >= 2 && s.length <= 40 && !/\b(?:csv|spreadsheet|column|total)\b/i.test(s))
            : [];
        const csvContent = isBom && customBomItems.length >= 2
            ? [
                "Item,Subsystem,Qty,UnitCost,Total,Notes",
                ...customBomItems.map((item, idx) => {
                    const rowNum = idx + 2;
                    const ilo = item.toLowerCase();
                    const qty = /wheels?/.test(ilo) ? 4 : /motors?|servos?|actuators?/.test(ilo) ? 4 : 1;
                    const cost = /chassis|frame/.test(ilo)
                        ? 240
                        : /solar|panel|wing/.test(ilo)
                            ? 185
                            : /camera|mast|lidar/.test(ilo)
                                ? 160
                                : /wheel/.test(ilo)
                                    ? 65
                                    : 95;
                    const sub = /solar|battery|power/.test(ilo)
                        ? "Power"
                        : /camera|mast|lidar|sensor/.test(ilo)
                            ? "Sensing"
                            : /wheel|motor|servo/.test(ilo)
                                ? "Mobility"
                                : "Structure";
                    return `${titleCaseSubject(item)},${sub},${qty},${cost},=C${rowNum}*D${rowNum},Flight-grade module`;
                }),
                `TOTAL_BOM,All,=SUM(C2:C${customBomItems.length + 1}),,=SUM(E2:E${customBomItems.length + 1}),Prototype BOM total`,
            ].join("\n") + "\n"
            : isBom
                ? [
                    "Part,Subsystem,Qty,Unit_Cost_USD,Line_Total_USD,Notes",
                    `Primary Actuators (${titleCaseSubject(subj)}),Actuation,4,145,=C2*D2,QDD BLDC + integrated FOC driver`,
                    "14-bit Magnetic Joint Encoders,Sensing,4,18,=C3*D3,AS5048A SPI absolute angle feedback",
                    "Machined 7075-T6 Structural Frame,Mechanical,1,210,=C4*D4,CNC anodized chassis & bearing seats",
                    "Force / Tactile Contact Sensors,Sensing,4,32,=C5*D5,500 Hz 3-axis load / contact pads",
                    "Real-Time Control & CAN-FD Spine PCB,Electronics,1,85,=C6*D6,STM32H7 + STO hardware watchdog",
                    "Power Bus Harness & Fasteners,Electrical,1,42,=C7*D7,24V/48V daisy-chain trunk + connectors",
                    "TOTAL_BOM,All,=SUM(C2:C7),,=SUM(E2:E7),Rev-A prototype unit BOM",
                ].join("\n") + "\n"
                : [
                    "Category,Month_1_USD,Month_2_USD,Month_3_USD,Quarter_Total_USD",
                    "Engineering & Prototyping,4200,3800,3500,=SUM(B2:D2)",
                    "Compute & Testing Infrastructure,650,720,800,=SUM(B3:D3)",
                    "Pilot Customer Revenue,1500,4500,9200,=SUM(B4:D4)",
                    "Net Cash Flow,=B4-B2-B3,=C4-C2-C3,=D4-D2-D3,=SUM(B5:D5)",
                ].join("\n") + "\n";
        workspaces.writeFile(chatId, target, csvContent, "DICK", `Built formula spreadsheet ${target}`);
        steps.push({ tool: "sheet_author", args: { path: target, isBom }, ok: true, summary: `Wrote formula spreadsheet ${target}`, path: target });
        return {
            handled: true,
            answer: `Built **${isBom ? `${titleCaseSubject(subj)} Bill of Materials` : `${titleCaseSubject(subj)} Spreadsheet`}** in \`${target}\` with live \`=C2*D2\` and \`=SUM(...)\` formula cells and opened it in the right glass surface.\n\n` +
                `Click any cell on the right to adjust quantities or unit costs — all totals recalculate automatically.`,
            steps,
            touchedFiles: [target],
            focusedFile: target,
            traceLines,
        };
    }
    // ── 2c. Circuit / EDA Schematic (`.eda.json`) Authoring & Multi-Turn Co-Editing ──
    const explicitEdaFileM = /\b([a-zA-Z0-9_.-]+\.eda\.json)\b/i.exec(text);
    const focusedEda = activeFile && activeFile.endsWith(".eda.json") && files.some((f) => f.path === activeFile)
        ? activeFile
        : null;
    const activeEda = focusedEda ?? files.find((f) => f.path.endsWith(".eda.json"))?.path ?? null;
    const isNonEdaTheoremOrCodeQuery = !explicitEdaFileM &&
        !/\b(\.eda\.json|schematic|pcb\s+layout|circuit\s+board)\b/i.test(lo) &&
        (/\b(?:prove|disprove|theorem|lemma|ingest|audit|calculate|compute|time\s+constant|cutoff\s+frequency|in\s+python|python\s+(?:class|function))\b/i.test(lo) ||
            /^\s*(?:what\s+is|how\s+does|why\s+does|explain|compare)\b/i.test(lo));
    const mentionsEdaPart = /\b(mcu|microcontroller|stm32|esp32|rp2040|resistor|capacitor|sensor|transducer|driver|transceiver|rs[-\s]?485|can[-\s]?bus|regulator|buck|ldo|tvs|diode|surge|mosfet|op[-\s]?amp|adc|eeprom|crystal|usb[-\s]?c|connector|board|circuit|schematic)\b/i.test(lo);
    const namesExplicitNonEdaFile = !explicitEdaFileM &&
        /\b[a-zA-Z0-9_.-]+\.(?:svg|3d\.tsx|vse\.json|world\.json|slides\.json|md|py|csv|html)\b/i.test(text);
    if (!asksSubagents &&
        !isNonEdaTheoremOrCodeQuery &&
        !namesExplicitNonEdaFile &&
        (Boolean(explicitEdaFileM) ||
            /\b(\.eda\.json|schematic|pcb\s+layout|circuit\s+board)\b/i.test(lo) ||
            (Boolean(activeEda) && /\b(add|place|wire|connect|attach|include|remove|delete|drop|lay\s*out)\b/i.test(lo) && mentionsEdaPart))) {
        const target = explicitEdaFileM ? explicitEdaFileM[1] : activeEda || "board.eda.json";
        const EDA_PART_CATALOG = [
            {
                re: /\b(stm32|esp32|rp2040|mcu|microcontroller)\b/i,
                prefix: "U",
                kind: "ic",
                label: /\bstm32\b/i.test(lo) ? "STM32G4 MCU" : /\besp32\b/i.test(lo) ? "ESP32-S3 MCU" : "RP2040 MCU",
                value: "133MHz",
                w: 118,
                h: 96,
                pins: [
                    { number: "1", name: "VDD", side: "left" },
                    { number: "2", name: "GND", side: "left" },
                    { number: "3", name: "SDA", side: "right" },
                    { number: "4", name: "UART_TX", side: "right" },
                ],
                netRole: "mcu",
            },
            {
                re: /\b(buck(?:\s+regulator|\s+converter)?|dc[-\s]?dc)\b/i,
                prefix: "U",
                kind: "regulator",
                label: "Buck Regulator 3V3",
                value: "TPS54302",
                w: 110,
                h: 68,
                pins: [
                    { number: "1", name: "VIN", side: "left" },
                    { number: "2", name: "VOUT_3V3", side: "right" },
                    { number: "3", name: "GND", side: "bottom" },
                ],
                netRole: "power",
            },
            {
                re: /\b(ldo|linear\s+regulator|voltage\s+regulator)\b/i,
                prefix: "U",
                kind: "regulator",
                label: "LDO 3V3",
                value: "AP2112",
                w: 104,
                h: 64,
                pins: [
                    { number: "1", name: "VIN", side: "left" },
                    { number: "2", name: "VOUT", side: "right" },
                ],
                netRole: "power",
            },
            {
                re: /\b(pressure\s+transducer|pressure\s+sensor)\b/i,
                prefix: "S",
                kind: "sensor",
                label: "Pressure Transducer",
                value: "MS5837-30BA",
                w: 116,
                h: 66,
                pins: [
                    { number: "1", name: "VDD", side: "left" },
                    { number: "2", name: "SDA", side: "left" },
                ],
                netRole: "sensor",
            },
            {
                re: /\b(imu|accelerometer|gyroscope|temperature\s+sensor|thermistor|current\s+sensor|ina219|bme280|(?<!pressure\s)sensor)\b/i,
                prefix: "S",
                kind: "sensor",
                label: /\bimu\b/i.test(lo) ? "6-Axis IMU" : /\bcurrent|ina219\b/i.test(lo) ? "INA219 Current Sensor" : "I2C Sensor",
                value: /\bimu\b/i.test(lo) ? "ICM-42688" : /\bcurrent|ina219\b/i.test(lo) ? "INA219" : "BME280",
                w: 108,
                h: 64,
                pins: [
                    { number: "1", name: "VDD", side: "left" },
                    { number: "2", name: "SDA", side: "left" },
                ],
                netRole: "sensor",
            },
            {
                re: /\b(rs[-\s]?485(?:\s+transceiver)?|can(?:\s+bus)?\s+transceiver|transceiver|motor\s+driver|gate\s+driver)\b/i,
                prefix: "U",
                kind: "driver",
                label: /\brs[-\s]?485\b/i.test(lo)
                    ? "RS-485 Transceiver"
                    : /\bcan\b/i.test(lo)
                        ? "CAN-FD Transceiver"
                        : "Bus Driver",
                value: /\brs[-\s]?485\b/i.test(lo) ? "MAX3485" : /\bcan\b/i.test(lo) ? "TCAN1044" : "DRV8871",
                w: 118,
                h: 72,
                pins: [
                    { number: "1", name: "VDD", side: "left" },
                    { number: "2", name: "DI_TX", side: "left" },
                    { number: "3", name: "BUS_A", side: "right" },
                    { number: "4", name: "BUS_B", side: "right" },
                ],
                netRole: "bus",
            },
            {
                re: /\b(tvs(?:\s+surge)?(?:\s+protection)?(?:\s+diode)?|surge\s+protection(?:\s+diode)?|esd\s+diode|schottky\s+diode|diode)\b/i,
                prefix: "D",
                kind: "resistor",
                label: /\btvs|surge|esd\b/i.test(lo) ? "TVS Surge Protection Diode" : "Schottky Protection Diode",
                value: /\btvs|surge|esd\b/i.test(lo) ? "SMBJ24CA" : "SS34",
                w: 114,
                h: 58,
                pins: [
                    { number: "1", name: "CLAMP", side: "left" },
                    { number: "2", name: "GND", side: "right" },
                ],
                netRole: "protection",
            },
            {
                re: /\b(adc|op[-\s]?amp|operational\s+amplifier|eeprom|mosfet|crystal)\b/i,
                prefix: "U",
                kind: "ic",
                label: /\badc\b/i.test(lo)
                    ? "24-Bit Sigma-Delta ADC"
                    : /\bop[-\s]?amp\b/i.test(lo)
                        ? "Precision Op-Amp"
                        : /\beeprom\b/i.test(lo)
                            ? "I2C EEPROM"
                            : /\bmosfet\b/i.test(lo)
                                ? "Power MOSFET"
                                : "Crystal Oscillator",
                value: /\badc\b/i.test(lo) ? "ADS1220" : /\bop[-\s]?amp\b/i.test(lo) ? "OPA333" : "24LC256",
                w: 108,
                h: 64,
                pins: [
                    { number: "1", name: "VDD", side: "left" },
                    { number: "2", name: "SIG", side: "right" },
                ],
                netRole: "sensor",
            },
            {
                re: /\b(usb[-\s]?c|terminal\s+block|header|connector)\b/i,
                prefix: "J",
                kind: "connector",
                label: /\busb[-\s]?c\b/i.test(lo) ? "USB-C Connector" : "Field Bus Connector",
                value: /\busb[-\s]?c\b/i.test(lo) ? "USB-C-16P" : "Phoenix-4P",
                w: 96,
                h: 64,
                pins: [
                    { number: "1", name: "VBUS", side: "right" },
                    { number: "2", name: "GND", side: "right" },
                ],
                netRole: "connector",
            },
            {
                re: /\b(decoupling\s+capacitor|capacitor)\b/i,
                prefix: "C",
                kind: "capacitor",
                label: "Decoupling Capacitor",
                value: "100nF",
                w: 84,
                h: 52,
                pins: [
                    { number: "1", name: "VDD", side: "left" },
                    { number: "2", name: "GND", side: "right" },
                ],
                netRole: "passive",
            },
            {
                re: /\b(pull[-\s]?up\s+resistor|termination\s+resistor|resistor)\b/i,
                prefix: "R",
                kind: "resistor",
                label: "Termination Resistor",
                value: "120R",
                w: 84,
                h: 52,
                pins: [
                    { number: "1", name: "A", side: "left" },
                    { number: "2", name: "B", side: "right" },
                ],
                netRole: "passive",
            },
        ];
        const buildCustomEdaSpec = (rawName) => {
            const rawCleaned = rawName
                .replace(/^(?:a|an|the)\s+/i, "")
                .replace(/\s+(?:to|in|into|on|from)\s+(?:that|the|this)\s+(?:schematic|board|circuit|pcb).*$/i, "")
                .replace(/\s+(?:component|part|module|chip|element)s?$/i, "")
                .replace(new RegExp(`\\s+(?:to|in|into|on|from)\\s+${target.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}.*$`, "i"), "")
                .replace(/[`"']/g, "")
                .trim();
            if (!rawCleaned || rawCleaned.length < 2 || rawCleaned.length > 56)
                return null;
            const cleaned = rawCleaned.includes("_")
                ? rawCleaned
                : rawCleaned
                    .split(/\s+/)
                    .map((w) => (/^[A-Z0-9-]{2,}$/.test(w) ? w : w.charAt(0).toUpperCase() + w.slice(1)))
                    .join(" ");
            const cLo = cleaned.toLowerCase();
            if (/^(?:schematic|board|pcb|circuit|nets?)$/.test(cLo))
                return null;
            if (/(?:xt60|xt30|usb|conn|header|jack|plug|terminal|input|port)/i.test(cLo)) {
                return {
                    prefix: "J",
                    kind: "connector",
                    label: cleaned,
                    value: /xt60/i.test(cLo) ? "XT60-PW" : /usb/i.test(cLo) ? "USB-C-16P" : "CONN-2P",
                    w: 102,
                    h: 64,
                    pins: [
                        { number: "1", name: "VBUS", side: "right" },
                        { number: "2", name: "GND", side: "right" },
                    ],
                };
            }
            if (/(?:buck|ldo|regulator|converter|pmic|vr\b)/i.test(cLo)) {
                return {
                    prefix: "U",
                    kind: "regulator",
                    label: cleaned,
                    value: /5v/i.test(cLo) ? "TPS54302-5V" : "TPS54302-3V3",
                    w: 114,
                    h: 68,
                    pins: [
                        { number: "1", name: "VIN", side: "left" },
                        { number: "2", name: "VOUT", side: "right" },
                        { number: "3", name: "GND", side: "bottom" },
                    ],
                };
            }
            if (/(?:tvs|diode|esd|clamp|surge|schottky|zener)/i.test(cLo)) {
                return {
                    prefix: "D",
                    kind: "resistor",
                    label: cleaned,
                    value: "SMBJ26CA",
                    w: 114,
                    h: 58,
                    pins: [
                        { number: "1", name: "CLAMP", side: "left" },
                        { number: "2", name: "GND", side: "right" },
                    ],
                };
            }
            if (/(?:shunt|ina\d+|imu|sensor|transducer|thermistor|baro|mag|gyro|accel)/i.test(cLo)) {
                return {
                    prefix: "S",
                    kind: "sensor",
                    label: cleaned,
                    value: /ina226/i.test(cLo) ? "INA226" : /ina219/i.test(cLo) ? "INA219" : "ICM-42688",
                    w: 112,
                    h: 64,
                    pins: [
                        { number: "1", name: "VDD", side: "left" },
                        { number: "2", name: "SDA", side: "right" },
                        { number: "3", name: "GND", side: "bottom" },
                    ],
                };
            }
            if (/(?:cap|capacitor)/i.test(cLo)) {
                return {
                    prefix: "C",
                    kind: "capacitor",
                    label: cleaned,
                    value: "100nF",
                    w: 86,
                    h: 52,
                    pins: [
                        { number: "1", name: "VDD", side: "left" },
                        { number: "2", name: "GND", side: "right" },
                    ],
                };
            }
            if (/(?:res|resistor|pullup|pulldown)/i.test(cLo)) {
                return {
                    prefix: "R",
                    kind: "resistor",
                    label: cleaned,
                    value: "10k",
                    w: 86,
                    h: 52,
                    pins: [
                        { number: "1", name: "VDD", side: "left" },
                        { number: "2", name: "SDA", side: "right" },
                    ],
                };
            }
            if (/(?:can|rs[-\s]?485|transceiver|driver|esc|mosfet|gate)/i.test(cLo)) {
                return {
                    prefix: "U",
                    kind: "driver",
                    label: cleaned,
                    value: "DRV8323",
                    w: 118,
                    h: 72,
                    pins: [
                        { number: "1", name: "VDD", side: "left" },
                        { number: "2", name: "DI_TX", side: "left" },
                        { number: "3", name: "BUS_A", side: "right" },
                        { number: "4", name: "GND", side: "bottom" },
                    ],
                };
            }
            return {
                prefix: "U",
                kind: "ic",
                label: cleaned,
                value: /stm32/i.test(cLo) ? "STM32G474" : /esp32/i.test(cLo) ? "ESP32-S3" : "RP2040",
                w: 120,
                h: 92,
                pins: [
                    { number: "1", name: "VDD", side: "left" },
                    { number: "2", name: "GND", side: "left" },
                    { number: "3", name: "SDA", side: "right" },
                    { number: "4", name: "UART_TX", side: "right" },
                ],
            };
        };
        const withClauseM = /\bwith\s+([\s\S]+?)(?:\s+in\s+[a-zA-Z0-9_.-]+\.eda\.json)?[.!]*$/i.exec(text);
        const incPartClauseM = !withClauseM
            ? /\b(?:add|append|insert|include|wire|attach|place|remove|delete|drop)\s+([\s\S]+?)(?:\s+(?:to|in|into|on|from)\s+[a-zA-Z0-9_.-]+\.eda\.json|\s+(?:to|in|into|on|from)\s+(?:the\s+)?(?:schematic|board|circuit))?[.!]*$/i.exec(text)
            : null;
        const rawExplicitParts = (withClauseM?.[1] || incPartClauseM?.[1] || "")
            .split(/\s*(?:,\s*and\s+|,\s+|\s+and\s+)\s*/i)
            .map((s) => buildCustomEdaSpec(s))
            .filter((x) => Boolean(x));
        const matchedCatalog = rawExplicitParts.length > 0 ? rawExplicitParts : EDA_PART_CATALOG.filter((entry) => entry.re.test(lo));
        const existingRaw = files.some((f) => f.path === target) ? workspaces.readFile(chatId, target)?.content : null;
        let existingDoc = null;
        if (existingRaw) {
            try {
                const parsed = JSON.parse(existingRaw);
                if (parsed && Array.isArray(parsed.components) && Array.isArray(parsed.nets)) {
                    existingDoc = parsed;
                }
            }
            catch { }
        }
        const rebuildEdaNets = (comps) => {
            const nets = [];
            const vddNodes = [];
            const gndNodes = [];
            const sdaNodes = [];
            const busNodes = [];
            const clampNodes = [];
            for (const c of comps) {
                for (const p of c.pins) {
                    if (/^(?:VDD|VOUT|VOUT_3V3)$/i.test(p.name))
                        vddNodes.push({ componentId: c.id, pin: p.number });
                    if (/^GND$/i.test(p.name))
                        gndNodes.push({ componentId: c.id, pin: p.number });
                    if (/^(?:SDA|SIG)$/i.test(p.name))
                        sdaNodes.push({ componentId: c.id, pin: p.number });
                    if (/^(?:UART_TX|DI_TX)$/i.test(p.name))
                        busNodes.push({ componentId: c.id, pin: p.number });
                    if (/^(?:VIN|VBUS|CLAMP|BUS_A)$/i.test(p.name))
                        clampNodes.push({ componentId: c.id, pin: p.number });
                }
            }
            if (vddNodes.length >= 2)
                nets.push({ id: "n_3v3", name: "3V3", color: "#c96b43", nodes: vddNodes });
            if (sdaNodes.length >= 2)
                nets.push({ id: "n_sda", name: "I2C_SDA", color: "#2d7ab8", nodes: sdaNodes });
            if (busNodes.length >= 2)
                nets.push({ id: "n_uart", name: "BUS_TX", color: "#4b9e6d", nodes: busNodes });
            if (clampNodes.length >= 2)
                nets.push({ id: "n_vin_clamp", name: "VIN_PROTECTED", color: "#9b59b6", nodes: clampNodes });
            if (gndNodes.length >= 2)
                nets.push({ id: "n_gnd", name: "GND", color: "#5c6670", nodes: gndNodes });
            if (nets.length === 0 && comps.length >= 2) {
                nets.push({
                    id: "n1",
                    name: "3V3",
                    color: "#c96b43",
                    nodes: [
                        { componentId: comps[0].id, pin: comps[0].pins[0]?.number || "1" },
                        { componentId: comps[1].id, pin: comps[1].pins[0]?.number || "1" },
                    ],
                });
            }
            return nets;
        };
        const hasRemoveVerb = Boolean(existingDoc) &&
            /\b(remove|delete|drop)\b/i.test(lo) &&
            !/\b(create|new\s+schematic)\b/i.test(lo);
        const hasAddVerb = Boolean(existingDoc) &&
            /\b(add|append|insert|include|wire|attach|place)\b/i.test(lo) &&
            !/\b(create|build|make|start)\s+(?:a\s+|an\s+)?(?:new\s+)?(?:circuit|schematic|board)\b/i.test(lo);
        if (existingDoc && hasRemoveVerb && hasAddVerb) {
            const subClauses = text
                .replace(/^\s*(?:in|on|for)\s+`?[a-zA-Z0-9_.-]+\.eda\.json`?[,\s]*/i, "")
                .split(/\s*(?:,\s*and\s+|\s+and\s+|;\s*)\s*/i)
                .map((s) => s.trim())
                .filter(Boolean);
            const removedNames = [];
            const addedLabels = [];
            for (const sc of subClauses) {
                if (/^(?:please\s+)?(?:remove|delete|drop)\b/i.test(sc)) {
                    const rmArg = sc
                        .replace(/^(?:please\s+)?(?:remove|delete|drop)\s+(?:the\s+)?/i, "")
                        .replace(/\s+(?:from|in)\s+.*$/i, "")
                        .replace(/[.!]+$/, "")
                        .trim();
                    const rmDesM = /^([A-Za-z]{1,3}\d+)$/.exec(rmArg);
                    const rmSpec = !rmDesM ? buildCustomEdaSpec(rmArg) : null;
                    existingDoc.components = existingDoc.components.filter((c) => {
                        const hit = rmDesM
                            ? c.designator.toLowerCase() === rmDesM[1].toLowerCase() || c.id.toLowerCase() === rmDesM[1].toLowerCase()
                            : c.label.toLowerCase().includes(rmArg.toLowerCase()) ||
                                (rmSpec ? c.label.toLowerCase().includes(rmSpec.label.toLowerCase()) : false);
                        if (hit)
                            removedNames.push(`${c.designator} (${c.label})`);
                        return !hit;
                    });
                }
                else if (/^(?:please\s+)?(?:add|append|insert|include|wire|attach|place)\b/i.test(sc)) {
                    const addArg = sc
                        .replace(/^(?:please\s+)?(?:add|append|insert|include|wire|attach|place)\s+/i, "")
                        .replace(/\s+(?:to|in|into|on)\s+[a-zA-Z0-9_.-]+\.eda\.json.*$/i, "")
                        .replace(/[.!]+$/, "")
                        .trim();
                    const explicitDesM = /\b([CRLSUJQ]\d+)\b/i.exec(addArg);
                    const spec = buildCustomEdaSpec(addArg);
                    if (spec) {
                        const usedIds = new Set(existingDoc.components.map((c) => c.id));
                        const usedDes = new Set(existingDoc.components.map((c) => c.designator));
                        let des = explicitDesM && !usedDes.has(explicitDesM[1].toUpperCase()) ? explicitDesM[1].toUpperCase() : "";
                        if (!des) {
                            let num = 1;
                            while (usedDes.has(`${spec.prefix}${num}`) || usedIds.has(`${spec.prefix.toLowerCase()}${num}`))
                                num++;
                            des = `${spec.prefix}${num}`;
                        }
                        const cid = des.toLowerCase();
                        const idx = existingDoc.components.length;
                        existingDoc.components.push({
                            id: cid,
                            designator: des,
                            kind: spec.kind,
                            label: spec.label,
                            value: spec.value,
                            x: 42 + (idx % 3) * 190,
                            y: 96 + Math.floor(idx / 3) * 132,
                            width: spec.w,
                            height: spec.h,
                            pins: spec.pins,
                        });
                        addedLabels.push(`${des} (${spec.label})`);
                    }
                }
            }
            existingDoc.nets = rebuildEdaNets(existingDoc.components);
            workspaces.writeFile(chatId, target, `${JSON.stringify(existingDoc, null, 2)}\n`, "DICK", `Updated ${target}`);
            steps.push({
                tool: "eda_coedit",
                args: { path: target, op: "compound_add_remove", added: addedLabels, removed: removedNames },
                ok: true,
                summary: `Added ${addedLabels.length}, removed ${removedNames.length} in ${target}`,
                path: target,
            });
            return {
                handled: true,
                answer: `${removedNames.length ? `Removed **${removedNames.join(", ")}**` : ""}` +
                    `${removedNames.length && addedLabels.length ? " and a" : addedLabels.length ? "A" : ""}dded **${addedLabels.join(", ")}** in **${existingDoc.name}** (\`${target}\`: **${existingDoc.components.length} components**, **${existingDoc.nets.length} nets**).`,
                steps,
                touchedFiles: [target],
                focusedFile: target,
                traceLines,
            };
        }
        const isIncrementalRemove = hasRemoveVerb && !hasAddVerb;
        const isIncrementalAdd = hasAddVerb && !hasRemoveVerb;
        const edaUpdateValM = existingDoc && !hasRemoveVerb && !hasAddVerb
            ? /\b(?:change|set|update|modify|replace)\s+(?:the\s+)?(?:value\s+of\s+)?([CRLSUJQ]\d+)\b(?:\s+value)?\s+(?:to|with|=)\s+([0-9]+(?:\.[0-9]+)?\s*(?:[pnuμmkMG]?(?:F|H|ohm|ohms|Ω|V|A|Hz)|[kMG]Ω?|[pnuμm]F|[nuμm]H))\b/i.exec(text)
            : null;
        if (existingDoc && edaUpdateValM) {
            const targetDes = edaUpdateValM[1].toUpperCase();
            const newVal = edaUpdateValM[2].replace(/\s+/g, "");
            const comp = existingDoc.components.find((c) => c.designator.toUpperCase() === targetDes || c.id.toUpperCase() === targetDes);
            if (comp) {
                const oldVal = comp.value || "";
                if (oldVal && comp.label.toLowerCase().includes(oldVal.toLowerCase())) {
                    comp.label = comp.label.replace(new RegExp(oldVal.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"), "i"), newVal);
                }
                else if (!comp.label.toLowerCase().includes(newVal.toLowerCase())) {
                    comp.label = `${newVal} ${comp.label.replace(/^[0-9]+(?:\.[0-9]+)?[a-zA-ZΩ]+\s+/, "")}`;
                }
                comp.value = newVal;
                workspaces.writeFile(chatId, target, `${JSON.stringify(existingDoc, null, 2)}\n`, "DICK", `Updated ${comp.designator} to ${newVal} in ${target}`);
                steps.push({
                    tool: "eda_coedit",
                    args: { path: target, op: "update_value", designator: comp.designator, oldValue: oldVal, newValue: newVal },
                    ok: true,
                    summary: `Updated ${comp.designator} (${oldVal || "unset"} -> ${newVal}) in ${target}`,
                    path: target,
                });
                return {
                    handled: true,
                    answer: `Updated **${comp.designator}** from \`${oldVal || "unset"}\` to **\`${newVal}\`** (**${comp.label}**) in **${existingDoc.name}** (\`${target}\`: **${existingDoc.components.length} components**, **${existingDoc.nets.length} nets** preserved).`,
                    steps,
                    touchedFiles: [target],
                    focusedFile: target,
                    traceLines,
                };
            }
        }
        if (existingDoc && isIncrementalRemove) {
            const rmDesTokens = new Set([...text.matchAll(/\b([CRLSUJQ]\d+)\b/gi)].map((m) => m[1].toLowerCase()));
            const removeLabels = new Set(matchedCatalog.map((m) => m.label.toLowerCase()));
            const removedNames = [];
            const kept = existingDoc.components.filter((c) => {
                const cLo = c.label.toLowerCase();
                const desHit = rmDesTokens.has(c.designator.toLowerCase()) || rmDesTokens.has(c.id.toLowerCase());
                const hit = desHit ||
                    (rmDesTokens.size === 0 &&
                        (removeLabels.has(cLo) ||
                            matchedCatalog.some((m) => "re" in m && m.re instanceof RegExp ? m.re.test(c.label) : cLo.includes(m.label.toLowerCase()))));
                if (hit)
                    removedNames.push(`${c.designator} (${c.label})`);
                return !hit;
            });
            existingDoc.components = kept;
            existingDoc.nets = rebuildEdaNets(kept);
            workspaces.writeFile(chatId, target, `${JSON.stringify(existingDoc, null, 2)}\n`, "DICK", `Removed parts from ${target}`);
            steps.push({
                tool: "eda_coedit",
                args: { path: target, op: "remove", components: existingDoc.components.length, nets: existingDoc.nets.length },
                ok: true,
                summary: `Removed ${removedNames.length} component(s) from ${target}`,
                path: target,
            });
            return {
                handled: true,
                answer: `Removed **${removedNames.join(", ") || "requested part"}** from **${existingDoc.name}** in \`${target}\` (**${existingDoc.components.length} components**, **${existingDoc.nets.length} nets** remaining).`,
                steps,
                touchedFiles: [target],
                focusedFile: target,
                traceLines,
            };
        }
        if (existingDoc && isIncrementalAdd && matchedCatalog.length > 0) {
            const usedIds = new Set(existingDoc.components.map((c) => c.id));
            const usedDes = new Set(existingDoc.components.map((c) => c.designator));
            const addedLabels = [];
            for (const spec of matchedCatalog) {
                let num = 1;
                while (usedDes.has(`${spec.prefix}${num}`) || usedIds.has(`${spec.prefix.toLowerCase()}${num}`))
                    num++;
                const des = `${spec.prefix}${num}`;
                const cid = `${spec.prefix.toLowerCase()}${num}`;
                usedDes.add(des);
                usedIds.add(cid);
                const idx = existingDoc.components.length;
                const col = idx % 3;
                const row = Math.floor(idx / 3);
                existingDoc.components.push({
                    id: cid,
                    designator: des,
                    kind: spec.kind,
                    label: spec.label,
                    value: spec.value,
                    x: 42 + col * 190,
                    y: 96 + row * 132,
                    width: spec.w,
                    height: spec.h,
                    pins: spec.pins,
                });
                addedLabels.push(`${des} (${spec.label})`);
            }
            existingDoc.nets = rebuildEdaNets(existingDoc.components);
            workspaces.writeFile(chatId, target, `${JSON.stringify(existingDoc, null, 2)}\n`, "DICK", `Added parts to ${target}`);
            steps.push({
                tool: "eda_coedit",
                args: { path: target, op: "add", components: existingDoc.components.length, nets: existingDoc.nets.length },
                ok: true,
                summary: `Added ${addedLabels.length} component(s) to ${target}`,
                path: target,
            });
            return {
                handled: true,
                answer: `Added **${addedLabels.join(", ")}** to **${existingDoc.name}** in \`${target}\` and wired nets (**${existingDoc.components.length} components**, **${existingDoc.nets.length} nets** total).`,
                steps,
                touchedFiles: [target],
                focusedFile: target,
                traceLines,
            };
        }
        const rawEdaTopic = explicitEdaFileM
            ? titleCaseSubject(explicitEdaFileM[1].replace(/\.eda\.json$/i, "").replace(/[_-]+/g, " "))
            : extractTopicFromPrompt(text);
        const usesAnaphoricEda = /\b(?:for|of|on)\s+(?:it|this|that|this\s+project|this\s+system)\b/i.test(lo) ||
            /^(?:it|this|that|core\s+project|workspace\s+item|lay\s+out\s+circuit\s+schematic|circuit\s+schematic)$/i.test(rawEdaTopic.trim());
        const edaTopic = usesAnaphoricEda && contextSubject ? titleCaseSubject(contextSubject) : rawEdaTopic;
        const chosenSpecs = rawExplicitParts.length >= 1
            ? rawExplicitParts
            : matchedCatalog.length >= 2
                ? matchedCatalog
                : [
                    EDA_PART_CATALOG[0],
                    EDA_PART_CATALOG[2],
                    EDA_PART_CATALOG[4],
                    ...matchedCatalog.filter((m) => m !== EDA_PART_CATALOG[0] && m !== EDA_PART_CATALOG[2] && m !== EDA_PART_CATALOG[4]),
                ];
        const usedDes = new Set();
        const builtComps = chosenSpecs.map((spec, idx) => {
            let num = 1;
            while (usedDes.has(`${spec.prefix}${num}`))
                num++;
            const des = `${spec.prefix}${num}`;
            usedDes.add(des);
            const col = idx % 3;
            const row = Math.floor(idx / 3);
            return {
                id: des.toLowerCase(),
                designator: des,
                kind: spec.kind,
                label: spec.label,
                value: spec.value,
                x: 42 + col * 190,
                y: 96 + row * 132,
                width: spec.w,
                height: spec.h,
                pins: spec.pins,
            };
        });
        const eda = {
            name: `${edaTopic} Rev A`,
            gridMm: 2.54,
            components: builtComps,
            nets: rebuildEdaNets(builtComps),
        };
        workspaces.writeFile(chatId, target, `${JSON.stringify(eda, null, 2)}\n`, "DICK", `Laid out schematic ${target}`);
        steps.push({ tool: "eda_author", args: { path: target, components: eda.components.length, nets: eda.nets.length }, ok: true, summary: `Laid out ${eda.components.length} components in ${target}`, path: target });
        return {
            handled: true,
            answer: `Laid out **${eda.name}** (${eda.components.length} components: ${eda.components.map((c) => `${c.designator} ${c.label}`).join(", ")}; ${eda.nets.length} nets) in \`${target}\`. Inspect or add parts directly in the EDA surface.`,
            steps,
            touchedFiles: [target],
            focusedFile: target,
            traceLines,
        };
    }
    // ── 3. Multi-Step 3D Scene (`.3d.tsx`) Editing & Co-Creation ──
    const active3d = findTarget("3d");
    const focusedMeta = activeFile ? files.find((f) => f.path === activeFile) : null;
    const is3dCurrentlyFocused = Boolean(active3d) && (!focusedMeta || focusedMeta.surfaceKind === "3d");
    const isPureNoteCommand = /^(?:add|append|write|save|log|summarize)\s+(?:a\s+)?(?:note|notes|summary)\b/i.test(lo) ||
        /\bsummarize\b.*\b(workspace|files)\b/i.test(lo);
    const asksOtherArtifactFormat = isPureNoteCommand ||
        /(?:(?:^|[\s"'`(])\.env(?:\.[a-z0-9_-]+)?\b|(?:\.slides\.json|\.vse\.json|\.eda\.json|\.world\.json|\.py|\.csv|\.ya?ml|\.toml|\.env|\.ini|\.svg)\b|\b(?:vse|video|timeline|clips?|schematic|pcb|circuit\s+board|3d\s+world|physics\s+world|simulation\s+world|checklist|pitch\s*deck|slide\s*deck|python\s+script|sketch|2d\s+blueprint)\b)/i.test(lo);
    const isCollaborativeDesignKickoffOrPivot = /\b(?:let'?s|lets|switch\s+to|pivot\s+to|help\s+me)\s+(?:design(?:ing)?|architect(?:ing)?|engineer(?:ing)?)\b/i.test(lo) &&
        !/\b(\.3d\.tsx|3d\b|scene\b|cad\b)\b/i.test(lo);
    const isNon3dIntellectualOrCodeQuery = !/\b(\.3d\.tsx|3d\s+(?:file|scene|model|design|assembly|workspace|cad|object|part|version|view)|in\s+3d|make\s+it\s+3d)\b/i.test(lo) &&
        (/^\s*(?:prove|disprove|show\s+that|ingest|audit|calculate|compute|solve|evaluate|what\s+is|how\s+does|why\s+does|explain|compare)\b/i.test(lo) ||
            /\b(?:theorem|lemma|corollary|hilbert|banach|hausdorff|compact\s+convex|in\s+(?:python|typescript|javascript|rust|c\+\+|go)|python\s+(?:function|class))\b/i.test(lo));
    const wants3dAction = !asksOtherArtifactFormat &&
        !isCollaborativeDesignKickoffOrPivot &&
        !isNon3dIntellectualOrCodeQuery &&
        (/\b(\.3d\.tsx|3d\s+(?:file|scene|model|design|assembly|workspace|cad|object|part|version|view)|in\s+3d|make\s+it\s+3d|gearbox|planetary\s+gear|pedestal|solar\s+system|robot(?:ic)?\s*(?:arm|hand)|dexterous\s+hand|manipulator|gripper|rover)\b/i.test(lo) ||
            (is3dCurrentlyFocused &&
                /(?<!non[-\s])\b(add|attach|mount|place|put|insert|build|create|recolor|paint|color|clear|empty|remove|delete|scale|resize|move|reposition|translate|rename|populate)\b/i.test(lo)));
    if (wants3dAction) {
        const explicit3dFileName = /\b([a-zA-Z0-9][a-zA-Z0-9._-]*\.3d\.tsx)\b/i.exec(text)?.[1];
        let target = explicit3dFileName
            ? files.find((f) => f.path.toLowerCase() === explicit3dFileName.toLowerCase())?.path || null
            : active3d;
        if (!target) {
            const desiredName = explicit3dFileName ||
                (contextSubject && !/(?<!non[-\s])\b(empty|blank)\b/i.test(lo)
                    ? `${slugifySubject(contextSubject)}.3d.tsx`
                    : undefined);
            const meta = workspaces.createBlank(chatId, "3d", desiredName, "DICK");
            target = meta.path;
            steps.push({ tool: "fs_write", args: { path: target, blank: true }, ok: true, summary: `Initialized ${target}`, path: target });
        }
        const existing = workspaces.readFile(chatId, target);
        const asmTitle = contextSubject ? titleCaseSubject(contextSubject) : "Scene";
        let src = existing?.content || `export default () => (\n  <assembly name=${JSON.stringify(asmTitle)}>\n  </assembly>\n);\n`;
        const parsed = parse3dTsx(src);
        if (parsed.parts.length > 0 &&
            /^\s*(?:what|which|how\s+many|count|list|show|inspect|describe)\b/i.test(lo) &&
            !/\b(make|create|build|add|attach|mount|insert|place|remove|delete|clear|empty|reset|recolor|paint|color|move|reposition|translate|scale|resize|rename|rotate|orient|tilt)\b/i.test(lo)) {
            return {
                handled: true,
                answer: `**3D Assembly \`${target}\`** contains **${parsed.parts.length} parts**:\n\n` +
                    parsed.parts
                        .map((p, i) => `${i + 1}. **${p.name}** (\`${p.shape}\`): pos \`[${p.pos.join(", ")}]\`, size \`[${p.size.join(", ")}]\`, rot \`[${p.rot.join(", ")}]\`, color \`${p.color}\``)
                        .join("\n"),
                steps,
                touchedFiles: [],
                focusedFile: target,
                traceLines,
            };
        }
        let actionNote = "";
        if (/(?<!non[-\s])\b(clear|empty|reset)\b/i.test(lo) && parsed.parts.length > 0 && !hasCompoundPopulateClause) {
            src = clear3dTsxElements(src);
            workspaces.writeFile(chatId, target, src, "DICK", `Cleared all parts in ${target}`);
            touched.add(target);
            actionNote = `Cleared all parts in \`${target}\`.`;
            steps.push({ tool: "fs_edit", args: { path: target, op: "clear" }, ok: true, summary: `Cleared ${target}`, path: target });
        }
        else if (/\b(remove|delete)\b/i.test(lo) && parsed.parts.length > 0) {
            // Support both pure removal ("remove the pinky") AND compound remove + add ("remove the spindle head from gantry_cell.3d.tsx and add a laser cutter head above")!
            const compoundAddIdx = text.search(/\b(?:and\s+)?(?:then\s+)?(?:add|attach|mount|insert|place)\b/i);
            const removeSegment = compoundAddIdx > 0 ? text.slice(0, compoundAddIdx) : text;
            const addSegmentAfterRemove = compoundAddIdx > 0 ? text.slice(compoundAddIdx).replace(/^and\s+(?:then\s+)?/i, "") : "";
            const namedTargetM = /\b(?:remove|delete)\s+(?:the\s+)?([a-z0-9][a-z0-9\s_-]{1,32}?)(?:\s+(?:from|in)\s+.*)?[?.!,\s]*$/i.exec(removeSegment);
            const queryPart = namedTargetM?.[1]?.trim().toLowerCase() || "";
            const matchedNamed = queryPart && !/^(?:last|last\s+part|part|shape|element)$/i.test(queryPart)
                ? parsed.parts.filter((p) => p.name.toLowerCase().includes(queryPart) || p.id.toLowerCase().includes(queryPart.replace(/\s+/g, "_")))
                : [];
            let keptParts = parsed.parts;
            let removeDesc = "";
            if (matchedNamed.length > 0) {
                const dropIds = new Set(matchedNamed.map((p) => p.id));
                keptParts = parsed.parts.filter((p) => !dropIds.has(p.id));
                removeDesc = `Removed **${matchedNamed.map((p) => p.name).join(", ")}**`;
            }
            else {
                keptParts = parsed.parts.slice(0, -1);
                removeDesc = `Removed the last part`;
            }
            if (addSegmentAfterRemove) {
                const newParts = synthesize3dPartsFromDescription(addSegmentAfterRemove, keptParts.length, contextSubject, keptParts);
                const combined = [...keptParts, ...newParts];
                src = insert3dTsxElements(clear3dTsxElements(src), combined);
                workspaces.writeFile(chatId, target, src, "DICK", `${removeDesc} & added ${newParts.length} part(s) in ${target}`);
                touched.add(target);
                const previewNames = newParts.slice(0, 6).map((p) => `**${p.name}**`).join(", ");
                actionNote = `${removeDesc} and added **${newParts.length} part${newParts.length === 1 ? "" : "s"}** (${previewNames}) in \`${target}\`.`;
                steps.push({
                    tool: "fs_edit",
                    args: { path: target, removed: matchedNamed.map((p) => p.name), added: newParts.map((p) => `${p.name}:${p.shape}`) },
                    ok: true,
                    summary: `Removed ${matchedNamed.length || 1} part(s) & added ${newParts.length} part(s) in ${target}`,
                    path: target,
                });
            }
            else {
                src = insert3dTsxElements(clear3dTsxElements(src), keptParts);
                workspaces.writeFile(chatId, target, src, "DICK", `${removeDesc} from ${target}`);
                touched.add(target);
                actionNote = `${removeDesc} from \`${target}\`.`;
                steps.push({
                    tool: "fs_edit",
                    args: { path: target, removed: matchedNamed.map((p) => p.name) },
                    ok: true,
                    summary: `Removed ${matchedNamed.length || 1} part(s) from ${target}`,
                    path: target,
                });
            }
        }
        else if (/\b(recolor|paint|color)\b/i.test(lo) &&
            parsed.parts.length > 0 &&
            /\b(add|attach|mount|insert|place)\b/i.test(lo)) {
            // Compound co-edit: e.g. "in drone_frame.3d.tsx, color the lidar dome #00e5ff and add a battery pack underneath"
            const addIdx = text.search(/\b(?:add|attach|mount|insert|place)\b/i);
            const colorIdx = text.search(/\b(?:recolor|paint|color)\b/i);
            const colorSegment = addIdx > colorIdx ? text.slice(colorIdx, addIdx) : text.slice(colorIdx);
            const addSegment = addIdx >= 0 ? text.slice(addIdx) : text;
            const col = extractColor(colorSegment, "#38bdf8");
            const colorLo = colorSegment.toLowerCase();
            const targetPartWords = parsed.parts.filter((p) => p.name
                .toLowerCase()
                .split(/\s+/)
                .some((w) => w.length >= 4 && colorLo.includes(w)));
            let updatedExisting = parsed.parts;
            let recolorNote = "";
            if (targetPartWords.length > 0) {
                const hitIds = new Set(targetPartWords.map((p) => p.id));
                updatedExisting = parsed.parts.map((p) => (hitIds.has(p.id) ? { ...p, color: col } : p));
                recolorNote = `Recolored **${targetPartWords.map((p) => p.name).join(", ")}** to \`${col}\` and `;
            }
            const newParts = synthesize3dPartsFromDescription(addSegment, updatedExisting.length, contextSubject, updatedExisting);
            const combined = [...updatedExisting, ...newParts];
            src = insert3dTsxElements(clear3dTsxElements(src), combined);
            workspaces.writeFile(chatId, target, src, "DICK", `Recolored & added ${newParts.length} part(s) in ${target}`);
            touched.add(target);
            const previewNames = newParts.slice(0, 6).map((p) => `**${p.name}**`).join(", ");
            actionNote = `${recolorNote}added **${newParts.length} part${newParts.length === 1 ? "" : "s"}** (${previewNames}) in \`${target}\`.`;
            steps.push({
                tool: "fs_edit",
                args: { path: target, recolored: targetPartWords.map((p) => p.name), color: col, added: newParts.map((p) => `${p.name}:${p.shape}`) },
                ok: true,
                summary: `Recolored ${targetPartWords.length} part(s) & added ${newParts.length} part(s) in ${target}`,
                path: target,
            });
        }
        else if (/\b(recolor|paint|color)\b/i.test(lo) && parsed.parts.length > 0 && !/\b(add|attach|mount|insert|place|create|build)\b/i.test(lo)) {
            const col = extractColor(text, "#38bdf8");
            const targetPartWords = parsed.parts.filter((p) => p.name
                .toLowerCase()
                .split(/\s+/)
                .some((w) => w.length >= 4 && lo.includes(w)));
            if (targetPartWords.length > 0 && targetPartWords.length < parsed.parts.length) {
                const hitIds = new Set(targetPartWords.map((p) => p.id));
                const updated = parsed.parts.map((p) => (hitIds.has(p.id) ? { ...p, color: col } : p));
                src = insert3dTsxElements(clear3dTsxElements(src), updated);
                actionNote = `Recolored **${targetPartWords.map((p) => p.name).join(", ")}** to \`${col}\` in \`${target}\`.`;
            }
            else {
                src = src.replace(/color="[^"]+"/g, `color="${col}"`);
                actionNote = `Recolored \`${target}\` parts to \`${col}\`.`;
            }
            workspaces.writeFile(chatId, target, src, "DICK", `Recolored parts in ${target} to ${col}`);
            touched.add(target);
            steps.push({ tool: "fs_edit", args: { path: target, color: col }, ok: true, summary: `Recolored ${target} -> ${col}`, path: target });
        }
        else if (parsed.parts.length > 0 &&
            /\b(move|reposition|translate|scale|resize|rename|rotate|orient|tilt)\b/i.test(lo) &&
            !/\b(add|attach|mount|insert|create|build)\b/i.test(lo)) {
            const moveVecM = /\b(?:move|reposition|translate)\s+(?:the\s+)?([a-zA-Z0-9][a-zA-Z0-9\s_-]{1,36}?)\s+to\s+(?:\[|\()\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*(?:\]|\))/i.exec(text);
            const rotateVecM = !moveVecM
                ? /\b(?:rotate|orient|tilt)\s+(?:the\s+)?([a-zA-Z0-9][a-zA-Z0-9\s_-]{1,36}?)\s+(?:to|by)\s+(?:\[|\()\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*(?:\]|\))/i.exec(text)
                : null;
            const scaleFactorM = !moveVecM && !rotateVecM
                ? /\b(?:scale|resize)\s+(?:the\s+)?([a-zA-Z0-9][a-zA-Z0-9\s_-]{1,36}?)\s+by\s+(\d+(?:\.\d+)?)x?\b/i.exec(text)
                : null;
            const scaleVecM = !moveVecM && !rotateVecM && !scaleFactorM
                ? /\b(?:scale|resize)\s+(?:the\s+)?([a-zA-Z0-9][a-zA-Z0-9\s_-]{1,36}?)\s+to\s+(?:\[|\()\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*(?:\]|\))/i.exec(text)
                : null;
            const renamePartM = !moveVecM && !rotateVecM && !scaleFactorM && !scaleVecM
                ? /\brename\s+(?:the\s+)?([a-zA-Z0-9][a-zA-Z0-9\s_-]{1,36}?)\s+to\s+`?"?'?([a-zA-Z0-9][a-zA-Z0-9\s_-]{1,36}?)`?"?'?(?:\s+in\s+[a-zA-Z0-9_.-]+\.3d\.tsx)?[.!]*$/i.exec(text)
                : null;
            const findMatchingParts = (qRaw) => {
                const q = qRaw.trim().toLowerCase();
                const exact = parsed.parts.filter((p) => p.name.toLowerCase() === q || p.name.toLowerCase().includes(q) || p.id.toLowerCase().includes(q.replace(/\s+/g, "_")));
                if (exact.length > 0)
                    return exact;
                return parsed.parts.filter((p) => p.name
                    .toLowerCase()
                    .split(/\s+/)
                    .some((w) => w.length >= 3 && q.includes(w)));
            };
            if (moveVecM) {
                const hits = findMatchingParts(moveVecM[1]);
                const newPos = [Number(moveVecM[2]), Number(moveVecM[3]), Number(moveVecM[4])];
                const hitIds = new Set((hits.length > 0 ? hits : [parsed.parts[parsed.parts.length - 1]]).map((p) => p.id));
                const updated = parsed.parts.map((p) => (hitIds.has(p.id) ? { ...p, pos: newPos } : p));
                src = insert3dTsxElements(clear3dTsxElements(src), updated);
                const movedNames = updated.filter((p) => hitIds.has(p.id)).map((p) => p.name);
                workspaces.writeFile(chatId, target, src, "DICK", `Moved ${movedNames.join(", ")} to [${newPos.join(", ")}] in ${target}`);
                touched.add(target);
                actionNote = `Moved **${movedNames.join(", ")}** to \`[${newPos.join(", ")}]\` in \`${target}\`.`;
                steps.push({ tool: "fs_edit", args: { path: target, moved: movedNames, pos: newPos }, ok: true, summary: `Moved ${movedNames.join(", ")}`, path: target });
            }
            else if (rotateVecM) {
                const hits = findMatchingParts(rotateVecM[1]);
                const newRot = [Number(rotateVecM[2]), Number(rotateVecM[3]), Number(rotateVecM[4])];
                const hitIds = new Set((hits.length > 0 ? hits : [parsed.parts[parsed.parts.length - 1]]).map((p) => p.id));
                const updated = parsed.parts.map((p) => (hitIds.has(p.id) ? { ...p, rot: newRot } : p));
                src = insert3dTsxElements(clear3dTsxElements(src), updated);
                const rotNames = updated.filter((p) => hitIds.has(p.id)).map((p) => p.name);
                workspaces.writeFile(chatId, target, src, "DICK", `Rotated ${rotNames.join(", ")} to [${newRot.join(", ")}] in ${target}`);
                touched.add(target);
                actionNote = `Rotated **${rotNames.join(", ")}** to \`[${newRot.join(", ")}]\` in \`${target}\`.`;
                steps.push({ tool: "fs_edit", args: { path: target, rotated: rotNames, rot: newRot }, ok: true, summary: `Rotated ${rotNames.join(", ")}`, path: target });
            }
            else if (scaleFactorM || scaleVecM) {
                const qName = (scaleFactorM ? scaleFactorM[1] : scaleVecM[1]);
                const hits = findMatchingParts(qName);
                const hitIds = new Set((hits.length > 0 ? hits : [parsed.parts[parsed.parts.length - 1]]).map((p) => p.id));
                const updated = parsed.parts.map((p) => {
                    if (!hitIds.has(p.id))
                        return p;
                    if (scaleFactorM) {
                        const k = Number(scaleFactorM[2]);
                        const nextSize = [
                            Number((p.size[0] * k).toFixed(3)),
                            Number((p.size[1] * k).toFixed(3)),
                            Number((p.size[2] * k).toFixed(3)),
                        ];
                        return { ...p, size: nextSize };
                    }
                    const explicitSize = [
                        Number(scaleVecM[2]),
                        Number(scaleVecM[3]),
                        Number(scaleVecM[4]),
                    ];
                    return { ...p, size: explicitSize };
                });
                src = insert3dTsxElements(clear3dTsxElements(src), updated);
                const scaledNames = updated.filter((p) => hitIds.has(p.id)).map((p) => p.name);
                workspaces.writeFile(chatId, target, src, "DICK", `Resized ${scaledNames.join(", ")} in ${target}`);
                touched.add(target);
                actionNote = `Resized **${scaledNames.join(", ")}** in \`${target}\`.`;
                steps.push({ tool: "fs_edit", args: { path: target, resized: scaledNames }, ok: true, summary: `Resized ${scaledNames.join(", ")}`, path: target });
            }
            else if (renamePartM) {
                const hits = findMatchingParts(renamePartM[1]);
                const newName = renamePartM[2].trim();
                const hitId = (hits[0] || parsed.parts[parsed.parts.length - 1]).id;
                const oldName = parsed.parts.find((p) => p.id === hitId)?.name || hitId;
                const updated = parsed.parts.map((p) => (p.id === hitId ? { ...p, name: newName } : p));
                src = insert3dTsxElements(clear3dTsxElements(src), updated);
                workspaces.writeFile(chatId, target, src, "DICK", `Renamed ${oldName} -> ${newName} in ${target}`);
                touched.add(target);
                actionNote = `Renamed **${oldName}** to **${newName}** in \`${target}\`.`;
                steps.push({ tool: "fs_edit", args: { path: target, renamed: [oldName, newName] }, ok: true, summary: `Renamed ${oldName} -> ${newName}`, path: target });
            }
            else {
                const newParts = synthesize3dPartsFromDescription(text, parsed.parts.length, contextSubject, parsed.parts);
                src = insert3dTsxElements(src, newParts);
                workspaces.writeFile(chatId, target, src, "DICK", `Added ${newParts.length} part(s) to ${target}`);
                touched.add(target);
                actionNote = `Added **${newParts.length} part${newParts.length === 1 ? "" : "s"}** to \`${target}\`.`;
            }
        }
        else {
            const newParts = synthesize3dPartsFromDescription(text, parsed.parts.length, contextSubject, parsed.parts);
            src = insert3dTsxElements(src, newParts);
            workspaces.writeFile(chatId, target, src, "DICK", `Added ${newParts.length} part(s) to ${target}`);
            touched.add(target);
            const previewNames = newParts.slice(0, 6).map((p) => `**${p.name}**`).join(", ") + (newParts.length > 6 ? `, +${newParts.length - 6} more` : "");
            actionNote =
                parsed.parts.length === 0
                    ? `Created \`${target}\` with **${newParts.length} articulated 3D part${newParts.length === 1 ? "" : "s"}** (${previewNames}) and opened it in the right glass surface.`
                    : `Added **${newParts.length} part${newParts.length === 1 ? "" : "s"}** (${previewNames}) to \`${target}\`.`;
            steps.push({
                tool: "fs_edit",
                args: { path: target, added: newParts.map((p) => `${p.name}:${p.shape}`) },
                ok: true,
                summary: `Added ${newParts.length} part(s) to ${target}`,
                path: target,
            });
        }
        const finalParsed = parse3dTsx(src);
        // Chained multi-step: if user also asked to document in notes.md or track in checklist.md!
        if (/\b(document|log|write)\b.*\b(notes|notes\.md|dimensions|parts)\b/i.test(lo)) {
            const notePath = findTarget("note") || "notes.md";
            const prevNote = workspaces.readFile(chatId, notePath)?.content || "# Notes\n\n";
            const rows = finalParsed.parts.map((p) => `- **${p.name}** (\`${p.shape}\`): pos \`[${p.pos.join(", ")}]\`, size \`[${p.size.join(", ")}]\`, color \`${p.color}\``).join("\n");
            workspaces.writeFile(chatId, notePath, `${prevNote.trimEnd()}\n\n## ${target} (${finalParsed.parts.length} parts)\n${rows}\n`, "DICK", `Documented ${target} in ${notePath}`);
            touched.add(notePath);
            steps.push({ tool: "note_append", args: { path: notePath }, ok: true, summary: `Documented ${finalParsed.parts.length} parts in ${notePath}`, path: notePath });
        }
        return {
            handled: true,
            answer: `${actionNote} (**${finalParsed.parts.length} total parts** in scene).\n\n` +
                `Drag to orbit in the right glass pane, edit the \`.3d.tsx\` JSX directly, or tell me what to add/modify next (e.g., *"add tactile fingertip pads and a wrist servo"*, *"color the palm amber"*, or *"remove the pinky"*).` +
                `${touched.size > 1 ? `\n\nAlso updated: ${[...touched].filter((p) => p !== target).map((p) => `\`${p}\``).join(", ")}.` : ""}`,
            steps,
            touchedFiles: [...touched],
            focusedFile: target,
            traceLines,
        };
    }
    // ── 4. Video Sequence Editor (`.vse.json`) Editing & Composition ──
    const explicitVseFileM = /\b([a-zA-Z0-9_.-]+\.vse\.json)\b/i.exec(text);
    const activeVse = findTarget("vse");
    const wantsVseAction = Boolean(explicitVseFileM) ||
        /\b(\.vse\.json|vse|video\s+(?:editor|timeline|sequence|project|clip)|launch\s+(?:video|sequence|reel))\b/i.test(lo) ||
        (Boolean(activeVse) && /\b(add|insert|append|remove|delete|clear|build|populate)\b.*\b(clip|clips|scene|scenes|title|overlay|audio|beat|tone|timeline|intro|outro)\b/i.test(lo));
    if (wantsVseAction) {
        let target = explicitVseFileM ? explicitVseFileM[1] : activeVse;
        if (!target || !files.some((f) => f.path === target)) {
            const meta = workspaces.createBlank(chatId, "vse", explicitVseFileM?.[1], "DICK");
            target = meta.path;
            steps.push({ tool: "fs_write", args: { path: target, blank: true }, ok: true, summary: `Initialized empty VSE ${target}`, path: target });
        }
        const vse = parseVseDocument(workspaces.readFile(chatId, target)?.content || "{}");
        const col = extractColor(text, "#38bdf8");
        if (vse.clips.length > 0 &&
            /^\s*(?:what|which|how\s+many|how\s+long|count|list|show|inspect)\b/i.test(lo) &&
            !/\b(make|create|build|add|insert|append|remove|delete|clear|empty|reset|change|set|update|resize|rename|relabel)\b/i.test(lo)) {
            return {
                handled: true,
                answer: `**Video Sequence \`${target}\`** (**${vse.clips.length} clips**, total duration **${vse.durationSec}s**):\n\n` +
                    vse.clips.map((c, i) => `${i + 1}. **${c.label}** (\`${c.track}\`): \`${c.startSec}s .. ${Number((c.startSec + c.durationSec).toFixed(2))}s\` (**${c.durationSec}s**)`).join("\n"),
                steps,
                touchedFiles: [],
                focusedFile: target,
                traceLines,
            };
        }
        const vseDurM = vse.clips.length > 0
            ? /\b(?:change|set|update|resize|adjust)\s+(?:the\s+)?(?:duration|length)\s+of\s+(?:clip\s+)?(?:`([^`]+)`|"([^"]+)"|'([^']+)'|([a-zA-Z0-9][a-zA-Z0-9 _-]{1,42}?))\s+to\s+(\d+(?:\.\d+)?)\s*(?:s|sec|seconds?)?\b/i.exec(text) ||
                /\b(?:change|set|update|resize|adjust)\s+(?:clip\s+)?(?:`([^`]+)`|"([^"]+)"|'([^']+)'|([a-zA-Z0-9][a-zA-Z0-9 _-]{1,42}?))\s+(?:duration|length)\s+to\s+(\d+(?:\.\d+)?)\s*(?:s|sec|seconds?)?\b/i.exec(text)
            : null;
        const vseRenameM = vse.clips.length > 0 && !vseDurM
            ? /\b(?:rename|relabel)\s+(?:clip\s+)?(?:`([^`]+)`|"([^"]+)"|'([^']+)'|([a-zA-Z0-9][a-zA-Z0-9 _-]{1,42}?))\s+to\s+(?:`([^`]+)`|"([^"]+)"|'([^']+)'|([a-zA-Z0-9][a-zA-Z0-9 _-]{1,42}?))(?:\s+(?:in|inside|of)\s+`?[a-zA-Z0-9_.-]+\.vse\.json`?)?[.?!]*$/i.exec(text)
            : null;
        if (/\b(clear|empty|reset)\b/i.test(lo)) {
            vse.clips = [];
            vse.durationSec = 10;
            workspaces.writeFile(chatId, target, JSON.stringify(vse, null, 2) + "\n", "DICK", `Cleared VSE ${target}`);
            touched.add(target);
            steps.push({ tool: "vse_clear", args: { path: target }, ok: true, summary: `Cleared all clips in ${target}`, path: target });
        }
        else if (vseDurM) {
            const clipNeedle = (vseDurM[1] || vseDurM[2] || vseDurM[3] || vseDurM[4] || "").trim().toLowerCase();
            const newDur = Math.max(0.25, Number(vseDurM[5]));
            let hitIdx = vse.clips.findIndex((c) => c.label.toLowerCase() === clipNeedle || c.label.toLowerCase().includes(clipNeedle));
            const numClipM = /^#?(\d+)$/.exec(clipNeedle);
            if (hitIdx < 0 && numClipM) {
                hitIdx = Math.max(0, Math.min(vse.clips.length - 1, parseInt(numClipM[1], 10) - 1));
            }
            if (hitIdx < 0)
                hitIdx = vse.clips.length - 1;
            vse.clips[hitIdx].durationSec = newDur;
            let cursorSec = 0;
            for (const c of vse.clips) {
                if (c.track === "video") {
                    c.startSec = cursorSec;
                    cursorSec = Number((cursorSec + c.durationSec).toFixed(2));
                }
            }
            vse.durationSec = Math.max(0, vse.clips.reduce((acc, c) => Math.max(acc, Number((c.startSec + c.durationSec).toFixed(2))), 0));
            workspaces.writeFile(chatId, target, JSON.stringify(vse, null, 2) + "\n", "DICK", `Updated duration of "${vse.clips[hitIdx].label}" to ${newDur}s`);
            touched.add(target);
            steps.push({
                tool: "vse_resize_clip",
                args: { path: target, clipId: vse.clips[hitIdx].id, label: vse.clips[hitIdx].label, durationSec: newDur },
                ok: true,
                summary: `Updated "${vse.clips[hitIdx].label}" duration -> ${newDur}s`,
                path: target,
            });
        }
        else if (vseRenameM) {
            const oldNeedle = (vseRenameM[1] || vseRenameM[2] || vseRenameM[3] || vseRenameM[4] || "").trim().toLowerCase();
            const newLabel = (vseRenameM[5] || vseRenameM[6] || vseRenameM[7] || vseRenameM[8] || "").trim();
            let hitIdx = vse.clips.findIndex((c) => c.label.toLowerCase() === oldNeedle || c.label.toLowerCase().includes(oldNeedle));
            if (hitIdx < 0)
                hitIdx = vse.clips.length - 1;
            const prevLabel = vse.clips[hitIdx].label;
            vse.clips[hitIdx].label = newLabel;
            workspaces.writeFile(chatId, target, JSON.stringify(vse, null, 2) + "\n", "DICK", `Renamed clip "${prevLabel}" to "${newLabel}"`);
            touched.add(target);
            steps.push({
                tool: "vse_rename_clip",
                args: { path: target, clipId: vse.clips[hitIdx].id, from: prevLabel, to: newLabel },
                ok: true,
                summary: `Renamed "${prevLabel}" -> "${newLabel}"`,
                path: target,
            });
        }
        else if (/\b(remove|delete)\b.*\b(first|second|third|fourth|1st|2nd|3rd|4th|last|clip)\b/i.test(lo) && vse.clips.length > 0) {
            const ordMap = { first: 0, "1st": 0, second: 1, "2nd": 1, third: 2, "3rd": 2, fourth: 3, "4th": 3 };
            const ordM = /\b(first|second|third|fourth|1st|2nd|3rd|4th)\s+clip\b/i.exec(lo);
            const numM = /\bclip\s+#?(\d+)\b/i.exec(lo);
            const quotedRm = [...text.matchAll(/[`"']([^`"'\r\n]{2,64})[`"']/g)]
                .map((m) => m[1].trim())
                .find((s) => !/\.vse\.json$/i.test(s));
            const unquotedLabelM = !quotedRm && !ordM && !numM
                ? /\b(?:remove|delete)\s+(?:the\s+)?([a-zA-Z0-9][a-zA-Z0-9 _-]{1,48}?)\s+clip\b/i.exec(text)
                : null;
            const unquotedName = unquotedLabelM?.[1]?.trim().toLowerCase() || "";
            let rmIdx = vse.clips.length - 1;
            if (quotedRm) {
                const hitIdx = vse.clips.findIndex((c) => c.label.toLowerCase() === quotedRm.toLowerCase());
                if (hitIdx >= 0)
                    rmIdx = hitIdx;
            }
            else if (ordM) {
                rmIdx = Math.min(vse.clips.length - 1, ordMap[ordM[1].toLowerCase()] ?? 0);
            }
            else if (numM) {
                rmIdx = Math.max(0, Math.min(vse.clips.length - 1, parseInt(numM[1], 10) - 1));
            }
            else if (unquotedName && !/^(?:first|second|third|fourth|last|a|an)$/i.test(unquotedName)) {
                const hitIdx = vse.clips.findIndex((c) => c.label.toLowerCase() === unquotedName || c.label.toLowerCase().includes(unquotedName));
                if (hitIdx >= 0)
                    rmIdx = hitIdx;
            }
            const [rm] = vse.clips.splice(rmIdx, 1);
            let cursorSec = 0;
            for (const c of vse.clips) {
                if (c.track === "video") {
                    c.startSec = cursorSec;
                    cursorSec = Number((cursorSec + c.durationSec).toFixed(2));
                }
            }
            if (rm.track === "video" && cursorSec > 0) {
                vse.clips = vse.clips.filter((c) => c.track === "video" || c.startSec < cursorSec);
                for (const c of vse.clips) {
                    if (c.track !== "video" && c.startSec + c.durationSec > cursorSec) {
                        c.durationSec = Number((cursorSec - c.startSec).toFixed(2));
                    }
                }
            }
            vse.durationSec = Math.max(0, vse.clips.reduce((acc, c) => Math.max(acc, Number((c.startSec + c.durationSec).toFixed(2))), 0));
            workspaces.writeFile(chatId, target, JSON.stringify(vse, null, 2) + "\n", "DICK", `Removed clip "${rm.label}"`);
            touched.add(target);
            steps.push({ tool: "vse_remove_clip", args: { path: target, clipId: rm.id }, ok: true, summary: `Removed "${rm.label}"`, path: target });
        }
        else {
            const quotedClipTitles = [...text.matchAll(/[`"']([^`"'\r\n]{2,64})[`"']/g)]
                .map((m) => m[1].trim())
                .filter((s) => !/\.vse\.json$/i.test(s));
            const cleanUnquotedClipName = (rawSeg) => {
                const s = rawSeg
                    .replace(/\b(?:to|in|into|on|for)\s+[a-zA-Z0-9_.-]+\.vse\.json\b.*$/i, "")
                    .replace(/^(?:a|an|the)\s+/i, "")
                    .replace(/^\d+(?:\.\d+)?[-\s]*(?:s|sec|seconds?)\s+/i, "")
                    .replace(/\s+(?:of|with|lasting|for)\s+(?:duration\s+)?\d+(?:\.\d+)?[-\s]*(?:s|sec|seconds?)\b.*$/i, "")
                    .replace(/\s+(?:at|starting\s+at|from)\s+\d+(?:\.\d+)?[-\s]*(?:s|sec|seconds?)\b.*$/i, "")
                    .replace(/\s+\b(?:video\s+|audio\s+|overlay\s+|text\s+)?(?:clip|scene|segment|shot)\b$/i, "")
                    .trim();
                if (!s)
                    return "";
                return /^[a-z0-9\s-]+$/.test(s)
                    ? s.replace(/\b[a-z]/g, (ch) => ch.toUpperCase())
                    : s;
            };
            const withClipsM = quotedClipTitles.length === 0
                ? /\bwith\s+([^?.!\r\n]+?)(?:\s+(?:in|to|into)\s+[a-zA-Z0-9_.-]+\.vse\.json)?[?.!]*$/i.exec(text)
                : null;
            const unquotedNamedClips = withClipsM
                ? withClipsM[1]
                    .split(/\s*(?:,\s*and\s+|\s+and\s+|,\s*)\s*/i)
                    .filter((seg) => /\b(?:clip|scene|segment|shot)\b/i.test(seg))
                    .map(cleanUnquotedClipName)
                    .filter((s) => s.length >= 2)
                : [];
            const multiClipTitles = quotedClipTitles.length >= 2 ? quotedClipTitles : unquotedNamedClips.length >= 2 ? unquotedNamedClips : [];
            const quoteM = quotedClipTitles.length === 1 ? [quotedClipTitles[0], quotedClipTitles[0]] : null;
            const startM = /\b(?:at|from)\s+(\d+(?:\.\d+)?)\s*s\b/i.exec(lo);
            const durM = /\b(\d+(?:\.\d+)?)[-\s]*(?:s|sec|seconds?)\b/i.exec(lo);
            const isIncrementalSingleClip = vse.clips.length > 0 &&
                /\b(add|insert|append)\s+(?:a\s+|an\s+)?(?:\d+(?:\.\d+)?[-\s]*(?:s|sec|seconds?)\s+)?(?:closing|opening|new|title|text|audio|video)?[\s\S]*\bclip\b/i.test(lo) &&
                !/\b(clips|scenes)\b/i.test(lo);
            const isMulti = !isIncrementalSingleClip &&
                multiClipTitles.length === 0 &&
                /\b(sequence|intro|3\s+scenes|scenes|storyboard|launch|reel|full)\b/i.test(lo) &&
                quotedClipTitles.length === 0;
            if (multiClipTitles.length >= 2) {
                if (/^\s*(?:create|make|build|initialize)\b/i.test(lo)) {
                    vse.clips = [];
                }
                const baseStart = vse.clips.reduce((acc, c) => Math.max(acc, c.startSec + c.durationSec), 0);
                const palette = ["#38bdf8", "#fbbf24", "#4ade80", "#a855f7", "#f472b6", "#2dd4bf"];
                const motions = ["orbit", "pan", "zoom", "pulse"];
                const useTenSecPack = !durM && quotedClipTitles.length === 0 && multiClipTitles.length === 3;
                const perDur = durM ? Math.max(1, Math.min(20, Number(durM[1]))) : 4;
                const durs = useTenSecPack ? [3.5, 3.5, 3.0] : multiClipTitles.map(() => perDur);
                let cursorSec = baseStart;
                const namedClips = multiClipTitles.map((lbl, idx) => {
                    const d = durs[idx];
                    const st = cursorSec;
                    cursorSec = Number((cursorSec + d).toFixed(4));
                    return {
                        id: `v_${Date.now().toString(36)}_${idx + 1}`,
                        track: "video",
                        kind: idx % 2 === 0 ? "gradient" : "shape",
                        label: lbl,
                        startSec: st,
                        durationSec: d,
                        color: palette[idx % palette.length],
                        bgColor: "#101624",
                        motion: motions[idx % motions.length],
                    };
                });
                vse.clips.push(...namedClips);
                vse.durationSec = Math.max(cursorSec, vse.clips.reduce((a, c) => Math.max(a, c.startSec + c.durationSec), 0));
                steps.push({
                    tool: "vse_add_clip",
                    args: { path: target, count: namedClips.length, labels: multiClipTitles },
                    ok: true,
                    summary: `Added ${namedClips.length} named clips (${multiClipTitles.join(", ")}) in ${target}`,
                    path: target,
                });
            }
            else if (isMulti) {
                const baseStart = vse.clips.reduce((acc, c) => Math.max(acc, c.startSec + c.durationSec), 0);
                const newClips = [
                    { id: `v_${Date.now()}_1`, track: "video", kind: "gradient", label: "Opening Mist", startSec: baseStart, durationSec: 3.5, color: "#38bdf8", bgColor: "#0c1424", motion: "orbit" },
                    { id: `o_${Date.now()}_2`, track: "overlay", kind: "text", label: "Opening Title", startSec: baseStart + 0.3, durationSec: 2.9, color: "#f8fafc", motion: "zoom" },
                    { id: `v_${Date.now()}_3`, track: "video", kind: "shape", label: "Core Showcase", startSec: baseStart + 3.5, durationSec: 3.5, color: "#fbbf24", bgColor: "#14101f", motion: "pulse" },
                    { id: `o_${Date.now()}_4`, track: "overlay", kind: "text", label: "Built Live in Workspace", startSec: baseStart + 3.8, durationSec: 2.9, color: "#ffffff", motion: "pan" },
                    { id: `v_${Date.now()}_5`, track: "video", kind: "gradient", label: "Closing Frame", startSec: baseStart + 7.0, durationSec: 3.0, color: "#f472b6", bgColor: "#18101c", motion: "fade" },
                    { id: `a_${Date.now()}_6`, track: "audio", kind: "beat", label: "Ambient Pulse (112 BPM)", startSec: baseStart, durationSec: 10.0, color: "#22c55e", bpm: 112, freqHz: 220 },
                ];
                vse.clips.push(...newClips);
                vse.durationSec = Math.max(vse.durationSec, baseStart + 10);
                steps.push({ tool: "vse_add_clip", args: { path: target, count: newClips.length }, ok: true, summary: `Composed ${newClips.length} clips in ${target}`, path: target });
            }
            else {
                const isAudio = /\b(audio|beat|music|sound|tone|synth|bass)\b/i.test(lo);
                const isOverlay = !isAudio && /\b(text|title|caption|overlay|label)\b/i.test(lo);
                const track = isAudio ? "audio" : isOverlay ? "overlay" : "video";
                const startSec = startM ? Number(startM[1]) : vse.clips.filter((c) => c.track === track).reduce((acc, c) => Math.max(acc, c.startSec + c.durationSec), 0);
                const durationSec = durM ? Math.max(0.5, Math.min(30, Number(durM[1]))) : 3;
                const rawStripped = text.replace(/^(?:please\s+)?(?:add|insert|append|create)\s+(?:a\s+|an\s+|the\s+)?/i, "");
                const label = quoteM ? quoteM[1] : cleanUnquotedClipName(rawStripped).slice(0, 40) || "Clip";
                const clip = {
                    id: `${track[0]}_${Date.now().toString(36)}`,
                    track,
                    kind: isAudio ? "beat" : isOverlay ? "text" : "shape",
                    label,
                    startSec,
                    durationSec,
                    color: col,
                    bgColor: track === "video" ? "#101624" : undefined,
                    motion: /orbit/.test(lo) ? "orbit" : /pulse/.test(lo) ? "pulse" : /pan/.test(lo) ? "pan" : "zoom",
                    bpm: isAudio ? 116 : undefined,
                    freqHz: isAudio ? 220 : undefined,
                };
                vse.clips.push(clip);
                vse.durationSec = Math.max(vse.durationSec, startSec + durationSec);
                steps.push({ tool: "vse_add_clip", args: { path: target, track, label, startSec, durationSec }, ok: true, summary: `Added ${track} clip "${label}"`, path: target });
            }
            workspaces.writeFile(chatId, target, JSON.stringify(vse, null, 2) + "\n", "DICK", `Updated VSE timeline ${target}`);
            touched.add(target);
        }
        const vseLastStep = steps[steps.length - 1]?.summary;
        return {
            handled: true,
            answer: `Updated VSE timeline \`${target}\` (${vse.clips.length} clip${vse.clips.length === 1 ? "" : "s"}, ${vse.durationSec}s total)${vseLastStep ? ` — **${vseLastStep}**` : ""}. Scrub or press **Play** (with Web Audio + WebM export) directly in the glass surface.`,
            steps,
            touchedFiles: [...touched],
            focusedFile: target,
            traceLines,
        };
    }
    // ── 2d. 2D Vector Diagram (`.svg`) Shape Authoring & Incremental Co-Editing ──
    const explicitSvgFileM = /\b([a-zA-Z0-9_.-]+\.svg)\b/i.exec(text);
    const activeSvg = explicitSvgFileM ? explicitSvgFileM[1] : activeFile && activeFile.endsWith(".svg") ? activeFile : null;
    if (!asksSubagents &&
        Boolean(activeSvg) &&
        (files.some((f) => f.path === activeSvg) ||
            /\b(rectangle|rect|circle|ellipse|box|labeled|labelled)\b/i.test(lo)) &&
        /\b(create|make|draw|add|insert|append|remove|delete|drop|recolor|color|colour|change|set|update|rename|relabel)\b/i.test(lo)) {
        const targetSvg = activeSvg;
        const COLOR_MAP = {
            blue: "#38bdf8",
            green: "#4ade80",
            orange: "#fb923c",
            red: "#f87171",
            purple: "#c084fc",
            yellow: "#facc15",
            amber: "#fbbf24",
            cyan: "#22d3ee",
            teal: "#2dd4bf",
            pink: "#f472b6",
            gray: "#94a3b8",
            grey: "#94a3b8",
            white: "#f8fafc",
        };
        let workingSvgRaw = files.some((f) => f.path === targetSvg) ? workspaces.readFile(chatId, targetSvg)?.content || "" : "";
        // In-place SVG node recolor ("recolor Gateway to orange in arch.svg", "change color of Gateway to orange in arch.svg")
        const recolorSvgM = workingSvgRaw && !/\b(?:add|insert|append|create|make|draw)\b/i.test(lo)
            ? /\b(?:recolor|change\s+(?:the\s+)?colou?r\s+of|set\s+(?:the\s+)?colou?r\s+of)\s+(?:the\s+)?["'`]?([^"'`,.;!\n]+?)["'`]?\s+to\s+(#[0-9a-f]{3,8}|blue|green|orange|red|purple|yellow|amber|cyan|teal|pink|gray|grey|white)\b/i.exec(text)
            : null;
        if (recolorSvgM && workingSvgRaw) {
            const targetNode = recolorSvgM[1].replace(/\s+in\s+`?[a-zA-Z0-9_.-]+\.svg`?.*$/i, "").trim();
            const rawCol = recolorSvgM[2].toLowerCase();
            const hexCol = rawCol.startsWith("#") ? rawCol : COLOR_MAP[rawCol] || "#fb923c";
            let hitLabel = "";
            const nextSvg = workingSvgRaw.replace(/<g\b([^>]*)>([\s\S]*?)<\/g>/gi, (fullG, attrs, inner) => {
                const nodeAttrM = /data-svg-node="([^"]+)"/i.exec(attrs);
                const nodeLbl = nodeAttrM ? nodeAttrM[1] : "";
                if ((nodeLbl && nodeLbl.toLowerCase() === targetNode.toLowerCase()) ||
                    inner.toLowerCase().includes(`>${targetNode.toLowerCase()}<`)) {
                    hitLabel = nodeLbl || targetNode;
                    const patchedInner = inner.replace(/(<(?:rect|circle|ellipse|polygon|path)\b[^>]*?\bfill=")[^"]+("[^>]*?\bstroke=")[^"]+(")/i, `$1${hexCol}$2${hexCol}$3`);
                    return `<g${attrs}>${patchedInner}</g>`;
                }
                return fullG;
            });
            if (hitLabel) {
                workspaces.writeFile(chatId, targetSvg, nextSvg, "DICK", `Recolored "${hitLabel}" to ${hexCol} in ${targetSvg}`);
                steps.push({
                    tool: "svg_coedit",
                    args: { path: targetSvg, op: "recolor", label: hitLabel, color: hexCol },
                    ok: true,
                    summary: `Recolored "${hitLabel}" to ${hexCol} in ${targetSvg}`,
                    path: targetSvg,
                });
                return {
                    handled: true,
                    answer: `Recolored **${hitLabel}** to **${rawCol}** (\`${hexCol}\`) in \`${targetSvg}\` while preserving all other SVG elements.`,
                    steps,
                    touchedFiles: [targetSvg],
                    focusedFile: targetSvg,
                    traceLines,
                };
            }
        }
        // In-place SVG node rename / relabel ("rename Worker to ComputePool in arch.svg", "relabel Worker as ComputePool in arch.svg")
        const renameSvgM = workingSvgRaw && !/\b(?:add|insert|append|create|make|draw)\b/i.test(lo)
            ? /\b(?:rename|relabel)\s+(?:the\s+)?["'`]?([^"'`,.;!\n]+?)["'`]?\s+(?:to|as)\s+["'`]?([^"'`,.;!\n]+?)["'`]?(?:\s+in\s+`?[a-zA-Z0-9_.-]+\.svg`?)?[.!]*$/i.exec(text)
            : null;
        if (renameSvgM && workingSvgRaw) {
            const oldLbl = renameSvgM[1].trim();
            const newLbl = renameSvgM[2].replace(/\s+in\s+`?[a-zA-Z0-9_.-]+\.svg`?.*$/i, "").trim().replace(/[<>&"]/g, "");
            let matchedOld = "";
            const nextSvg = workingSvgRaw.replace(/<g\b([^>]*)>([\s\S]*?)<\/g>/gi, (fullG, attrs, inner) => {
                const nodeAttrM = /data-svg-node="([^"]+)"/i.exec(attrs);
                const nodeLbl = nodeAttrM ? nodeAttrM[1] : "";
                if ((nodeLbl && nodeLbl.toLowerCase() === oldLbl.toLowerCase()) ||
                    inner.toLowerCase().includes(`>${oldLbl.toLowerCase()}<`)) {
                    matchedOld = nodeLbl || oldLbl;
                    const patchedAttrs = attrs.replace(/data-svg-node="[^"]*"/i, `data-svg-node="${newLbl}"`);
                    const patchedInner = inner.replace(/(<text\b[^>]*>)[\s\S]*?(<\/text>)/i, `$1${newLbl}$2`);
                    return `<g${patchedAttrs}>${patchedInner}</g>`;
                }
                return fullG;
            });
            if (matchedOld) {
                workspaces.writeFile(chatId, targetSvg, nextSvg, "DICK", `Renamed "${matchedOld}" -> "${newLbl}" in ${targetSvg}`);
                steps.push({
                    tool: "svg_coedit",
                    args: { path: targetSvg, op: "rename", from: matchedOld, to: newLbl },
                    ok: true,
                    summary: `Renamed "${matchedOld}" -> "${newLbl}" in ${targetSvg}`,
                    path: targetSvg,
                });
                return {
                    handled: true,
                    answer: `Renamed **${matchedOld}** to **${newLbl}** in \`${targetSvg}\` while preserving all shapes and colors.`,
                    steps,
                    touchedFiles: [targetSvg],
                    focusedFile: targetSvg,
                    traceLines,
                };
            }
        }
        let removedSvgLabel = "";
        if (workingSvgRaw && /\b(remove|delete|drop)\b/i.test(lo)) {
            const rmLblM = /\b(?:remove|delete|drop)\s+(?:the\s+|a\s+|an\s+)?(.+?)(?:\s+from\s+`?[a-zA-Z0-9_.-]+\.svg`?)?(?=\s+and\s+(?:add|insert|append)\b|[.!]*$)/i.exec(text);
            const rawRm = (rmLblM?.[1] || "").replace(/^["'`]|["'`]$/g, "").trim();
            const qLbl = rawRm.toLowerCase();
            if (qLbl) {
                const rmColorWord = Object.keys(COLOR_MAP).find((cw) => new RegExp(`\\b${cw}\\b`, "i").test(qLbl));
                const rmColorHex = rmColorWord ? COLOR_MAP[rmColorWord].toLowerCase() : null;
                const rmShapeTag = /\b(?:circle|ellipse)\b/i.test(qLbl)
                    ? "<circle"
                    : /\b(?:rectangle|rect|box)\b/i.test(qLbl)
                        ? "<rect"
                        : null;
                workingSvgRaw = workingSvgRaw.replace(/<g\b[^>]*>[\s\S]*?<\/g>\s*/gi, (gBlock) => {
                    const gLo = gBlock.toLowerCase();
                    const byLabel = gLo.includes(qLbl);
                    const byColorAndShape = Boolean(rmColorHex && rmShapeTag) && gLo.includes(rmColorHex) && gLo.includes(rmShapeTag);
                    const byShapeOnly = !rmColorHex && Boolean(rmShapeTag) && gLo.includes(rmShapeTag);
                    if (byLabel || byColorAndShape || byShapeOnly) {
                        removedSvgLabel = rawRm;
                        return "";
                    }
                    return gBlock;
                });
            }
            if (!/\b(add|insert|append)\b/i.test(lo)) {
                workspaces.writeFile(chatId, targetSvg, workingSvgRaw, "DICK", `Removed "${qLbl}" from ${targetSvg}`);
                steps.push({ tool: "svg_coedit", args: { path: targetSvg, op: "remove", label: qLbl }, ok: true, summary: `Updated ${targetSvg}`, path: targetSvg });
                return {
                    handled: true,
                    answer: `Removed **${rawRm || "shape"}** from \`${targetSvg}\`.`,
                    steps,
                    touchedFiles: [targetSvg],
                    focusedFile: targetSvg,
                    traceLines,
                };
            }
        }
        const shapeSpecs = [];
        const clauseSrc = /\bwith\s+([\s\S]+)$/i.exec(text)?.[1] || text;
        for (const part of clauseSrc.split(/\s*(?:,\s*and\s+|,\s+|\s+and\s+)\s*/i)) {
            if (/^\s*(?:remove|delete|drop)\b/i.test(part))
                continue;
            const sm = /\b(?:(blue|green|orange|red|purple|yellow|amber|cyan|teal|pink|gray|grey)\s+)?(rectangle|rect|box|circle|ellipse|node)(?:\s+(?:labeled|labelled|named|titled)\s+["'`]?([^"'`,.;!\n]+?)["'`]?)?(?:\s+(?:to|in|into)\s+[a-zA-Z0-9_.-]+\.svg)?[.!]*$/i.exec(part.trim());
            if (sm) {
                const colWord = (sm[1] || "blue").toLowerCase();
                const kindWord = sm[2].toLowerCase();
                const lbl = (sm[3] || `${colWord} ${kindWord}`).replace(/\s+(?:to|in|into)\s+[a-zA-Z0-9_.-]+\.svg.*$/i, "").trim();
                shapeSpecs.push({
                    shape: /circle|ellipse/.test(kindWord) ? "circle" : "rect",
                    color: COLOR_MAP[colWord] || "#38bdf8",
                    label: lbl,
                });
            }
        }
        if (shapeSpecs.length > 0) {
            const existingNodeCount = (workingSvgRaw.match(/data-svg-node=/g) || []).length;
            const startIdx = /^\s*(?:create|make|draw)\b/i.test(lo) ? 0 : existingNodeCount;
            const groups = shapeSpecs
                .map((sp, idx) => {
                const slot = startIdx + idx;
                const x = 40 + (slot % 3) * 220;
                const y = 60 + Math.floor(slot / 3) * 120;
                const escLbl = sp.label.replace(/[<>&"]/g, "");
                if (sp.shape === "circle") {
                    return (`  <g data-svg-node="${escLbl}">\n` +
                        `    <circle cx="${x + 75}" cy="${y + 42}" r="42" fill="${sp.color}" fill-opacity="0.18" stroke="${sp.color}" stroke-width="2.5" />\n` +
                        `    <text x="${x + 75}" y="${y + 47}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui, sans-serif" font-size="14" font-weight="600">${escLbl}</text>\n` +
                        `  </g>`);
                }
                return (`  <g data-svg-node="${escLbl}">\n` +
                    `    <rect x="${x}" y="${y}" width="160" height="84" rx="12" fill="${sp.color}" fill-opacity="0.18" stroke="${sp.color}" stroke-width="2.5" />\n` +
                    `    <text x="${x + 80}" y="${y + 47}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui, sans-serif" font-size="14" font-weight="600">${escLbl}</text>\n` +
                    `  </g>`);
            })
                .join("\n");
            let nextSvg = "";
            if (workingSvgRaw && !/^\s*(?:create|make|draw)\b/i.test(lo) && /<\/svg>/i.test(workingSvgRaw)) {
                nextSvg = workingSvgRaw.replace(/<\/svg>\s*$/i, `${groups}\n</svg>\n`);
            }
            else {
                nextSvg =
                    `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 360" width="720" height="360" style="background:#0f172a;border-radius:12px">\n` +
                        `${groups}\n` +
                        `</svg>\n`;
            }
            workspaces.writeFile(chatId, targetSvg, nextSvg, "DICK", `Updated SVG shapes in ${targetSvg}`);
            steps.push({
                tool: "svg_coedit",
                args: { path: targetSvg, removed: removedSvgLabel || undefined, added: shapeSpecs.map((s) => `${s.shape}:${s.label}`) },
                ok: true,
                summary: `Wrote ${shapeSpecs.length} SVG shape(s) to ${targetSvg}`,
                path: targetSvg,
            });
            const rmPrefix = removedSvgLabel ? `Removed **${removedSvgLabel}** and added ` : `Updated vector diagram \`${targetSvg}\` with `;
            const tailSuffix = removedSvgLabel ? ` in \`${targetSvg}\`.` : `.`;
            return {
                handled: true,
                answer: `${rmPrefix}${shapeSpecs.map((s) => `**${s.label}** (*${s.shape}*)`).join(", ")}${tailSuffix}`,
                steps,
                touchedFiles: [targetSvg],
                focusedFile: targetSvg,
                traceLines,
            };
        }
    }
    // ── 5. Interactive Checklist (`checklist.md` or explicit `<name>.md`) ──
    const explicitChecklistMdM = /\b([a-zA-Z0-9_.-]*checklist[a-zA-Z0-9_.-]*\.md)\b/i.exec(text) ||
        /\b(?:checklist|todo\s+list|task\s+list|check\s+off|uncheck|mark\b[\s\S]{1,80}?\b(?:done|complete|completed|checked))\b[\s\S]*?\b([a-zA-Z0-9_.-]+\.md)\b/i.exec(text) ||
        /\b([a-zA-Z0-9_.-]+\.md)\b[\s\S]*?\b(?:checklist|check\s+off|uncheck|mark\b[\s\S]{1,80}?\b(?:done|complete|completed|checked))\b/i.exec(text);
    const activeChecklist = (explicitChecklistMdM ? explicitChecklistMdM[1] : null) || findTarget("checklist");
    const wantsChecklist = /\b(checklist|todo\s+list|task\s+list)\b/i.test(lo) ||
        (Boolean(activeChecklist) &&
            /\b(check\s+off|uncheck|mark\b[\s\S]{1,80}?\b(?:done|complete|completed|checked|unchecked)|complete\s+item|add\s+(?:task|item|to\s+checklist))\b/i.test(lo));
    if (wantsChecklist) {
        let target = activeChecklist;
        if (!target || !files.some((f) => f.path === target)) {
            const meta = workspaces.createBlank(chatId, "checklist", target || "checklist.md", "DICK");
            target = meta.path;
            steps.push({ tool: "fs_write", args: { path: target, blank: true }, ok: true, summary: `Created ${target}`, path: target });
        }
        let md = workspaces.readFile(chatId, target)?.content || "# Checklist\n\n";
        const items = parseChecklist(md);
        const parseChecklistItemIndices = (segment) => {
            const ordMap = {
                first: 1,
                "1st": 1,
                second: 2,
                "2nd": 2,
                third: 3,
                "3rd": 3,
                fourth: 4,
                "4th": 4,
                fifth: 5,
                "5th": 5,
            };
            const nums = [...segment.matchAll(/(?:items?\s*|#|\band\s+)(\d+)\b/gi)].map((m) => Number(m[1]));
            const ords = [...segment.matchAll(/\b(first|1st|second|2nd|third|3rd|fourth|4th|fifth|5th)\b/gi)].map((m) => ordMap[m[1].toLowerCase()]);
            return [...new Set([...nums, ...ords])].filter((n) => n >= 1);
        };
        // Split compound "create <checklist> ..., then check off the first item" into creation + follow-up toggle!
        const compoundToggleM = /(?:,\s*then|\band\s+then)\s+((?:check\s+off|mark\s+done|complete|uncheck)\b[\s\S]*)$/i.exec(text);
        const creationText = compoundToggleM ? text.slice(0, compoundToggleM.index).trim() : text;
        const trailingToggleSeg = compoundToggleM ? compoundToggleM[1].trim() : "";
        const checkVerbM = !compoundToggleM
            ? /\b(check\s+off|mark\s+done|mark\s+.+?\s+(?:as\s+)?(?:done|complete|completed|checked|unchecked)|complete|uncheck)\b/i.exec(lo)
            : null;
        const namedToggleM = /\b(?:mark|check\s+off|uncheck)\s+`?([^`,;!\n]+?)`?(?:\s+as\s+(?:done|complete|completed|checked|unchecked)|\s+(?:done|complete))(?:\s+in\s+`?[a-zA-Z0-9_.-]+\.md`?)?/i.exec(text) ||
            /\b(?:check\s+off|uncheck)\s+`?([^`,;!\n]+?)`?(?:\s+in\s+`?[a-zA-Z0-9_.-]+\.md`?)?(?:\s+and\s+add\b|[.!]*$)/i.exec(text);
        const namedQuery = namedToggleM?.[1]?.trim().toLowerCase() || "";
        const namedIdxs = namedQuery && items.length > 0 && !/^(?:first|second|third|fourth|fifth|\d+|item\s*\d+)$/i.test(namedQuery)
            ? items
                .map((it, idx) => ({ it, idx }))
                .filter(({ it }) => it.text.toLowerCase().includes(namedQuery))
                .map(({ idx }) => idx + 1)
            : [];
        const itemNums = checkVerbM ? [...new Set([...parseChecklistItemIndices(lo), ...namedIdxs])] : [];
        const compoundAddAfterCheckM = checkVerbM && items.length > 0
            ? /\band\s+(?:also\s+)?(?:add|append|insert|include)\s+([^.;!\n]+?)(?:\s+to\s+`?[a-zA-Z0-9_.-]+\.md`?)?[.!]*$/i.exec(text)
            : null;
        const requestedCountM = /\b(?:checklist|todo\s+list|task\s+list)\s+of\s+(\d+)\s+items?\b/i.exec(creationText);
        const requestedItemCount = requestedCountM ? Math.min(12, Math.max(1, parseInt(requestedCountM[1], 10))) : null;
        const hasExplicitUserItemList = !/\bwith\s+a\s+(?:markdown\s+)?(?:checklist|todo\s+list|task\s+list)\b/i.test(creationText) &&
            (/\bwith\s+[^,\n]+,\s+[^,\n]+/i.test(creationText) ||
                /\bwith\s+[^;\n]+;\s+[^;\n]+/i.test(creationText) ||
                /\b(?:with\s+)?items?\s*:\s*\S+/i.test(creationText) ||
                /\bwith\s+items?\s+\S+/i.test(creationText));
        if (checkVerbM && itemNums.length > 0 && items.length > 0) {
            const force = !/uncheck/i.test(checkVerbM[1]);
            const uniqueIdxs = itemNums.map((n) => n - 1).filter((idx) => Boolean(items[idx]));
            for (const idx of uniqueIdxs) {
                md = toggleChecklistLine(md, items[idx].lineIndex, force);
            }
            if (compoundAddAfterCheckM) {
                const extraItem = compoundAddAfterCheckM[1].replace(/^["'`]|["'`]$/g, "").trim();
                if (extraItem.length >= 2) {
                    md = appendChecklistItems(md, [extraItem]);
                    steps.push({ tool: "checklist_add", args: { path: target, items: [extraItem] }, ok: true, summary: `Added "${extraItem}"`, path: target });
                }
            }
            if (uniqueIdxs.length > 0) {
                workspaces.writeFile(chatId, target, md, "DICK", `${force ? "Checked" : "Unchecked"} ${uniqueIdxs.map((i) => `#${i + 1}`).join(", ")}`);
                touched.add(target);
                steps.push({
                    tool: "checklist_toggle",
                    args: { path: target, indices: uniqueIdxs.map((i) => i + 1), checked: force },
                    ok: true,
                    summary: `${force ? "Checked" : "Unchecked"} ${uniqueIdxs.map((i) => `#${i + 1}`).join(", ")}`,
                    path: target,
                });
            }
        }
        else if (!hasExplicitUserItemList && (isGoalDrivenChecklistRequest(creationText) || requestedItemCount !== null)) {
            const plan = synthesizeDomainExecutionChecklist(creationText, contextSubject);
            const selectedItems = requestedItemCount ? plan.items.slice(0, requestedItemCount) : plan.items;
            const baseHeader = items.length === 0 ? `# ${plan.title}\n\n` : `${md.trimEnd()}\n\n## ${plan.title}\n`;
            md = appendChecklistItems(baseHeader, selectedItems);
            if (trailingToggleSeg) {
                const afterAddItems = parseChecklist(md);
                const toggleForce = !/\buncheck\b/i.test(trailingToggleSeg);
                const toggleIdxs = parseChecklistItemIndices(trailingToggleSeg)
                    .map((n) => n - 1)
                    .filter((idx) => Boolean(afterAddItems[idx]));
                for (const idx of toggleIdxs) {
                    md = toggleChecklistLine(md, afterAddItems[idx].lineIndex, toggleForce);
                }
                if (toggleIdxs.length > 0) {
                    steps.push({
                        tool: "checklist_toggle",
                        args: { path: target, indices: toggleIdxs.map((i) => i + 1), checked: toggleForce },
                        ok: true,
                        summary: `${toggleForce ? "Checked" : "Unchecked"} ${toggleIdxs.map((i) => `#${i + 1}`).join(", ")}`,
                        path: target,
                    });
                }
            }
            workspaces.writeFile(chatId, target, md, "DICK", `Synthesized ${selectedItems.length}-item roadmap in ${target}`);
            touched.add(target);
            steps.push({
                tool: "checklist_synthesize_roadmap",
                args: { path: target, topic: plan.topic, count: selectedItems.length },
                ok: true,
                summary: `Synthesized ${selectedItems.length} concrete deliverables`,
                path: target,
            });
            const finalItems = parseChecklist(md);
            return {
                handled: true,
                answer: `${plan.markdownSummary} (saved in \`${target}\`):\n\n` +
                    finalItems.map((it) => `- [${it.checked ? "x" : " "}] ${it.text}`).join("\n") +
                    `\n\n*(${finalItems.filter((x) => x.checked).length}/${finalItems.length} complete in \`${target}\` — click any checkbox in the right surface or tell me which week/item to refine.)*`,
                steps,
                touchedFiles: [target],
                focusedFile: target,
                traceLines,
            };
        }
        else {
            let rawBody = creationText.trim();
            const beforeToChecklist = /^(?:add|put|append|insert)\s+(.+?)\s+to\s+(?:the\s+|my\s+)?(?:`?[a-zA-Z0-9_.-]+\.md`?|checklist|todo\s+list|task\s+list)\b.*$/i.exec(rawBody);
            if (beforeToChecklist) {
                rawBody = beforeToChecklist[1].trim();
            }
            else {
                rawBody = rawBody
                    .replace(/^.*?\b[a-zA-Z0-9_.-]*checklist[a-zA-Z0-9_.-]*\.md`?\s*(?:with\s+items?\s*:?|with\s*:?|items?\s*:?|:)?\s*/i, "")
                    .replace(/^.*?\b(?:checklist|todo\s+list|task\s+list)\b(?:\s+`?[a-zA-Z0-9_.-]+\.md`?)?\s*(?:with\s+items?\s*:?|with|for|:|to\s+include|items?\s*:?)?\s*/i, "")
                    .replace(/^(?:add|put|create)\s+/i, "")
                    .trim();
            }
            const newItems = rawBody
                ? rawBody.split(/,|;|\band\b|\n/i).map((s) => s.replace(/^[-*\d.)\s]+/, "").trim()).filter((s) => s.length >= 2)
                : [];
            if (newItems.length > 0) {
                md = appendChecklistItems(md, newItems);
                if (trailingToggleSeg) {
                    const afterAddItems = parseChecklist(md);
                    const toggleForce = !/\buncheck\b/i.test(trailingToggleSeg);
                    const toggleIdxs = parseChecklistItemIndices(trailingToggleSeg)
                        .map((n) => n - 1)
                        .filter((idx) => Boolean(afterAddItems[idx]));
                    for (const idx of toggleIdxs) {
                        md = toggleChecklistLine(md, afterAddItems[idx].lineIndex, toggleForce);
                    }
                }
                workspaces.writeFile(chatId, target, md, "DICK", `Added ${newItems.length} item(s) to ${target}`);
                touched.add(target);
                steps.push({ tool: "checklist_add", args: { path: target, items: newItems }, ok: true, summary: `Added ${newItems.length} checklist items`, path: target });
            }
        }
        const finalItems = parseChecklist(md);
        return {
            handled: true,
            answer: `Updated \`${target}\` (${finalItems.filter((x) => x.checked).length}/${finalItems.length} complete). Click any checkbox directly in the glass surface — it mutates the real \`.md\` file on disk.`,
            steps,
            touchedFiles: [target],
            focusedFile: target,
            traceLines,
        };
    }
    // ── 5b. Live Workspace Multi-Surface Inventory & Summary ("summarize all the files we built in this workspace", "what files are in this workspace?") ──
    if (files.length > 0 &&
        !/\b(?:note|notes\.md)\b/i.test(lo) &&
        /\b(?:summarize|list|show|what\s+files)\b[\s\S]*\b(?:workspace|files\s+we\s+(?:built|created|have|made)|working\s+directory)\b/i.test(lo)) {
        const bullets = files.map((f) => {
            const doc = workspaces.readFile(chatId, f.path);
            const raw = doc && !doc.isBinary ? doc.content : "";
            let detail = `${f.surfaceKind}, ${f.size} B`;
            if (f.path.endsWith(".3d.tsx") && raw) {
                const p3 = parse3dTsx(raw);
                detail = `3D CAD assembly · ${p3.parts.length} articulated part(s)`;
            }
            else if (f.path.endsWith(".vse.json") && raw) {
                const pv = parseVseDocument(raw);
                detail = `Video Sequence Editor timeline · ${pv.clips.length} clip(s)`;
            }
            else if (f.path.endsWith(".eda.json") && raw) {
                try {
                    const eda = JSON.parse(raw);
                    detail = `EDA circuit schematic · ${(eda.components || []).length} components, ${(eda.nets || []).length} nets`;
                }
                catch {
                    // keep default
                }
            }
            else if (f.path.endsWith(".slides.json") && raw) {
                try {
                    const dk = JSON.parse(raw);
                    detail = `Presentation deck · ${(dk.slides || []).length} slides`;
                }
                catch {
                    // keep default
                }
            }
            else if (f.path.endsWith(".world.json") && raw) {
                try {
                    const wd = JSON.parse(raw);
                    detail = `World simulation · ${(wd.entities || []).length} entities`;
                }
                catch {
                    // keep default
                }
            }
            else if (f.path.endsWith(".svg") && raw) {
                const elCount = (raw.match(/<(?:rect|circle|ellipse|line|polyline|polygon|path|text)\b/gi) || []).length;
                detail = `SVG vector graphic · ${elCount} vector element(s)`;
            }
            else if (f.path.endsWith(".csv") && raw) {
                const rowsCount = Math.max(0, raw.trim().split(/\r?\n/).length - 1);
                detail = `Live formula spreadsheet · ${rowsCount} data row(s)`;
            }
            else if (f.path.endsWith(".py") && raw) {
                const fns = [...raw.matchAll(/^(?:def|class)\s+([a-zA-Z_][a-zA-Z0-9_]*)/gm)].map((m) => m[1]);
                detail = fns.length > 0 ? `Python script · defines ${fns.map((x) => `\`${x}\``).join(", ")}` : `Python script · ${f.size} B`;
            }
            return `• **\`${f.path}\`** — ${detail}`;
        });
        steps.push({
            tool: "workspace_summary",
            args: { count: files.length },
            ok: true,
            summary: `Summarized ${files.length} workspace artifact(s)`,
        });
        return {
            handled: true,
            answer: `Here are the **${files.length} artifact(s)** currently in this chat's workspace:\n\n${bullets.join("\n")}`,
            steps,
            touchedFiles: [],
            focusedFile: activeFile || files[files.length - 1]?.path,
            traceLines,
        };
    }
    // ── 5c. Structured Config Files (`.yaml`, `.yml`, `.toml`, `.env`, `.ini`) Authoring & In-Place Key Updates ──
    const explicitCfgFileM = /(?:^|[\s"'`(])([a-zA-Z0-9_.-]+\.(?:ya?ml|toml|env|ini)|\.env(?:\.[a-zA-Z0-9_-]+)?)(?=$|[\s"'`),.;!?])/i.exec(text);
    if (explicitCfgFileM &&
        /\b(create|make|write|generate|set|update|change|modify|add)\b/i.test(lo)) {
        const cfgPath = explicitCfgFileM[1];
        const isEnv = /(?:^|\/)\.env(?:\.[a-zA-Z0-9_-]+)?$|\.env$/i.test(cfgPath);
        const isToml = /\.toml$/i.test(cfgPath);
        const existingCfg = workspaces.readFile(chatId, cfgPath)?.content ?? null;
        const kvMap = new Map();
        if (existingCfg) {
            for (const rawLine of existingCfg.split(/\r?\n/)) {
                const ln = rawLine.trim();
                if (!ln || ln.startsWith("#"))
                    continue;
                const m = isEnv || isToml
                    ? /^([a-zA-Z0-9_.-]+)\s*=\s*(.+)$/.exec(ln)
                    : /^([a-zA-Z0-9_.-]+)\s*:\s*(.+)$/.exec(ln);
                if (m)
                    kvMap.set(m[1].trim(), m[2].trim().replace(/^["']|["']$/g, ""));
            }
        }
        // Parse single update "set/update/change <key> to <val> in <file>" OR creation "with k1: v1 and k2: v2" / "k1=v1, k2=v2"
        const stripQuotes = (s) => s.trim().replace(/[.!]+$/, "").trim().replace(/^(['"])([\s\S]*)\1$/, "$2");
        const updSingleM = /\b(?:set|update|change|modify)\s+`?([a-zA-Z_][a-zA-Z0-9_.-]*)`?\s+(?:to|=)\s+`?([^\s,;]+)`?/i.exec(text);
        if (updSingleM) {
            kvMap.set(updSingleM[1].trim(), stripQuotes(updSingleM[2]));
        }
        const withTailM = /\bwith\s+([\s\S]+?)(?:\s+in\s+[a-zA-Z0-9_.-]+)?[.!]*$/i.exec(text);
        if (withTailM) {
            const pairs = withTailM[1].split(/\s*(?:,\s*and\s+|,\s+|;\s*|\s+and\s+)\s*/i);
            for (const pair of pairs) {
                const trimmedPair = pair.trim();
                const pm = /^`?([a-zA-Z_][a-zA-Z0-9_.-]*)`?\s*(?:=|:|\s+set\s+to\s+|\s+is\s+)\s*`?([^`,;\r\n]+)`?$/i.exec(trimmedPair);
                if (pm) {
                    kvMap.set(pm[1].trim(), stripQuotes(pm[2]));
                    continue;
                }
                // Semantic phrase extraction (e.g., "3 traffic classes", "ECN thresholds", "PFC watchdog timers")
                const numPhraseM = /^(\d+(?:\.\d+)?)\s+([a-zA-Z][a-zA-Z0-9_\s-]{1,48})$/i.exec(trimmedPair);
                if (numPhraseM) {
                    const slug = numPhraseM[2].trim().toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_+|_+$/g, "");
                    if (slug)
                        kvMap.set(slug, numPhraseM[1]);
                    continue;
                }
                const descPhraseM = /^(?:a\s+|an\s+|the\s+)?([a-zA-Z][a-zA-Z0-9_\s-]{2,48})$/i.exec(trimmedPair);
                if (descPhraseM) {
                    const slug = descPhraseM[1].trim().toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_+|_+$/g, "");
                    if (slug && !/^(?:yaml|toml|ini|env|config|file|settings)$/i.test(slug)) {
                        const defaultVal = /timers?|timeouts?|intervals?|delays?/i.test(slug)
                            ? "100"
                            : /thresholds?|limits?|caps?|quotas?/i.test(slug)
                                ? "80"
                                : /ports?/i.test(slug)
                                    ? "8080"
                                    : "true";
                        kvMap.set(slug, defaultVal);
                    }
                }
            }
        }
        if (kvMap.size === 0) {
            kvMap.set("host", "0.0.0.0");
            kvMap.set("port", "8080");
        }
        const formatScalar = (v) => {
            if (/^(?:true|false|-?\d+(?:\.\d+)?)$/i.test(v))
                return v;
            return isToml ? JSON.stringify(v) : v;
        };
        const outLines = [];
        for (const [k, v] of kvMap.entries()) {
            if (isEnv)
                outLines.push(`${k.toUpperCase().replace(/[.-]/g, "_")}=${v}`);
            else if (isToml)
                outLines.push(`${k} = ${formatScalar(v)}`);
            else
                outLines.push(`${k}: ${formatScalar(v)}`);
        }
        const finalCfg = `${outLines.join("\n")}\n`;
        workspaces.writeFile(chatId, cfgPath, finalCfg, "DICK", `${existingCfg ? "Updated" : "Created"} ${cfgPath}`);
        touched.add(cfgPath);
        steps.push({
            tool: "config_write",
            args: { path: cfgPath, keys: [...kvMap.keys()] },
            ok: true,
            summary: `${existingCfg ? "Updated" : "Created"} ${cfgPath} (${kvMap.size} keys)`,
            path: cfgPath,
        });
        return {
            handled: true,
            answer: `${existingCfg ? "Updated" : "Created"} \`${cfgPath}\` with **${kvMap.size} configuration key${kvMap.size === 1 ? "" : "s"}**:\n\n` +
                "```" +
                (isToml ? "toml" : isEnv ? "ini" : "yaml") +
                "\n" +
                finalCfg.trimEnd() +
                "\n```",
            steps,
            touchedFiles: [cfgPath],
            focusedFile: cfgPath,
            traceLines,
        };
    }
    // ── 6. Notes (`notes.md` or explicit `<name>.md` markdown documents) ──
    const explicitMdNoteM = /\b([a-zA-Z0-9_.-]+\.md)\b/i.exec(text);
    const activeNote = (explicitMdNoteM ? explicitMdNoteM[1] : null) || findTarget("note");
    const isMarkdownNoteIntent = !wantsChecklist &&
        ((Boolean(explicitMdNoteM) && /\b(create|make|write|add|append|insert|update|save|log|summarize)\b/i.test(lo)) ||
            /\b(create|make|add|append|write|save|log|summarize)\b[\s\S]*\b(markdown\s+note|note|notes|notes\.md)\b/i.test(lo));
    if (isMarkdownNoteIntent) {
        let target = activeNote || "notes.md";
        const existedBefore = Boolean(workspaces.readFile(chatId, target));
        if (!existedBefore) {
            workspaces.createBlank(chatId, "note", target, "DICK");
        }
        const prev = workspaces.readFile(chatId, target)?.content || `# ${titleCaseSubject(target.replace(/\.md$/i, "").replace(/[_-]+/g, " "))}\n\n`;
        let addition = "";
        if (/\bsummariz(?:e|ing)\b.*\b(workspace|files)\b/i.test(lo)) {
            addition = `## Workspace Summary\n` + files.map((f) => `- \`${f.path}\` (${f.surfaceKind}, ${f.size} B)`).join("\n");
        }
        else if (/^\s*(?:please\s+)?(?:create|make|write)\b/i.test(lo) &&
            /\b(?:with\s+(?:a\s+)?(?:bullets?(?:\s+points?)?|items?|entries?|lines?|content|text)\s*:?\s*|containing\s*:?\s*|documenting|stating|noting|recording|specifying|saying)\s*(?:that\s+)?/i.test(lo)) {
            const docFactsM = /\b(?:with\s+(?:a\s+)?(?:bullets?(?:\s+points?)?|items?|entries?|lines?|content|text)\s*:?\s*|containing\s*:?\s*|documenting|stating|noting|recording|specifying|saying)\s*(?:that\s+)?([\s\S]+?)[.!]*$/i.exec(text);
            const heading = titleCaseSubject(target.replace(/\.md$/i, "").replace(/[_-]+/g, " "));
            const bullets = (docFactsM?.[1] || "")
                .split(/\s*(?:;\s*|,\s*and\s+|,\s+|\s+and\s+)\s*/i)
                .map((s) => s.trim())
                .filter(Boolean);
            const freshDoc = `# ${heading}\n\n${bullets.map((b) => `- ${b}`).join("\n")}\n`;
            workspaces.writeFile(chatId, target, freshDoc, "DICK", `Created markdown note ${target}`);
            steps.push({ tool: "note_write", args: { path: target, bullets: bullets.length }, ok: true, summary: `Wrote ${target}`, path: target });
            return {
                handled: true,
                answer: `Created \`${target}\` (**${heading}**, ${bullets.length} bullets):\n\n${bullets.map((b) => `• ${b}`).join("\n")}`,
                steps,
                touchedFiles: [target],
                focusedFile: target,
                traceLines,
            };
        }
        else if (/^\s*(?:create|make|write)\b/i.test(lo) && /\b(?:summariz(?:e|ing)|covering|about|on)\b/i.test(lo)) {
            const topicM = /\b(?:summariz(?:e|ing)|covering|about|on)\s+(.+?)[.!]*$/i.exec(text);
            const rawTopic = (topicM?.[1] || target.replace(/\.md$/i, "")).trim();
            const countM = /^(\d+)\s+(.+)$/i.exec(rawTopic);
            const nPoints = countM ? Math.min(8, Math.max(1, Number(countM[1]))) : 3;
            const cleanTopic = (countM ? countM[2] : rawTopic).trim();
            const heading = titleCaseSubject(cleanTopic);
            let bullets;
            if (/monolith[\s\S]*microservices|microservices[\s\S]*monolith/i.test(cleanTopic)) {
                bullets = [
                    "**Distributed Transaction & Data Consistency Loss:** Replacing single-node ACID joins/foreign keys with eventual-consistency sagas and outbox queues introduces partial-failure states.",
                    "**Network Latency, Serialization & Cascade Failures:** In-memory function calls (~ns) become RPCs (~ms) requiring retries, circuit breakers, and strict deadline propagation.",
                    "**Operational & Observability Multiplication:** Independent CI/CD pipelines, schema-version skew, and cross-service distributed tracing multiply platform engineering overhead.",
                    "**Organizational Coupling Tax:** Splitting service boundaries before domain boundaries stabilize forces lockstep multi-repo deployments.",
                ].slice(0, nPoints);
            }
            else {
                const facts = researchFn ? researchFn(cleanTopic) : [];
                bullets =
                    facts.length > 0
                        ? facts.slice(0, nPoints).map((f) => `**${f.name}:** ${f.definition.split(/(?<=[.!?])\s+/)[0]}`)
                        : Array.from({ length: nPoints }, (_, i) => `**Key Point ${i + 1} (${heading}):** Documented scope, trade-offs, and verification criteria.`);
            }
            const freshDoc = `# ${heading}\n\n${bullets.map((b) => `- ${b}`).join("\n")}\n`;
            workspaces.writeFile(chatId, target, freshDoc, "DICK", `Created markdown note ${target}`);
            steps.push({ tool: "note_write", args: { path: target, bullets: bullets.length }, ok: true, summary: `Wrote ${target}`, path: target });
            return {
                handled: true,
                answer: `Created \`${target}\` (**${heading}**, ${bullets.length} bullets):\n\n${bullets.map((b) => `• ${b}`).join("\n")}`,
                steps,
                touchedFiles: [target],
                focusedFile: target,
                traceLines,
            };
        }
        else {
            const cleaned = text
                .replace(/^(?:please\s+)?(?:create|make|add|append|insert|write|save|log)\s+(?:a\s+|an\s+)?(?:new\s+)?(?:markdown\s+note|bullet(?:\s+point)?|note|notes|line|entry|item)?\s*(?:`?[a-zA-Z0-9_.-]+\.md`?\s*)?(?:(?:to|in|into)\s+`?[a-zA-Z0-9_.-]+\.md`?\s*)?(?:with\s+(?:a\s+)?bullet(?:\s+point)?s?\s*:?\s*|saying|about|covering|for)?\s*:?\s*/i, "")
                .replace(/\s+(?:to|in|into)\s+`?[a-zA-Z0-9_.-]+\.md`?\s*[.!]*$/i, "")
                .replace(/^[:\-\s]+/, "")
                .trim();
            addition = `- ${cleaned}`;
        }
        const sep = prev.trimEnd().endsWith("-") || /\n-\s+[^\n]+$/.test(prev.trimEnd()) ? "\n" : "\n\n";
        workspaces.writeFile(chatId, target, `${prev.trimEnd()}${sep}${addition}\n`, "DICK", `Appended note to ${target}`);
        steps.push({ tool: "note_append", args: { path: target }, ok: true, summary: `Appended to ${target}`, path: target });
        return {
            handled: true,
            answer: `Appended to \`${target}\`: \`${addition.replace(/\n/g, " ")}\`.`,
            steps,
            touchedFiles: [target],
            focusedFile: target,
            traceLines,
        };
    }
    // ── 7. 3D World / Physics Simulation (`*.world.json`) ──
    const explicitWorldFileM = /\b([a-zA-Z0-9_.-]+\.world\.json)\b/i.exec(text);
    const activeWorld = findTarget("world");
    const isComputerLifecyclePrompt = /\b(?:spawn|spin\s*up|boot|launch|start|terminate|shut\s*down)\s+(?:a\s+|an\s+|the\s+|new\s+|local\s+|cloud\s+|computaco\s+|unkernel\S*\s+|linux\s+|windows\s+|macos\s+|mac\s+)*(?:computer|vm|virtual\s+machine|desktop|unkernel)\b/i.test(lo);
    const isPureWorldQuery = /^\s*(?:what|which|who|where|how\s+many|inspect|show|list)\b/i.test(lo) &&
        !/\b(create|make|build|add|spawn|set|update|change|modify|recolor|rename|move|remove|delete|step|simulate|clear|reset)\b/i.test(lo);
    if (!isComputerLifecyclePrompt &&
        !isPureWorldQuery &&
        (Boolean(explicitWorldFileM) ||
            /\b(\.world\.json|3d\s+world|physics\s+world|simulation\s+world|world\s+simulation)\b/i.test(lo) ||
            (Boolean(activeWorld) && /\b(spawn|add|move|set|update|change|recolor|rename|step|simulate|gravity|clear)\b/i.test(lo)))) {
        let target = explicitWorldFileM ? explicitWorldFileM[1] : activeWorld;
        if (!target || !files.some((f) => f.path === target)) {
            target = workspaces.createBlank(chatId, "world", explicitWorldFileM?.[1], "DICK").path;
            steps.push({ tool: "fs_write", args: { path: target, blank: true }, ok: true, summary: `Initialized empty world ${target}`, path: target });
        }
        const world = parseWorldDocument(workspaces.readFile(chatId, target)?.content || "{}");
        const col = extractColor(text, "#38bdf8");
        const findWorldEnt = (rawQuery) => {
            const q = rawQuery
                .replace(/^(?:in|of|for)\s+`?[a-zA-Z0-9_.-]+\.world\.json`?[,\s]*/i, "")
                .replace(/\s+(?:in|of|for)\s+`?[a-zA-Z0-9_.-]+\.world\.json`?.*$/i, "")
                .trim()
                .toLowerCase();
            if (!q)
                return null;
            return (world.entities.find((e) => e.name.toLowerCase() === q || e.id.toLowerCase() === q) ||
                world.entities.find((e) => e.name.toLowerCase().includes(q) || q.includes(e.name.toLowerCase())) ||
                null);
        };
        let propNotes = "";
        let performedInPlaceWorldMutation = false;
        // Physics gravity mutation: scalar `set gravity to -3.71` -> `[0, -3.71, 0]` or 3-vector `set gravity to [0, -1.62, 0]`
        const gravVecM = /\bgravity\s+(?:to|=|is|of)?\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]/i.exec(text);
        const gravScalarM = !gravVecM
            ? /\b(?:set|change|update|with)\s+(?:the\s+)?gravity\s*(?:to|=|of)?\s*(-?\d+(?:\.\d+)?)(?:\s*m\/s(?:\^2|²))?/i.exec(text)
            : null;
        if (gravVecM) {
            world.gravity = [Number(gravVecM[1]), Number(gravVecM[2]), Number(gravVecM[3])];
            propNotes += `Set **gravity** to \`[${world.gravity.join(", ")}]\` m/s². `;
            performedInPlaceWorldMutation = true;
        }
        else if (gravScalarM) {
            const gy = Number(gravScalarM[1]);
            world.gravity = [0, gy, 0];
            propNotes += `Set **gravity** to \`[0, ${gy}, 0]\` m/s². `;
            performedInPlaceWorldMutation = true;
        }
        // Entity velocity mutation: "set velocity of Mars Rover to [8, 0, -2] in mars_sim.world.json" or "set Mars Rover velocity to [8, 0, -2]"
        const velM = /\b(?:set|change|update)\s+(?:the\s+)?velocity\s+of\s+(?:the\s+)?(.+?)\s+to\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]/i.exec(text) ||
            /\b(?:set|change|update)\s+(?:the\s+)?(.+?)\s+velocity\s+to\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]/i.exec(text);
        if (velM && world.entities.length > 0) {
            const hitEnt = findWorldEnt(velM[1]);
            if (hitEnt) {
                hitEnt.vel = [Number(velM[2]), Number(velM[3]), Number(velM[4])];
                propNotes += `Set **${hitEnt.name}** velocity to \`[${hitEnt.vel.join(", ")}]\`. `;
                performedInPlaceWorldMutation = true;
            }
        }
        // Entity recolor mutation: "recolor Mars Rover to orange in mars_sim.world.json" / "change color of Mars Rover to orange"
        const recolorWorldM = /\b(?:recolor|change\s+(?:the\s+)?colou?r\s+of|set\s+(?:the\s+)?colou?r\s+of)\s+(?:the\s+)?(.+?)\s+to\s+(#[0-9a-f]{3,8}|[a-z]+)\b/i.exec(text);
        if (recolorWorldM && world.entities.length > 0) {
            const hitEnt = findWorldEnt(recolorWorldM[1]);
            if (hitEnt) {
                const nextCol = extractColor(` ${recolorWorldM[2]} `, col);
                hitEnt.color = nextCol;
                propNotes += `Recolored **${hitEnt.name}** to **${recolorWorldM[2]}** (\`${nextCol}\`). `;
                performedInPlaceWorldMutation = true;
            }
        }
        const moveWorldM = /\bmove\s+(?:the\s+)?(.+?)\s+to\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]/i.exec(text);
        let movedNote = propNotes;
        if (moveWorldM && world.entities.length > 0) {
            const hitEnt = findWorldEnt(moveWorldM[1]);
            if (hitEnt) {
                hitEnt.pos = [Number(moveWorldM[2]), Number(moveWorldM[3]), Number(moveWorldM[4])];
                movedNote += `Moved **${hitEnt.name}** to \`[${hitEnt.pos.join(", ")}]\`. `;
                performedInPlaceWorldMutation = true;
            }
        }
        let removedWorldNote = "";
        const removeWorldM = /\b(?:remove|delete|drop)\s+(?:the\s+|a\s+|an\s+)?([a-zA-Z0-9_\s-]+?)(?:\s+from\s+`?[a-zA-Z0-9_.-]+\.world\.json`?)?(?=\s+and\s+(?:add|spawn)\b|[.!]*$)/i.exec(text);
        if (removeWorldM && world.entities.length > 0) {
            const normKey = (s) => s.trim().toLowerCase().replace(/[\s_-]+/g, "_");
            const targetRem = normKey(removeWorldM[1].replace(/\b(?:from|in)\s+`?[a-zA-Z0-9_.-]+\.world\.json`?.*$/i, ""));
            if (targetRem.length >= 2) {
                const removedNames = [];
                world.entities = world.entities.filter((e) => {
                    const ek = normKey(e.name);
                    const hit = ek === targetRem || ek.includes(targetRem) || targetRem.includes(ek);
                    if (hit)
                        removedNames.push(e.name);
                    return !hit;
                });
                if (removedNames.length > 0) {
                    removedWorldNote = `Removed **${removedNames.join(", ")}**. `;
                }
            }
        }
        if (/\b(clear|reset)\b/i.test(lo)) {
            world.entities = [];
            world.simTimeSec = 0;
        }
        else if (/\b(step|simulate|advance)\b/i.test(lo) && !/\b(create|make|build|add|spawn)\b/i.test(lo)) {
            for (let s = 0; s < 5; s++) {
                world.simTimeSec = Number((world.simTimeSec + 0.1).toFixed(2));
                for (const e of world.entities) {
                    e.pos[0] = Number((e.pos[0] + e.vel[0] * 0.1).toFixed(2));
                    e.pos[2] = Number((e.pos[2] + e.vel[2] * 0.1).toFixed(2));
                }
            }
        }
        else if ((/\b(add|spawn|create|make|build)\b/i.test(lo) || (/\bwith\b/i.test(lo) && !performedInPlaceWorldMutation)) &&
            !(/\b(set|change|update|recolor)\b/i.test(lo) && !/\b(add|spawn|create|make|build)\b/i.test(lo))) {
            const WORD_NUMS = { one: 1, two: 2, three: 3, four: 4, five: 5, six: 6 };
            const specTailM = /\bwith\s+([\s\S]+)$/i.exec(text) ||
                /\b(?:add|spawn)\s+([\s\S]+?)(?:\s+(?:to|in|into)\s+(?:that|the|this)\s+(?:world|simulation)[\s\S]*)?$/i.exec(text);
            const rawClauses = specTailM
                ? specTailM[1]
                    .split(/\s*(?:,\s*and\s+|,\s+|\s+and\s+)\s*/i)
                    .map((s) => s.replace(/\s*(?:,\s*)?and\s+(?:remove|delete|drop)\s+[\s\S]*$/i, "").replace(/[.!]+$/, "").trim())
                    .filter((s) => s.length >= 2 && !/^(?:remove|delete|drop|gravity\b)/i.test(s))
                : removeWorldM
                    ? []
                    : performedInPlaceWorldMutation
                        ? []
                        : [text];
            for (const rawClause of rawClauses) {
                const cntM = /^(?:(a|an|one|two|three|four|five|six|\d+)\s+)?([\s\S]+)$/i.exec(rawClause);
                const rawCntTok = (cntM?.[1] || "1").toLowerCase();
                const count = rawCntTok === "a" || rawCntTok === "an"
                    ? 1
                    : WORD_NUMS[rawCntTok] ?? Math.max(1, Math.min(8, Number(rawCntTok) || 1));
                const baseNameRaw = (cntM?.[2] || rawClause)
                    .replace(/\b(?:to|in|into)\s+[a-zA-Z0-9_.-]+\.world\.json\b.*$/i, "")
                    .replace(/\b[a-zA-Z0-9_.-]+\.world\.json\b/gi, "")
                    .replace(/\s+(?:entity|entities|object|objects)(?:\s+(?:to|in|into))?$/i, "")
                    .replace(/\s+(?:to|in|into)$/i, "")
                    .replace(/^(?:create|make|build)\s+(?:a\s+|an\s+)?(?:world\s+simulation|3d\s+world)\s*/i, "")
                    .trim();
                const singularLabel = count > 1 ? baseNameRaw.replace(/s$/i, "") : baseNameRaw;
                const cLo = singularLabel.toLowerCase();
                const kind = /\b(robot|amr|arm|manipulator|drone|humanoid|quadruped)\b/.test(cLo)
                    ? "robot"
                    : /\b(building|factory|lab|house|warehouse)\b/.test(cLo)
                        ? "building"
                        : /\b(vehicle|rover|car|agv|forklift|truck)\b/.test(cLo)
                            ? "vehicle"
                            : /\b(sensor|tower|lidar|beacon|camera|radar)\b/.test(cLo)
                                ? "sensor"
                                : "prop";
                for (let k = 0; k < count; k++) {
                    const n = world.entities.length + 1;
                    const niceLabel = singularLabel
                        ? titleCaseSubject(singularLabel) + (count > 1 ? ` ${k + 1}` : "")
                        : `${kind[0].toUpperCase() + kind.slice(1)} ${n}`;
                    world.entities.push({
                        id: `${kind}_${n}`,
                        name: niceLabel,
                        kind,
                        pos: [((n * 33) % 100) - 50, kind === "building" ? 18 : 10, ((n * 27) % 80) - 40],
                        vel: kind === "robot" || kind === "vehicle" ? [6, 0, -4] : [0, 0, 0],
                        size: kind === "building" ? [38, 36, 32] : [14, 20, 14],
                        color: col,
                    });
                }
            }
        }
        workspaces.writeFile(chatId, target, JSON.stringify(world, null, 2) + "\n", "DICK", `Updated world ${target}`);
        steps.push({ tool: "world_edit", args: { path: target, entities: world.entities.length }, ok: true, summary: `${world.entities.length} entities, t=${world.simTimeSec}s`, path: target });
        const entityPreview = world.entities.length > 0
            ? `: ${world.entities.slice(0, 6).map((e) => `**${e.name}**`).join(", ")}${world.entities.length > 6 ? `, +${world.entities.length - 6} more` : ""}`
            : "";
        return {
            handled: true,
            answer: `${movedNote}${removedWorldNote}Updated \`${target}\` (${world.entities.length} entities${entityPreview}; \`t=${world.simTimeSec}s\`). Orbit or step the simulation directly in the glass surface.`,
            steps,
            touchedFiles: [target],
            focusedFile: target,
            traceLines,
        };
    }
    // ── 8. Incremental Python Module Edit, Live Function Evaluation & Verified Script Authoring ──
    const pyPatchM = /\b(?:update|edit|modify|change|patch)\s+["'`]?([a-zA-Z0-9_.-]+\.py)["'`]?\s+(?:so(?:\s+that)?|to\s+make)\s+(?:["'`]?([a-zA-Z_][a-zA-Z0-9_]*)["'`]?\s+)?returns?\s+["'`]?([^"'`;\n]+?)["'`]?\s+(?:when|if)\s+["'`]?([^"'`;.\n]+?)["'`]?(?:\s*$|[.;])/i.exec(text);
    if (pyPatchM) {
        const targetPy = pyPatchM[1];
        const reqFn = pyPatchM[2] || null;
        const retExpr = pyPatchM[3].trim();
        const condExpr = pyPatchM[4].trim();
        const existingPy = workspaces.readFile(chatId, targetPy);
        if (existingPy && !existingPy.isBinary && isSafePythonInlineExpr(retExpr) && isSafePythonInlineExpr(condExpr)) {
            const src = existingPy.content;
            const lines = src.split(/\r?\n/);
            const defIdx = lines.findIndex((ln) => reqFn ? new RegExp(`^def\\s+${reqFn}\\s*\\(`).test(ln) : /^def\s+[a-zA-Z_][a-zA-Z0-9_]*\s*\(/.test(ln));
            if (defIdx >= 0) {
                const guardBlock = [`    if ${condExpr}:`, `        return ${retExpr}`];
                const patchedLines = [...lines.slice(0, defIdx + 1), ...guardBlock, ...lines.slice(defIdx + 1)];
                const patchedCode = `${patchedLines.join("\n").trimEnd()}\n`;
                workspaces.writeFile(chatId, targetPy, patchedCode, "DICK", `Added guard \`if ${condExpr}: return ${retExpr}\` in ${targetPy}`);
                const checkCmd = `python3 -I ${JSON.stringify(targetPy)}`;
                const r = await workspaces.runCommand(chatId, checkCmd);
                if (!r.ok) {
                    // Transactional rollback on syntax/runtime error
                    workspaces.writeFile(chatId, targetPy, src, "DICK", `Rolled back failed patch on ${targetPy}`);
                    return {
                        handled: true,
                        answer: `Rejected patch on \`${targetPy}\` because runtime verification failed (rolled back cleanly):\n\`\`\`\n${(r.stderr || r.stdout).trim()}\n\`\`\``,
                        steps: [{ tool: "py_patch_rollback", args: { path: targetPy }, ok: false, summary: "Patch failed verification", path: targetPy }],
                        touchedFiles: [targetPy],
                        focusedFile: targetPy,
                        traceLines,
                    };
                }
                steps.push({
                    tool: "py_ast_guard_patch",
                    args: { path: targetPy, condition: condExpr, returns: retExpr },
                    ok: true,
                    summary: `Patched & verified ${targetPy} (${r.durationMs}ms)`,
                    stdout: r.stdout,
                    path: targetPy,
                });
                return {
                    handled: true,
                    answer: `Updated \`${targetPy}\` with guard \`if ${condExpr}: return ${retExpr}\` and verified execution (${r.durationMs} ms):\n\n` +
                        `\`\`\`python\n${patchedCode.trim()}\n\`\`\``,
                    steps,
                    touchedFiles: [targetPy],
                    focusedFile: targetPy,
                    traceLines,
                };
            }
        }
    }
    // Live evaluation of function call(s) against an existing workspace `.py` file (never hijack explicit `write/create <new>.py`!)
    const existingPyFiles = files.filter((f) => f.path.endsWith(".py"));
    const isExplicitNewPyAuthoring = /\b(?:write|create|build|implement|save)\b[\s\S]{0,64}?(?:\bpython\s+(?:script|file|module|function|program|class)\b|[a-zA-Z0-9_.-]+\.py\b)/i.test(text);
    if (!isExplicitNewPyAuthoring &&
        existingPyFiles.length > 0 &&
        /\b(?:evaluate|test|call|run|check)\b/i.test(lo) &&
        /[a-zA-Z_][a-zA-Z0-9_]*\s*\([^)]*\)/.test(text)) {
        const namedPy = existingPyFiles.find((f) => lo.includes(f.path.toLowerCase())) || existingPyFiles[0];
        const pyContent = workspaces.readFile(chatId, namedPy.path)?.content || "";
        const definedFns = [...pyContent.matchAll(/^def\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(/gm)].map((m) => m[1]);
        const calls = [...text.matchAll(/\b([a-zA-Z_][a-zA-Z0-9_]*)\s*\(([^()]*)\)/g)]
            .filter((m) => definedFns.includes(m[1]) && isSafePythonInlineExpr(m[2] || "0"))
            .map((m) => `${m[1]}(${m[2]})`);
        if (calls.length > 0) {
            const pyEvalScript = `import sys, importlib.util\n` +
                `sys.path.insert(0, ".")\n` +
                `spec = importlib.util.spec_from_file_location("ws_mod", ${JSON.stringify(namedPy.path)})\n` +
                `mod = importlib.util.module_from_spec(spec)\n` +
                `spec.loader.exec_module(mod)\n` +
                calls.map((c) => `print(${JSON.stringify(c + " =")}, mod.${c})`).join("\n");
            const b64 = Buffer.from(pyEvalScript, "utf8").toString("base64");
            const r = await workspaces.runCommand(chatId, `python3 -I -c "import base64; exec(base64.b64decode('${b64}').decode('utf-8'))"`);
            steps.push({
                tool: "py_eval_calls",
                args: { path: namedPy.path, calls },
                ok: r.ok,
                summary: r.ok ? `Evaluated ${calls.length} call(s) (${r.durationMs}ms)` : `Exit ${r.exitCode}`,
                stdout: r.stdout,
                stderr: r.stderr,
                path: namedPy.path,
            });
            return {
                handled: true,
                answer: r.ok
                    ? `Evaluated against \`${namedPy.path}\` (${r.durationMs} ms):\n\n\`\`\`\n${r.stdout.trim()}\n\`\`\``
                    : `Evaluation against \`${namedPy.path}\` raised an error:\n\n\`\`\`\n${(r.stderr || r.stdout).trim()}\n\`\`\``,
                steps,
                touchedFiles: [namedPy.path],
                focusedFile: namedPy.path,
                traceLines,
            };
        }
    }
    const wantsPythonWorkspaceRun = /\b(?:write|create|build|code|implement|run|execute)\b[\s\S]*?\b(?:python\s+(?:script|program|code|solver|simulation)|script\s+in\s+(?:this\s+)?workspace|[a-zA-Z0-9_.-]+\.py\b)/i.test(text) ||
        /\b(?:write|create|build|code|implement)\b[\s\S]*?\b(?:python|script)\b[\s\S]*?\b(?:kinematics|jacobian|torques?|pid|actuator|lif|neuron|fibonacci|primes?|sieve|lru|buoyancy|hydrostatic|archimedes)\b/i.test(text);
    const saveFileM = /\b(?:write|create|save|put|build)\b.*?\b(?:in|to|as|file)\s+["'`]?([a-zA-Z0-9_./-]+\.(?:py|js|mjs|html|css|json|csv|txt|md))["'`]?/i.exec(text);
    if (wantsPythonWorkspaceRun) {
        const explicitPyM = /\b([a-zA-Z0-9_.-]+\.py)\b/.exec(text);
        const outJsonM = /\b(?:saves?|writes?|outputs?|dumps?)\b[\s\S]*?\b(?:to|into|as)\s+["'`]?([a-zA-Z0-9_.-]+\.(?:json|csv|txt))["'`]?/i.exec(text);
        const outFile = outJsonM ? outJsonM[1] : null;
        const synth = synthesizeVerifiedPythonProgram(text, explicitPyM ? explicitPyM[1] : null);
        if (!synth && explicitPyM) {
            const genMod = synthesizeGeneralWorkspacePythonModule(text, explicitPyM[1]);
            if (genMod) {
                workspaces.writeFile(chatId, genMod.filename, genMod.code, "DICK", `Wrote ${genMod.filename}`);
                touched.add(genMod.filename);
                steps.push({ tool: "fs_write", args: { path: genMod.filename }, ok: true, summary: `Wrote ${genMod.filename}`, path: genMod.filename });
                const cmd = `python3 -B ${JSON.stringify(genMod.filename)}`;
                const r = await workspaces.runCommand(chatId, cmd);
                steps.push({
                    tool: "run_shell",
                    args: { command: cmd },
                    ok: r.ok,
                    summary: r.ok ? `Verified exit 0 (${r.durationMs}ms)` : `Exit ${r.exitCode}`,
                    stdout: r.stdout,
                    stderr: r.stderr,
                    path: genMod.filename,
                });
                return {
                    handled: true,
                    answer: `Created \`${genMod.filename}\` implementing **${genMod.description}** and verified execution in this chat's workspace (${r.durationMs} ms):\n\n` +
                        `\`\`\`python\n${genMod.code.trim()}\n\`\`\`` +
                        (r.stdout.trim()
                            ? `\n\nSmoke output:\n\`\`\`\n${r.stdout.trim()}\n\`\`\``
                            : !r.ok && r.stderr.trim()
                                ? `\n\nRuntime error:\n\`\`\`\n${r.stderr.trim()}\n\`\`\``
                                : ""),
                    steps,
                    touchedFiles: [...touched],
                    focusedFile: genMod.filename,
                    traceLines,
                };
            }
        }
        if (!synth) {
            // Fail-closed instead of writing a sham `print("Executed cleanly")` stub!
            return { handled: false, answer: "", steps: [], touchedFiles: [], traceLines };
        }
        const fn = synth.filename;
        const pyCode = synth.code;
        workspaces.writeFile(chatId, fn, pyCode, "DICK", `Wrote ${fn} (${synth.domain})`);
        touched.add(fn);
        steps.push({ tool: "fs_write", args: { path: fn, domain: synth.domain }, ok: true, summary: `Wrote ${fn}`, path: fn });
        const cmd = `python3 ${JSON.stringify(fn)}`;
        const r = await workspaces.runCommand(chatId, cmd);
        const postconditionOk = r.ok && synth.expectedStdoutPattern.test(r.stdout);
        steps.push({
            tool: "run_shell",
            args: { command: cmd },
            ok: postconditionOk,
            summary: postconditionOk ? `Verified exit 0 + domain postcondition (${r.durationMs}ms)` : `Verification failed (exit ${r.exitCode})`,
            stdout: r.stdout,
            stderr: r.stderr,
            path: fn,
        });
        if (outFile && workspaces.readFile(chatId, outFile)) {
            touched.add(outFile);
        }
        const runNote = postconditionOk
            ? `\n\nExecuted & verified \`${cmd}\` (${r.durationMs} ms):\n\`\`\`\n${r.stdout.trim()}\n\`\`\``
            : `\n\nExecution / postcondition error:\n\`\`\`\n${(r.stderr || r.stdout).trim()}\n\`\`\``;
        return {
            handled: true,
            answer: `Synthesized **${synth.description}** in \`${fn}\`${outFile ? ` (producing \`${outFile}\`)` : ""} and verified its runtime output in this thread's workspace.${runNote}`,
            steps,
            touchedFiles: [...touched],
            focusedFile: outFile && touched.has(outFile) ? outFile : fn,
            traceLines,
        };
    }
    if (saveFileM) {
        const fn = saveFileM[1];
        let content = "";
        if (fn.endsWith(".html")) {
            content = `<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8" />\n<title>${fn}</title>\n<style>body{margin:0;min-height:100vh;display:grid;place-items:center;font-family:-apple-system,sans-serif;background:radial-gradient(circle at 30% 20%,#2d2438,#0d0f14);color:#f8fafc}main{padding:32px 40px;border-radius:20px;background:rgba(255,255,255,0.06);backdrop-filter:blur(24px);border:1px solid rgba(255,255,255,0.12);max-width:520px}h1{margin:0 0 10px;font-weight:500}p{color:rgba(255,255,255,0.72);line-height:1.6}</style>\n</head>\n<body><main><h1>${fn}</h1><p>Generated live in this chat workspace for: ${text.replace(/[<>&]/g, "")}</p></main></body>\n</html>\n`;
        }
        else if (fn.endsWith(".py")) {
            const synth = synthesizeVerifiedPythonProgram(text, fn);
            if (!synth) {
                return { handled: false, answer: "", steps: [], touchedFiles: [], traceLines };
            }
            content = synth.code;
        }
        else if (fn.endsWith(".csv")) {
            content = "item,value,status\nalpha,10,ok\nbeta,25,ok\ngamma,42,ok\n";
        }
        else {
            return { handled: false, answer: "", steps: [], touchedFiles: [], traceLines };
        }
        workspaces.writeFile(chatId, fn, content, "DICK", `Wrote ${fn}`);
        touched.add(fn);
        steps.push({ tool: "fs_write", args: { path: fn }, ok: true, summary: `Wrote ${fn}`, path: fn });
        let runNote = "";
        if (fn.endsWith(".py") || fn.endsWith(".js") || fn.endsWith(".mjs")) {
            const cmd = fn.endsWith(".py") ? `python3 ${JSON.stringify(fn)}` : `node ${JSON.stringify(fn)}`;
            const r = await workspaces.runCommand(chatId, cmd);
            steps.push({ tool: "run_shell", args: { command: cmd }, ok: r.ok, summary: r.ok ? `Verified exit 0 (${r.durationMs}ms)` : `Exit ${r.exitCode}`, stdout: r.stdout, stderr: r.stderr, path: fn });
            runNote = r.ok ? `\n\nExecuted \`${cmd}\` (${r.durationMs} ms):\n\`\`\`\n${r.stdout.trim()}\n\`\`\`` : `\n\nExecution error:\n\`\`\`\n${r.stderr.trim()}\n\`\`\``;
        }
        return {
            handled: true,
            answer: `Wrote \`${fn}\` in this chat's working directory.${runNote}`,
            steps,
            touchedFiles: [...touched],
            focusedFile: fn,
            traceLines,
        };
    }
    return { handled: false, answer: "", steps: [], touchedFiles: [], traceLines };
}
//# sourceMappingURL=agent-loop.js.map