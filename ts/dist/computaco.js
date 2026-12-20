/**
 * First-Class ComputaCo & Closed-Loop GUI OS Client for `@commandagi/neurosymbolic-harness`.
 *
 * Allows DICK / NeurosymbolicHarness to spin up real ComputaCo virtual machines &
 * environments on demand (Lightning Durable Objects or Heavy Containers), decompose
 * compound OS instructions into verified multi-step trajectories (`observe -> ground ->
 * act -> re-observe -> verify_postcondition`), step pointer/keyboard/browser actions,
 * render live PNG screenshots, and fail closed honestly when a requested app or control
 * does not exist on the target desktop.
 *
 * API Reference: `https://computaco.ai/v1` (CORS `*`, `Authorization: Bearer <key>`).
 */
const APP_SYNONYMS = {
    terminal: ["terminal", "shell", "console", "bash", "cmd", "command prompt"],
    editor: ["text editor", "editor", "notepad", "textedit", "notes"],
    files: ["files", "file manager", "explorer", "finder", "home", "folder"],
    code: ["vs code", "vscode", "code", "cursor", "ide"],
    browser: ["browser", "web browser", "chrome", "chromium", "firefox", "safari"],
    calculator: ["calculator", "calc", "xcalc"],
    settings: ["settings", "preferences", "system settings", "control panel"],
};
export function canonicalizeAppName(rawApp) {
    const clean = rawApp
        .toLowerCase()
        .replace(/\b(?:the|a|an|app|application|icon|window|program)\b/g, " ")
        .replace(/\s+/g, " ")
        .trim();
    for (const [canon, syns] of Object.entries(APP_SYNONYMS)) {
        if (syns.some((s) => clean === s || clean.includes(s)))
            return canon;
    }
    return clean;
}
function normalizeKeyName(rawKey) {
    const k = rawKey.trim().toLowerCase();
    if (k === "enter" || k === "return")
        return "Enter";
    if (k === "esc" || k === "escape")
        return "Escape";
    if (k === "tab")
        return "Tab";
    if (k === "space" || k === "spacebar")
        return "Space";
    if (k === "backspace")
        return "Backspace";
    if (k === "delete" || k === "del")
        return "Delete";
    if (k === "up" || k === "arrowup")
        return "ArrowUp";
    if (k === "down" || k === "arrowdown")
        return "ArrowDown";
    if (k === "left" || k === "arrowleft")
        return "ArrowLeft";
    if (k === "right" || k === "arrowright")
        return "ArrowRight";
    if (k.includes("+")) {
        return k
            .split("+")
            .map((p) => p.trim())
            .filter(Boolean)
            .map((p) => (p.length === 1 ? p.toLowerCase() : p[0].toUpperCase() + p.slice(1)))
            .join("+");
    }
    return rawKey.trim();
}
function shellSingleQuote(s) {
    return `'${s.replace(/'/g, `'\\''`)}'`;
}
/**
 * Strip trailing `"and press enter"` / `"then hit return"` from a typed payload so it is
 * never literally typed as characters into a terminal or input box!
 */
function splitTrailingKeyDirective(rawPayload) {
    const m = /^([\s\S]+?)\s+(?:and\s+|then\s+)(?:press|hit|tap)\s+(?:the\s+)?(enter|return|tab|escape|esc)(?:\s+key)?\s*[.!]?$/i.exec(rawPayload.trim());
    if (m) {
        return {
            cleanPayload: stripOuterQuotes(m[1].trim()),
            trailingKey: normalizeKeyName(m[2]),
        };
    }
    return { cleanPayload: stripOuterQuotes(rawPayload.trim()) };
}
function stripOuterQuotes(s) {
    const t = s.trim();
    if ((t.startsWith('"') && t.endsWith('"')) || (t.startsWith("'") && t.endsWith("'")) || (t.startsWith("`") && t.endsWith("`"))) {
        return t.slice(1, -1);
    }
    return t;
}
/**
 * Decompose natural-language single-step or multi-step GUI OS instructions into typed,
 * verifiable subgoals (`open_app`, `shell_command`, `type_text`, `press_key`, `navigate_url`, `click_target`).
 */
export function decomposeGuiInstruction(instruction) {
    const original = String(instruction || "").trim();
    const startsInTerminal = /^(?:in|inside|on)\s+(?:(?:the|that|this|my|our)\s+)?terminal\s*[,:]?\s+/i.test(original);
    const trimmed = original
        .replace(/^(?:on|in|inside)\s+(?:(?:computer|vm|virtual\s+machine|machine)\s+)?(?:uk|cw|vm)_[a-zA-Z0-9_-]+\s*[,:]?\s*/i, "")
        .replace(/^on\s+(?:computer|vm|machine)\s+[a-zA-Z0-9_-]+\s*,\s*/i, "")
        .replace(/^(?:in|inside|on)\s+(?:(?:the|that|this|my|our)\s+)?(?:(?:unkernel(?:-(?:linux|windows|macos))?|linux|windows|macos|ubuntu|cloud|local)\s+)*(?:computer|vm|virtual\s+machine|machine|desktop|unkernel(?:-(?:linux|windows|macos))?|terminal)(?:\s+[a-zA-Z0-9_-]+)?\s*[,:]\s*/i, "")
        .replace(/^(?:in|inside|on)\s+(?:(?:the|that|this|my|our)\s+)?(?:computer|vm|desktop|unkernel(?:-(?:linux|windows|macos))?|terminal)\s+/i, "")
        .trim();
    if (!trimmed)
        return [];
    // Pre-protect quoted literals so we don't split on "and" inside quotes!
    const quotePlaceholders = [];
    const masked = trimmed.replace(/(["'`])(?:\\.|(?!\1)[^\\])*\1/g, (match) => {
        const idx = quotePlaceholders.length;
        quotePlaceholders.push(match);
        return `__QUOTE_${idx}__`;
    });
    const unmask = (s) => s.replace(/__QUOTE_(\d+)__/g, (_, idx) => quotePlaceholders[Number(idx)] ?? "");
    // Split compound clauses on `, then `, `, and <verb>`, `, <verb>`, ` and then `, ` then `, `;`, or ` and <imperative-verb>`
    const rawClauses = masked
        .split(/\s*(?:,\s*then\s+|,?\s+and\s+then\s+|\s+then\s+|;\s*|(?:,\s*and\s+|,\s+|\s+and\s+)(?=(?:open|launch|start|click|tap|press|hit|type|write|save|put|enter|create|make|run|execute|navigate|go\s+to|visit|submit|rename|move|copy|delete|remove|append|read|show|cat|view|list|check|verify|tar|archive|compress|zip|untar|extract|print|display|inspect|get|apply|cd|change|search|grep|find|count)\b))/i)
        .map((c) => unmask(c)
        .trim()
        .replace(/[.!;,]+$/, "")
        .trim()
        .replace(/^(?:on|in|inside)\s+(?:(?:the|that|this|my|our)\s+)?(?:(?:unkernel(?:-(?:linux|windows|macos))?|linux|windows|macos|ubuntu|cloud|local)\s+)*(?:computer|vm|virtual\s+machine|machine|desktop|unkernel(?:-(?:linux|windows|macos))?)\s*,?\s+/i, "")
        .replace(/\s+(?:on|in|inside)\s+(?:(?:the|that|this|my|our)\s+)?(?:(?:unkernel(?:-(?:linux|windows|macos))?|linux|windows|macos|ubuntu|cloud|local)\s+)*(?:computer|vm|virtual\s+machine|machine|desktop|unkernel(?:-(?:linux|windows|macos))?)(?:\s+[a-zA-Z0-9_-]+)?$/i, "")
        .trim())
        .filter(Boolean);
    const ensureParentDirPrefix = (fp) => {
        const clean = fp.trim();
        const slashIdx = clean.lastIndexOf("/");
        if (slashIdx > 0) {
            const parent = clean.slice(0, slashIdx);
            if (parent && parent !== "." && parent !== "/") {
                return `mkdir -p ${shellSingleQuote(parent)} && `;
            }
        }
        return "";
    };
    const subgoals = [];
    let terminalContextActive = false;
    let activeShellCwd = null;
    let lastScriptPath = null;
    let lastDataFilePath = null;
    const resolveWithCwd = (fp) => {
        const clean = fp.trim();
        if (!activeShellCwd || clean.startsWith("/") || clean.startsWith("~"))
            return clean;
        if (clean === ".")
            return activeShellCwd;
        return `${activeShellCwd.replace(/\/+$/, "")}/${clean.replace(/^\.\//, "")}`;
    };
    if (startsInTerminal) {
        subgoals.push({ kind: "open_app", app: "terminal", canonicalApp: "terminal", rawClause: "open terminal" });
        terminalContextActive = true;
    }
    for (const rawClauseItem of rawClauses) {
        const strippedComputerLoc = rawClauseItem
            .replace(/^(?:on|in|inside)\s+(?:(?:the|that|this|my|our)\s+)?(?:(?:unkernel(?:-(?:linux|windows|macos))?|linux|windows|macos|ubuntu|cloud|local)\s+)*(?:computer|vm|virtual\s+machine|machine|desktop|unkernel(?:-(?:linux|windows|macos))?)\s*,?\s+/i, "")
            .replace(/\s+(?:on|in|inside)\s+(?:(?:the|that|this|my|our)\s+)?(?:(?:unkernel(?:-(?:linux|windows|macos))?|linux|windows|macos|ubuntu|cloud|local)\s+)*(?:computer|vm|virtual\s+machine|machine|desktop|unkernel(?:-(?:linux|windows|macos))?)(?=\s+(?:containing|with|and|to|that|printing|from|in)\b|[.?!]*$)/gi, "")
            .trim();
        const clause = strippedComputerLoc || rawClauseItem;
        // 0. Change working directory across compound shell steps: "cd into telemetry", "change directory to projects/src"
        const cdDirM = /^(?:cd(?:\s+into|\s+to)?|change\s+(?:the\s+)?(?:working\s+)?directory\s+(?:to|into))\s+([^\s"']+|["'][^"']+["'])$/i.exec(clause);
        if (cdDirM) {
            const targetDir = stripOuterQuotes(cdDirM[1].trim());
            activeShellCwd =
                targetDir === "~" || targetDir.startsWith("/")
                    ? targetDir
                    : activeShellCwd
                        ? `${activeShellCwd.replace(/\/+$/, "")}/${targetDir}`
                        : targetDir;
            if (!terminalContextActive && !subgoals.some((g) => g.kind === "open_app" && g.canonicalApp === "terminal")) {
                subgoals.push({ kind: "open_app", app: "terminal", canonicalApp: "terminal", rawClause: "open terminal" });
                terminalContextActive = true;
            }
            subgoals.push({
                kind: "shell_command",
                command: `mkdir -p ${shellSingleQuote(activeShellCwd)} && cd ${shellSingleQuote(activeShellCwd)}`,
                expectedDirectory: activeShellCwd,
                rawClause: clause,
            });
            continue;
        }
        // 1. Pure key press: "press enter", "hit escape", "press ctrl+s"
        const keyOnly = /^(?:press|hit|tap)\s+(?:the\s+)?([a-z0-9+_-]+)(?:\s+key)?[.!]?$/i.exec(clause);
        if (keyOnly && /^(?:enter|return|esc|escape|tab|space|backspace|delete|up|down|left|right|ctrl\+\w+|alt\+\w+|cmd\+\w+)$/i.test(keyOnly[1])) {
            subgoals.push({ kind: "press_key", key: normalizeKeyName(keyOnly[1]), rawClause: clause });
            continue;
        }
        // 2. URL navigation: "navigate to https://example.com", "go to example.com", "visit https://..."
        const navM = /^(?:navigate\s+to|go\s+to|visit|browse\s+to|open\s+url)\s+(\S+?)[.!]?$/i.exec(clause);
        if (navM && (/^https?:\/\//i.test(navM[1]) || /^[a-z0-9.-]+\.[a-z]{2,}(?:\/.*)?$/i.test(navM[1]))) {
            const rawUrl = stripOuterQuotes(navM[1]);
            const url = /^https?:\/\//i.test(rawUrl) ? rawUrl : `https://${rawUrl}`;
            subgoals.push({ kind: "navigate_url", url, rawClause: clause });
            continue;
        }
        // 3. Directory/folder creation: "create a folder demo", "make a directory projects/src"
        const createDirM = /^(?:create|make)\s+(?:a\s+)?(?:new\s+)?(?:folder|directory|dir)\s+(?:named\s+|called\s+)?([^\s"']+|["'][^"']+["'])$/i.exec(clause);
        if (createDirM) {
            const dirPath = resolveWithCwd(stripOuterQuotes(createDirM[1].trim()));
            if (!terminalContextActive && !subgoals.some((g) => g.kind === "open_app" && g.canonicalApp === "terminal")) {
                subgoals.push({ kind: "open_app", app: "terminal", canonicalApp: "terminal", rawClause: "open terminal" });
                terminalContextActive = true;
            }
            subgoals.push({
                kind: "shell_command",
                command: `mkdir -p ${shellSingleQuote(dirPath)}`,
                expectedDirectory: dirPath,
                rawClause: clause,
            });
            continue;
        }
        // 3a-1. List/check directory contents inside OS ("list files in telemetry", "check what files are in telemetry", "show what is inside telemetry"):
        const listDirM = /^(?:list|check|show|see|inspect)\s+(?:what\s+(?:files|items|entries)\s+(?:are\s+)?(?:in|inside|under)\s+|what(?:'s|\s+is)\s+(?:in|inside|under)\s+|(?:the\s+)?(?:files|contents|directory|folder)(?:\s+(?:in|of|inside|under))?\s*)([^\s"']*|"[^"]+"|'[^']+')?$/i.exec(clause) ||
            /^(?:list|ls|dir)(?:\s+(?!tools$|computers$|templates$|models$|documents$|subagents$)([^\s"']+|["'][^"']+["']))$/i.exec(clause);
        if (listDirM &&
            !/\b(?:current\s+(?:working\s+)?directory|working\s+directory|pwd|disk\s+(?:space|usage)|current\s+user|whoami|kernel\s+version|running\s+processes)\b/i.test(clause)) {
            const rawDirArg = listDirM[1] ? stripOuterQuotes(listDirM[1].trim()) : "";
            const isActualFileRead = /^(?:show|view|inspect)\b/i.test(clause) &&
                !/\b(?:what|files|folder|directory|dir|inside|under)\b/i.test(clause) &&
                /\.[a-z0-9]{1,8}$/i.test(rawDirArg);
            if (!isActualFileRead) {
                const dirPath = resolveWithCwd(rawDirArg || ".");
                if (!terminalContextActive && !subgoals.some((g) => g.kind === "open_app" && g.canonicalApp === "terminal")) {
                    subgoals.push({ kind: "open_app", app: "terminal", canonicalApp: "terminal", rawClause: "open terminal" });
                    terminalContextActive = true;
                }
                subgoals.push({
                    kind: "shell_command",
                    command: `ls -la ${shellSingleQuote(dirPath)}`,
                    expectedListDir: dirPath,
                    rawClause: clause,
                });
                continue;
            }
        }
        // 3a-2. Read/show file contents inside OS:
        const readFileM = /^(?:read(?:\s+back)?|show(?:\s+me)?|cat|view|print|display)\s+(?:the\s+)?(?:contents?\s+of\s+)?(?:file\s+)?([^\s"'`]+|["'`][^"'`]+["'`])(?:\s+(?:back|out|contents?))?(?:\s+to\s+me)?$/i.exec(clause);
        if (readFileM && !/^(?:files|directory|folder|dir|what)$/i.test(readFileM[1])) {
            const filePath = resolveWithCwd(stripOuterQuotes(readFileM[1].trim()));
            if (!terminalContextActive && !subgoals.some((g) => g.kind === "open_app" && g.canonicalApp === "terminal")) {
                subgoals.push({ kind: "open_app", app: "terminal", canonicalApp: "terminal", rawClause: "open terminal" });
                terminalContextActive = true;
            }
            subgoals.push({
                kind: "shell_command",
                command: `cat ${shellSingleQuote(filePath)}`,
                expectedReadFile: filePath,
                rawClause: clause,
            });
            continue;
        }
        // 3b. Append to file, delete file/folder, or rename/copy file:
        const appendFileM = /^append\s+([\s\S]+?)\s+to\s+(?:file\s+)?([^\s"']+|["'][^"']+["'])$/i.exec(clause);
        if (appendFileM) {
            const content = splitTrailingKeyDirective(appendFileM[1]).cleanPayload;
            const filePath = resolveWithCwd(stripOuterQuotes(appendFileM[2].trim()));
            if (!terminalContextActive && !subgoals.some((g) => g.kind === "open_app" && g.canonicalApp === "terminal")) {
                subgoals.push({ kind: "open_app", app: "terminal", canonicalApp: "terminal", rawClause: "open terminal" });
                terminalContextActive = true;
            }
            subgoals.push({
                kind: "shell_command",
                command: `${ensureParentDirPrefix(filePath)}printf '%s\\n' ${shellSingleQuote(content)} >> ${shellSingleQuote(filePath)}`,
                expectedFile: { path: filePath, content },
                rawClause: clause,
            });
            continue;
        }
        const writeToFileM = /^(?:write|save|put)\s+([\s\S]+?)\s+(?:to|into)\s+(?:file\s+)?((?:[^\s"']*[./][^\s"']+)|(?:["'`][^"'`]*[./][^"'`]+["'`]))$/i.exec(clause);
        if (writeToFileM && !/\b(?:field|box|input|bar|window)\b/i.test(writeToFileM[2])) {
            let content = stripOuterQuotes(splitTrailingKeyDirective(writeToFileM[1]).cleanPayload);
            if (content.includes("\\n") && !content.includes("\n")) {
                content = content.replace(/\\n/g, "\n").replace(/\n+$/, "");
            }
            const filePath = resolveWithCwd(stripOuterQuotes(writeToFileM[2].trim()));
            if (/\.(?:csv|tsv|jsonl|json|txt|log)$/i.test(filePath)) {
                lastDataFilePath = filePath;
            }
            if (!terminalContextActive && !subgoals.some((g) => g.kind === "open_app" && g.canonicalApp === "terminal")) {
                subgoals.push({ kind: "open_app", app: "terminal", canonicalApp: "terminal", rawClause: "open terminal" });
                terminalContextActive = true;
            }
            const writeCmd = /[\r\n]/.test(content)
                ? `${ensureParentDirPrefix(filePath)}printf '%s' '${Buffer.from(content + "\n", "utf8").toString("base64")}' | base64 -d > ${shellSingleQuote(filePath)}`
                : `${ensureParentDirPrefix(filePath)}printf '%s\\n' ${shellSingleQuote(content)} > ${shellSingleQuote(filePath)}`;
            subgoals.push({
                kind: "shell_command",
                command: writeCmd,
                expectedFile: { path: filePath, content: content.split(/\r?\n/)[0] },
                rawClause: clause,
            });
            continue;
        }
        const deleteFileM = /^(?:delete|remove)\s+(?:the\s+)?(?:(file|folder|directory|dir)\s+)?([^\s"']+|["'][^"']+["'])$/i.exec(clause);
        if (deleteFileM) {
            const explicitKind = (deleteFileM[1] || "").toLowerCase();
            const rawDelTarget = stripOuterQuotes(deleteFileM[2].trim());
            const looksLikeFsPath = Boolean(explicitKind) ||
                (/[./]/.test(rawDelTarget) && !/^(?:button|icon|window|tab|row|item)$/i.test(rawDelTarget));
            if (looksLikeFsPath) {
                const filePath = resolveWithCwd(rawDelTarget);
                const isDirKind = explicitKind === "folder" || explicitKind === "directory" || explicitKind === "dir";
                if (!terminalContextActive && !subgoals.some((g) => g.kind === "open_app" && g.canonicalApp === "terminal")) {
                    subgoals.push({ kind: "open_app", app: "terminal", canonicalApp: "terminal", rawClause: "open terminal" });
                    terminalContextActive = true;
                }
                subgoals.push({
                    kind: "shell_command",
                    command: isDirKind ? `rm -rf ${shellSingleQuote(filePath)}` : `rm -f ${shellSingleQuote(filePath)}`,
                    expectedDeletedFile: filePath,
                    rawClause: clause,
                });
                continue;
            }
        }
        const renameOrCopyM = /^(rename|move|copy)\s+(?:file\s+)?([^\s"']+|["'][^"']+["'])\s+to\s+([^\s"']+|["'][^"']+["'])$/i.exec(clause);
        if (renameOrCopyM) {
            const verb = renameOrCopyM[1].toLowerCase();
            const src = resolveWithCwd(stripOuterQuotes(renameOrCopyM[2].trim()));
            const dst = resolveWithCwd(stripOuterQuotes(renameOrCopyM[3].trim()));
            if (!terminalContextActive && !subgoals.some((g) => g.kind === "open_app" && g.canonicalApp === "terminal")) {
                subgoals.push({ kind: "open_app", app: "terminal", canonicalApp: "terminal", rawClause: "open terminal" });
                terminalContextActive = true;
            }
            subgoals.push({
                kind: "shell_command",
                command: verb === "copy" ? `cp -r ${shellSingleQuote(src)} ${shellSingleQuote(dst)}` : `mv ${shellSingleQuote(src)} ${shellSingleQuote(dst)}`,
                expectedFile: { path: dst },
                rawClause: clause,
            });
            continue;
        }
        // 3b-2. Write a Python/Shell script in OS ("write a python script app/healthcheck.py that prints '{"status": "ok"}'")
        const writePyScriptM = /^(?:create|make|write)\s+(?:a\s+)?(?:new\s+)?(python|bash|shell)\s+(?:script|file|program)\s+(?:named\s+|called\s+)?([^\s"']+|["'`][^"'`]+["'`])(?:\s+that\s+prints\s+([\s\S]+)|\s+(?:containing|with)\s+([\s\S]+))?$/i.exec(clause);
        if (writePyScriptM) {
            const lang = writePyScriptM[1].toLowerCase();
            const filePath = resolveWithCwd(stripOuterQuotes(writePyScriptM[2].trim()));
            const printPayloadRaw = writePyScriptM[3] ? stripOuterQuotes(writePyScriptM[3].trim()) : "";
            const bodyPayloadRaw = writePyScriptM[4] ? stripOuterQuotes(writePyScriptM[4].trim()) : "";
            const scriptBody = printPayloadRaw
                ? lang === "python"
                    ? `print(${JSON.stringify(printPayloadRaw)})`
                    : `printf '%s\\n' ${shellSingleQuote(printPayloadRaw)}`
                : bodyPayloadRaw || (lang === "python" ? 'print("ok")' : "echo ok");
            lastScriptPath = filePath;
            if (!terminalContextActive && !subgoals.some((g) => g.kind === "open_app" && g.canonicalApp === "terminal")) {
                subgoals.push({ kind: "open_app", app: "terminal", canonicalApp: "terminal", rawClause: "open terminal" });
                terminalContextActive = true;
            }
            subgoals.push({
                kind: "shell_command",
                command: `${ensureParentDirPrefix(filePath)}printf '%s\\n' ${shellSingleQuote(scriptBody)} > ${shellSingleQuote(filePath)}`,
                expectedFile: { path: filePath },
                rawClause: clause,
            });
            continue;
        }
        // 3b-3. Tar / archive directory or file ("tar app into app_backup.tar.gz", "archive folder logs to logs.tar.gz")
        const tarArchiveM = /^(?:tar|archive|compress)\s+(?:the\s+)?(?:(?:folder|directory|dir)\s+)?([^\s"']+|["'`][^"'`]+["'`])\s+(?:into|to|as)\s+([^\s"']+|["'`][^"'`]+["'`])$/i.exec(clause);
        if (tarArchiveM) {
            const srcPath = resolveWithCwd(stripOuterQuotes(tarArchiveM[1].trim()));
            const dstArchive = resolveWithCwd(stripOuterQuotes(tarArchiveM[2].trim()));
            if (!terminalContextActive && !subgoals.some((g) => g.kind === "open_app" && g.canonicalApp === "terminal")) {
                subgoals.push({ kind: "open_app", app: "terminal", canonicalApp: "terminal", rawClause: "open terminal" });
                terminalContextActive = true;
            }
            subgoals.push({
                kind: "shell_command",
                command: `${ensureParentDirPrefix(dstArchive)}tar -czf ${shellSingleQuote(dstArchive)} ${shellSingleQuote(srcPath)}`,
                expectedFile: { path: dstArchive },
                rawClause: clause,
            });
            continue;
        }
        // 3b-4. Verify / check file or directory exists ("verify app_backup.tar.gz exists", "check that app/probe.py exists")
        const verifyExistsM = /^(?:verify|check|confirm)\s+(?:that\s+)?(?:(?:the\s+)?(?:file|folder|directory|archive)\s+)?([^\s"']+|["'`][^"'`]+["'`])\s+exists$/i.exec(clause);
        if (verifyExistsM) {
            const targetPath = resolveWithCwd(stripOuterQuotes(verifyExistsM[1].trim()));
            if (!terminalContextActive && !subgoals.some((g) => g.kind === "open_app" && g.canonicalApp === "terminal")) {
                subgoals.push({ kind: "open_app", app: "terminal", canonicalApp: "terminal", rawClause: "open terminal" });
                terminalContextActive = true;
            }
            subgoals.push({
                kind: "shell_command",
                command: `test -e ${shellSingleQuote(targetPath)} && ls -la ${shellSingleQuote(targetPath)}`,
                expectedFile: { path: targetPath },
                rawClause: clause,
            });
            continue;
        }
        // 3b-5. Count lines/words/bytes in a file ("count how many lines are in rov_logs/dive1.csv")
        const countFileM = /^count\s+(?:how\s+many\s+)?(lines|words|bytes|characters)\s+(?:are\s+)?(?:in|inside)\s+(?:(?:the\s+)?file\s+)?([^\s"']+|["'`][^"'`]+["'`])$/i.exec(clause);
        if (countFileM) {
            const unitKind = countFileM[1].toLowerCase();
            const flag = unitKind === "words" ? "-w" : unitKind === "bytes" || unitKind === "characters" ? "-c" : "-l";
            const targetPath = resolveWithCwd(stripOuterQuotes(countFileM[2].trim()));
            if (!terminalContextActive && !subgoals.some((g) => g.kind === "open_app" && g.canonicalApp === "terminal")) {
                subgoals.push({ kind: "open_app", app: "terminal", canonicalApp: "terminal", rawClause: "open terminal" });
                terminalContextActive = true;
            }
            subgoals.push({
                kind: "shell_command",
                command: `wc ${flag} ${shellSingleQuote(targetPath)}`,
                rawClause: clause,
            });
            continue;
        }
        // 3b-6. Grep / search for pattern in file ("grep for 25.0 in rov_logs/dive1.csv", "search for ERROR in app.log")
        const grepFileM = /^(?:grep|search)\s+(?:for\s+)?([^\s"']+|["'`][^"'`]+["'`])\s+(?:in|inside)\s+(?:(?:the\s+)?file\s+)?([^\s"']+|["'`][^"'`]+["'`])$/i.exec(clause);
        if (grepFileM) {
            const pattern = stripOuterQuotes(grepFileM[1].trim());
            const targetPath = resolveWithCwd(stripOuterQuotes(grepFileM[2].trim()));
            if (!terminalContextActive && !subgoals.some((g) => g.kind === "open_app" && g.canonicalApp === "terminal")) {
                subgoals.push({ kind: "open_app", app: "terminal", canonicalApp: "terminal", rawClause: "open terminal" });
                terminalContextActive = true;
            }
            subgoals.push({
                kind: "shell_command",
                command: `grep -n ${shellSingleQuote(pattern)} ${shellSingleQuote(targetPath)}`,
                rawClause: clause,
            });
            continue;
        }
        // Strip leading "on the computer, " / "in the vm, " framing on the first clause
        const cleanClause = clause
            .replace(/^(?:on|in|inside)\s+(?:(?:the|that|this|my|our)\s+)?(?:(?:unkernel(?:-(?:linux|windows|macos))?|linux|windows|macos|ubuntu|cloud|local)\s+)*(?:computer|vm|virtual\s+machine|machine|desktop|unkernel(?:-(?:linux|windows|macos))?)\s*,?\s+/i, "")
            .trim();
        const clauseEff = cleanClause || clause;
        // 3c. File creation in terminal / OS: "create a file hello.txt containing 'hello world'", "create `/tmp/telemetry.csv` with `ts,rpm\n1,4200`"
        const createFileM = /^(?:create|make|write)\s+(?:(?:a\s+)?(?:new\s+)?(?:text\s+|csv\s+|json\s+|jsonl\s+)?file\s+(?:named\s+|called\s+)?([^\s"':]+|["'`][^"'`]+["'`])|((?:\/|~\/|\.\.?\/)[^\s"':]+|[a-zA-Z0-9_.-]+\.[a-zA-Z0-9]{1,8}|["'`](?:(?:\/|~\/|\.\.?\/)[^"'`]+|[a-zA-Z0-9_./-]+\.[a-zA-Z0-9]{1,8})["'`]))(?:\s+(?:containing|with(?:\s+the)?(?:\s+text|\s+content|\s+contents)?)\s*:?\s*([\s\S]+))?$/i.exec(clauseEff);
        if (createFileM) {
            const rawTarget = (createFileM[1] || createFileM[2] || "").trim();
            const filePath = resolveWithCwd(stripOuterQuotes(rawTarget));
            let rawContent = createFileM[3] ? stripOuterQuotes(splitTrailingKeyDirective(createFileM[3]).cleanPayload) : "";
            if (rawContent.includes("\\n") && !rawContent.includes("\n")) {
                rawContent = rawContent.replace(/\\n/g, "\n");
            }
            if (/\.(?:csv|tsv|jsonl|json|txt|log)$/i.test(filePath)) {
                lastDataFilePath = filePath;
            }
            if (!terminalContextActive && !subgoals.some((g) => g.kind === "open_app" && g.canonicalApp === "terminal")) {
                subgoals.push({ kind: "open_app", app: "terminal", canonicalApp: "terminal", rawClause: "open terminal" });
                terminalContextActive = true;
            }
            const cmd = rawContent
                ? /[\r\n]/.test(rawContent)
                    ? `${ensureParentDirPrefix(filePath)}printf '%s' '${Buffer.from(rawContent + "\n", "utf8").toString("base64")}' | base64 -d > ${shellSingleQuote(filePath)}`
                    : `${ensureParentDirPrefix(filePath)}printf '%s\\n' ${shellSingleQuote(rawContent)} > ${shellSingleQuote(filePath)}`
                : `${ensureParentDirPrefix(filePath)}touch ${shellSingleQuote(filePath)}`;
            subgoals.push({
                kind: "shell_command",
                command: cmd,
                expectedFile: { path: filePath, content: rawContent ? rawContent.split(/\r?\n/)[0] : undefined },
                rawClause: clause,
            });
            continue;
        }
        // 3d. Colloquial OS inspection subgoals ("check the current directory", "check disk space", "check current user", "check kernel version")
        const colloquialSysM = /^(?:check|print|show|display|inspect|get)\s+(?:the\s+)?(current\s+(?:working\s+)?directory|working\s+directory|pwd|disk\s+(?:space|usage)|current\s+user|whoami|kernel\s+version|system\s+uname|running\s+processes)$/i.exec(clauseEff);
        if (colloquialSysM) {
            const targetKind = colloquialSysM[1].toLowerCase();
            const mappedCmd = /directory|pwd/.test(targetKind)
                ? "pwd"
                : /disk/.test(targetKind)
                    ? "df -h"
                    : /user|whoami/.test(targetKind)
                        ? "whoami"
                        : /kernel|uname/.test(targetKind)
                            ? "uname -a"
                            : "ps aux";
            if (!terminalContextActive && !subgoals.some((g) => g.kind === "open_app" && g.canonicalApp === "terminal")) {
                subgoals.push({ kind: "open_app", app: "terminal", canonicalApp: "terminal", rawClause: "open terminal" });
                terminalContextActive = true;
            }
            subgoals.push({ kind: "shell_command", command: mappedCmd, rawClause: clause });
            continue;
        }
        // 3e. Natural-language Python command / one-liner reading a JSONL/CSV/JSON/TXT file on the computer
        const runPyDataExplicitM = /^(?:run|execute)\s+(?:a\s+)?python3?\s+(?:command|one[-\s]*liner|snippet|expression)(?:\s+(?:on|in|inside)\s+(?:the\s+|that\s+|this\s+)?(?:computer|vm|machine|terminal|unkernel))?\s+that\s+reads\s+([^\s"']+|["'`][^"'`]+["'`])\s+and\s+prints\s+(?:the\s+)?(max(?:imum)?|min(?:imum)?|sum|total|avg|average|mean|count)(?:\s+of(?:\s+the)?)?(?:\s+`?([a-zA-Z_][a-zA-Z0-9_-]*)`?)?(?:\s+(?:values?|numbers?|items?))?$/i.exec(clauseEff);
        const runPyDataEllipticalM = !runPyDataExplicitM
            ? /^(?:run|execute)\s+(?:a\s+)?python3?\s+(?:command|one[-\s]*liner|snippet|expression)(?:\s+(?:on|in|inside)\s+(?:the\s+|that\s+|this\s+)?(?:computer|vm|machine|terminal|unkernel))?\s+(?:to\s+print|that\s+prints|printing)\s+(?:the\s+)?(max(?:imum)?|min(?:imum)?|sum|total|avg|average|mean|count)(?:\s+of(?:\s+the)?)?(?:\s+`?([a-zA-Z_][a-zA-Z0-9_-]*)`?)?(?:\s+(?:values?|numbers?|items?))?(?:\s+(?:from|in)\s+([^\s"']+|["'`][^"'`]+["'`]))?$/i.exec(clauseEff)
            : null;
        const resolvedPyDataPath = runPyDataExplicitM
            ? resolveWithCwd(stripOuterQuotes(runPyDataExplicitM[1].trim()))
            : runPyDataEllipticalM && (runPyDataEllipticalM[3] || lastDataFilePath)
                ? resolveWithCwd(stripOuterQuotes((runPyDataEllipticalM[3] || lastDataFilePath)))
                : null;
        if (resolvedPyDataPath && (runPyDataExplicitM || runPyDataEllipticalM)) {
            const targetPath = resolvedPyDataPath;
            const aggRaw = (runPyDataExplicitM ? runPyDataExplicitM[2] : runPyDataEllipticalM[1]).toLowerCase();
            const fieldName = ((runPyDataExplicitM ? runPyDataExplicitM[3] : runPyDataEllipticalM[2]) || "").trim();
            const isPlainNumberStream = !fieldName ||
                /^(?:numbers?|values?|floats?|ints?|integers?|items?|elements?)$/i.test(fieldName) ||
                /\.(?:txt|dat)$/i.test(targetPath);
            const aggExpr = aggRaw.startsWith("max")
                ? "max(vals)"
                : aggRaw.startsWith("min")
                    ? "min(vals)"
                    : aggRaw === "sum" || aggRaw === "total"
                        ? "(int(round(sum(vals))) if all(float(v).is_integer() for v in vals) else round(sum(vals), 6))"
                        : aggRaw === "count"
                            ? "len(vals)"
                            : "round(sum(vals)/len(vals), 6)";
            const pyOneLiner = isPlainNumberStream
                ? `import re; vals=[float(x) for x in re.findall(r'-?\\d+(?:\\.\\d+)?', open(${JSON.stringify(targetPath)}).read())]; print(${aggExpr})`
                : targetPath.toLowerCase().endsWith(".csv")
                    ? `import csv; rows=list(csv.DictReader(open(${JSON.stringify(targetPath)}))); vals=[float(r[${JSON.stringify(fieldName)}]) for r in rows if r.get(${JSON.stringify(fieldName)}) not in (None,'')]; print(${aggExpr})`
                    : `import json; rows=[json.loads(l) for l in open(${JSON.stringify(targetPath)}) if l.strip()]; vals=[float(r[${JSON.stringify(fieldName)}]) for r in rows if ${JSON.stringify(fieldName)} in r]; print(${aggExpr})`;
            const pyB64 = Buffer.from(pyOneLiner, "utf8").toString("base64");
            if (!terminalContextActive && !subgoals.some((g) => g.kind === "open_app" && g.canonicalApp === "terminal")) {
                subgoals.push({ kind: "open_app", app: "terminal", canonicalApp: "terminal", rawClause: "open terminal" });
                terminalContextActive = true;
            }
            subgoals.push({
                kind: "shell_command",
                command: `python3 -c "import base64; exec(base64.b64decode('${pyB64}').decode())"`,
                rawClause: clause,
            });
            continue;
        }
        // 3e-bis. Natural-language Python expression over JSON/CSV fields on the computer (e.g. "run a python command on the computer to print `imu_hz / lidar_hz`")
        const runPyExprOverDataM = /^(?:run|execute)\s+(?:a\s+)?python3?\s+(?:command|one[-\s]*liner|snippet|expression)(?:\s+(?:on|in|inside)\s+(?:the\s+|that\s+|this\s+)?(?:computer|vm|machine|terminal|unkernel))?\s+(?:to\s+print|that\s+prints|printing)\s+`?([a-zA-Z_][a-zA-Z0-9_]*(?:\s*[+\-*/%]\s*(?:[a-zA-Z_][a-zA-Z0-9_]*|\d+(?:\.\d+)?))+|[a-zA-Z_][a-zA-Z0-9_]*)`?(?:\s+(?:from|in)\s+([^\s"']+|["'`][^"'`]+["'`]))?$/i.exec(clauseEff);
        const exprDataPath = runPyExprOverDataM && (runPyExprOverDataM[2] || lastDataFilePath)
            ? resolveWithCwd(stripOuterQuotes((runPyExprOverDataM[2] || lastDataFilePath)))
            : null;
        if (runPyExprOverDataM && exprDataPath && /\.(?:json|jsonl|csv)$/i.test(exprDataPath)) {
            const arithExpr = runPyExprOverDataM[1].trim();
            if (/^[a-zA-Z0-9_+\-*/%().\s]+$/.test(arithExpr) && !/__/.test(arithExpr)) {
                const pyOneLiner = exprDataPath.toLowerCase().endsWith(".json")
                    ? `import json; d=json.load(open(${JSON.stringify(exprDataPath)})); print(eval(${JSON.stringify(arithExpr)}, {"__builtins__": {"round": round, "min": min, "max": max, "abs": abs}}, d))`
                    : exprDataPath.toLowerCase().endsWith(".csv")
                        ? `import csv; rows=list(csv.DictReader(open(${JSON.stringify(exprDataPath)}))); d={k: float(rows[-1][k]) for k in rows[-1] if rows[-1][k] not in (None,'')}; print(eval(${JSON.stringify(arithExpr)}, {"__builtins__": {"round": round, "min": min, "max": max, "abs": abs}}, d))`
                        : `import json; rows=[json.loads(l) for l in open(${JSON.stringify(exprDataPath)}) if l.strip()]; d=rows[-1]; print(eval(${JSON.stringify(arithExpr)}, {"__builtins__": {"round": round, "min": min, "max": max, "abs": abs}}, d))`;
                const pyB64 = Buffer.from(pyOneLiner, "utf8").toString("base64");
                if (!terminalContextActive && !subgoals.some((g) => g.kind === "open_app" && g.canonicalApp === "terminal")) {
                    subgoals.push({ kind: "open_app", app: "terminal", canonicalApp: "terminal", rawClause: "open terminal" });
                    terminalContextActive = true;
                }
                subgoals.push({
                    kind: "shell_command",
                    command: `python3 -c "import base64; exec(base64.b64decode('${pyB64}').decode())"`,
                    rawClause: clause,
                });
                continue;
            }
        }
        // 4. Explicit shell execution: "run ls -la", "execute uname -a in the terminal", "run command `...` on uk_macos_...", or anaphoric "run it"
        const runCmdM = /^(?:run|execute)\s+(?:command\s+)?([\s\S]+?)(?:\s+in\s+(?:the\s+)?terminal)?$/i.exec(clauseEff);
        if (runCmdM) {
            const strippedVmTail = runCmdM[1]
                .replace(/\s+(?:on|in|inside)\s+(?:`?(?:uk|vm)_[a-zA-Z0-9_-]+`?|(?:(?:the|that|this|my|our)\s+)?(?:(?:unkernel(?:-(?:linux|windows|macos))?|linux|windows|macos|ubuntu|cloud|local)\s+)*(?:computer|vm|virtual\s+machine|machine|desktop|terminal|unkernel(?:-(?:linux|windows|macos))?))\s*$/i, "")
                .trim();
            const { cleanPayload } = splitTrailingKeyDirective(strippedVmTail);
            const resolvedCmd = /^(?:it|that|the\s+script|that\s+script)$/i.test(cleanPayload.trim()) && lastScriptPath
                ? lastScriptPath.endsWith(".py")
                    ? `python3 ${shellSingleQuote(lastScriptPath)}`
                    : `sh ${shellSingleQuote(lastScriptPath)}`
                : stripOuterQuotes(cleanPayload);
            if (!terminalContextActive && !subgoals.some((g) => g.kind === "open_app" && g.canonicalApp === "terminal")) {
                subgoals.push({ kind: "open_app", app: "terminal", canonicalApp: "terminal", rawClause: "open terminal" });
                terminalContextActive = true;
            }
            subgoals.push({ kind: "shell_command", command: resolvedCmd, rawClause: clause });
            continue;
        }
        // 5. Typing text (with or without target field, with or without trailing key):
        //    e.g. `type "ops@computaco.ai" into the Contact Email field`
        //    e.g. `type "echo hello > hello.txt"` (when combined with `and press enter`, `press_key` follows!)
        const typeIntoM = /^(?:type|write|enter|input)\s+((?:["'`])[\s\S]+?(?:["'`])|\S[\s\S]*?)\s+(?:into|in)\s+(?:the\s+)?([a-zA-Z0-9 _-]+?)(?:\s+(?:field|box|input|bar|area|window))?$/i.exec(clause);
        if (typeIntoM) {
            const { cleanPayload, trailingKey } = splitTrailingKeyDirective(typeIntoM[1]);
            const targetRaw = typeIntoM[2].trim();
            const canonTarget = canonicalizeAppName(targetRaw);
            if (canonTarget === "terminal") {
                terminalContextActive = true;
                subgoals.push({
                    kind: "type_text",
                    text: cleanPayload,
                    trailingKey,
                    rawClause: clause,
                });
            }
            else {
                subgoals.push({
                    kind: "type_text",
                    text: cleanPayload,
                    targetLabel: targetRaw,
                    trailingKey,
                    rawClause: clause,
                });
            }
            continue;
        }
        const bareTypeM = /^(?:type|write|enter|input)\s+([\s\S]+)$/i.exec(clause);
        if (bareTypeM) {
            const { cleanPayload, trailingKey } = splitTrailingKeyDirective(bareTypeM[1]);
            subgoals.push({
                kind: "type_text",
                text: cleanPayload,
                trailingKey,
                rawClause: clause,
            });
            continue;
        }
        // 6. Open/launch application or click launcher icon: "open the terminal", "open browser", "click the text editor"
        const openAppM = /^(?:open|launch|start)\s+(?:the\s+|a\s+|an\s+)?([a-zA-Z0-9 ._-]+?)(?:\s+(?:app|application|window|icon))?$/i.exec(clause);
        if (openAppM) {
            const rawTarget = openAppM[1].trim();
            if (/^https?:\/\//i.test(rawTarget) || /^[a-z0-9.-]+\.(?:com|org|net|io|ai|dev)(?:\/.*)?$/i.test(rawTarget)) {
                const url = /^https?:\/\//i.test(rawTarget) ? rawTarget : `https://${rawTarget}`;
                subgoals.push({ kind: "navigate_url", url, rawClause: clause });
            }
            else {
                const canon = canonicalizeAppName(rawTarget);
                if (canon === "terminal")
                    terminalContextActive = true;
                subgoals.push({ kind: "open_app", app: rawTarget, canonicalApp: canon, rawClause: clause });
            }
            continue;
        }
        // 7. Click specific control or app icon: "click the Export CSV button", "click Terminal", "submit"
        const clickM = /^(?:click|tap|select|focus)\s+(?:on\s+)?(?:the\s+)?([\s\S]+?)(?:\s+icon)?$/i.exec(clause);
        if (clickM) {
            const target = clickM[1].trim();
            const canon = canonicalizeAppName(target);
            if (canon in APP_SYNONYMS && !/\b(?:button|link|tab|checkbox|field|input)\b/i.test(target)) {
                if (canon === "terminal")
                    terminalContextActive = true;
                subgoals.push({ kind: "open_app", app: target, canonicalApp: canon, rawClause: clause });
            }
            else {
                subgoals.push({ kind: "click_target", target, rawClause: clause });
            }
            continue;
        }
        if (/^submit(?:\s+(?:it|the\s+form|form))?[.!]?$/i.test(clause)) {
            subgoals.push({ kind: "click_target", target: "Submit", rawClause: clause });
            continue;
        }
        // Fallback: general click/action target routed through NeurosymbolicHarness
        subgoals.push({ kind: "click_target", target: clause, rawClause: clause });
    }
    // Coalesce adjacent `type_text` + `press_key("Enter")` so trailingKey is cleanly tracked or kept explicit
    return subgoals;
}
function isTopStatusBarElement(node) {
    const cy = node.bounds ? node.bounds.y + (node.bounds.height ?? 0) / 2 : 100;
    const idLo = String(node.id || "").toLowerCase();
    const lblLo = String(node.label || "").toLowerCase();
    if (cy < 36 && !/\b(url|address|search|tab)\b/.test(lblLo) && !/\b(url|address|search|tab)\b/.test(idLo)) {
        return true;
    }
    if (/^(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\s+\d+/i.test(lblLo)) {
        return true;
    }
    return false;
}
export function liftSceneElementsToUxNodes(elements) {
    return elements.map((el, idx) => {
        const cx = el.center
            ? el.center[0]
            : el.bounds
                ? el.bounds.x + (el.bounds.width ?? el.bounds.w ?? 0) / 2
                : el.box
                    ? (el.box[0] + el.box[2]) / 2
                    : 0;
        const cy = el.center
            ? el.center[1]
            : el.bounds
                ? el.bounds.y + (el.bounds.height ?? el.bounds.h ?? 0) / 2
                : el.box
                    ? (el.box[1] + el.box[3]) / 2
                    : 0;
        const w = el.bounds ? (el.bounds.width ?? el.bounds.w ?? 40) : el.box ? Math.max(8, el.box[2] - el.box[0]) : 40;
        const h = el.bounds ? (el.bounds.height ?? el.bounds.h ?? 24) : el.box ? Math.max(8, el.box[3] - el.box[1]) : 24;
        const rawLabel = el.label ?? el.name ?? el.text ?? el.interaction ?? `el_${idx}`;
        const humanLabel = String(rawLabel)
            .replace(/^shell:launch:editor$/i, "Text Editor")
            .replace(/^shell:launch:terminal$/i, "Terminal")
            .replace(/^shell:launch:browser$/i, "Browser")
            .replace(/^shell:launch:files$/i, "Files")
            .replace(/^shell:launch:code$/i, "VS Code")
            .replace(/^shell:launch:/i, "");
        return {
            id: el.interaction ?? `el_${idx}`,
            interaction: el.interaction ?? `el_${idx}`,
            role: el.role ?? (String(el.interaction ?? "").includes("launch") ? "button" : "element"),
            label: humanLabel,
            value: el.value,
            enabled: el.enabled,
            focused: el.focused,
            bounds: { x: cx - w / 2, y: cy - h / 2, width: w, height: h },
        };
    });
}
function centerOfNode(node) {
    const b = node.bounds ?? { x: 0, y: 0, width: 0, height: 0 };
    return {
        x: Math.round(b.x + (b.width ?? 0) / 2),
        y: Math.round(b.y + (b.height ?? 0) / 2),
    };
}
function findMatchingAppControl(uxNodes, canonicalApp, rawApp) {
    const synonyms = APP_SYNONYMS[canonicalApp] ?? [canonicalApp, rawApp.toLowerCase()];
    // Prefer explicit shell:launch:<app> or dock/window controls with non-topbar bounds
    let best = null;
    let bestRank = -1;
    for (const node of uxNodes) {
        if (isTopStatusBarElement(node))
            continue;
        const idLo = String(node.id || "").toLowerCase();
        const lblLo = String(node.label || "").toLowerCase();
        for (const syn of synonyms) {
            const exactId = idLo === `shell:launch:${canonicalApp}` || idLo === `shell:launch:${syn}`;
            const exactLbl = lblLo === syn;
            const wordMatch = new RegExp(`(?:^|[^a-z0-9])${syn.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}(?:$|[^a-z0-9])`, "i").test(lblLo) ||
                new RegExp(`(?:^|[^a-z0-9])${syn.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}(?:$|[^a-z0-9])`, "i").test(idLo);
            if (exactId && bestRank < 4) {
                best = node;
                bestRank = 4;
            }
            else if (exactLbl && bestRank < 3) {
                best = node;
                bestRank = 3;
            }
            else if (wordMatch && bestRank < 2) {
                best = node;
                bestRank = 2;
            }
        }
    }
    return best;
}
function listAvailableDesktopControls(uxNodes) {
    const seen = new Set();
    for (const n of uxNodes) {
        if (isTopStatusBarElement(n))
            continue;
        const lbl = String(n.label || "").trim();
        if (!lbl || /^window:\d+:(?:resize|drag)/i.test(lbl) || /^el_\d+$/.test(lbl))
            continue;
        seen.add(lbl);
    }
    return [...seen].slice(0, 10);
}
export class ComputaCoClient {
    baseUrl;
    apiKey;
    _fetch;
    constructor(opts = {}) {
        this.baseUrl = (opts.baseUrl ?? "https://computaco.ai").replace(/\/$/, "");
        this.apiKey = opts.apiKey ?? null;
        this._fetch = opts.fetchImpl ?? globalThis.fetch.bind(globalThis);
    }
    async requestJson(method, route, opts = {}) {
        const token = opts.token ?? this.apiKey;
        const headers = {};
        if (token)
            headers.authorization = `Bearer ${token}`;
        if (opts.body !== undefined)
            headers["content-type"] = "application/json";
        const res = await this._fetch(`${this.baseUrl}/v1${route}`, {
            method,
            headers,
            body: opts.body === undefined ? undefined : JSON.stringify(opts.body),
        });
        if (res.status === 204)
            return null;
        const text = await res.text();
        let parsed = null;
        try {
            parsed = text ? JSON.parse(text) : null;
        }
        catch {
            parsed = { raw: text };
        }
        if (!res.ok) {
            const msg = parsed?.error?.message || parsed?.message || `${method} ${route} failed (${res.status})`;
            throw new Error(msg);
        }
        return parsed;
    }
    /** Check API health (public, no auth required). */
    async health() {
        return this.requestJson("GET", "/health");
    }
    /** List available ComputaCo VM templates (`GET /v1/templates`). */
    async listTemplates() {
        const res = await this.requestJson("GET", "/templates");
        return res?.templates ?? [];
    }
    /** List running environments for this account (`GET /v1/environments`). */
    async listEnvironments() {
        const res = await this.requestJson("GET", "/environments");
        return res?.environments ?? [];
    }
    /**
     * Spin up a live ComputaCo VM/environment on demand and attach an agent with an actor token.
     */
    async spinUpVm(opts = {}) {
        if (!this.apiKey) {
            throw new Error("ComputaCo API key is required to boot a VM. Connect your ComputaCo API key first.");
        }
        const template = opts.template ?? "agent-desktop";
        const name = opts.name ?? `dick-${Date.now().toString(36)}`;
        const width = opts.width ?? 1280;
        const height = opts.height ?? 800;
        // Dedicated ComputaCo real internet browser session (`/v1/browser/sessions`)
        if (template === "browser") {
            const bBody = { viewport: { width, height } };
            if (opts.place)
                bBody.place = opts.place;
            const bSess = await this.requestJson("POST", "/browser/sessions", { body: bBody });
            return {
                environmentId: bSess.id,
                name,
                template: "browser",
                place: bSess.place?.kind ?? bSess.place?.id ?? "lightning",
                bootMs: bSess.boot_ms,
                agentId: "browser_session",
                actorToken: this.apiKey,
                width,
                height,
                isBrowserSession: true,
            };
        }
        const bootBody = { template, seed: opts.seed ?? 1, name };
        if (opts.place)
            bootBody.place = opts.place;
        const boot = await this.requestJson("POST", "/environments", { body: bootBody });
        const envId = boot.id;
        const agent = await this.requestJson("POST", `/environments/${encodeURIComponent(envId)}/agents`, {
            body: { label: "dick" },
        });
        return {
            environmentId: envId,
            name,
            template,
            place: boot.place?.kind ?? boot.place?.id ?? "lightning",
            bootMs: boot.boot_ms,
            agentId: agent.id,
            actorToken: agent.token,
            width,
            height,
            isBrowserSession: false,
        };
    }
    /** Observe the live VM's UX scene (`GET /scene?elements=1`, or `/browser/sessions/{id}` + `/links`). */
    async observeScene(vm) {
        if (vm.isBrowserSession) {
            const info = await this.requestJson("GET", `/browser/sessions/${encodeURIComponent(vm.environmentId)}`).catch(() => ({}));
            let links = [];
            if (info?.url) {
                const lRes = await this.requestJson("GET", `/browser/sessions/${encodeURIComponent(vm.environmentId)}/links`).catch(() => ({}));
                links = Array.isArray(lRes?.links) ? lRes.links : [];
            }
            const elements = links.slice(0, 24).map((lk, idx) => ({
                interaction: `link:${idx}`,
                role: "link",
                label: String(lk.text || lk.href || `Link ${idx + 1}`).trim(),
                value: lk.href,
                center: [640, Math.min(760, 180 + idx * 28)],
                bounds: { x: 200, y: Math.min(744, 166 + idx * 28), width: 880, height: 24 },
            }));
            return { elements, raw: { info, links } };
        }
        const data = await this.requestJson("GET", `/environments/${encodeURIComponent(vm.environmentId)}/agents/${encodeURIComponent(vm.agentId)}/scene?width=${vm.width}&height=${vm.height}&elements=1`, { token: vm.actorToken });
        const elements = Array.isArray(data?.elements)
            ? data.elements
            : Array.isArray(data?.nodes)
                ? data.nodes
                : [];
        return { elements, raw: data };
    }
    /** Render the live VM screen as PNG bytes (`GET /render` or `/browser/sessions/{id}/screenshot`). */
    async renderScreen(vm) {
        if (vm.isBrowserSession) {
            const res = await this._fetch(`${this.baseUrl}/v1/browser/sessions/${encodeURIComponent(vm.environmentId)}/screenshot`, { headers: { authorization: `Bearer ${this.apiKey ?? vm.actorToken}` } });
            if (!res.ok)
                throw new Error(`Browser screenshot failed (${res.status})`);
            return new Uint8Array(await res.arrayBuffer());
        }
        const res = await this._fetch(`${this.baseUrl}/v1/environments/${encodeURIComponent(vm.environmentId)}/agents/${encodeURIComponent(vm.agentId)}/render?width=${vm.width}&height=${vm.height}`, { headers: { authorization: `Bearer ${vm.actorToken}` } });
        if (!res.ok)
            throw new Error(`Render failed (${res.status})`);
        return new Uint8Array(await res.arrayBuffer());
    }
    /** Execute concrete pointer/keyboard/browser actions on the live VM (`POST /step` or `/browser/sessions/{id}/actions`). */
    async stepActions(vm, actions) {
        if (vm.isBrowserSession) {
            const res = await this.requestJson("POST", `/browser/sessions/${encodeURIComponent(vm.environmentId)}/actions`, { body: { actions } });
            return { outcomes: Array.isArray(res?.outcomes) ? res.outcomes : [] };
        }
        const res = await this.requestJson("POST", `/environments/${encodeURIComponent(vm.environmentId)}/agents/${encodeURIComponent(vm.agentId)}/step`, { token: vm.actorToken, body: { actions } });
        return { outcomes: Array.isArray(res?.outcomes) ? res.outcomes : [] };
    }
    /** Tear down a running ComputaCo VM (`DELETE /v1/environments/{id}` or `/browser/sessions/{id}`). */
    async destroyVm(vm) {
        if (typeof vm !== "string" && vm.isBrowserSession) {
            await this.requestJson("DELETE", `/browser/sessions/${encodeURIComponent(vm.environmentId)}`);
            return;
        }
        const id = typeof vm === "string" ? vm : vm.environmentId;
        await this.requestJson("DELETE", `/environments/${encodeURIComponent(id)}`);
    }
    /**
     * Closed-loop multi-step neurosymbolic VM execution:
     *   1. Decompose instruction into verifiable atomic GUI subgoals (`decomposeGuiInstruction`).
     *   2. Before EACH subgoal, observe the live VM scene (`observeScene -> liftSceneElementsToUxNodes`).
     *   3. Ground target controls without top-bar clock/notification misclicks (`y >= 36` guard) and
     *      fail closed honestly if a requested app/control does not exist on the desktop!
     *   4. Dispatch `pointer.v1`, `keyboard.v1` (`type` + `key`), or `browser.v1` actions step-by-step,
     *      verifying each step's postcondition before advancing.
     *   5. Render the final PNG screenshot and return full step-by-step execution provenance.
     */
    async actWithHarness(vm, harness, instruction) {
        const subgoals = decomposeGuiInstruction(instruction).slice(0, 8);
        const allExecutedActions = [];
        const allOutcomes = [];
        const steps = [];
        let latestScene = await this.observeScene(vm);
        let latestUxNodes = liftSceneElementsToUxNodes(latestScene.elements);
        let lastDecision = await harness.decide({
            sentence: instruction,
            ux: { app: vm.template, nodes: latestUxNodes.filter((n) => !isTopStatusBarElement(n)) },
        });
        let abortedReason;
        for (let i = 0; i < subgoals.length; i++) {
            const sg = subgoals[i];
            if (i > 0) {
                latestScene = await this.observeScene(vm);
                latestUxNodes = liftSceneElementsToUxNodes(latestScene.elements);
            }
            const safeNodes = latestUxNodes.filter((n) => !isTopStatusBarElement(n));
            const stepActions = [];
            let matchedControl = null;
            if (sg.kind === "open_app") {
                const ctrl = findMatchingAppControl(latestUxNodes, sg.canonicalApp, sg.app);
                if (!ctrl) {
                    const avail = listAvailableDesktopControls(latestUxNodes);
                    abortedReason =
                        `Application "${sg.app}" was not found on \`${vm.template}\` ` +
                            `(available desktop controls: ${avail.length ? avail.join(", ") : "none"}).` +
                            (sg.canonicalApp === "browser"
                                ? ` Spawn template \`browser\` for a web browser environment, or use Terminal.`
                                : "");
                    steps.push({
                        stepIndex: i + 1,
                        subgoal: sg,
                        matchedControl: null,
                        actions: [],
                        outcomes: [],
                        postconditionMet: false,
                        note: abortedReason,
                    });
                    break;
                }
                const pt = centerOfNode(ctrl);
                matchedControl = `${ctrl.label} (${pt.x}, ${pt.y})`;
                stepActions.push({
                    family: "pointer.v1",
                    op: "click",
                    payload: { x: pt.x, y: pt.y, width: vm.width, height: vm.height },
                });
            }
            else if (sg.kind === "shell_command") {
                // Ensure active terminal body has focus (never click top bar!)
                const termBody = safeNodes.find((n) => /window:\d+:(?:body|content|terminal|canvas)|terminal/i.test(String(n.id || "")) &&
                    !String(n.id || "").startsWith("shell:launch:"));
                if (termBody && !termBody.focused) {
                    const pt = centerOfNode(termBody);
                    stepActions.push({
                        family: "pointer.v1",
                        op: "click",
                        payload: { x: pt.x, y: pt.y, width: vm.width, height: vm.height },
                    });
                }
                const termName = (termBody?.label && termBody.label.trim()) || "Terminal";
                matchedControl = `${termName} (\`${sg.command}\`)`;
                stepActions.push({
                    family: "keyboard.v1",
                    op: "type",
                    payload: { text: sg.command },
                });
                stepActions.push({
                    family: "keyboard.v1",
                    op: "key",
                    payload: { key: "Enter" },
                });
            }
            else if (sg.kind === "type_text") {
                if (sg.targetLabel) {
                    // Explicit target field named -> ground via NeurosymbolicHarness over non-topbar UX nodes
                    const d = await harness.decide({
                        sentence: `Type "${sg.text}" into ${sg.targetLabel}`,
                        ux: { app: vm.template, nodes: safeNodes },
                    });
                    lastDecision = d;
                    const p = (d.output?.kind === "action" ? d.output.payload : null);
                    const explicitMatch = safeNodes.find((n) => String(n.label || "")
                        .toLowerCase()
                        .includes(sg.targetLabel.toLowerCase()));
                    if (explicitMatch) {
                        const pt = centerOfNode(explicitMatch);
                        matchedControl = `${explicitMatch.label} (${pt.x}, ${pt.y})`;
                        stepActions.push({
                            family: "pointer.v1",
                            op: "click",
                            payload: { x: pt.x, y: pt.y, width: vm.width, height: vm.height },
                        });
                    }
                    else if (p && typeof p.x === "number" && typeof p.y === "number" && p.y >= 36) {
                        matchedControl = `Grounded field (${Math.round(p.x)}, ${Math.round(p.y)})`;
                        stepActions.push({
                            family: "pointer.v1",
                            op: "click",
                            payload: { x: Math.round(p.x), y: Math.round(p.y), width: vm.width, height: vm.height },
                        });
                    }
                    else {
                        const avail = listAvailableDesktopControls(latestUxNodes);
                        abortedReason = `Target input field "${sg.targetLabel}" was not found on \`${vm.template}\` (available controls: ${avail.join(", ") || "none"}).`;
                        steps.push({
                            stepIndex: i + 1,
                            subgoal: sg,
                            matchedControl: null,
                            actions: [],
                            outcomes: [],
                            postconditionMet: false,
                            note: abortedReason,
                        });
                        break;
                    }
                }
                else {
                    // Bare typing ("type 'echo hello > hello.txt'") -> send directly to currently focused window/input (NEVER click top-bar clock!)
                    const focusedInput = safeNodes.find((n) => n.focused);
                    matchedControl = focusedInput ? `${focusedInput.label} (focused)` : "Active Focused Window";
                }
                stepActions.push({
                    family: "keyboard.v1",
                    op: "type",
                    payload: { text: sg.text },
                });
                if (sg.trailingKey) {
                    stepActions.push({
                        family: "keyboard.v1",
                        op: "key",
                        payload: { key: sg.trailingKey },
                    });
                }
            }
            else if (sg.kind === "press_key") {
                matchedControl = "Active Focused Window";
                stepActions.push({
                    family: "keyboard.v1",
                    op: "key",
                    payload: { key: sg.key },
                });
            }
            else if (sg.kind === "navigate_url") {
                const urlBar = safeNodes.find((n) => /\b(url|address|location|omnibox)\b/i.test(`${n.id || ""} ${n.label || ""} ${n.role || ""}`));
                const hasBrowser = vm.template === "browser" ||
                    Boolean(urlBar) ||
                    Boolean(findMatchingAppControl(latestUxNodes, "browser", "browser"));
                if (!hasBrowser) {
                    const avail = listAvailableDesktopControls(latestUxNodes);
                    abortedReason = `Cannot navigate to ${sg.url}: no browser window or URL bar is present on \`${vm.template}\` (available controls: ${avail.join(", ") || "none"}). Spawn template \`browser\` first.`;
                    steps.push({
                        stepIndex: i + 1,
                        subgoal: sg,
                        matchedControl: null,
                        actions: [],
                        outcomes: [],
                        postconditionMet: false,
                        note: abortedReason,
                    });
                    break;
                }
                if (urlBar) {
                    const pt = centerOfNode(urlBar);
                    matchedControl = `${urlBar.label} (${pt.x}, ${pt.y})`;
                    stepActions.push({
                        family: "pointer.v1",
                        op: "click",
                        payload: { x: pt.x, y: pt.y, width: vm.width, height: vm.height },
                    });
                    stepActions.push({
                        family: "keyboard.v1",
                        op: "type",
                        payload: { text: sg.url },
                    });
                    stepActions.push({
                        family: "keyboard.v1",
                        op: "key",
                        payload: { key: "Enter" },
                    });
                }
                else {
                    matchedControl = "browser.v1/navigate";
                    stepActions.push({
                        family: "browser.v1",
                        op: "navigate",
                        payload: { url: sg.url },
                    });
                }
            }
            else if (sg.kind === "click_target") {
                const targetLo = sg.target.toLowerCase().replace(/\s+link$/i, "").trim();
                const lexicalHit = safeNodes.find((n) => {
                    const lbl = String(n.label || "").toLowerCase();
                    return lbl && (lbl === targetLo || lbl.includes(targetLo) || targetLo.includes(lbl));
                });
                if (vm.isBrowserSession && lexicalHit && typeof lexicalHit.value === "string" && /^https?:\/\//i.test(lexicalHit.value)) {
                    matchedControl = `Link "${lexicalHit.label}" -> ${lexicalHit.value}`;
                    stepActions.push({
                        family: "browser.v1",
                        op: "navigate",
                        payload: { url: lexicalHit.value },
                    });
                }
                else {
                    const d = await harness.decide({
                        sentence: `Click ${sg.target}`,
                        ux: { app: vm.template, nodes: safeNodes },
                    });
                    lastDecision = d;
                    const p = (d.output?.kind === "action" ? d.output.payload : null);
                    if (lexicalHit) {
                        const pt = centerOfNode(lexicalHit);
                        matchedControl = `${lexicalHit.label} (${pt.x}, ${pt.y})`;
                        stepActions.push({
                            family: "pointer.v1",
                            op: "click",
                            payload: { x: pt.x, y: pt.y, width: vm.width, height: vm.height },
                        });
                    }
                    else if (p && typeof p.x === "number" && typeof p.y === "number" && p.y >= 36 && (d.output?.score ?? 0) >= 0.72) {
                        matchedControl = `${p.target?.label ?? "Grounded control"} (${Math.round(p.x)}, ${Math.round(p.y)})`;
                        stepActions.push({
                            family: "pointer.v1",
                            op: "click",
                            payload: { x: Math.round(p.x), y: Math.round(p.y), width: vm.width, height: vm.height },
                        });
                    }
                    else {
                        const avail = listAvailableDesktopControls(latestUxNodes);
                        abortedReason = `Control "${sg.target}" could not be grounded with high confidence on \`${vm.template}\` (available controls: ${avail.join(", ") || "none"}).`;
                        steps.push({
                            stepIndex: i + 1,
                            subgoal: sg,
                            matchedControl: null,
                            actions: [],
                            outcomes: [],
                            postconditionMet: false,
                            note: abortedReason,
                        });
                        break;
                    }
                }
            }
            let stepOutcomes = [];
            let postOk = false;
            if (stepActions.length > 0) {
                try {
                    const stepped = await this.stepActions(vm, stepActions);
                    stepOutcomes = stepped.outcomes;
                    allExecutedActions.push(...stepActions);
                    allOutcomes.push(...stepOutcomes);
                    postOk =
                        stepOutcomes.length > 0 &&
                            stepOutcomes.every((o) => o && (o.success === true || o.error == null));
                }
                catch (err) {
                    abortedReason = `Step ${i + 1} (${sg.kind}) failed on VM: ${err?.message ?? String(err)}`;
                    steps.push({
                        stepIndex: i + 1,
                        subgoal: sg,
                        matchedControl,
                        actions: stepActions,
                        outcomes: [],
                        postconditionMet: false,
                        note: abortedReason,
                    });
                    break;
                }
            }
            const firstOutcomeErr = stepOutcomes
                .map((o) => o?.error?.message || (typeof o?.error === "string" ? o.error : null))
                .find(Boolean);
            steps.push({
                stepIndex: i + 1,
                subgoal: sg,
                matchedControl,
                actions: stepActions,
                outcomes: stepOutcomes,
                postconditionMet: postOk,
                note: postOk
                    ? `Step ${i + 1}: ${sg.kind} -> ${(matchedControl && matchedControl.trim()) || "ok"} (${stepActions.length} action${stepActions.length === 1 ? "" : "s"} verified)`
                    : `Step ${i + 1}: ${sg.kind} postcondition failed${firstOutcomeErr ? ` (${firstOutcomeErr})` : ""}`,
            });
            if (!postOk) {
                abortedReason = `Step ${i + 1} (${sg.rawClause}) did not satisfy its postcondition${firstOutcomeErr ? `: ${firstOutcomeErr}` : "."}`;
                break;
            }
        }
        // Final re-observe + screenshot after closed-loop trajectory completes
        try {
            latestScene = await this.observeScene(vm);
            latestUxNodes = liftSceneElementsToUxNodes(latestScene.elements);
        }
        catch { }
        let screenshotPng = null;
        try {
            screenshotPng = await this.renderScreen(vm);
        }
        catch {
            screenshotPng = null;
        }
        const verified = !abortedReason && steps.length > 0 && steps.every((s) => s.postconditionMet);
        const verificationSummary = verified
            ? steps.map((s) => s.note).join(" · ")
            : abortedReason ?? "No executable GUI subgoals matched instruction.";
        return {
            decision: lastDecision,
            executedActions: allExecutedActions,
            outcomes: allOutcomes,
            screenshotPng,
            sceneElementCount: latestUxNodes.length,
            sceneElements: latestUxNodes,
            steps,
            verified,
            verificationSummary,
            abstainedReason: abortedReason,
        };
    }
}
//# sourceMappingURL=computaco.js.map