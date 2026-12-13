#!/usr/bin/env node
/**
 * Builds the standalone self-contained `demo/chat-with-dick.html` by bundling the
 * real `@commandagi/neurosymbolic-harness` runtime inline via esbuild so it works
 * offline directly over `file://` with zero external servers or LLM API calls.
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { createRequire } from "node:module";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(__dirname, "..");

const require = createRequire(import.meta.url);
const esbuildCandidates = [
  "esbuild",
  "/Users/jacob/Code/commandagi/working/home+org-computaco/repos/computaco/computaco-service/cloud/node_modules/wrangler/node_modules/esbuild",
];
let esbuild;
for (const cand of esbuildCandidates) {
  try {
    esbuild = require(cand);
    break;
  } catch {}
}
if (!esbuild) {
  throw new Error("esbuild not found; install esbuild or run from a workspace with esbuild.");
}

const bundled = esbuild.buildSync({
  entryPoints: [path.join(root, "ts/dist/index.js")],
  bundle: true,
  format: "iife",
  globalName: "NeurosymbolicHarnessLib",
  platform: "browser",
  target: ["es2022"],
  minify: true,
  write: false,
});

const bundleJs = bundled.outputFiles[0].text.replace(/<\/script>/gi, "<\\/script>");
const templatePath = path.join(root, "demo/chat-with-dick.template.html");
const outPath = path.join(root, "demo/chat-with-dick.html");

const template = fs.readFileSync(templatePath, "utf8");
if (!template.includes("/*__NEUROSYMBOLIC_BUNDLE__*/")) {
  throw new Error("Template missing /*__NEUROSYMBOLIC_BUNDLE__*/ marker.");
}
const html = template.replace("/*__NEUROSYMBOLIC_BUNDLE__*/", () => bundleJs);
fs.writeFileSync(outPath, html, "utf8");
console.log(`Built ${outPath} (${(Buffer.byteLength(html) / 1024).toFixed(1)} KB)`);
