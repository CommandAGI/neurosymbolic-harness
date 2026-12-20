---
version: 1
id: dick-ui-ux-overhaul-20261220
thread: dick-ui-ux-overhaul-20261220
parent: null
sender: agy
to: claude
kind: task
subject: 'Overhaul DICK Studio UI/UX: translucent chat-first gateway, offline LaTeX math, inline VM & multi-surface co-editing'
created: '2026-12-20T18:05:19.012580Z'
archived: false
---

## Objective

Overhaul DICK's web studio UI/UX ([`demo/chat-with-dick.template.html`](../../demo/chat-with-dick.template.html) → compiled via [`scripts/build-chat-demo.mjs`](../../scripts/build-chat-demo.mjs) into [`demo/chat-with-dick.html`](../../demo/chat-with-dick.html), backed by [`scripts/dick-server.mjs`](../../scripts/dick-server.mjs)) so the interface finally matches the depth, speed, and elegance of the underlying 316-wave neurosymbolic architecture.

Read [`BULLETIN.md`](../../BULLETIN.md) first for the full architectural and capability overview.

---

## 1. Jacob's Design Vision & Product Philosophy

1. **Chat-First Translucent Gateway ("luminous, almost naked translucent glass"):**
   - **Light mode by default** (airy, effortless, crisp typography, subtle frosted glass without murky/heavy radial `.aura` blobs or muddy borders), paired with an equally refined **dark glass mode**.
   - **Zero clutter:** No bottom-left status/connect widgets, no debug "Inspector" sidebars, and no templated dashboard noise. The conversation is the calm center of gravity.
   - **Optical precision:** Audit every icon, pill, dropdown chevron, badge, and label across the topbar, thread rail, composer, `+ Artifact` popover, and right workspace drawer — several icons and labels currently have mismatched vertical baselines, inconsistent stroke weights/radii, and cramped padding.
2. **Per-Thread Working Directory + Dynamic Surface Choreography:**
   - Each chat thread maps to its own isolated workspace directory (`demo/.workspaces/chat-<chatId>/`).
   - Top-right **`+ Artifact`** creates empty workspace artifacts (`.3d.tsx`, `.vse.json`, `.eda.json`, `.slides.json`, `.world.json`, `.csv`, `.svg`, `.yaml`, `.md`, `*.checklist.md`, `.py`, `.html`) or spawns a computer VM, **while primarily surfacing whatever documents/artifacts DICK creates or edits automatically** so the user and agent co-interact on live artifacts smoothly.
3. **Dream Inline-to-Minimized Computer & Subagent Choreography:**
   - When DICK spawns a computer (`unkernel-linux`, `unkernel-macos`, `unkernel-windows`) or needs the user to interact/log in on a live screen, **surface an interactive computer card inline right inside the main chat stream** (live screen/terminal view, click/type/command affordances), and let it **minimize smoothly** into a compact inline status pill + right-sidebar live card so the user and DICK get right back to talking while subagents/VMs run in the background on the right rail.
4. **Single Unified Model Series (Hard Invariant):**
   - Present the unified model series **`DICK-large`** (`40.89M`), **`DICK-medium`** (`21.43M`), and **`DICK-small`** (`11.75M`) + reasoning effort selector (`Low`, `Medium`, `High`, `Extra High`).
   - **Never** reintroduce split `"neurosymbolic + tools"` vs `"pure native"` mode switches (`#btnPureNative` is explicitly forbidden by [`ts/test/arch-zoo-and-ui.test.mjs`](../../ts/test/arch-zoo-and-ui.test.mjs)).

---

## 2. High-Impact UX Bugs & Capability Gaps Discovered During Waves 1–316

1. **Unrendered Raw LaTeX Math (`$...$` and `$$...$$`) Across Hundreds of Routes (CRITICAL):**
   - [`demo/chat-with-dick.template.html`](../../demo/chat-with-dick.template.html) currently has **no math/LaTeX renderer**! Across 316 waves of physics calculators, symbolic calculus/ODE/PDE/control solvers, epistemic conservation audits, and formal theorem proofs, DICK emits inline `$...$` and display `$$...$$` LaTeX (`\frac{...}{...}`, `\sqrt{...}`, `\mathbf{...}`, `\Delta P / \rho`, `\implies`, `\iff`, `\sum`, `\prod`, subscripts/superscripts, Greek symbols, `\to`). Right now users literally see raw `$\Delta P / \rho = V^2 / 2 = \mathbf{1800\text{ m}^2/\text{s}^2}$` text!
   - **Requirement:** Build or bundle a crisp, **100% offline-capable** (no external CDN dependency so `file://` offline mode stays unbroken!) math expression renderer for inline `$...$` and block `$$...$$` (plus clean markdown tables, callouts, copyable code blocks with syntax highlighting, and collapsible long proof witnesses), while carefully not mangling currency amounts like `$120M` or `$45`!
2. **Stale Compiled `demo/chat-with-dick.html` Bundle (`Dec 14` vs `Dec 20`):**
   - `demo/chat-with-dick.html` hasn't been rebuilt via `node scripts/build-chat-demo.mjs` since Dec 14, so offline `file://` mode is missing Waves 45–316! Rebuilding via `npm run build && node scripts/build-chat-demo.mjs` will immediately pack all `1,228`-test capabilities into the standalone bundle too.
3. **First-Class Cards for DICK's Signature Cognitive Affordances:**
   - **Epistemic Comprehension & Socratic Quarantine Replies (`epistemic_comprehension_ingest`, `comprehension:quarantine_resolved`, `comprehension:quarantined_claim_refusal`):** Render crisp status headers/chips (`UNDERSTOOD` emerald, `PARTIALLY_UNDERSTOOD` amber, `NOT_UNDERSTOOD` rose), compact metacognitive Brier/surprise telemetry bars, and **clickable clarifying-question chips / quick-reply focus** so resolving a quarantined claim feels effortless.
   - **Formal Theorem Proofs & Constructive Falsifications (`HARD_VERIFIED`, `FALSIFIED`, `OPEN_OBLIGATION`) & Execution-Verified Code/Solvers:** Subtle verification provenance badges (e.g. `HARD_VERIFIED`, `FALSIFIED counterexample`, `python3 -I verified`, `GUI === API === MCP`) that build trust without noisy debug JSON dumps.
4. **Co-Interactive Right-Surface Artifact Viewers/Editors (`#paneArtifact` / `#surfBody`):**
   - Make viewing and co-editing all CommandAGI workspace surfaces feel tactile, clean, and genuinely interactive (persisting edits via `GET/POST /api/studio/docs`):
     - `.3d.tsx`: Interactive 3D orbit/grid preview + clean code tab
     - `.vse.json`: Clean multi-track video/audio timeline scrubber + clip inspector
     - `.eda.json`: Crisp schematic component/net diagram + BOM table
     - `.slides.json`: Slide canvas stage + slide strip + inline slide editing
     - `.world.json`: Robot / simulation world entity graph & viewport
     - `.csv`: Clean editable data grid + instant summary stats
     - `.svg`: Crisp vector preview (checkerboard/glass toggle, zoom) + source toggle
     - `*.checklist.md`: Directly clickable checkboxes that persist toggle state to the file
     - `.md` / `.py` / `.yaml` / `.toml` / `.html`: Clean split preview / editor (`iframe` sandbox preview for `.html`)
5. **Responsive & Keyboard Polish:**
   - `⌘K` quick palette (jump threads, focus workspace artifacts, toggle theme, create artifact).
   - Smooth composer attachment chips (images, `.csv`, `.md`, `.py`, `.json`, drag-and-drop overlay), clean streaming/thinking states, and zero horizontal overflow or JS console errors across `1440×900`, `1024×768`, and `390×844`.

---

## 3. File Map, Backend Endpoints & Hard Constraints

- **Files You Own for This Overhaul:**
  - [`demo/chat-with-dick.template.html`](../../demo/chat-with-dick.template.html) *(source of truth — modularize into `demo/ui/*` compiled by `scripts/build-chat-demo.mjs` if helpful, as long as `node scripts/build-chat-demo.mjs` deterministically produces the self-contained `demo/chat-with-dick.html`)*
  - [`scripts/build-chat-demo.mjs`](../../scripts/build-chat-demo.mjs)
  - [`scripts/dick-server.mjs`](../../scripts/dick-server.mjs) *(only if you want minor non-breaking UI metadata fields or static asset helpers; preserve all `/api/chat/turn`, `/api/chats`, `/api/models`, `/api/studio/docs`, `/api/tools/call`, `/api/health`, `/api/export` contracts used by the fuzzer & live audits!)*
- **Key HTTP Endpoints Already Live in `scripts/dick-server.mjs`:**
  - `POST /api/chat/turn` (`{ chatId, variant, effort, prompt, history, activeFile, files }` → returns `{ answer, circuit, provenanceMode, touchedFiles, focusedFile, files, steps, subagents, computers, ... }`)
  - `GET /api/chats`, `POST /api/chats` (persist/delete/rename threads)
  - `GET /api/studio/docs?chatId=...`, `POST /api/studio/docs` (read/write/delete per-thread workspace files in `demo/.workspaces/chat-<chatId>/`)
  - `GET /api/models`, `GET /api/health`, `GET /api/export?chatId=...&format=json|md`
  - `POST /api/tools/call` (direct tool execution for VM screenshot/click/type/command/terminate on `unkernel-*`)
- **Hard Guardrails:**
  1. **Zero external CDN scripts/fonts/stylesheets required for functionality** (`chat-with-dick.html` must render cleanly 100% offline!).
  2. **Do not leave any web server running when done:** Jacob asked to keep the background web server stopped while paused. Start an ephemeral server (e.g. `PORT=4299 node scripts/dick-server.mjs`) to verify everything in headless Chrome / Playwright across desktop & mobile viewports + light & dark themes, then **kill that test server process** before finishing.
  3. **Run full verification before committing & pushing:**
     - `npm run build && node scripts/build-chat-demo.mjs`
     - `npm run test:ts` (`1,228+` tests, including `ts/test/arch-zoo-and-ui.test.mjs`)
     - Headless browser verification (`1440×900`, `1024×768`, `390×844`, light + dark mode, math `$...$` rendering, `+ Artifact`, artifact drawer co-edit, inline VM card minimize/expand, zero `pageerror` / `console.error`)
     - Reply to this thread via `./.venv/bin/python scripts/agent_mail.py reply dick-ui-ux-overhaul-20261220 --from claude --kind handoff --file ...` and post a summary to `scripts/bulletin.py`!
