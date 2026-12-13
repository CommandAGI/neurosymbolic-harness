/**
 * Omni-Modal Input Encoders — lift ANY data structure into an `OmniGraph`.
 *
 * Supported first-class structures:
 *   1. Solid wall of image tensors     (`fromImageTensor`) — (H, W, C) pixels or (Gh, Gw, D) patch tensors
 *   2. Saccade graph of embeddings     (`fromSaccadeGraph`) — foveated fixations + spatial/temporal gaze edges
 *   3. String graph of token embeddings(`fromTokenString`) — 1D sequence + dilated skip-edges
 *   4. Formally parsed sentence tree   (`fromParseTree`, `parseSentenceToTree`) — constituency / dependency AST
 *   5. GUI / UX accessibility graph    (`fromUxGraph`) — ComputaCo UxGraph & CommandAGI observe()
 *   6. World / Device / Skill graphs   (`fromWorldState`, `fromSkillDoc`)
 *   7. Multi-modal bundle composition  (`encodeOmniInput`)
 */

import {
  OmniGraph,
  composeGraphs,
  hashTextEmbedding,
  l2Normalize,
  toFloat32,
  type ModalityKind,
} from "./graph.js";

export interface ImageTensorInput {
  height: number;
  width: number;
  channels: number;
  /** Row-major flat buffer of length height * width * channels (normalized 0..1 or 0..255). */
  data: Float32Array | readonly number[];
  /** Optional patch size to pool dense pixel walls into patch grid nodes (default 1 = 1 node per cell). */
  patchSize?: number;
  /** Include 8-connected diagonal neighbors in addition to 4-connected grid edges (default false). */
  connectDiagonals?: boolean;
  /** Build hierarchical 2x2 quadtree pyramid levels above the patch grid to reduce graph diameter (default 1). */
  pyramidLevels?: number;
  /** Target embedding dimension per node (default 32). */
  dim?: number;
}

/**
 * Lift a solid wall of image tensors (H x W x C pixels OR Gh x Gw x D patch embeddings)
 * into a sparse spatial lattice + optional multi-scale quadtree OmniGraph.
 */
export function fromImageTensor(input: ImageTensorInput, id = "image"): OmniGraph {
  const { height, width, channels, data } = input;
  const patchSize = Math.max(1, Math.floor(input.patchSize ?? 1));
  const dim = input.dim ?? 32;
  const gh = Math.max(1, Math.ceil(height / patchSize));
  const gw = Math.max(1, Math.ceil(width / patchSize));
  const g = new OmniGraph({
    id,
    meta: { modality: "image", width, height, channels, gridWidth: gw, gridHeight: gh, patchSize },
  });

  // Detect 0..255 vs 0..1 scale once
  let maxVal = 0;
  const probe = Math.min(data.length, 256);
  for (let i = 0; i < probe; i++) if (Math.abs(data[i]) > maxVal) maxVal = Math.abs(data[i]);
  const scaleDiv = maxVal > 1.5 ? 255 : 1;

  const patchVecs: Float32Array[][] = [];
  const patchLuma: number[][] = [];

  for (let py = 0; py < gh; py++) {
    patchVecs[py] = [];
    patchLuma[py] = [];
    for (let px = 0; px < gw; px++) {
      const y0 = py * patchSize;
      const x0 = px * patchSize;
      const y1 = Math.min(height, y0 + patchSize);
      const x1 = Math.min(width, x0 + patchSize);
      const area = Math.max(1, (y1 - y0) * (x1 - x0));

      const meanCh = new Float32Array(channels);
      const sqCh = new Float32Array(channels);
      for (let y = y0; y < y1; y++) {
        for (let x = x0; x < x1; x++) {
          const base = (y * width + x) * channels;
          for (let c = 0; c < channels; c++) {
            const v = (data[base + c] ?? 0) / scaleDiv;
            meanCh[c] += v;
            sqCh[c] += v * v;
          }
        }
      }
      let energy = 0;
      let variance = 0;
      for (let c = 0; c < channels; c++) {
        meanCh[c] /= area;
        const v2 = Math.max(0, sqCh[c] / area - meanCh[c] * meanCh[c]);
        variance += v2;
        energy += meanCh[c] * meanCh[c];
      }
      const luma =
        channels >= 3
          ? 0.299 * meanCh[0] + 0.587 * meanCh[1] + 0.114 * meanCh[2]
          : meanCh[0] ?? 0;
      const nx = gw > 1 ? px / (gw - 1) : 0.5;
      const ny = gh > 1 ? py / (gh - 1) : 0.5;

      // Build fixed-dim patch embedding preserving channel features + spatial Fourier positional encoding
      const vec = new Float32Array(dim);
      if (channels === dim) {
        vec.set(meanCh);
      } else {
        for (let i = 0; i < Math.min(channels, dim); i++) vec[i] = meanCh[i];
        // Pack variance + positional sinusoids in remaining slots when channels < dim
        if (channels < dim) {
          const basePos = Math.min(channels, Math.max(0, dim - 6));
          if (basePos + 0 < dim) vec[basePos + 0] = Math.sqrt(variance / Math.max(1, channels));
          if (basePos + 1 < dim) vec[basePos + 1] = luma;
          if (basePos + 2 < dim) vec[basePos + 2] = Math.sin(nx * Math.PI);
          if (basePos + 3 < dim) vec[basePos + 3] = Math.cos(nx * Math.PI);
          if (basePos + 4 < dim) vec[basePos + 4] = Math.sin(ny * Math.PI);
          if (basePos + 5 < dim) vec[basePos + 5] = Math.cos(ny * Math.PI);
        }
      }
      patchVecs[py][px] = l2Normalize(vec);
      patchLuma[py][px] = luma;

      g.addNode({
        id: `p_${px}_${py}`,
        type: "image_patch",
        modality: "image",
        label: `patch(${px},${py})`,
        vec: patchVecs[py][px],
        spatial: {
          x: (x0 + x1) / 2,
          y: (y0 + y1) / 2,
          w: x1 - x0,
          h: y1 - y0,
          scale: patchSize,
        },
        attrs: {
          gx: px,
          gy: py,
          luma,
          variance: variance / Math.max(1, channels),
          energy: Math.sqrt(energy / Math.max(1, channels)),
          salience: 0,
        },
      });
    }
  }

  // Compute local contrast salience + sparse lattice edges (4- or 8-connected)
  const dirs: Array<[number, number, string]> = [
    [1, 0, "spatial_right"],
    [0, 1, "spatial_down"],
  ];
  if (input.connectDiagonals) {
    dirs.push([1, 1, "spatial_diag"], [-1, 1, "spatial_diag"]);
  }

  for (let py = 0; py < gh; py++) {
    for (let px = 0; px < gw; px++) {
      const cur = g.getNode(`p_${px}_${py}`)!;
      // Local contrast salience relative to immediate 4-neighbors
      let diffSum = 0;
      let nbCount = 0;
      for (const [dx, dy] of [
        [-1, 0],
        [1, 0],
        [0, -1],
        [0, 1],
      ]) {
        const nx = px + dx;
        const ny = py + dy;
        if (nx >= 0 && nx < gw && ny >= 0 && ny < gh) {
          diffSum += Math.abs(patchLuma[py][px] - patchLuma[ny][nx]);
          nbCount++;
        }
      }
      const contrast = nbCount > 0 ? diffSum / nbCount : 0;
      cur.attrs.salience = Math.min(1, contrast * 2.5 + Number(cur.attrs.variance ?? 0) * 2.0 + Number(cur.attrs.energy ?? 0) * 0.25);

      for (const [dx, dy, etype] of dirs) {
        const nx = px + dx;
        const ny = py + dy;
        if (nx >= 0 && nx < gw && ny >= 0 && ny < gh) {
          g.addEdge({
            src: `p_${px}_${py}`,
            dst: `p_${nx}_${ny}`,
            type: etype,
            weight: 1.0,
            vec: Float32Array.from([dx / gw, dy / gh]),
          });
          g.addEdge({
            src: `p_${nx}_${ny}`,
            dst: `p_${px}_${py}`,
            type: etype === "spatial_right" ? "spatial_left" : etype === "spatial_down" ? "spatial_up" : etype,
            weight: 1.0,
            vec: Float32Array.from([-dx / gw, -dy / gh]),
          });
        }
      }
    }
  }

  // Optional hierarchical 2x2 quadtree pyramid to give O(log N) coarse-to-fine shortcuts
  const levels = Math.max(0, Math.floor(input.pyramidLevels ?? 1));
  let prevW = gw;
  let prevH = gh;
  let prevPrefix = "p";
  for (let lvl = 1; lvl <= levels && (prevW > 1 || prevH > 1); lvl++) {
    const curW = Math.max(1, Math.ceil(prevW / 2));
    const curH = Math.max(1, Math.ceil(prevH / 2));
    const prefix = `q${lvl}`;
    for (let cy = 0; cy < curH; cy++) {
      for (let cx = 0; cx < curW; cx++) {
        const children: string[] = [];
        const pooled = new Float32Array(dim);
        let sx = 0;
        let sy = 0;
        let maxSal = 0;
        for (let dy = 0; dy < 2; dy++) {
          for (let dx = 0; dx < 2; dx++) {
            const ox = cx * 2 + dx;
            const oy = cy * 2 + dy;
            if (ox < prevW && oy < prevH) {
              const cid = `${prevPrefix}_${ox}_${oy}`;
              const cn = g.getNode(cid);
              if (cn) {
                children.push(cid);
                if (cn.vec) for (let i = 0; i < Math.min(dim, cn.vec.length); i++) pooled[i] += cn.vec[i];
                sx += cn.spatial?.x ?? 0;
                sy += cn.spatial?.y ?? 0;
                maxSal = Math.max(maxSal, Number(cn.attrs.salience ?? 0));
              }
            }
          }
        }
        const nid = `${prefix}_${cx}_${cy}`;
        const nKids = Math.max(1, children.length);
        g.addNode({
          id: nid,
          type: "image_region",
          modality: "image",
          label: `region_L${lvl}(${cx},${cy})`,
          vec: l2Normalize(pooled),
          spatial: { x: sx / nKids, y: sy / nKids, scale: patchSize * 2 ** lvl },
          attrs: { level: lvl, gx: cx, gy: cy, salience: maxSal, childCount: children.length },
        });
        for (const cid of children) {
          g.addEdge({ src: nid, dst: cid, type: "contains", weight: 1.0 });
          g.addEdge({ src: cid, dst: nid, type: "part_of", weight: 1.0 });
        }
      }
    }
    prevW = curW;
    prevH = curH;
    prevPrefix = prefix;
  }

  return g;
}

export interface SaccadeFixation {
  id?: string;
  x: number;
  y: number;
  scale?: number;
  t?: number;
  embedding: Float32Array | readonly number[];
  label?: string;
  salience?: number;
  visited?: boolean;
  attrs?: Record<string, unknown>;
}

export interface SaccadeGraphInput {
  fixations: SaccadeFixation[];
  /** Connect spatially nearby fixations within `spatialRadius` (default 0.25 for normalized coords or 160 for pixels). */
  spatialRadius?: number;
  /** Optional explicit edges `[{ src, dst, type? }]`. */
  edges?: Array<{ src: string; dst: string; type?: string; weight?: number }>;
  viewport?: { width: number; height: number };
}

/**
 * Lift a foveated saccade graph of image embeddings into an OmniGraph with
 * temporal `saccade_next`, spatial `saccade_near`, and `return_fixation` edges
 * carrying relative `(dx, dy, dscale, dt)` tensors.
 */
export function fromSaccadeGraph(input: SaccadeGraphInput, id = "saccade"): OmniGraph {
  const fixations = input.fixations ?? [];
  const vw = input.viewport?.width ?? 1;
  const vh = input.viewport?.height ?? 1;
  const isPixelSpace = fixations.some((f) => Math.abs(f.x) > 2 || Math.abs(f.y) > 2);
  const normW = isPixelSpace ? Math.max(vw, 1000) : 1;
  const normH = isPixelSpace ? Math.max(vh, 1000) : 1;
  const radius = input.spatialRadius ?? (isPixelSpace ? 180 : 0.25);

  const g = new OmniGraph({
    id,
    meta: { modality: "saccade", fixationCount: fixations.length, viewport: input.viewport ?? null },
  });

  const ids: string[] = [];
  for (let i = 0; i < fixations.length; i++) {
    const f = fixations[i];
    const nid = f.id ?? `fix_${i}`;
    ids.push(nid);
    const vec = l2Normalize(toFloat32(f.embedding) ?? new Float32Array(32));
    g.addNode({
      id: nid,
      type: "saccade_fixation",
      modality: "saccade",
      label: f.label ?? `fixation_${i}`,
      vec,
      spatial: { x: f.x, y: f.y, scale: f.scale ?? 1.0 },
      t: f.t ?? i,
      attrs: {
        index: i,
        salience: f.salience ?? 0.5,
        visited: f.visited ?? true,
        ...(f.attrs ?? {}),
      },
    });
  }

  // Temporal saccade chain edges
  for (let i = 0; i + 1 < fixations.length; i++) {
    const a = fixations[i];
    const b = fixations[i + 1];
    const dx = (b.x - a.x) / normW;
    const dy = (b.y - a.y) / normH;
    const ds = (b.scale ?? 1) - (a.scale ?? 1);
    const dt = (b.t ?? i + 1) - (a.t ?? i);
    g.addEdge({
      src: ids[i],
      dst: ids[i + 1],
      type: "saccade_next",
      weight: 1.0,
      vec: Float32Array.from([dx, dy, ds, dt]),
      attrs: { dx, dy, dscale: ds, dt },
    });
  }

  // Sparse k-NN spatial proximity & return-fixation edges (O(k * |V|) edges, never quadratic)
  const maxSpatialK = 4;
  for (let i = 0; i < fixations.length; i++) {
    const a = fixations[i];
    const nearby: Array<{ j: number; dist: number }> = [];
    for (let j = 0; j < fixations.length; j++) {
      if (i === j) continue;
      const b = fixations[j];
      const dist = Math.hypot(b.x - a.x, b.y - a.y);
      if (dist <= radius) nearby.push({ j, dist });
    }
    nearby.sort((u, v) => u.dist - v.dist);
    for (const { j, dist } of nearby.slice(0, maxSpatialK)) {
      const b = fixations[j];
      const dx = (b.x - a.x) / normW;
      const dy = (b.y - a.y) / normH;
      const simWeight = Math.max(0.1, 1 - dist / Math.max(1e-6, radius));
      const etype = Math.abs(j - i) > 1 && dist <= radius * 0.4 ? "return_fixation" : "saccade_near";
      g.addEdge({
        src: ids[i],
        dst: ids[j],
        type: etype,
        weight: simWeight,
        vec: Float32Array.from([dx, dy, 0, j - i]),
      });
    }
  }

  for (const e of input.edges ?? []) {
    if (g.hasNode(e.src) && g.hasNode(e.dst)) {
      g.addEdge({ src: e.src, dst: e.dst, type: e.type ?? "saccade_link", weight: e.weight ?? 1.0 });
    }
  }

  return g;
}

export interface TokenNodeInput {
  id?: string;
  text: string;
  embedding?: Float32Array | readonly number[];
  pos?: string;
  attrs?: Record<string, unknown>;
}

/**
 * Lift a 1D string of tokens + embeddings into a sparse sequential graph with
 * `next`, `prev`, and dilated skip-edges (`skip_2`, `skip_4`) for O(log L) diameter.
 */
export function fromTokenString(
  input: string | readonly string[] | readonly TokenNodeInput[],
  opts: { id?: string; dim?: number; skipStrides?: number[] } = {},
): OmniGraph {
  const dim = opts.dim ?? 32;
  const strides = opts.skipStrides ?? [2, 4];
  const rawTokens: TokenNodeInput[] =
    typeof input === "string"
      ? input
          .trim()
          .split(/\s+/)
          .filter(Boolean)
          .map((text) => ({ text }))
      : input.map((t) => (typeof t === "string" ? { text: t } : t));

  const g = new OmniGraph({
    id: opts.id ?? "tokens",
    meta: { modality: "tokens", length: rawTokens.length, text: rawTokens.map((t) => t.text).join(" ") },
  });

  const ids: string[] = [];
  for (let i = 0; i < rawTokens.length; i++) {
    const tok = rawTokens[i];
    const nid = tok.id ?? `tok_${i}`;
    ids.push(nid);
    const vec = tok.embedding ? l2Normalize(toFloat32(tok.embedding)!) : hashTextEmbedding(tok.text, dim);
    g.addNode({
      id: nid,
      type: "token",
      modality: "tokens",
      label: tok.text,
      vec,
      t: i,
      attrs: {
        index: i,
        text: tok.text,
        lower: tok.text.toLowerCase(),
        ...(tok.pos ? { pos: tok.pos } : {}),
        ...(tok.attrs ?? {}),
      },
    });
  }

  for (let i = 0; i + 1 < ids.length; i++) {
    g.addEdge({ src: ids[i], dst: ids[i + 1], type: "next", weight: 1.0 });
    g.addEdge({ src: ids[i + 1], dst: ids[i], type: "prev", weight: 0.8 });
  }
  for (const stride of strides) {
    for (let i = 0; i + stride < ids.length; i++) {
      g.addEdge({ src: ids[i], dst: ids[i + stride], type: `skip_${stride}`, weight: 1 / stride });
    }
  }
  return g;
}

export interface ParseTreeNode {
  id?: string;
  /** Syntactic category or token text (e.g. "S", "VP", "NP", "V", "N", "LIT"). */
  type: string;
  label: string;
  role?: string;
  embedding?: Float32Array | readonly number[];
  attrs?: Record<string, unknown>;
  children?: ParseTreeNode[];
}

const DETERMINERS = new Set(["the", "a", "an", "this", "that", "my", "our", "any"]);
const PREPOSITIONS = new Set(["into", "in", "on", "to", "from", "with", "at", "for", "of", "by", "under", "over"]);
const KNOWN_VERBS = new Set([
  "click",
  "press",
  "tap",
  "open",
  "launch",
  "select",
  "choose",
  "submit",
  "save",
  "close",
  "type",
  "enter",
  "write",
  "fill",
  "input",
  "scroll",
  "drag",
  "focus",
  "look",
  "foveate",
  "find",
  "locate",
  "inspect",
  "run",
  "call",
  "invoke",
  "execute",
  "deploy",
  "move",
  "grasp",
  "set",
]);

/**
 * Lightweight formal phrase-structure parser turning natural-language commands/sentences
 * into a formal constituency + semantic-role tree (`S -> VP(V, NP/LIT, PP(P, NP))`).
 * External parsers (SpaCy, Tree-Sitter, Stanza, Benepar) can pass their AST directly to `fromParseTree`.
 */
export function parseSentenceToTree(
  sentence: string,
  tokenEmbeddings?: Record<string, Float32Array | readonly number[]>,
): ParseTreeNode {
  // Tokenize keeping quoted string literals intact
  const rawParts: Array<{ text: string; quoted: boolean }> = [];
  const re = /"([^"]*)"|'([^']*)'|([^\s,;]+)/g;
  let m: RegExpExecArray | null;
  while ((m = re.exec(sentence)) !== null) {
    if (m[1] !== undefined) rawParts.push({ text: m[1], quoted: true });
    else if (m[2] !== undefined) rawParts.push({ text: m[2], quoted: true });
    else if (m[3] !== undefined) rawParts.push({ text: m[3].replace(/[.!?]+$/, ""), quoted: false });
  }
  if (!rawParts.length) {
    return { type: "S", label: "", children: [] };
  }

  let seq = 0;
  const nextId = (prefix: string) => `${prefix}_${++seq}`;
  const embOf = (word: string) => tokenEmbeddings?.[word] ?? tokenEmbeddings?.[word.toLowerCase()];

  const buildNP = (parts: Array<{ text: string; quoted: boolean }>, role: string): ParseTreeNode => {
    const phrase = parts.map((p) => p.text).join(" ");
    const kids: ParseTreeNode[] = [];
    const contentWords: string[] = [];
    for (let i = 0; i < parts.length; i++) {
      const p = parts[i];
      const lw = p.text.toLowerCase();
      if (p.quoted) {
        kids.push({
          id: nextId("lit"),
          type: "LIT",
          label: p.text,
          role: "literal",
          embedding: embOf(p.text),
          attrs: { text: p.text, quoted: true },
        });
        contentWords.push(p.text);
      } else if (DETERMINERS.has(lw) && i === 0 && parts.length > 1) {
        kids.push({
          id: nextId("det"),
          type: "DET",
          label: p.text,
          role: "det",
          embedding: embOf(p.text),
          attrs: { text: p.text },
        });
      } else if (i === parts.length - 1) {
        kids.push({
          id: nextId("n"),
          type: "N",
          label: p.text,
          role: "head",
          embedding: embOf(p.text),
          attrs: { text: p.text },
        });
        contentWords.push(p.text);
      } else {
        kids.push({
          id: nextId("mod"),
          type: "MOD",
          label: p.text,
          role: "mod",
          embedding: embOf(p.text),
          attrs: { text: p.text },
        });
        contentWords.push(p.text);
      }
    }
    const cleanPhrase = contentWords.join(" ") || phrase;
    return {
      id: nextId("np"),
      type: "NP",
      label: cleanPhrase,
      role,
      attrs: { phrase: cleanPhrase, rawPhrase: phrase },
      children: kids,
    };
  };

  // Split into verb + object segment + prepositional phrases
  let verbIdx = 0;
  if (rawParts.length > 1 && !KNOWN_VERBS.has(rawParts[0].text.toLowerCase()) && KNOWN_VERBS.has(rawParts[1].text.toLowerCase())) {
    verbIdx = 1;
  }

  const rootKids: ParseTreeNode[] = [];
  if (verbIdx > 0) {
    rootKids.push(buildNP(rawParts.slice(0, verbIdx), "subj"));
  }

  const verbPart = rawParts[verbIdx];
  const vpKids: ParseTreeNode[] = [
    {
      id: nextId("v"),
      type: "V",
      label: verbPart.text.toLowerCase(),
      role: "verb",
      embedding: embOf(verbPart.text),
      attrs: { text: verbPart.text, lemma: verbPart.text.toLowerCase() },
    },
  ];

  // Partition remaining tokens by prepositions
  const rest = rawParts.slice(verbIdx + 1);
  const segments: Array<{ prep: string | null; tokens: Array<{ text: string; quoted: boolean }> }> = [];
  let curPrep: string | null = null;
  let curTokens: Array<{ text: string; quoted: boolean }> = [];
  for (const tok of rest) {
    if (!tok.quoted && PREPOSITIONS.has(tok.text.toLowerCase()) && curTokens.length > 0) {
      segments.push({ prep: curPrep, tokens: curTokens });
      curPrep = tok.text.toLowerCase();
      curTokens = [];
    } else if (!tok.quoted && PREPOSITIONS.has(tok.text.toLowerCase()) && curPrep === null && curTokens.length === 0) {
      curPrep = tok.text.toLowerCase();
    } else {
      curTokens.push(tok);
    }
  }
  if (curTokens.length > 0 || curPrep !== null) {
    segments.push({ prep: curPrep, tokens: curTokens });
  }

  for (const seg of segments) {
    if (seg.prep === null) {
      if (seg.tokens.length === 1 && seg.tokens[0].quoted) {
        vpKids.push({
          id: nextId("lit"),
          type: "LIT",
          label: seg.tokens[0].text,
          role: "value",
          embedding: embOf(seg.tokens[0].text),
          attrs: { text: seg.tokens[0].text, quoted: true },
        });
      } else if (seg.tokens.length > 0) {
        vpKids.push(buildNP(seg.tokens, "obj"));
      }
    } else {
      const ppKids: ParseTreeNode[] = [
        {
          id: nextId("p"),
          type: "P",
          label: seg.prep,
          role: "prep",
          embedding: embOf(seg.prep),
          attrs: { text: seg.prep },
        },
      ];
      if (seg.tokens.length > 0) {
        const targetRole = seg.prep === "into" || seg.prep === "on" || seg.prep === "at" || seg.prep === "to" ? "target" : "prep_obj";
        ppKids.push(buildNP(seg.tokens, targetRole));
      }
      vpKids.push({
        id: nextId("pp"),
        type: "PP",
        label: `${seg.prep} ${seg.tokens.map((t) => t.text).join(" ")}`.trim(),
        role: "pp",
        attrs: { prep: seg.prep },
        children: ppKids,
      });
    }
  }

  rootKids.push({
    id: nextId("vp"),
    type: "VP",
    label: sentence.trim(),
    role: "predicate",
    children: vpKids,
  });

  return {
    id: "parse_root",
    type: "S",
    label: sentence.trim(),
    role: "root",
    attrs: { sentence: sentence.trim() },
    children: rootKids,
  };
}

/**
 * Lift a formal parse tree (constituency or dependency AST) into a typed OmniGraph.
 * Bottom-up pools child token embeddings into phrase embeddings whenever phrase vectors are omitted.
 */
export function fromParseTree(
  treeOrSentence: ParseTreeNode | string,
  opts: { id?: string; dim?: number; tokenEmbeddings?: Record<string, Float32Array | readonly number[]> } = {},
): OmniGraph {
  const dim = opts.dim ?? 32;
  const root =
    typeof treeOrSentence === "string"
      ? parseSentenceToTree(treeOrSentence, opts.tokenEmbeddings)
      : treeOrSentence;
  const g = new OmniGraph({
    id: opts.id ?? "parse_tree",
    meta: { modality: "parse_tree", rootLabel: root.label },
  });

  let seq = 0;
  function visit(node: ParseTreeNode, depth: number): { id: string; vec: Float32Array } {
    const nid = node.id ?? `pt_${++seq}`;
    const childResults: Array<{ id: string; vec: Float32Array; role?: string }> = [];
    for (const c of node.children ?? []) {
      const r = visit(c, depth + 1);
      childResults.push({ ...r, role: c.role });
    }

    // Determine embedding: explicit > pooled from children + own label > hashed own label
    let vec: Float32Array;
    if (node.embedding) {
      vec = l2Normalize(toFloat32(node.embedding)!);
    } else if (childResults.length > 0) {
      vec = new Float32Array(dim);
      const own = hashTextEmbedding(node.label, dim);
      for (let i = 0; i < dim; i++) vec[i] = own[i] * 0.5;
      for (const cr of childResults) {
        for (let i = 0; i < Math.min(dim, cr.vec.length); i++) vec[i] += cr.vec[i] / childResults.length;
      }
      vec = l2Normalize(vec);
    } else {
      vec = hashTextEmbedding(node.label, dim);
    }

    g.addNode({
      id: nid,
      type: `parse_${node.type.toLowerCase()}`,
      modality: "parse_tree",
      label: node.label,
      vec,
      attrs: {
        category: node.type,
        role: node.role ?? null,
        depth,
        ...(node.attrs ?? {}),
      },
    });

    for (let i = 0; i < childResults.length; i++) {
      const cr = childResults[i];
      g.addEdge({ src: nid, dst: cr.id, type: cr.role ? `syn_${cr.role}` : "syn_child", weight: 1.0 });
      g.addEdge({ src: cr.id, dst: nid, type: "syn_parent", weight: 0.7 });
      if (i + 1 < childResults.length) {
        g.addEdge({ src: cr.id, dst: childResults[i + 1].id, type: "syn_sibling", weight: 0.6 });
      }
    }
    return { id: nid, vec };
  }

  visit(root, 0);
  return g;
}

export interface UxNodeInput {
  id?: string;
  interaction?: string;
  role?: string;
  label?: string;
  name?: string;
  text?: string;
  value?: string;
  enabled?: boolean;
  focused?: boolean;
  bounds?: { x: number; y: number; width?: number; height?: number; w?: number; h?: number };
  box?: [number, number, number, number];
  parent?: string;
  embedding?: Float32Array | readonly number[];
  attrs?: Record<string, unknown>;
}

/**
 * Lift a GUI / DOM / UX Graph (ComputaCo `UxGraph` OR CommandAGI `observe()`) into an OmniGraph.
 */
export function fromUxGraph(
  ux: { nodes?: UxNodeInput[]; elements?: UxNodeInput[]; items?: UxNodeInput[]; app?: string; window?: string },
  opts: { id?: string; dim?: number } = {},
): OmniGraph {
  const dim = opts.dim ?? 32;
  const raw = ux.nodes ?? ux.elements ?? ux.items ?? [];
  const g = new OmniGraph({
    id: opts.id ?? "ux",
    meta: { modality: "ux", app: ux.app ?? null, window: ux.window ?? null, count: raw.length },
  });

  const ids: string[] = [];
  for (let i = 0; i < raw.length; i++) {
    const n = raw[i];
    const nid = n.id ?? n.interaction ?? `ux_${i}`;
    ids.push(nid);
    const label = String(n.label ?? n.name ?? n.text ?? n.interaction ?? "").trim();
    const role = String(n.role ?? "element").toLowerCase();
    const b = n.bounds ?? (n.box ? { x: n.box[0], y: n.box[1], w: n.box[2], h: n.box[3] } : undefined);
    const w = b ? b.width ?? b.w ?? 0 : 0;
    const h = b ? b.height ?? b.h ?? 0 : 0;
    const cx = b ? b.x + w / 2 : 0;
    const cy = b ? b.y + h / 2 : 0;
    const vec = n.embedding ? l2Normalize(toFloat32(n.embedding)!) : hashTextEmbedding(`${label} ${role}`, dim);

    const isInput = ["input", "textbox", "textarea", "searchbox", "field", "edit", "combobox"].includes(role);
    const isButton = ["button", "link", "menuitem", "tab", "checkbox", "submit"].includes(role);
    const nodeType = isInput ? "ux_input" : isButton ? "ux_control" : "ux_node";

    g.addNode({
      id: nid,
      type: nodeType,
      modality: "ux",
      label,
      vec,
      ...(b ? { spatial: { x: cx, y: cy, w, h } } : {}),
      attrs: {
        role,
        interaction: n.interaction ?? nid,
        value: n.value ?? "",
        enabled: n.enabled !== false,
        focused: Boolean(n.focused),
        hasValue: Boolean(n.value && String(n.value).length > 0),
        ...(n.attrs ?? {}),
      },
    });
  }

  for (let i = 0; i < raw.length; i++) {
    const p = raw[i].parent;
    if (p && g.hasNode(p)) {
      g.addEdge({ src: p, dst: ids[i], type: "ux_contains", weight: 1.0 });
    }
  }
  // Sparse k-NN spatially proximate UI controls (e.g. input field -> adjacent submit button),
  // strictly O(k * |V|) edges instead of O(|V|^2) all-pairs.
  const nodes = g.nodes();
  const maxUxK = 4;
  for (let i = 0; i < nodes.length; i++) {
    const a = nodes[i];
    if (!a.spatial) continue;
    const nearby: Array<{ b: (typeof nodes)[number]; dist: number }> = [];
    for (let j = 0; j < nodes.length; j++) {
      if (i === j) continue;
      const b = nodes[j];
      if (!b.spatial) continue;
      const dist = Math.hypot(b.spatial.x - a.spatial.x, b.spatial.y - a.spatial.y);
      if (dist <= 260) nearby.push({ b, dist });
    }
    nearby.sort((u, v) => u.dist - v.dist);
    for (const { b, dist } of nearby.slice(0, maxUxK)) {
      g.addEdge({ src: a.id, dst: b.id, type: "ux_near", weight: Math.max(0.1, 1 - dist / 260) });
    }
  }

  return g;
}

export interface WorldToolOrDevice {
  id: string;
  name: string;
  type?: string;
  description?: string;
  params?: string[];
  embedding?: Float32Array | readonly number[];
  attrs?: Record<string, unknown>;
}

/**
 * Lift CommandAGI world tools / devices / channels / skills into an OmniGraph.
 */
export function fromWorldState(
  world: {
    tools?: WorldToolOrDevice[];
    devices?: WorldToolOrDevice[];
    entities?: WorldToolOrDevice[];
    relations?: Array<{ src: string; dst: string; type: string; weight?: number }>;
  },
  opts: { id?: string; dim?: number } = {},
): OmniGraph {
  const dim = opts.dim ?? 32;
  const g = new OmniGraph({ id: opts.id ?? "world", meta: { modality: "world" } });
  const addItems = (items: WorldToolOrDevice[] | undefined, defaultType: string, modality: ModalityKind) => {
    for (const item of items ?? []) {
      const vec = item.embedding
        ? l2Normalize(toFloat32(item.embedding)!)
        : hashTextEmbedding(`${item.name} ${item.description ?? ""}`, dim);
      g.addNode({
        id: item.id,
        type: item.type ?? defaultType,
        modality,
        label: item.name,
        vec,
        attrs: {
          name: item.name,
          description: item.description ?? "",
          params: item.params ?? [],
          ...(item.attrs ?? {}),
        },
      });
    }
  };
  addItems(world.tools, "tool", "world");
  addItems(world.devices, "device", "world");
  addItems(world.entities, "entity", "world");
  for (const rel of world.relations ?? []) {
    if (g.hasNode(rel.src) && g.hasNode(rel.dst)) {
      g.addEdge({ src: rel.src, dst: rel.dst, type: rel.type, weight: rel.weight ?? 1.0 });
    }
  }
  return g;
}

export interface DialogueTurnInput {
  id?: string;
  role: "user" | "assistant" | "system" | string;
  text: string;
  t?: number;
  embedding?: Float32Array | readonly number[];
  attrs?: Record<string, unknown>;
}

/**
 * Lift a multi-turn conversation into a typed dialogue OmniGraph (`dialogue_turn` nodes
 * linked by `reply_to` edges, plus a formal parse tree attached to the latest user turn).
 */
export function fromConversation(
  turns: readonly DialogueTurnInput[],
  opts: { id?: string; dim?: number } = {},
): OmniGraph {
  const dim = opts.dim ?? 32;
  const g = new OmniGraph({ id: opts.id ?? "dialogue", meta: { modality: "dialogue", turnCount: turns.length } });
  const ids: string[] = [];
  for (let i = 0; i < turns.length; i++) {
    const turn = turns[i];
    const nid = turn.id ?? `turn_${i}`;
    ids.push(nid);
    const vec = turn.embedding ? l2Normalize(toFloat32(turn.embedding)!) : hashTextEmbedding(turn.text, dim);
    const isLatest = i === turns.length - 1;
    const isQuestion = turn.text.trim().endsWith("?") || /^(what|who|where|when|why|how|can|is|are|do|does)\b/i.test(turn.text.trim());
    g.addNode({
      id: nid,
      type: "dialogue_turn",
      modality: "dialogue",
      label: turn.text,
      vec,
      t: turn.t ?? i,
      attrs: {
        role: turn.role,
        text: turn.text,
        index: i,
        isLatest,
        isQuestion,
        ...(turn.attrs ?? {}),
      },
    });
    if (i > 0) {
      g.addEdge({ src: ids[i - 1], dst: nid, type: "reply_to", weight: 1.0 });
    }
  }
  return g;
}

export interface RobotJointInput {
  id: string;
  name?: string;
  position: number;
  velocity?: number;
  target?: number;
  parent?: string;
  limits?: [number, number];
  embedding?: Float32Array | readonly number[];
}

export interface KinematicGraphInput {
  joints: readonly RobotJointInput[];
  goalPose?: readonly number[];
  endEffectorPose?: readonly number[];
  controlMode?: "velocity" | "torque" | "position_delta";
}

/**
 * Lift a robot kinematic chain + goal pose into a typed `motor` OmniGraph for continuous control.
 */
export function fromKinematicGraph(input: KinematicGraphInput, opts: { id?: string; dim?: number } = {}): OmniGraph {
  const dim = opts.dim ?? 32;
  const g = new OmniGraph({
    id: opts.id ?? "robot",
    meta: { modality: "motor", controlMode: input.controlMode ?? "position_delta", jointCount: input.joints.length },
  });
  for (let i = 0; i < input.joints.length; i++) {
    const j = input.joints[i];
    const err = j.target !== undefined ? j.target - j.position : 0;
    const vec = j.embedding
      ? l2Normalize(toFloat32(j.embedding)!)
      : l2Normalize(Float32Array.from([j.position, j.velocity ?? 0, j.target ?? j.position, err, i / Math.max(1, input.joints.length), ...new Array(Math.max(0, dim - 5)).fill(0)]));
    g.addNode({
      id: j.id,
      type: "robot_joint",
      modality: "motor",
      label: j.name ?? j.id,
      vec,
      attrs: {
        index: i,
        position: j.position,
        velocity: j.velocity ?? 0,
        target: j.target ?? j.position,
        error: err,
        limits: j.limits ?? null,
        controlMode: input.controlMode ?? "position_delta",
      },
    });
  }
  for (const j of input.joints) {
    if (j.parent && g.hasNode(j.parent)) {
      g.addEdge({ src: j.parent, dst: j.id, type: "kinematic_child", weight: 1.0 });
      g.addEdge({ src: j.id, dst: j.parent, type: "kinematic_parent", weight: 0.8 });
    }
  }
  if (input.goalPose && input.goalPose.length > 0) {
    const ee = input.endEffectorPose ?? new Array(input.goalPose.length).fill(0);
    const delta = input.goalPose.map((v, idx) => v - (ee[idx] ?? 0));
    g.addNode({
      id: "goal_pose",
      type: "robot_goal",
      modality: "motor",
      label: "goal_pose",
      vec: l2Normalize(Float32Array.from(delta)),
      attrs: { goalPose: [...input.goalPose], endEffectorPose: [...ee], poseDelta: delta },
    });
    for (const j of input.joints) {
      g.addEdge({ src: j.id, dst: "goal_pose", type: "targets_goal", weight: 1.0 });
    }
  }
  return g;
}

export interface VideoFramesInput {
  frames: readonly ImageTensorInput[];
  dim?: number;
}

/**
 * Lift a temporal sequence of image tensor walls `[frame_{t-1}, frame_t, ...]` into a
 * spatio-temporal `video` OmniGraph with `temporal_next` edges carrying measured per-patch
 * feature velocity (ΔX = X_t - X_{t-1}) for vision next-frame prediction.
 */
export function fromVideoFrames(input: VideoFramesInput, id = "video"): OmniGraph {
  const frames = input.frames ?? [];
  const dim = input.dim ?? 32;
  const g = new OmniGraph({
    id,
    meta: {
      modality: "video",
      frameCount: frames.length,
      width: frames[0]?.width ?? 0,
      height: frames[0]?.height ?? 0,
      channels: frames[0]?.channels ?? 0,
    },
  });
  if (frames.length === 0) return g;

  const perFrameGraphs = frames.map((f, t) => fromImageTensor({ ...f, dim, pyramidLevels: 0 }, `f${t}`));
  for (let t = 0; t < perFrameGraphs.length; t++) {
    const fg = perFrameGraphs[t];
    const isLatest = t === perFrameGraphs.length - 1;
    for (const n of fg.nodes()) {
      const nid = `t${t}_${n.id}`;
      g.addNode({
        ...n,
        id: nid,
        type: isLatest ? "video_patch_latest" : "video_patch",
        modality: "video",
        t,
        attrs: { ...n.attrs, frameIndex: t, isLatest, patchKey: n.id },
      });
    }
    for (const e of fg.edges()) {
      g.addEdge({ src: `t${t}_${e.src}`, dst: `t${t}_${e.dst}`, type: e.type, weight: e.weight, vec: e.vec });
    }
  }

  // Link corresponding patches across consecutive frames with velocity delta vectors
  for (let t = 0; t + 1 < perFrameGraphs.length; t++) {
    const prevG = perFrameGraphs[t];
    const currG = perFrameGraphs[t + 1];
    for (const pn of prevG.nodes()) {
      const cn = currG.getNode(pn.id);
      if (!cn) continue;
      const dluma = Number(cn.attrs.luma ?? 0) - Number(pn.attrs.luma ?? 0);
      const prevVec = pn.vec ?? new Float32Array(dim);
      const currVec = cn.vec ?? new Float32Array(dim);
      const deltaVec = new Float32Array(Math.min(prevVec.length, currVec.length));
      for (let i = 0; i < deltaVec.length; i++) deltaVec[i] = currVec[i] - prevVec[i];
      g.addEdge({
        src: `t${t}_${pn.id}`,
        dst: `t${t + 1}_${cn.id}`,
        type: "temporal_next",
        weight: 1.0,
        vec: deltaVec,
        attrs: { dluma, prevLuma: pn.attrs.luma ?? 0, currLuma: cn.attrs.luma ?? 0 },
      });
    }
  }
  return g;
}

/** Omni-modal input accepted directly by `NeurosymbolicHarness.decide(...)`. */
export interface OmniInput {
  /** Pre-built OmniGraph (merged with any other modalities present). */
  graph?: OmniGraph;
  /** Solid wall of image tensors (H x W x C or Gh x Gw x D). */
  image?: ImageTensorInput;
  /** Temporal sequence of image tensor walls for vision next-frame prediction. */
  video?: VideoFramesInput | readonly ImageTensorInput[];
  /** Foveated saccade graph of image embeddings. */
  saccades?: SaccadeGraphInput | SaccadeFixation[];
  /** 1D string graph of token embeddings. */
  tokens?: string | readonly string[] | readonly TokenNodeInput[];
  /** Multi-turn dialogue / conversation history. */
  conversation?: readonly DialogueTurnInput[];
  /** Robot kinematic joint/goal state for continuous robot control. */
  robot?: KinematicGraphInput;
  /** Natural-language sentence or goal (automatically parsed into a formal parse tree). */
  sentence?: string;
  goal?: string;
  /** Pre-parsed constituency/dependency AST. */
  parseTree?: ParseTreeNode;
  /** GUI / DOM / UX accessibility graph. */
  ux?: { nodes?: UxNodeInput[]; elements?: UxNodeInput[]; items?: UxNodeInput[]; app?: string; window?: string };
  /** CommandAGI world tools / devices / entities. */
  world?: {
    tools?: WorldToolOrDevice[];
    devices?: WorldToolOrDevice[];
    entities?: WorldToolOrDevice[];
    relations?: Array<{ src: string; dst: string; type: string; weight?: number }>;
  };
  /** Optional raw query embedding (e.g. from CLIP / text encoder) for direct neural matching against image/saccade graphs. */
  queryEmbedding?: Float32Array | readonly number[];
  queryLabel?: string;
  /** Desired output modalities (omit to allow any matched motif head). */
  outputModes?: string[];
  meta?: Record<string, unknown>;
}

/**
 * Lift ANY single-modality or heterogeneous multi-modal input into one unified `OmniGraph`.
 */
export function encodeOmniInput(input: OmniGraph | OmniInput, opts: { dim?: number } = {}): OmniGraph {
  if (input instanceof OmniGraph) return input;
  const dim = opts.dim ?? 32;
  const parts: Array<{ prefix?: string; graph: OmniGraph }> = [];

  if (input.graph) parts.push({ graph: input.graph });
  if (input.image) parts.push({ prefix: "img", graph: fromImageTensor({ ...input.image, dim }) });
  if (input.video) {
    const vInput: VideoFramesInput = "frames" in input.video ? { ...input.video, dim } : { frames: input.video, dim };
    parts.push({ prefix: "vid", graph: fromVideoFrames(vInput) });
  }
  if (input.saccades) {
    const sInput = Array.isArray(input.saccades) ? { fixations: input.saccades } : input.saccades;
    parts.push({ prefix: "sac", graph: fromSaccadeGraph(sInput) });
  }
  if (input.tokens !== undefined) parts.push({ prefix: "tok", graph: fromTokenString(input.tokens, { dim }) });
  if (input.conversation && input.conversation.length > 0) {
    parts.push({ prefix: "dlg", graph: fromConversation(input.conversation, { dim }) });
  }
  if (input.robot) {
    parts.push({ prefix: "rob", graph: fromKinematicGraph(input.robot, { dim }) });
  }
  if (input.parseTree) {
    parts.push({ prefix: "syn", graph: fromParseTree(input.parseTree, { dim }) });
  } else if (input.sentence || input.goal) {
    parts.push({ prefix: "syn", graph: fromParseTree(input.sentence ?? input.goal!, { dim }) });
  }
  if (input.ux) parts.push({ prefix: "ux", graph: fromUxGraph(input.ux, { dim }) });
  if (input.world) parts.push({ prefix: "wld", graph: fromWorldState(input.world, { dim }) });

  if (input.queryEmbedding) {
    const qg = new OmniGraph({ id: "query", meta: { modality: "custom" } });
    qg.addNode({
      id: "node",
      type: "query",
      modality: "custom",
      label: input.queryLabel ?? input.goal ?? input.sentence ?? "query",
      vec: l2Normalize(toFloat32(input.queryEmbedding)!),
      attrs: { label: input.queryLabel ?? input.goal ?? "" },
    });
    parts.push({ prefix: "qry", graph: qg });
  }

  if (parts.length === 0) return new OmniGraph({ id: "empty", meta: input.meta });
  if (parts.length === 1 && !parts[0].prefix) return parts[0].graph;
  return composeGraphs(parts, { id: "omni", meta: input.meta });
}
