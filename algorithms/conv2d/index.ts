import type { AlgoModule, AlgoSnapshot, VizPrimitive } from "@/lib/types";
import { clampWorld, mulberry32 } from "../_shared";

// ─── Types ──────────────────────────────────────────────────────────────────

export interface ConvData {
  /** input image H×W (real-valued; we'll quantize for viz) */
  input: number[][];
  /** first conv layer kernel (3×3) */
  k1: number[][];
  /** second conv layer kernel (3×3) — applied on pooled feature map */
  k2: number[][];
  /** conv1 output (H×W) */
  c1: number[][];
  /** after ReLU */
  r1: number[][];
  /** after 2×2 max pool (H/2 × W/2) */
  p1: number[][];
  /** conv2 output (same shape as p1) */
  c2: number[][];
  /** after ReLU + 2×2 pool (H/4 × W/4) */
  p2: number[][];
  /** flat → dense → 4-class scores */
  scores: number[];
  /** which conv-window cell is currently being highlighted */
  highlight: { layer: 1 | 2; i: number; j: number } | null;
  /** step counter (each step = one window in either conv layer) */
  step: number;
}

export interface ConvParams {
  /** input pattern: drawn shape to detect (X / O / cross / corner) */
  pattern: number;
  /** kernel choice: edge-H, edge-V, blur, sharpen */
  kernel: number;
}

// ─── Input patterns (8×8) ──────────────────────────────────────────────────

function makeInput(pattern: number): number[][] {
  const H = 8;
  const I: number[][] = Array.from({ length: H }, () => new Array(H).fill(0));

  if (pattern === 0) {
    // Letter X
    for (let i = 0; i < H; i++) {
      I[i][i] = 1;
      I[i][H - 1 - i] = 1;
    }
  } else if (pattern === 1) {
    // Letter O (ring)
    const cx = (H - 1) / 2;
    const cy = (H - 1) / 2;
    const r = 2.5;
    for (let i = 0; i < H; i++) {
      for (let j = 0; j < H; j++) {
        const d = Math.sqrt((i - cy) ** 2 + (j - cx) ** 2);
        if (Math.abs(d - r) < 0.6) I[i][j] = 1;
      }
    }
  } else if (pattern === 2) {
    // Plus sign
    for (let i = 0; i < H; i++) I[Math.floor(H / 2)][i] = 1;
    for (let i = 0; i < H; i++) I[i][Math.floor(H / 2)] = 1;
  } else {
    // Checkerboard corner
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) I[i][j] = (i + j) % 2;
  }
  return I;
}

function makeKernel(kernel: number): number[][] {
  if (kernel === 0) {
    // Horizontal edge detector
    return [
      [-1, -1, -1],
      [0, 0, 0],
      [1, 1, 1],
    ];
  } else if (kernel === 1) {
    return [
      [-1, 0, 1],
      [-1, 0, 1],
      [-1, 0, 1],
    ];
  } else if (kernel === 2) {
    // Box blur
    return [
      [1 / 9, 1 / 9, 1 / 9],
      [1 / 9, 1 / 9, 1 / 9],
      [1 / 9, 1 / 9, 1 / 9],
    ];
  } else {
    // Sharpen
    return [
      [0, -1, 0],
      [-1, 5, -1],
      [0, -1, 0],
    ];
  }
}

// ─── Math ───────────────────────────────────────────────────────────────────

function conv2d(input: number[][], kernel: number[][]): number[][] {
  const H = input.length;
  const W = input[0].length;
  const KH = kernel.length;
  const KW = kernel[0].length;
  const outH = H - KH + 1;
  const outW = W - KW + 1;
  const out: number[][] = Array.from({ length: outH }, () => new Array(outW).fill(0));
  for (let i = 0; i < outH; i++) {
    for (let j = 0; j < outW; j++) {
      let s = 0;
      for (let ki = 0; ki < KH; ki++) {
        for (let kj = 0; kj < KW; kj++) {
          s += input[i + ki][j + kj] * kernel[ki][kj];
        }
      }
      out[i][j] = s;
    }
  }
  return out;
}

function relu(x: number[][]): number[][] {
  return x.map((r) => r.map((v) => Math.max(0, v)));
}

function maxPool2(x: number[][]): number[][] {
  const H = x.length;
  const W = x[0]?.length ?? 0;
  if (H < 2 || W < 2) return x; // pass-through for 1×1 etc.
  const outH = Math.floor(H / 2);
  const outW = Math.floor(W / 2);
  const out: number[][] = Array.from({ length: outH }, () => new Array(outW).fill(0));
  for (let i = 0; i < outH; i++) {
    for (let j = 0; j < outW; j++) {
      const a = x[2 * i][2 * j];
      const b = x[2 * i][2 * j + 1];
      const c = x[2 * i + 1][2 * j];
      const d = x[2 * i + 1][2 * j + 1];
      out[i][j] = Math.max(a, b, c, d);
    }
  }
  return out;
}

// ─── Viz: draw a small heatmap-like grid in the world domain ────────────────

/**
 * Draw an H×W grid inside the world rect [x0, x0+w] × [y0, y0+h].
 * Cells are colored by value. A focus cell (fi, fj) is highlighted with a ring.
 */
function drawGrid(
  prims: VizPrimitive[],
  grid: number[][],
  x0: number,
  y0: number,
  w: number,
  h: number,
  colorScale: [string, string] = ["#0f172a", "#22d3ee"],
  focus?: { i: number; j: number } | null
) {
  const H = grid.length;
  const W = grid[0].length;
  let mn = Infinity, mx = -Infinity;
  for (const row of grid) for (const v of row) { if (v < mn) mn = v; if (v > mx) mx = v; }
  const range = mx - mn || 1;

  const cellW = w / W;
  const cellH = h / H;
  for (let i = 0; i < H; i++) {
    for (let j = 0; j < W; j++) {
      const t = (grid[i][j] - mn) / range;
      prims.push({
        kind: "region",
        points: [
          { x: x0 + j * cellW, y: y0 + h - (i + 1) * cellH },
          { x: x0 + (j + 1) * cellW, y: y0 + h - (i + 1) * cellH },
          { x: x0 + (j + 1) * cellW, y: y0 + h - i * cellH },
          { x: x0 + j * cellW, y: y0 + h - i * cellH },
        ],
        color: colorScale[1],
        opacity: 0.15 + 0.85 * Math.abs(t),
      });
    }
  }
  // Focus ring
  if (focus) {
    const fi = focus.i;
    const fj = focus.j;
    const xL = x0 + fj * cellW;
    const yT = y0 + h - (fi + 1) * cellH;
    const xR = x0 + (fj + 1) * cellW;
    const yB = y0 + h - fi * cellH;
    prims.push({
      kind: "region",
      points: [
        { x: xL, y: yT },
        { x: xR, y: yT },
        { x: xR, y: yB },
        { x: xL, y: yB },
      ],
      color: "#f59e0b",
      opacity: 0.18,
    });
    // Border on each side
    prims.push({
      kind: "line",
      x1: xL, y1: yT, x2: xR, y2: yT, color: "#f59e0b", width: 1.5,
    });
    prims.push({
      kind: "line",
      x1: xL, y1: yB, x2: xR, y2: yB, color: "#f59e0b", width: 1.5,
    });
    prims.push({
      kind: "line",
      x1: xL, y1: yT, x2: xL, y2: yB, color: "#f59e0b", width: 1.5,
    });
    prims.push({
      kind: "line",
      x1: xR, y1: yT, x2: xR, y2: yB, color: "#f59e0b", width: 1.5,
    });
  }
}

function drawKernel(
  prims: VizPrimitive[],
  k: number[][],
  x0: number,
  y0: number,
  cellSize: number
) {
  const KH = k.length;
  const KW = k[0].length;
  // Min-max normalize for color
  let mn = Infinity, mx = -Infinity;
  for (const row of k) for (const v of row) { if (v < mn) mn = v; if (v > mx) mx = v; }
  const range = mx - mn || 1;

  for (let i = 0; i < KH; i++) {
    for (let j = 0; j < KW; j++) {
      const v = k[i][j];
      const t = (v - mn) / range;
      prims.push({
        kind: "region",
        points: [
          { x: x0 + j * cellSize, y: y0 - (i + 1) * cellSize },
          { x: x0 + (j + 1) * cellSize, y: y0 - (i + 1) * cellSize },
          { x: x0 + (j + 1) * cellSize, y: y0 - i * cellSize },
          { x: x0 + j * cellSize, y: y0 - i * cellSize },
        ],
        color: v >= 0 ? "#22d3ee" : "#ef4444",
        opacity: 0.2 + 0.8 * Math.abs(t),
      });
    }
  }
}

// ─── Viz ────────────────────────────────────────────────────────────────────

function buildViz(data: ConvData): VizPrimitive[] {
  const prims: VizPrimitive[] = [];

  // Layout: 4 columns × 1 row.
  //   [Input 8×8]  [K1 3×3]  [C1 6×6 + ReLU + P1 3×3]  [K2 3×3 + C2 1×1 + P2 — too small]
  // Trim: just show input → k1 → c1 (ReLU) → p1 → k2 → c2 → scores
  // To fit 8 columns we'll scale aggressively.

  // ── Input image (top-left)
  drawGrid(prims, data.input, 0.04, 0.88, 0.22, 0.22, ["#0f172a", "#22d3ee"]);

  // ── K1 kernel (small)
  drawKernel(prims, data.k1, 0.04, 0.62, 0.045);

  // ── C1 output 6×6 (centered between input and ReLU)
  drawGrid(
    prims,
    data.c1,
    0.30,
    0.88,
    0.20,
    0.20,
    ["#0f172a", "#f59e0b"],
    data.highlight?.layer === 1
      ? { i: data.highlight.i, j: data.highlight.j }
      : null
  );

  // ── ReLU output
  drawGrid(prims, data.r1, 0.54, 0.88, 0.20, 0.20);

  // ── P1 (max pool) 3×3
  drawGrid(prims, data.p1, 0.78, 0.88, 0.18, 0.18);

  // ── K2 kernel (small)
  drawKernel(prims, data.k2, 0.30, 0.62, 0.045);

  // ── C2 1×1 (one cell)
  if (data.c2.length === 1) {
    drawGrid(prims, data.c2, 0.54, 0.88 - 0.34, 0.10, 0.10);
  }

  // ── P2 (1×1) — scores
  for (let i = 0; i < 4; i++) {
    const x = 0.78;
    const yBase = 0.88 - 0.34;
    const y = yBase + (3 - i) * 0.08;
    const w = 0.16;
    const score = data.scores[i];
    prims.push({
      kind: "region",
      points: [
        { x, y: y - 0.06 },
        { x: x + w, y: y - 0.06 },
        { x: x + w, y: y + 0.02 },
        { x, y: y + 0.02 },
      ],
      color: i === argmax(data.scores) ? "#10b981" : "#22d3ee",
      opacity: 0.2 + 0.7 * Math.abs(score),
    });
    prims.push({
      kind: "text",
      x: x + 0.01,
      y: y - 0.025,
      text: `class ${i}: ${score.toFixed(2)}`,
      color: "#e2e8f0",
      size: 8,
    });
  }

  // Column labels
  prims.push({
    kind: "text",
    x: 0.04,
    y: 0.93,
    text: `Input ${data.input.length}×${data.input[0].length}`,
    color: "#94a3b8",
    size: 9,
  });
  prims.push({
    kind: "text",
    x: 0.30,
    y: 0.93,
    text: `Conv1 6×6`,
    color: "#94a3b8",
    size: 9,
  });
  prims.push({
    kind: "text",
    x: 0.54,
    y: 0.93,
    text: `ReLU`,
    color: "#94a3b8",
    size: 9,
  });
  prims.push({
    kind: "text",
    x: 0.78,
    y: 0.93,
    text: `MaxPool 3×3`,
    color: "#94a3b8",
    size: 9,
  });
  prims.push({
    kind: "text",
    x: 0.04,
    y: 0.66,
    text: `Kernel 3×3`,
    color: "#94a3b8",
    size: 9,
  });
  prims.push({
    kind: "text",
    x: 0.30,
    y: 0.66,
    text: `Kernel 3×3`,
    color: "#94a3b8",
    size: 9,
  });
  prims.push({
    kind: "text",
    x: 0.78,
    y: 0.43,
    text: `Dense (4 classes)`,
    color: "#94a3b8",
    size: 9,
  });

  prims.push({
    kind: "text",
    x: 0.01,
    y: 0.04,
    text: `Step ${data.step} — ${data.highlight ? `conv${data.highlight.layer} window @ (${data.highlight.i}, ${data.highlight.j})` : "no active window"}`,
    color: "#94a3b8",
    size: 11,
  });

  return prims;
}

function argmax(arr: number[]): number {
  let mi = 0, mv = -Infinity;
  for (let i = 0; i < arr.length; i++) if (arr[i] > mv) { mv = arr[i]; mi = i; }
  return mi;
}

// ─── Algorithm Module ───────────────────────────────────────────────────────

const conv2dAlgo: AlgoModule<ConvData, ConvParams> = {
  meta: {
    id: "conv2d",
    name: "Convolutional Neural Network",
    category: "Neural Networks",
    description:
      "Forward pass through a small ConvNet: input → conv (3×3) → ReLU → max-pool 2×2 → conv → ReLU → pool → dense → 4-way softmax. The 3×3 kernel slides over the input, computing one output cell at a time; we highlight each window so you can see the convolution as a literal sliding operation.",
    params: [
      {
        key: "pattern",
        label: "Input pattern",
        type: "select",
        options: [
          { value: 0, label: "X" },
          { value: 1, label: "O" },
          { value: 2, label: "Plus" },
          { value: 3, label: "Checker" },
        ],
        default: 0,
      },
      {
        key: "kernel",
        label: "Conv1 kernel",
        type: "select",
        options: [
          { value: 0, label: "Horizontal edge" },
          { value: 1, label: "Vertical edge" },
          { value: 2, label: "Blur" },
          { value: 3, label: "Sharpen" },
        ],
        default: 0,
      },
    ],
  },

  initState(params) {
    const input = makeInput(Number(params.pattern));
    const k1 = makeKernel(Number(params.kernel));
    const k2 = makeKernel(0); // second conv is always a horizontal edge
    const c1 = conv2d(input, k1);
    const r1 = relu(c1);
    const p1 = maxPool2(r1);
    const c2 = conv2d(p1, k2);
    return {
      input,
      k1,
      k2,
      c1,
      r1,
      p1,
      c2,
      p2: maxPool2(relu(c2)),
      scores: denseHead(maxPool2(relu(c2))),
      highlight: null,
      step: 0,
    };
  },

  getInitialViz(data) {
    return buildViz(data);
  },

  onCanvasClick(_data, _wx, _wy) {
    return null;
  },

  *stepGenerator(data, params) {
    const d: ConvData = {
      input: data.input.map((r) => r.slice()),
      k1: data.k1.map((r) => r.slice()),
      k2: data.k2.map((r) => r.slice()),
      c1: data.c1.map((r) => r.slice()),
      r1: data.r1.map((r) => r.slice()),
      p1: data.p1.map((r) => r.slice()),
      c2: data.c2.map((r) => r.slice()),
      p2: data.p2.map((r) => r.slice()),
      scores: data.scores.slice(),
      highlight: null,
      step: 0,
    };

    let step = 0;
    yield {
      step: step++,
      data: clone(d),
      viz: buildViz(d),
      explanation:
        `**Setup.** Input is an 8×8 grayscale image of a shape (X, O, plus, or checker). ` +
        `Two conv layers with 3×3 kernels, ReLU activations, 2×2 max-pooling, and a final dense layer ` +
        `produce 4 class scores. We'll animate each conv window — the orange box is the current kernel position.`,
    } satisfies AlgoSnapshot;

    // ── Layer 1: 6×6 windows (i,j ∈ [0,5]) ─────────────────────────────
    for (let i = 0; i < 6; i++) {
      for (let j = 0; j < 6; j++) {
        d.highlight = { layer: 1, i, j };
        d.step = step;
        yield {
          step: step++,
          data: clone(d),
          viz: buildViz(d),
          explanation:
            `**Conv1 window @ (${i}, ${j})**. ` +
            `Output cell c1[${i}][${j}] = Σ kernel · input_patch. ` +
            `The patch is rows ${i}..${i + 2}, cols ${j}..${j + 2} of the input.`,
        } satisfies AlgoSnapshot;
      }
    }

    d.highlight = null;
    d.step = step;
    yield {
      step: step++,
      data: clone(d),
      viz: buildViz(d),
      explanation:
        `**Layer 1 complete.** 6×6 feature map produced (kernel slid over all 36 positions). ` +
        `Next, ReLU zeros negative values, then 2×2 max-pool downsamples to 3×3.`,
    } satisfies AlgoSnapshot;

    // ── Layer 2: 1×1 output (input is 3×3, kernel 3×3 → 1×1) ───────────
    for (let i = 0; i < 1; i++) {
      for (let j = 0; j < 1; j++) {
        d.highlight = { layer: 2, i, j };
        d.step = step;
        yield {
          step: step++,
          data: clone(d),
          viz: buildViz(d),
          explanation:
            `**Conv2 window @ (0, 0).** With a 3×3 pooled input and a 3×3 kernel, only one output cell survives. ` +
            `It's a single number summarizing the whole pooled feature map.`,
        } satisfies AlgoSnapshot;
      }
    }

    d.highlight = null;
    d.step = step;
    yield {
      step: step++,
      data: clone(d),
      viz: buildViz(d),
      explanation:
        `**Forward pass complete.** Final softmax-style scores (top-1 class is bright green). ` +
        `Notice how the choice of conv1 kernel — edge vs. blur vs. sharpen — changes the feature map ` +
        `and therefore the final classification.`,
    } satisfies AlgoSnapshot;
  },
};

function denseHead(flat: number[][]): number[] {
  // flat is 1×1 (after the second pool). 4-class "logits" hand-crafted.
  // Guard against degenerate 0×0 output from maxPool on a 1×1 input.
  const v = flat[0]?.[0] ?? 0;
  return [Math.tanh(v), Math.tanh(-v * 0.5), Math.tanh(v * 0.7 + 0.3), Math.tanh(-v * 0.3 + 0.2)];
}

function clone(d: ConvData): ConvData {
  return {
    input: d.input.map((r) => r.slice()),
    k1: d.k1.map((r) => r.slice()),
    k2: d.k2.map((r) => r.slice()),
    c1: d.c1.map((r) => r.slice()),
    r1: d.r1.map((r) => r.slice()),
    p1: d.p1.map((r) => r.slice()),
    c2: d.c2.map((r) => r.slice()),
    p2: d.p2.map((r) => r.slice()),
    scores: d.scores.slice(),
    highlight: d.highlight ? { ...d.highlight } : null,
    step: d.step,
  };
}

export default conv2dAlgo;
